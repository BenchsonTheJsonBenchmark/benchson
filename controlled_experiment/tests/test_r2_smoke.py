"""Local tests for the R2 aLoRA GPU smoke (no torch, transformers, peft, GPU or network). The GPU-only code cannot run here, so it is tested through (a) the pure verification functions it calls, (b) the
real PEFT 0.19.1 aLoRA semantics re-implemented from the PEFT source (mask = positions >= T - offset, offset = T - start of the LAST occurrence), (c) tiny stand-ins for torch / transformers / peft that let the
wrapper shims (LoraConfig injection, ALoraLinearVariant recorder, R2SmokeTrainer.compute_loss recording) execute, and (d) static cross-reference checks that every helper the GPU scripts call exists.
Run (from controlled_experiment/): python3 -m unittest tests.test_r2_smoke"""
import ast
import hashlib
import importlib
import json
import os
import re
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.dirname(HERE)
ROOT = os.path.dirname(CE)
SCRIPTS = os.path.join(CE, "scripts")
sys.path.insert(0, SCRIPTS)
import r2_alora_cpu_check as C  # noqa: E402
import r2_smoke as S  # noqa: E402
from tests.test_r2_alora_cpu_check import FakeTok, row  # noqa: E402

TRAIN_LORA = os.path.join(ROOT, "original_training", "scripts", "train_lora.py")
INV = S.INVOCATION_IDS
NEW_PY = ("r2_smoke.py", "r2_smoke_trainer.py", "run_r2_smoke.py", "r2_lmeval_probe.py", "r2_s02_diagnose.py")


def fake_tmam():
    return C.load_original(TRAIN_LORA)[0]


def good_manifest():
    n_t, n_v = S.SMOKE_N_TRAIN, S.SMOKE_N_VAL
    sha = "a" * 64
    return {"smoke": True, "mode": S.PURPOSE, "data_file": "r2_smoke_data.jsonl", "n_train": n_t, "n_val": n_v, "epochs": 3, **S.smoke_steps(), "model": S.P.MODEL, "revision": S.P.REVISION,
            "overrides": {}, "invocation_ids": list(INV), "test_rows_used": False, "r1_artifacts_modified": False,
            "parent": {"manifest_sha256": sha, "data_sha256": sha, "selection": {"train_file_rows": list(range(n_t)), "val_file_rows": list(range(6250, 6250 + n_v))},
                       "selected_row_sha256": [sha] * (n_t + n_v)}}


class TestSelection(unittest.TestCase):
    def cands(self, n=400, start=0):
        cl = ["complete"] * 6 + ["partial"] * 2 + ["fully_masked_template_cut"] + ["fully_masked_no_target_tokens"]
        return [{"index": start + i, "task": ("create", "fix", "modify")[i % 3], "cls": cl[i % len(cl)], "sha": hashlib.sha256(str(i).encode()).hexdigest()} for i in range(n)]

    def test_quotas_balance_and_determinism(self):
        tr, va = self.cands(), [{**c, "cls": "complete"} for c in self.cands(60, 1000)]
        a = S.select_rows(tr, va)
        b = S.select_rows(list(reversed(tr)), list(reversed(va)))
        self.assertEqual(a, b)                                           # independent of input order
        t_idx, v_idx, short = a
        self.assertEqual((len(t_idx), len(v_idx), short), (54, 6, {}))
        self.assertEqual(t_idx, sorted(t_idx))
        cls = {c["index"]: c for c in tr + va}
        counts = {}
        for i in t_idx:
            counts[cls[i]["cls"]] = counts.get(cls[i]["cls"], 0) + 1
        self.assertEqual(counts, dict(S.TRAIN_QUOTA))
        self.assertEqual({cls[i]["task"] for i in t_idx}, {"create", "fix", "modify"})
        self.assertEqual(sorted(cls[i]["task"] for i in v_idx), ["create", "create", "fix", "fix", "modify", "modify"])

    def test_shortfall_is_topped_up_from_complete_and_recorded(self):
        tr = [c for c in self.cands() if c["cls"] != "fully_masked_no_target_tokens"]
        va = [{**c, "cls": "complete"} for c in self.cands(60, 1000)]
        t_idx, v_idx, short = S.select_rows(tr, va)
        self.assertEqual(len(t_idx), 54)
        self.assertEqual(short["fully_masked_no_target_tokens"], {"wanted": 2, "found": 0})

    def test_too_few_rows_is_an_error(self):
        with self.assertRaises(S.P.SmokeError):
            S.select_rows(self.cands(20), [{**c, "cls": "complete"} for c in self.cands(60, 1000)])
        with self.assertRaises(S.P.SmokeError):
            S.select_rows(self.cands(), [{**c, "cls": "complete"} for c in self.cands(3, 1000)])

    def test_real_row_analysis_feeds_the_selection(self):
        tok, fn = FakeTok(), fake_tmam()
        rows = [row(user=f"u{i}", answer=json.dumps({"k": i}), task=("create", "fix", "modify")[i % 3]) for i in range(30)] + [row(user="word " * 3000) for _ in range(12)]
        cands = []
        for k, r in enumerate(rows):
            a = C.analyse_row(r, tok, fn, INV, 2048)
            self.assertEqual(a["failures"], [])
            cands.append({"index": k, "task": a["task"], "cls": a["class"], "sha": str(k)})
        self.assertEqual({c["cls"] for c in cands}, {"complete", "fully_masked_template_cut"})


class TestManifestAndGuards(unittest.TestCase):
    def test_good_manifest(self):
        self.assertEqual(S.manifest_problems(good_manifest()), [])
        self.assertEqual(S.smoke_steps(), {"microbatches_per_epoch": 27, "steps_per_epoch": 4, "total_steps": 12, "last_window_microbatches": 3})
        self.assertTrue(S.Q.split_arithmetic_ok(54, 6))

    def test_each_violation_is_refused(self):
        for key, bad in (("smoke", False), ("mode", "r1"), ("n_train", 6250), ("n_val", 695), ("total_steps", 1173), ("epochs", 1), ("model", "x"), ("revision", "y"), ("overrides", {"max_steps": 5}),
                         ("invocation_ids", [1, 2, 3]), ("test_rows_used", True), ("r1_artifacts_modified", True)):
            m = good_manifest()
            m[key] = bad
            self.assertTrue(S.manifest_problems(m), key)
        m = good_manifest()
        m["parent"]["selected_row_sha256"] = []
        self.assertTrue(S.manifest_problems(m))

    def test_full_r1_manifest_is_refused(self):
        full = {"n_train": 6250, "n_val": 695, "total_steps": 1173, "steps_per_epoch": 391, "epochs": 3, "data_file": "r1_train_test.jsonl"}
        self.assertTrue(len(S.manifest_problems(full)) >= 3)

    def test_run_location(self):
        self.assertEqual(S.run_location_problems("/home/u/ibm-benchson/r2_smoke_runs", "r2smoke-123-r0"), [])
        for base in ("/home/u/ibm-benchson/r1_runs", "/home/u/ibm-benchson/r2_runs", "/home/u/ibm-benchson/r0_runs", "/home/u/ibm-benchson/r1_smoke_runs", "/home/u/r2_smoke_runs/r1_runs/r2_smoke_runs"):
            self.assertTrue(S.run_location_problems(base, "r2smoke-123-r0"), base)
        for rid in ("r1-123-r0", "r2-123-r0", "r2smoke-0-r0", "r2smoke-12", "../r2smoke-1-r0", "r2smoke-1-r01"):
            self.assertTrue(S.run_location_problems("/x/r2_smoke_runs", rid), rid)

    def test_argv_guard(self):
        ok = S.wrapper_argv("/snap", "/d.jsonl", "/o", "/r.json")
        self.assertEqual(S.argv_problems(ok), [])
        self.assertEqual(ok[-6:], ["--data_path", "/d.jsonl", "--output_dir", "/o", "--model_name", "/snap"])
        for extra in (["--num_train_epochs", "30"], ["--learning_rate", "1e-3"], ["--max_steps", "5"], ["--per_device_train_batch_size", "8"]):
            self.assertTrue(S.argv_problems(ok + extra), extra)
        self.assertTrue(S.argv_problems(["--protocol", "strict", "--trainer-class", S.TRAINER_SPEC, "--", "--data_path", "a", "--output_dir", "b", "--model_name", "c"]))
        self.assertTrue(S.argv_problems(["--protocol", "corrected", "--trainer-class", "zero_safe_trainer:ZeroSafeTrainer", "--", "--data_path", "a", "--output_dir", "b", "--model_name", "c"]))
        self.assertTrue(S.argv_problems(["--protocol", "corrected"]))

    def test_guard_combines_everything(self):
        argv = S.wrapper_argv("/s", "/d", "/o", "/r")
        self.assertEqual(S.guard_problems(good_manifest(), "/x/r2_smoke_runs", "r2smoke-9-r0", argv), [])
        self.assertTrue(S.guard_problems(good_manifest(), "/x/r1_runs", "r1-9-r0", argv + ["--num_train_epochs", "3"]))

    def test_data_problems_byte_identity(self):
        parent = [json.dumps(row(user=f"u{i}", answer=json.dumps({"i": i}))).encode() for i in range(80)]
        m = good_manifest()
        sel_t, sel_v = list(range(0, 54)), list(range(60, 66))
        m["parent"]["selection"] = {"train_file_rows": sel_t, "val_file_rows": sel_v}
        lines = [parent[i] for i in sel_t + sel_v]
        m["parent"]["selected_row_sha256"] = [S.row_sha(l) for l in lines]
        self.assertEqual(S.data_problems(lines, m, parent), [])
        changed = list(lines)
        changed[3] = changed[3].replace(b"u3", b"u3 ")
        self.assertTrue(S.data_problems(changed, m, parent))
        self.assertTrue(S.data_problems(lines[:-1], m, parent))
        swapped = list(lines)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        self.assertTrue(S.data_problems(swapped, m, parent))
        reordered_parent = list(parent)
        reordered_parent[0], reordered_parent[5] = reordered_parent[5], reordered_parent[0]
        self.assertTrue(S.data_problems(lines, m, reordered_parent))


class TestOriginalRecipe(unittest.TestCase):
    def test_injection_baseline_equals_the_real_original_script(self):
        _, template, recipe = C.load_original(TRAIN_LORA)
        rec = {k: v for k, v in recipe.items() if k != "task_type"}                       # task_type is TaskType.CAUSAL_LM (not a literal)
        self.assertEqual(rec, {k: v for k, v in S.ORIGINAL_LORA_KWARGS.items() if k != "task_type"})
        self.assertNotIn("alora_invocation_tokens", recipe)
        self.assertEqual(template, C.INVOCATION_TEXT)

    def test_injected_config_problems(self):
        self.assertEqual(S.injected_config_problems(dict(S.ORIGINAL_LORA_KWARGS)), [])
        for k, bad in (("r", 32), ("lora_alpha", 16), ("lora_dropout", 0.1), ("bias", "all"), ("task_type", "SEQ_CLS"), ("target_modules", ["q_proj"])):
            self.assertTrue(S.injected_config_problems({**S.ORIGINAL_LORA_KWARGS, k: bad}), k)
        self.assertTrue(S.injected_config_problems({**S.ORIGINAL_LORA_KWARGS, "use_dora": True}))
        self.assertTrue(S.injected_config_problems({k: v for k, v in S.ORIGINAL_LORA_KWARGS.items() if k != "r"}))
        enum_like = types.SimpleNamespace(value="CAUSAL_LM")
        self.assertEqual(S.injected_config_problems({**S.ORIGINAL_LORA_KWARGS, "task_type": enum_like}), [])

    def test_saved_config_problems(self):
        good = {**{k: v for k, v in S.ORIGINAL_LORA_KWARGS.items() if k != "task_type"}, "peft_type": "LORA", "alora_invocation_tokens": list(INV)}
        self.assertEqual(S.saved_config_problems(good), [])
        self.assertEqual(S.saved_config_problems({**good, "peft_type": "PeftType.LORA"}), [])
        for k, bad in (("alora_invocation_tokens", None), ("alora_invocation_tokens", [100264, 78191]), ("peft_type", "ADALORA"), ("r", 32), ("target_modules", ["q_proj"])):
            self.assertTrue(S.saved_config_problems({**good, k: bad}), k)


def peft_offsets(batch):
    """PEFT 0.19.1 calculate_alora_offsets, re-implemented from the source: seq_len - start of the LAST occurrence (None if absent)."""
    out = []
    for seq in batch:
        best = -1
        for i in range(len(seq) - 2):
            if seq[i:i + 3] == INV and i > best:
                best = i
        out.append(len(seq) - best if best != -1 else None)
    return out


def peft_mask(T, offsets):
    return [[p >= T - (0 if o is None else min(o, T)) for p in range(T)] for o in offsets]


def collate(rows, tok, fn):
    feats = [fn(r, tok, 2048, list(INV)) for r in rows]
    mx = max(len(f["input_ids"]) for f in feats)
    ids = [f["input_ids"] + [tok.pad_token_id] * (mx - len(f["input_ids"])) for f in feats]
    lab = [f["labels"] + [-100] * (mx - len(f["labels"])) for f in feats]
    return ids, lab


def record(ids, lab, n_calls=S.N_ADAPTED_MODULES, offsets=None):
    return {"T": len(ids[0]), "B": len(ids), "n_calls": n_calls, "offsets": peft_offsets(ids) if offsets is None else offsets, "distinct_offset_lists": 1, "input_ids": ids,
            "first_supervised": [next((i for i, l in enumerate(r) if l != -100), None) for r in lab]}


class TestForwardRecords(unittest.TestCase):
    def setUp(self):
        self.tok, self.fn = FakeTok(), fake_tmam()

    def test_padded_batches_all_classes_pass_and_cover_the_supervision(self):
        long_ = row(user="word " * 3000)
        mixes = [[row(), row(user="a much longer user message " * 5, answer='{"x": [1, 2, 3, 4, 5, 6]}')], [row(), long_], [long_, long_], [row(answer='{"a": 1, "b": 2, "c": 3}'), row(user="u " * 100)]]
        for batch in mixes:
            ids, lab = collate(batch, self.tok, self.fn)
            rec = record(ids, lab)
            self.assertEqual(S.forward_record_problems(rec), [], batch[0]["messages"][1]["content"][:10])
            mask = peft_mask(rec["T"], rec["offsets"])
            for r, (l, m) in enumerate(zip(lab, mask)):
                sup = [i for i, x in enumerate(l) if x != -100]
                self.assertTrue(all(m[i] for i in sup))                      # every supervised token lies inside the adapter-active window
                self.assertFalse(any(m[i] for i in range(0, max(0, rec["T"] - rec["offsets"][r]))) if rec["offsets"][r] else any(m))

    def test_rows_without_supervision_are_not_activation_failures(self):
        ids, lab = collate([row(user="word " * 3000), row(user="word " * 3000)], self.tok, self.fn)
        rec = record(ids, lab)
        self.assertEqual(rec["offsets"], [None, None])                     # template removed by truncation: PEFT activates nothing, as intended
        self.assertEqual(rec["first_supervised"], [None, None])
        self.assertEqual(S.forward_record_problems(rec), [])

    def test_failures_are_detected(self):
        ids, lab = collate([row(), row(answer='{"b": 2}')], self.tok, self.fn)
        good = record(ids, lab)
        self.assertEqual(S.forward_record_problems(good), [])
        self.assertTrue(S.forward_record_problems({**good, "n_calls": 279}))
        self.assertTrue(S.forward_record_problems({**good, "offsets": [good["offsets"][0] + 1, good["offsets"][1]]}))
        self.assertTrue(S.forward_record_problems({**good, "offsets": [None, good["offsets"][1]]}))
        self.assertTrue(S.forward_record_problems({**good, "offsets": []}))
        self.assertTrue(S.forward_record_problems({**good, "distinct_offset_lists": 2}))
        early = {**good, "first_supervised": [good["first_supervised"][0] - 1, good["first_supervised"][1]]}
        self.assertTrue(S.forward_record_problems(early))                  # supervision starting inside the invocation
        weird = {**good, "offsets": [None, None]}
        self.assertTrue(S.forward_record_problems(weird))                  # supervised rows but nothing activated

    def test_last_occurrence_semantics_with_a_duplicated_sequence(self):
        ids, lab = collate([row(user="x " + C.INVOCATION_TEXT + " y")], self.tok, self.fn)
        rec = record(ids, lab)
        self.assertEqual(S.forward_record_problems(rec), [])
        self.assertEqual(rec["offsets"], [len(ids[0]) - C.find_occurrences(ids[0], INV)[-1]])

    def test_expected_offset_matches_the_peft_formula(self):
        for ids in ([1, 2] + INV + [4, 5], INV, [1, 2, 3], INV + [9] + INV + [8], [100264, 78191, 5, 100265]):
            self.assertEqual(S.expected_offset(ids), peft_offsets([ids])[0])


class TestVerificationFunctions(unittest.TestCase):
    def test_delta(self):
        d = [0.0] * 5 + [0.3] * 7
        self.assertEqual(S.delta_problems(d, 5, 12), [])
        self.assertTrue(S.delta_problems([0.0] * 4 + [1e-9] + [0.3] * 7, 5, 12))          # a change before the start
        self.assertTrue(S.delta_problems([0.0] * 12, 5, 12))                              # no change after the start (B still zero)
        self.assertTrue(S.delta_problems(d, 5, 13))

    def test_prefix_and_broken(self):
        self.assertEqual(S.prefix_problems(0.0, 0.4, 0.0, 10), [])
        self.assertTrue(S.prefix_problems(0.2, 0.4, 0.0, 10))
        self.assertTrue(S.prefix_problems(0.0, 0.0, 0.0, 10))
        self.assertEqual(S.prefix_problems(0.01, 0.4, 0.01, 10), [])                      # within the measured noise floor
        self.assertEqual(S.broken_invocation_problems(0.0, 0.0), [])
        self.assertTrue(S.broken_invocation_problems(0.3, 0.0))

    def test_generation(self):
        g = {"active_tokens": [1, 2], "base_tokens": [1, 3], "broken_tokens": [5, 6], "broken_base_tokens": [5, 6], "first_logit_diff_active_vs_base": 0.2, "uncached_first_token_equal": True, "uncached_full_equal": True}
        self.assertEqual(S.generation_problems(g), [])
        for k, bad in (("broken_tokens", [5, 7]), ("first_logit_diff_active_vs_base", 0.0), ("uncached_first_token_equal", False)):
            self.assertTrue(S.generation_problems({**g, k: bad}), k)

    def test_decode_records(self):
        ok = {repr([3])}
        self.assertEqual(S.decode_record_problems(ok, ok, 280 * 15, 16), [])
        self.assertEqual(S.decode_record_problems(ok, set(), 0, 1), [])
        self.assertTrue(S.decode_record_problems({repr([4])}, ok, 280 * 15, 16))
        self.assertTrue(S.decode_record_problems(ok, {repr([None])}, 280 * 15, 16))
        self.assertTrue(S.decode_record_problems(ok, ok, 280 * 10, 16))
        self.assertTrue(S.decode_record_problems(ok, set(), 0, 16))

    def test_gradients_and_weights(self):
        steps = [{"n_grads": 560, "grad_finite": True, "weights_finite": True, "grad_norm": 0.5} for _ in range(12)]
        self.assertEqual(S.grad_problems(steps, 12), [])
        self.assertTrue(S.grad_problems(steps[:11], 12))
        self.assertTrue(S.grad_problems([{**steps[0], "grad_finite": False}] + steps[1:], 12))
        self.assertTrue(S.grad_problems([{**steps[0], "weights_finite": False}] + steps[1:], 12))
        self.assertTrue(S.grad_problems([{**steps[0], "n_grads": 280}] + steps[1:], 12))
        self.assertTrue(S.grad_problems([{**steps[0], "grad_norm": 0.0}] + steps[1:], 12))
        w = {"n_A_tensors": 280, "n_A_changed": 280, "n_B_tensors": 280, "n_B_changed": 280, "max_abs_change_A": 1e-4, "max_abs_change_B": 1e-3, "B_initially_zero": True}
        self.assertEqual(S.weight_change_problems(w), [])
        for k, bad in (("n_B_changed", 279), ("n_A_changed", 0), ("B_initially_zero", False), ("n_A_tensors", 279)):
            self.assertTrue(S.weight_change_problems({**w, k: bad}), k)

    def test_reload(self):
        r = {"config_tokens": list(INV), "config_tokens_reloaded": list(INV), "offsets_reloaded": [90], "offsets_expected": [90], "logit_diff_vs_trained": 0.0, "noise_floor": 0.0}
        self.assertEqual(S.reload_problems(r), [])
        for k, bad in (("config_tokens_reloaded", []), ("config_tokens_reloaded", None), ("offsets_reloaded", [None]), ("logit_diff_vs_trained", 0.5)):
            self.assertTrue(S.reload_problems({**r, k: bad}), k)

    def test_probe(self):
        pre = [{"T": 700, "B": 1, "offsets": [3], "prompt_tokens": 700}, {"T": 650, "B": 1, "offsets": [3], "prompt_tokens": 650}]
        p = {"adapter": {"docs": 2, "prefill_records": 2, "prefill": pre, "decode_passes": 60, "decode_calls_with_offset": 60, "decode_offsets_not_3": 0, "variant_calls": 280 * 62}, "base": {"variant_calls": 0}}
        self.assertEqual(S.probe_problems(p), [])
        import copy
        for mut in (lambda q: q["base"].update(variant_calls=5), lambda q: q["adapter"].update(prefill_records=1), lambda q: q["adapter"]["prefill"][0].update(offsets=[None]),
                    lambda q: q["adapter"]["prefill"][1].update(T=651), lambda q: q["adapter"].update(decode_calls_with_offset=0), lambda q: q["adapter"].update(decode_offsets_not_3=2), lambda q: q["adapter"].update(docs=0, prefill_records=0, prefill=[])):
            q = copy.deepcopy(p)
            mut(q)
            self.assertTrue(S.probe_problems(q))

    def test_gate_for_any_future_full_run(self):
        st = {"status": "COMPLETED", "exit_code": 0, "purpose": S.PURPOSE, "manifest_sha256": "m"}
        meta = {"script_sha256": {"r2_smoke.py": "h1", "run_r2_smoke.py": "h2"}}
        probe = {"verdict": "PASS"}
        now = {"r2_smoke.py": "h1", "run_r2_smoke.py": "h2"}
        self.assertEqual(S.gate_problems(st, meta, probe, "m", now), [])
        self.assertEqual(S.gate_problems({**st, "status": "COMPLETED_WITH_WARNINGS"}, meta, probe, "m", now), [])
        for args in (({**st, "status": "FAILED_VERIFICATION", "exit_code": 4}, meta, probe, "m", now), ({**st, "purpose": "r1"}, meta, probe, "m", now), (st, meta, probe, "other", now),
                     (st, meta, {"verdict": "FAIL"}, "m", now), (st, meta, None, "m", now), (st, meta, probe, "m", {**now, "r2_smoke.py": "changed"}), (st, {}, probe, "m", now)):
            self.assertTrue(S.gate_problems(*args))


# ---- stand-ins that let the wrapper shims run without torch / transformers / peft
class FakeTensor:
    def __init__(self, data):
        self.data = data

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.data


class FakeResult:
    def __init__(self, B, T):
        self.shape = (B, T, 8)

    def dim(self):
        return 3


def load_trainer_module():
    """Imports r2_smoke_trainer with stand-ins for torch / transformers / r0_trainer; returns (module, fake peft modules dict)."""
    tr = types.ModuleType("transformers")
    tr.TrainerCallback = type("TrainerCallback", (), {})
    r0 = types.ModuleType("r0_trainer")

    class R0Trainer:
        def __init__(self, *a, **k):
            self.callbacks = []

        def add_callback(self, cb):
            self.callbacks.append(cb)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            ids = inputs["input_ids"].tolist()
            T, offs = len(ids[0]), peft_offsets(ids)
            from peft.tuners.lora.variants import ALoraLinearVariant
            for m in range(S.N_ADAPTED_MODULES):
                ALoraLinearVariant.forward(object(), active_adapter="default", x=None, result=FakeResult(len(ids), T), alora_offsets=offs)
            return 0.5
    r0.R0Trainer = R0Trainer
    peft = types.ModuleType("peft")

    class LoraConfig:
        def __init__(self, **kw):
            self.kw = kw
    peft.LoraConfig = LoraConfig
    var = types.ModuleType("peft.tuners.lora.variants")

    class ALoraLinearVariant:
        @staticmethod
        def forward(module, active_adapter, x, result, **kwargs):
            ALoraLinearVariant.seen.append(kwargs.get("alora_offsets"))
            return result
        seen = []
    var.ALoraLinearVariant = ALoraLinearVariant
    mods = {"torch": types.ModuleType("torch"), "transformers": tr, "r0_trainer": r0, "peft": peft, "peft.tuners": types.ModuleType("peft.tuners"), "peft.tuners.lora": types.ModuleType("peft.tuners.lora"),
            "peft.tuners.lora.variants": var}
    sys.modules.pop("r2_smoke_trainer", None)
    with mock.patch.dict(sys.modules, mods):
        mod = importlib.import_module("r2_smoke_trainer")
    sys.modules.pop("r2_smoke_trainer", None)
    return mod, mods


class TestShims(unittest.TestCase):
    def setUp(self):
        self.mod, self.mods = load_trainer_module()
        self.patcher = mock.patch.dict(sys.modules, self.mods)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_lora_config_injection(self):
        import peft
        orig = peft.LoraConfig
        self.mod.install_lora_config_patch()
        cfg = peft.LoraConfig(**{**S.ORIGINAL_LORA_KWARGS, "task_type": types.SimpleNamespace(value="CAUSAL_LM")})
        self.assertIsInstance(cfg, orig)
        self.assertEqual(cfg.kw["alora_invocation_tokens"], INV)
        self.assertEqual({k: v for k, v in cfg.kw.items() if k != "alora_invocation_tokens"}.keys(), S.ORIGINAL_LORA_KWARGS.keys())
        self.assertTrue(self.mod.INJECTION["injected"])
        with self.assertRaises(RuntimeError):
            peft.LoraConfig(**{**S.ORIGINAL_LORA_KWARGS, "r": 32})
        with self.assertRaises(RuntimeError):
            peft.LoraConfig(**{**S.ORIGINAL_LORA_KWARGS, "use_dora": True})
        with self.assertRaises(RuntimeError):
            peft.LoraConfig(16)
        self.mod.install_lora_config_patch()                                # idempotent: still one wrapper level
        self.assertIs(peft._r2_original_lora_config, orig)

    def test_recorder_passes_through_and_records(self):
        from peft.tuners.lora.variants import ALoraLinearVariant as V
        self.mod.install_recorder()
        self.mod.install_recorder()
        self.mod.RECORDER.reset()
        V.seen.clear()
        res = FakeResult(2, 9)
        out = V.forward(object(), active_adapter="default", x=None, result=res, alora_offsets=[3, None])
        self.assertIs(out, res)                                             # the result is returned unchanged
        self.assertEqual(V.seen, [[3, None]])                               # the original function ran exactly once
        self.assertEqual(self.mod.RECORDER.calls[0][1:], (2, 9, [3, None]))

    def test_trainer_records_every_forward_like_the_real_one(self):
        tok, fn = FakeTok(), fake_tmam()
        ids, lab = collate([row(), row(user="word " * 3000)], tok, fn)
        t = self.mod.R2SmokeTrainer()
        model = types.SimpleNamespace(training=True)
        inputs = {"input_ids": FakeTensor(ids), "labels": FakeTensor(lab)}
        self.assertEqual(t.compute_loss(model, inputs), 0.5)
        model.training = False
        t.compute_loss(model, inputs)
        self.assertEqual((len(t.r2["train_forwards"]), len(t.r2["eval_forwards"])), (1, 1))
        rec = t.r2["train_forwards"][0]
        self.assertEqual((rec["n_calls"], rec["distinct_offset_lists"], rec["B"]), (280, 1, 2))
        self.assertEqual(S.forward_record_problems(rec), [])
        self.assertEqual(rec["offsets"][1], None)                           # the truncated row has no invocation
        self.assertIsNone(rec["first_supervised"][1])
        self.assertEqual(len(t.callbacks), 1)


class TestStaticChecks(unittest.TestCase):
    def read(self, rel):
        with open(os.path.join(CE, rel), encoding="utf-8") as f:
            return f.read()

    def test_all_new_python_files_parse(self):
        for n in NEW_PY:
            ast.parse(self.read(os.path.join("scripts", n)), n)

    def test_every_helper_the_gpu_scripts_call_exists(self):
        import eval_r0_plan as E
        import r0_plan as R
        import smoke_plan as P
        mods = {"S": S, "C": C, "P": P, "R": R, "E": E}
        for n in ("run_r2_smoke.py", "r2_smoke_trainer.py", "r2_lmeval_probe.py", "r2_smoke.py", "r2_s02_diagnose.py"):
            tree = ast.parse(self.read(os.path.join("scripts", n)))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mods:
                    self.assertTrue(hasattr(mods[node.value.id], node.attr), f"{n}: {node.value.id}.{node.attr} does not exist")
        try:
            import smoke_preflight as PF
        except ImportError:
            PF = None
        if PF is not None:
            for node in ast.walk(ast.parse(self.read("scripts/run_r2_smoke.py"))):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "PF":
                    self.assertTrue(hasattr(PF, node.attr), node.attr)
        import run_train_lora
        self.assertTrue(hasattr(run_train_lora, "main"))
        self.assertTrue(re.search(r"def collect\(", self.read("scripts/run_r0.py")))
        self.assertTrue(re.search(r"def derive_task_dir\(", self.read("scripts/eval_r0_plan.py")))

    def test_no_full_training_mode_and_no_overrides_in_the_runner(self):
        src = self.read("scripts/run_r2_smoke.py")
        self.assertIsNone(re.search(r"--mode(?!l)", src))
        self.assertNotIn("max_steps", src.replace("max_steps/", ""))                # only mentioned in prose about the absence of overrides
        for bad in ("--num_train_epochs", "--learning_rate", "r1_runs", "r0_runs", "shutil", "os.remove", "rmtree", "subprocess"):
            self.assertNotIn(bad, src, bad)
        self.assertIn("S.guard_problems", src)
        self.assertIn("sys.exit(2)", src)
        self.assertLess(src.index("S.guard_problems"), src.index("P.create_run_dir"))      # refusals come before anything is created
        self.assertIn("sorted(flags) != sorted(ORIGINAL_ARGS)", self.read("scripts/r2_smoke.py"))

    def test_original_and_r0_r1_code_untouched(self):
        self.assertEqual(C.sha256_file(TRAIN_LORA), C.ORIGINAL_TRAIN_SHA256)
        for n in NEW_PY:
            for forbidden in ("r1_plan.py\", \"w", "train_lora.py\", \"w", "open(TRAIN_LORA, \"w"):
                self.assertNotIn(forbidden, self.read(os.path.join("scripts", n)))

    def sbatch(self, name):
        s = self.read(os.path.join("slurm", name))
        body = "\n".join(l for l in s.splitlines() if l.strip() and not l.lstrip().startswith("#"))
        return s, body

    def test_gpu_sbatch_is_bounded_isolated_and_offline(self):
        s, body = self.sbatch("r2_smoke.sbatch")
        self.assertEqual(len(re.findall(r"^#SBATCH --gpus=", s, re.M)), 1)
        self.assertIn("--gpus=rtx_pro_6000:1", s)
        self.assertRegex(s, r"#SBATCH --time=00:[0-4][0-9]:00")
        self.assertIn("#SBATCH --no-requeue", s)
        self.assertIn("r2smoke-${SLURM_JOB_ID}-r${ATTEMPT}", s)
        self.assertIn('OUT_BASE="$HOME/ibm-benchson/r2_smoke_runs"', s)
        for need in ("HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "run_r2_smoke.py", "r2_lmeval_probe.py", "SLURM_JOB_ID", "exit 10", '[ ! -e "$OUT_BASE/$RUN_ID" ]'):
            self.assertIn(need, s, need)
        for bad in ("pip install", "pip3 install", "uv ", "conda", "curl", "wget", "git ", "rm ", "rmdir", "mv ", "huggingface-cli", "snapshot_download", "r1_runs", "r0_runs", "--max_steps", "--num_train_epochs"):
            self.assertNotIn(bad, body, bad)
        self.assertIsNone(re.search(r"^\s*(sbatch|srun|salloc)\b", body, re.M))
        self.assertIsNone(re.search(r"python\S*\s+\S*train_lora\.py", body))
        self.assertIsNone(re.search(r"--mode(?!l)", body))

    def test_cpu_prepare_sbatch_has_no_gpu(self):
        s, body = self.sbatch("r2_smoke_prepare_cpu.sbatch")
        self.assertNotIn("--gpus", s)
        self.assertNotIn("--gres", s)
        self.assertIn('export CUDA_VISIBLE_DEVICES=""', s)
        self.assertIn('[ ! -e "$OUT" ]', s)
        for bad in ("pip install", "curl", "wget", "git ", "rm ", "mv ", "r1_runs", "r0_runs"):
            self.assertNotIn(bad, body, bad)
        self.assertIn("r2_smoke.py\" prepare", body)


class FakeT:
    def __init__(self, v, dtype="torch.float32"):
        self.v, self.dtype = v, dtype


def fdiff(x, y):
    return abs(x.v - y.v), 0


def sd(n=560, val=1.0, dtype="torch.float32"):
    return {f"k{i}": FakeT(val, dtype) for i in range(n)}


def stmt(src, name):
    """Source text of the `checks.append(chk("<name> ...))` call, balanced by parentheses (it may span several lines)."""
    i = src.index(f'checks.append(chk("{name}')
    depth, seen = 0, False
    for j in range(i, len(src)):
        depth += src[j] == "("
        depth -= src[j] == ")"
        seen = seen or depth > 0
        if seen and depth == 0:
            return src[i:j + 1]
    raise AssertionError(name)


class TestS02Decomposition(unittest.TestCase):
    """Regression for job 25099974 (S02: reloaded logits differ from the in-memory model by 1.25). The original S02 check must stay and must not be loosened; the decomposition tells WHICH link broke."""

    def test_original_s02_check_is_unchanged_and_still_essential(self):
        r = {"config_tokens": list(INV), "config_tokens_reloaded": list(INV), "offsets_reloaded": [90], "offsets_expected": [90], "logit_diff_vs_trained": 1.25, "noise_floor": 0.0}
        self.assertTrue(S.reload_problems(r))                                              # the observed failure is still a failure
        self.assertEqual(S.reload_problems({**r, "logit_diff_vs_trained": 0.001}), [])
        self.assertTrue(S.reload_problems({**r, "logit_diff_vs_trained": 0.0011}))        # tolerance is still noise floor + 1e-3
        self.assertTrue(S.reload_problems({**r, "logit_diff_vs_trained": 0.2, "noise_floor": 0.1}))     # the tolerance is noise_floor + 1e-3 = 0.101, so 0.2 must still FAIL
        src = open(os.path.join(SCRIPTS, "run_r2_smoke.py"), encoding="utf-8").read()
        self.assertIn('chk("S02 reload: alora_invocation_tokens preserved, offsets correct, logits equal the trained model\'s", S.reload_problems(rl))', src)
        self.assertNotIn("essential=False", src[src.index('"S02 reload'):src.index('"S02 reload') + 200])
        for name in ("S02a", "S02b", "S02c"):
            self.assertIn(f'chk("{name} ', src)
            line = next(l for l in src.splitlines() if f'chk("{name} ' in l)
            self.assertNotIn("essential=False", line)                                      # all new checks are essential too

    def test_state_dict_comparison_is_exact(self):
        a, b = sd(), sd()
        w = S.compare_state_dicts(a, b, fdiff)
        self.assertEqual(S.weight_roundtrip_problems(w, "x"), [])
        b2 = dict(b)
        b2["k7"] = FakeT(1.0 + 1e-9)
        self.assertTrue(S.weight_roundtrip_problems(S.compare_state_dicts(a, b2, fdiff), "x"))   # no tolerance at all
        self.assertTrue(S.weight_roundtrip_problems(S.compare_state_dicts(a, {k: v for k, v in b.items() if k != "k3"}, fdiff), "x"))   # missing key
        self.assertTrue(S.weight_roundtrip_problems(S.compare_state_dicts(a, {**b, "extra": FakeT(1.0)}, fdiff), "x"))
        self.assertTrue(S.weight_roundtrip_problems(S.compare_state_dicts(a, sd(dtype="torch.bfloat16"), fdiff), "x"))        # dtype mismatch
        self.assertTrue(S.weight_roundtrip_problems(S.compare_state_dicts(sd(10), sd(10), fdiff), "x"))                      # wrong tensor count
        self.assertTrue(S.weight_roundtrip_problems({**w, "n_nonfinite": 1}, "x"))

    def test_control_uses_the_same_tolerance(self):
        self.assertEqual(S.control_problems({"logit_diff": 0.0, "noise_floor": 0.0}), [])
        self.assertTrue(S.control_problems({"logit_diff": 0.0011, "noise_floor": 0.0}))
        self.assertTrue(S.control_problems({"logit_diff": 1.25, "noise_floor": 0.0}))

    def test_classification_of_each_failure_mode(self):
        base = {"noise_floor": 0.0, "reload_diff": 1.25, "mem_vs_file_equal": None, "file_vs_reloaded_equal": None, "control_diff": None, "reload_vs_base": None, "memory_vs_base": 1.3,
                "saved_equals_best": None, "saved_equals_last": None, "best_equals_last": None}
        has = lambda f, text: any(text in x for x in S.classify_s02({**base, **f}))
        self.assertTrue(has({"mem_vs_file_equal": False, "saved_equals_best": True, "saved_equals_last": False}, "BEST checkpoint"))       # load_best_model_at_end mismatch
        self.assertTrue(has({"mem_vs_file_equal": False}, "SAVED_FILE_DIFFERS"))
        self.assertTrue(has({"file_vs_reloaded_equal": False}, "RELOADED_MODEL_DOES_NOT_HOLD"))
        self.assertTrue(has({"reload_vs_base": 0.0}, "ADAPTER_INERT_AFTER_RELOAD"))                                                      # adapter silently not applied
        self.assertFalse(has({"reload_vs_base": 0.9}, "ADAPTER_INERT_AFTER_RELOAD"))
        self.assertTrue(has({"mem_vs_file_equal": True, "file_vs_reloaded_equal": True, "control_diff": 1.2}, "NUMERICAL_INSTANCE_DIFFERENCE"))
        self.assertTrue(has({"mem_vs_file_equal": True, "file_vs_reloaded_equal": True, "control_diff": 0.0}, "WEIGHTS_AND_CONTROL_EQUAL_BUT_S02_DIFFERS"))
        self.assertTrue(has({}, "UNEXPLAINED"))
        self.assertTrue(has({"reload_diff": 0.0}, "S02_NOT_REPRODUCED"))
        self.assertTrue(S.classify_s02({}))                                                                                              # never empty

    def test_runner_orders_exact_checks_before_the_logit_check_and_keeps_all_old_checks(self):
        src = open(os.path.join(SCRIPTS, "run_r2_smoke.py"), encoding="utf-8").read()
        for name in ("D01", "D02", "D03", "G01", "G02", "G03", "G04", "S01", "S02 reload", "T01", "T12"):
            self.assertIn(f'"{name}', src, name)
        self.assertLess(src.index('"S02a '), src.index('"S02 reload'))
        self.assertIn("set_peft_model_state_dict(m2, mem_sd)", src)
        self.assertIn("load_peft_weights(out_dir", src)
        self.assertLess(src.index("l2 = fwd(m2"), src.index("set_peft_model_state_dict(m2, mem_sd)"))   # S02 compares the freshly RELOADED logits, taken before the control overwrites weights
        self.assertIn('"logit_diff_vs_trained": float((l1_plain - l2).abs().max())', src)

    def test_diagnosis_script_is_read_only_and_refuses_unsafe_paths(self):
        src = open(os.path.join(SCRIPTS, "r2_s02_diagnose.py"), encoding="utf-8").read()
        ast.parse(src)
        for bad in ("run_train_lora", "Trainer", "shutil", "os.remove", "rmtree", "optimizer", "backward", "save_pretrained", "save_file", "subprocess", ".write(", "torch.save"):
            self.assertNotIn(bad, src, bad)
        self.assertIsNone(re.search(r"open\([^)]*,\s*[\"'][wax+]", src))                      # no file is ever opened for writing; the only writer is write_json_exclusive into the NEW directory
        self.assertIn("exist_ok=False", src)
        self.assertIn("write_json_exclusive", src)
        sys.modules.pop("r2_s02_diagnose", None)
        D = importlib.import_module("r2_s02_diagnose")
        tmp = os.path.join(os.path.dirname(HERE), "__s02tmp__")
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            run = os.path.join(t, "r2_smoke_runs", "r2smoke-5-r0")
            os.makedirs(os.path.join(run, "train_output"))
            for f in ("status.json", "diagnostics.json", "observations.json", "train_output/adapter_model.safetensors", "train_output/adapter_config.json"):
                open(os.path.join(run, f), "w").write(json.dumps({"purpose": S.PURPOSE}) if f == "status.json" else "{}")
            ns = lambda run_dir, out: types.SimpleNamespace(run_dir=run_dir, out_dir=out)
            self.assertEqual(D.refusals(ns(run, os.path.join(t, "r2_smoke_diag", "s02-1"))), [])
            self.assertTrue(D.refusals(ns(run, os.path.join(run, "inside"))))                          # inside the run directory
            self.assertTrue(D.refusals(ns(run, run)))
            self.assertTrue(D.refusals(ns(run, t)))                                                    # an ancestor of the run
            self.assertTrue(D.refusals(ns(run, os.path.join(t, "r1_runs", "x"))))
            os.makedirs(os.path.join(t, "exists"))
            self.assertTrue(D.refusals(ns(run, os.path.join(t, "exists"))))
            self.assertTrue(D.refusals(ns(os.path.join(t, "r1_runs", "r2smoke-5-r0"), os.path.join(t, "o"))))
            self.assertTrue(D.refusals(ns(os.path.join(t, "r2_smoke_runs", "r2smoke-6-r0"), os.path.join(t, "o"))))   # missing files
            open(os.path.join(run, "status.json"), "w").write(json.dumps({"purpose": "r1"}))
            self.assertTrue(D.refusals(ns(run, os.path.join(t, "o2"))))

    def test_diagnose_sbatch(self):
        s = open(os.path.join(CE, "slurm", "r2_s02_diagnose.sbatch"), encoding="utf-8").read()
        body = "\n".join(l for l in s.splitlines() if l.strip() and not l.lstrip().startswith("#"))
        self.assertIn("--gpus=rtx_pro_6000:1", s)
        self.assertIn('OUT="$HOME/ibm-benchson/r2_smoke_diag/s02-${SLURM_JOB_ID}"', s)
        self.assertIn('[ ! -e "$OUT" ]', s)
        self.assertIn("HF_HUB_OFFLINE=1", s)
        for bad in ("pip install", "curl", "wget", "git ", "rm ", "mv ", "r1_runs", "r0_runs", "run_r2_smoke", "run_train_lora", "--max_steps", "--num_train_epochs"):
            self.assertNotIn(bad, body, bad)
        self.assertIsNone(re.search(r"^\s*(sbatch|srun|salloc)\b", body, re.M))
        self.assertIn("r2_s02_diagnose.py", body)
        self.assertIsNone(re.search(r"python\S*\s+\S*train_lora", body))


class TestExecutionRegimeAttribution(unittest.TestCase):
    """Job 25100223: S02a/S02b PASS (weights identical), S02c FAIL (0.890625). Hypothesis backed by the library source: Accelerate's prepare_model() stores a bf16-autocast wrapper in
    `model.forward` of the Trainer's model, so the post-training instance runs the LoRA branch under autocast while a fresh model runs it in fp32."""

    base = {"noise_floor": 0.0, "mem_patched_vs_fresh_plain": 0.890625, "mem_raw_vs_fresh_plain": 0.0, "mem_patched_vs_fresh_autocast": 0.0, "trained_repeat": 0.0}

    def test_regime_verdict_distinguishes_the_alternatives(self):
        v = lambda **k: S.regime_verdict({**self.base, **k})
        self.assertTrue(v().startswith("ROOT_CAUSE_EXECUTION_REGIME"))
        self.assertTrue(v(mem_patched_vs_fresh_autocast=0.5).startswith("REGIME_PARTIAL"))
        self.assertTrue(v(mem_raw_vs_fresh_plain=0.9, mem_patched_vs_fresh_autocast=0.9).startswith("NOT_EXECUTION_REGIME"))     # differs even without the wrapper: base params / config / layers next
        self.assertTrue(v(trained_repeat=0.3).startswith("TRAINED_INSTANCE_NONDETERMINISTIC"))
        self.assertTrue(v(mem_patched_vs_fresh_plain=0.0).startswith("S02_NOT_REPRODUCED"))
        self.assertTrue(v(mem_patched_vs_fresh_plain=0.0011, noise_floor=0.0, mem_raw_vs_fresh_plain=0.0).startswith("ROOT_CAUSE"))   # 0.0011 > 1e-3: still a real gap, tolerance not relaxed
        self.assertTrue(v(mem_patched_vs_fresh_plain=0.0009).startswith("S02_NOT_REPRODUCED"))

    def test_autocast_replica_must_match_the_recorded_numbers_exactly(self):
        r = {"ac_vs_plain": 0.890625, "vs_base_ac": 38.4375, "vs_base_plain": 38.75, "recorded_reload_diff": 0.890625, "recorded_memory_vs_base": 38.4375, "recorded_reload_vs_base": 38.75, "noise_floor": 0.0}
        self.assertEqual(S.autocast_replica_verdict(r), "AUTOCAST_REPLICA_MATCHES_RECORDED_RUN_EXACTLY")
        self.assertTrue(S.autocast_replica_verdict({**r, "vs_base_ac": 38.4375001}).startswith("AUTOCAST_CHANGES_LOGITS_BUT_DOES_NOT_MATCH_RECORDED"))   # exact equality, no tolerance
        self.assertTrue(S.autocast_replica_verdict({**r, "ac_vs_plain": 0.5}).startswith("AUTOCAST_CHANGES_LOGITS_BUT_DOES_NOT_MATCH_RECORDED"))
        self.assertTrue(S.autocast_replica_verdict({**r, "ac_vs_plain": 0.0}).startswith("AUTOCAST_NOT_RELEVANT"))
        self.assertTrue(S.autocast_replica_verdict({**r, "recorded_reload_diff": None, "recorded_memory_vs_base": None, "recorded_reload_vs_base": None}).startswith("AUTOCAST_CHANGES_LOGITS_BUT_NO_RECORDED"))
        self.assertEqual(S.autocast_replica_verdict({**r, "recorded_reload_vs_base": None}), "AUTOCAST_REPLICA_MATCHES_RECORDED_RUN_EXACTLY")          # a run recorded before the decomposition: match on what exists

    def test_s02_is_not_weakened_by_the_regime_work(self):
        r = {"config_tokens": list(INV), "config_tokens_reloaded": list(INV), "offsets_reloaded": [90], "offsets_expected": [90], "logit_diff_vs_trained": 0.890625, "noise_floor": 0.0}
        self.assertTrue(S.reload_problems(r))
        src = open(os.path.join(SCRIPTS, "run_r2_smoke.py"), encoding="utf-8").read()
        for name in ("S02 reload", "S02a", "S02b", "S02c", "S02h"):
            self.assertNotIn("essential=False", stmt(src, name), name)                          # mandatory
        for name in ("S02d", "S02e", "S02f", "S02g"):                                             # informational, recorded
            self.assertIn("essential=False", stmt(src, name), name)

    def test_runner_captures_the_runtime_state_the_hypotheses_need(self):
        src = open(os.path.join(SCRIPTS, "run_r2_smoke.py"), encoding="utf-8").read()
        ast.parse(src)
        for needle in ('vars(m_).get("forward")', "_original_forward", "type(m_).forward(m_, input_ids=t_)", 'torch.autocast("cuda", dtype=torch.bfloat16)', "torch.equal(pm[n_], pf[n_])", "named_buffers",
                       "to_dict()", "_forward_hooks", "_hf_hook", "is_gradient_checkpointing", "_attn_implementation", "active_adapters", '"trained_repeat"', '"base_only"', "S.regime_verdict(reg)"):
            self.assertIn(needle, src, needle)
        self.assertLess(src.index("S.regime_verdict(reg)"), src.index('"S02a '))
        self.assertLess(src.index("l1 = fwd(model, r0"), src.index("def fwd2"))                       # S02's own l1/l2 are untouched and taken first
        self.assertNotIn("model.train(", src)
        self.assertNotIn(".zero_grad", src)
        self.assertNotIn("load_state_dict(", src.split("def fwd2")[1].split("S02a")[0])             # the regime block only reads

    def test_diagnose_script_replicates_both_regimes_and_localises_the_first_layer(self):
        src = open(os.path.join(SCRIPTS, "r2_s02_diagnose.py"), encoding="utf-8").read()
        ast.parse(src)
        for needle in ("S.autocast_replica_verdict(rr)", 'torch.autocast("cuda", dtype=torch.bfloat16)', "register_forward_hook", "h.remove()", '"first_layer_with_difference"', "before_invocation", 'r"\\.layers\\.(\\d+)$"'):
            self.assertIn(needle, src, needle)
        self.assertIn("try:", src[src.index("register_forward_hook"):])                       # hooks are always removed
        self.assertNotIn("backward", src)
        self.assertIsNone(re.search(r"open\([^)]*,\s*[\"'][wax+]", src))


class _Wrapped:
    """Pure-python model of the mechanism: the INSTANCE carries a `forward` (what Accelerate's prepare_model stores), the CLASS forward is the plain one."""

    def forward(self, x):
        return ("plain", x)


def wrap(m):
    original = m.forward
    m._original_forward = original
    m.forward = lambda x: ("autocast", original(x)[1])
    return m


class TestRegimeFix(unittest.TestCase):
    def test_class_forward_bypasses_the_instance_wrapper_without_touching_it(self):
        m = wrap(_Wrapped())
        wrapper = vars(m).get("forward")
        self.assertEqual(m.forward(3)[0], "autocast")                                   # what the trained instance does when called
        self.assertEqual(type(m).forward(m, 3)[0], "plain")                             # what S02 / S02c now use: the evaluation regime
        self.assertIs(vars(m).get("forward"), wrapper)                                  # the wrapper is bypassed, never replaced
        fresh = _Wrapped()
        self.assertNotIn("forward", vars(fresh))
        self.assertEqual(type(m).forward(m, 3), fresh.forward(3))                       # the bypassed trained instance == a fresh one

    def test_regime_match_gate(self):
        ok = {"trained_plain": {"wrapper_bypassed": True, "autocast_active": False}, "reloaded_plain": {"wrapper_bypassed": True, "autocast_active": False},
              "fresh_with_memory_weights_plain": {"wrapper_bypassed": True, "autocast_active": False}}
        self.assertEqual(S.regime_match_problems(ok, True), [])
        self.assertTrue(S.regime_match_problems({**ok, "trained_plain": {"wrapper_bypassed": False, "autocast_active": False}}, True))     # old behaviour: wrapped call
        self.assertTrue(S.regime_match_problems({**ok, "reloaded_plain": {"wrapper_bypassed": True, "autocast_active": True}}, True))      # autocast leaked into the comparison
        self.assertTrue(S.regime_match_problems(ok, False))                                                                                # forward attribute replaced
        self.assertTrue(S.regime_match_problems({}, True))                                                                                 # nothing recorded = nothing verified

    def test_genuine_discrepancies_still_fail_in_a_matched_regime(self):
        base = {"config_tokens": list(INV), "config_tokens_reloaded": list(INV), "offsets_reloaded": [90], "offsets_expected": [90], "noise_floor": 0.0}
        self.assertEqual(S.reload_problems({**base, "logit_diff_vs_trained": 0.0}), [])
        self.assertTrue(S.reload_problems({**base, "logit_diff_vs_trained": 0.890625}))          # the former failure value is still a failure; only the compared regime changed
        self.assertTrue(S.reload_problems({**base, "logit_diff_vs_trained": 0.0011}))
        self.assertTrue(S.control_problems({"logit_diff": 0.890625, "noise_floor": 0.0}))
        self.assertTrue(S.weight_roundtrip_problems(S.compare_state_dicts(sd(), {**sd(), "k9": FakeT(1.0000001)}, fdiff), "x"))     # a real weight change is caught exactly
        self.assertTrue(S.reload_problems({**base, "offsets_reloaded": [None], "logit_diff_vs_trained": 0.0}))                      # activation offsets still checked

    def test_wrapper_state_is_confirmed_or_reported(self):
        mem = {"instance_forward_attr": True, "has_original_forward": True}
        fresh = {"instance_forward_attr": False, "has_original_forward": False}
        self.assertEqual(S.wrapper_state_problems(mem, fresh, 0.890625, 0.001), [])
        self.assertTrue(S.wrapper_state_problems({"instance_forward_attr": False, "has_original_forward": False}, fresh, 0.89, 0.001))
        self.assertTrue(S.wrapper_state_problems(mem, mem, 0.89, 0.001))
        self.assertTrue(S.wrapper_state_problems(mem, fresh, 0.0, 0.001))

    def test_reporting_separates_unavailable_history_from_the_reproduced_cause(self):
        exact = "AUTOCAST_REPLICA_MATCHES_RECORDED_RUN_EXACTLY"
        facts = {"noise_floor": 0.0, "reload_diff": 0.890625, "mem_vs_file_equal": None, "file_vs_reloaded_equal": None, "control_diff": None, "reload_vs_base": 38.75, "memory_vs_base": 38.4375}
        v = S.combine_verdicts(facts, exact)
        self.assertTrue(v["primary_cause"].startswith("EXECUTION_REGIME_MISMATCH_REPRODUCED"))
        self.assertEqual(len(v["historical_in_memory_measurements_unavailable"]), 3)
        self.assertFalse(any("UNEXPLAINED" in x for x in v["serialization_equivalence"]))            # missing history is not an unexplained discrepancy
        self.assertTrue(v["serialization_equivalence"][0].startswith("NOT_ASSESSABLE_FROM_THIS_RUN"))
        full = S.combine_verdicts({**facts, "mem_vs_file_equal": True, "file_vs_reloaded_equal": True, "control_diff": 0.890625}, exact)
        self.assertEqual(full["historical_in_memory_measurements_unavailable"], [])
        self.assertTrue(any(x.startswith("NUMERICAL_INSTANCE_DIFFERENCE") for x in full["serialization_equivalence"]))
        self.assertTrue(S.combine_verdicts(facts, "AUTOCAST_CHANGES_LOGITS_BUT_DOES_NOT_MATCH_RECORDED: x")["primary_cause"].startswith("NOT_ESTABLISHED"))   # no cause claimed without the exact match

    def test_offline_report_on_the_real_numbers_of_job_25100424(self):
        import r2_s02_report as RP
        dg = {"saved_equals_best": True, "saved_equals_last": True, "best_checkpoint_is_last_checkpoint": True,
              "autocast_replica": {"ac_vs_plain": 0.890625, "vs_base_ac": 38.4375, "vs_base_plain": 38.75, "base_ac_vs_base_plain": 0.0, "plain_repeat": 0.0, "ac_repeat": 0.0, "recorded_reload_diff": 0.890625,
                                   "recorded_memory_vs_base": 38.4375, "recorded_reload_vs_base": 38.75, "noise_floor": 0.0, "verdict": "AUTOCAST_REPLICA_MATCHES_RECORDED_RUN_EXACTLY"},
              "layerwise_autocast_vs_plain": {"n_layers": 40, "first_layer_with_difference": 0, "first_layer_with_difference_before_invocation": None}}
        out = RP.summarise(dg, None)
        self.assertEqual(out["replica_verdict_recomputed"], "AUTOCAST_REPLICA_MATCHES_RECORDED_RUN_EXACTLY")
        self.assertTrue(out["verdict"]["primary_cause"].startswith("EXECUTION_REGIME_MISMATCH_REPRODUCED"))
        self.assertEqual(len(out["verdict"]["historical_in_memory_measurements_unavailable"]), 3)
        self.assertFalse(any("UNEXPLAINED" in x for x in out["verdict"]["serialization_equivalence"]))
        self.assertEqual(out["layerwise"]["first_layer_with_difference_before_invocation"], None)
        rd = {"s02_decomposition": {"memory_vs_file": S.compare_state_dicts(sd(), sd(), fdiff), "file_vs_reloaded": S.compare_state_dicts(sd(), sd(), fdiff), "control": {"logit_diff": 0.890625}}}
        out2 = RP.summarise(dg, rd)
        self.assertEqual(out2["verdict"]["historical_in_memory_measurements_unavailable"], [])
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(os.system(f"{sys.executable} -c 'pass'"), 0)
            src = open(os.path.join(SCRIPTS, "r2_s02_report.py"), encoding="utf-8").read()
            self.assertIn('open(A.out, "x")', src)                                           # a NEW file only
            self.assertNotIn("torch", src)

    def test_s02_runs_in_the_evaluation_regime_as_the_eval_code_requires(self):
        ev = open(os.path.join(SCRIPTS, "eval_r0_plan.py"), encoding="utf-8").read()
        self.assertIn('("pretrained", "peft", "revision")', ev)                                  # the eval model_args guard rejects mixed_precision_dtype or any other key
        self.assertNotIn("autocast", ev)
        src = open(os.path.join(SCRIPTS, "run_r2_smoke.py"), encoding="utf-8").read()
        self.assertIn('l1_plain = fwd2(model, ids0, raw=True, tag="trained_plain")', src)
        self.assertIn('l3 = fwd2(m2, ids0, tag="fresh_with_memory_weights_plain")', src)
        self.assertIn('ctl = {"logit_diff": float((l1_plain - l3).abs().max()), "noise_floor": nf}', src)
        self.assertIn("vars(model).get(\"forward\") is fw_before", src)
        for bad in ("model.forward =", "del model.forward", "delattr(model", "setattr(model", "model.__dict__"):
            self.assertNotIn(bad, src, bad)                                                       # the instance wrapper is bypassed, never removed or replaced


if __name__ == "__main__":
    unittest.main()
