"""Regression tests for scripts/r2_alora_cpu_check.py. No tokenizer, torch, peft or network: a deterministic FakeTokenizer reproduces the structure that matters (special tokens, 'assistant' as an ordinary
token, the Granite chat-template layout verified against the real template and the recorded prompt hashes). Run: python3 -m unittest tests.test_r2_alora_cpu_check (from controlled_experiment/)."""
import hashlib
import io
import json
import os
import re
import struct
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "controlled_experiment", "scripts"))
import r2_alora_cpu_check as C  # noqa: E402

TRAIN_LORA = os.path.join(ROOT, "original_training", "scripts", "train_lora.py")
SBATCH = os.path.join(ROOT, "controlled_experiment", "slurm", "r2_alora_cpu_check.sbatch")
SCRIPT = os.path.join(ROOT, "controlled_experiment", "scripts", "r2_alora_cpu_check.py")
R0_PRED = os.path.join(ROOT, "controlled_experiment", "r1_results", "r0_predictions.jsonl")
SPECIAL = {"<|start_of_role|>": 100264, "<|end_of_role|>": 100265, "<|end_of_text|>": 100257}
INV = C.INVOCATION_IDS


class _Added:
    special = True


class FakeTok:
    padding_side = "right"
    pad_token_id = 100257
    eos_token_id = 100257
    all_special_ids = [100257]
    added_tokens_decoder = {100264: _Added(), 100265: _Added()}

    def __init__(self, assistant_id=78191):
        self.assistant_id = assistant_id

    def _enc(self, text):
        ids = []
        for part in re.split(r"(<\|[a-z_]+\|>)", text):
            if part in SPECIAL:
                ids.append(SPECIAL[part])
            elif part:
                for w in re.findall(r"\w+|\s+|[^\w\s]", part):
                    ids.append(self.assistant_id if w == "assistant" else 1000 + zlib.crc32(w.encode()) % 90000)
        return ids

    def encode(self, text, add_special_tokens=False):
        return self._enc(text)

    def __call__(self, text, truncation=False, max_length=None, padding=False):
        ids = self._enc(text)
        if truncation and max_length:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, continue_final_message=False):
        s = "".join(f"<|start_of_role|>{m['role']}<|end_of_role|>{m['content']}<|end_of_text|>\n" for m in messages)
        return s + (INVOCATION_TEXT if add_generation_prompt else "")

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in SPECIAL.items()}
        return [inv.get(i, "assistant" if i == self.assistant_id else f"tok{i}") for i in ids]


INVOCATION_TEXT = C.INVOCATION_TEXT


def row(user="Make JSON", answer='{"a": 1, "b": [1, 2, 3]}', task="create"):
    return {"task_type": task, "messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": user}, {"role": "assistant", "content": answer}]}


def tmam():
    fn, template, recipe = C.load_original(TRAIN_LORA)
    return fn


class TestPureFunctions(unittest.TestCase):
    def test_occurrences_and_partial(self):
        self.assertEqual(C.find_occurrences([1] + INV + [2] + INV + [3]), [1, 5])
        self.assertEqual(C.find_occurrences([100264, 78191]), [])
        self.assertTrue(C.partial_template_at_end([5, 100264, 78191]))
        self.assertTrue(C.partial_template_at_end([5, 100264]))
        self.assertFalse(C.partial_template_at_end([5] + INV))
        self.assertFalse(C.partial_template_at_end([100264, 5]))

    def test_classify_matches_analyze_tokens_definition(self):
        cases = [((10, 10, 4, 4, True), "complete"), ((10, 10, 3, 4, True), "anomaly_untruncated"), ((5, 10, 0, 6, False), "fully_masked_template_cut"),
                 ((5, 10, 0, 6, True), "fully_masked_no_target_tokens"), ((8, 10, 2, 6, True), "partial"), ((8, 10, 6, 6, True), "anomaly_truncated_but_complete"),
                 ((10, 10, 0, None, False), "anomaly_no_template_untruncated")]
        for args, want in cases:
            self.assertEqual(C.classify_row(*args), want, args)

    def test_original_function_extracted_and_pinned(self):
        fn, template, recipe = C.load_original(TRAIN_LORA)
        self.assertEqual(C.sha256_file(TRAIN_LORA), C.ORIGINAL_TRAIN_SHA256)
        self.assertEqual(template, INVOCATION_TEXT)
        self.assertEqual({k: recipe[k] for k in ("r", "lora_alpha", "lora_dropout", "bias")}, C.EXPECTED_RECIPE)
        self.assertEqual(sorted(recipe["target_modules"]), sorted(C.EXPECTED_TARGETS))
        out = fn(row(), FakeTok(), 2048, INV)                    # behaves like the original: loss only after the last template
        ids, labels = out["input_ids"], out["labels"]
        start = C.find_occurrences(ids)[-1]
        self.assertTrue(all(l == -100 for l in labels[:start + 3]))
        self.assertEqual(labels[start + 3:], ids[start + 3:])

    def test_config_and_parameter_count(self):
        cfg = {"architectures": ["GraniteForCausalLM"], "model_type": "granite", "num_hidden_layers": 40, "hidden_size": 2560, "num_attention_heads": 40, "num_key_value_heads": 8,
               "intermediate_size": 8192, "vocab_size": 100352, "max_position_embeddings": 131072, "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": True}
        dims, probs = C.verify_config(cfg)
        self.assertEqual(probs, [])
        self.assertEqual(dims["head_dim"], 64)
        mods = C.derive_modules(dims)
        self.assertEqual(mods["q_proj"], (2560, 2560))
        self.assertEqual(mods["k_proj"], (2560, 512))
        self.assertEqual(mods["down_proj"], (8192, 2560))
        ln = C.lora_numel(mods, 40, 16, C.EXPECTED_TARGETS)
        self.assertEqual(ln["per_layer"], 778240)
        self.assertEqual(ln["total"], 31_129_600)
        self.assertEqual(ln["adapted_modules"], 280)
        self.assertEqual(C.lora_numel(mods, 40, 32, ["q_proj", "k_proj", "v_proj", "o_proj"])["total"], 20_971_520)   # the June aLoRA shape, a second check of the dimensions
        for k, bad in (("num_hidden_layers", 36), ("hidden_size", 2048), ("num_key_value_heads", 40), ("intermediate_size", 4096), ("attention_bias", True), ("tie_word_embeddings", False), ("architectures", ["GraniteMoeHybridForCausalLM"])):
            _, p = C.verify_config({**cfg, k: bad})
            self.assertTrue(p, k)
        _, p = C.verify_config({k: v for k, v in cfg.items() if k != "num_attention_heads"})
        self.assertTrue(p)                                       # fail closed on missing fields

    @staticmethod
    def tensors(layers=40, **over):
        t = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [100352, 2560]}, "model.norm.weight": {"dtype": "BF16", "shape": [2560]}}
        shapes = {"q_proj": [2560, 2560], "k_proj": [512, 2560], "v_proj": [512, 2560], "o_proj": [2560, 2560], "gate_proj": [8192, 2560], "up_proj": [8192, 2560], "down_proj": [2560, 8192]}
        for L in range(layers):
            for m, s in shapes.items():
                part = "self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                t[f"model.layers.{L}.{part}.{m}.weight"] = {"dtype": "BF16", "shape": list(s)}
            t[f"model.layers.{L}.input_layernorm.weight"] = {"dtype": "BF16", "shape": [2560]}
            t[f"model.layers.{L}.post_attention_layernorm.weight"] = {"dtype": "BF16", "shape": [2560]}
        t.update(over)
        return t

    def dims_modules(self):
        d = {"layers": 40, "hidden": 2560, "heads": 40, "kv_heads": 8, "head_dim": 64, "intermediate": 8192, "vocab": 100352}
        return d, C.derive_modules(d)

    def test_weights_verification(self):
        d, m = self.dims_modules()
        info, probs = C.verify_weights(self.tensors(), d, m)
        self.assertEqual(probs, [])
        self.assertEqual(info["adapted_weights_found"], 280)
        self.assertEqual(info["base_parameters"], 3_402_836_480)
        self.assertEqual(info["base_parameters"] + 31_129_600, C.EXPECTED_TOTAL)
        bad = self.tensors(**{"model.layers.3.self_attn.k_proj.weight": {"dtype": "BF16", "shape": [2560, 2560]}})
        self.assertTrue(C.verify_weights(bad, d, m)[1])
        self.assertTrue(C.verify_weights(self.tensors(**{"model.layers.0.self_attn.q_proj.bias": {"dtype": "BF16", "shape": [2560]}}), d, m)[1])
        self.assertTrue(C.verify_weights(self.tensors(**{"lm_head.weight": {"dtype": "BF16", "shape": [100352, 2560]}}), d, m)[1])
        self.assertTrue(C.verify_weights(self.tensors(layers=39), d, m)[1])

    def test_safetensors_header_and_adapter_header(self):
        hdr = {"__metadata__": {"format": "pt"}, "a.lora_A.weight": {"dtype": "F32", "shape": [16, 2560], "data_offsets": [0, 0]}}
        raw = json.dumps(hdr).encode()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.safetensors")
            with open(p, "wb") as f:
                f.write(struct.pack("<Q", len(raw)) + raw)
            self.assertEqual(C.parse_safetensors_header(p), {"a.lora_A.weight": {"dtype": "F32", "shape": [16, 2560]}})
        d_, m = self.dims_modules()
        t = {}
        for L in range(40):
            for mod in C.EXPECTED_TARGETS:
                i, o = m[mod]
                part = "self_attn" if mod in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                t[f"base_model.model.model.layers.{L}.{part}.{mod}.lora_A.weight"] = {"dtype": "F32", "shape": [16, i]}
                t[f"base_model.model.model.layers.{L}.{part}.{mod}.lora_B.weight"] = {"dtype": "F32", "shape": [o, 16]}
        info, probs = C.check_adapter_header(t, 16, C.EXPECTED_TRAINABLE)
        self.assertEqual((info["lora_A"], info["lora_B"], info["elements"], probs), (280, 280, 31_129_600, []))
        t.pop(next(iter(t)))
        self.assertTrue(C.check_adapter_header(t, 16, C.EXPECTED_TRAINABLE)[1])


class TestRowAnalysis(unittest.TestCase):
    def setUp(self):
        self.fn = tmam()
        self.tok = FakeTok()

    def an(self, r, max_len=2048):
        return C.analyse_row(r, self.tok, self.fn, INV, max_len)

    def test_complete_row(self):
        a = self.an(row())
        self.assertEqual((a["class"], a["occ_full"], a["occ_trunc"], a["failures"], a["removed_by_truncation"]), ("complete", 1, 1, [], False))
        self.assertEqual(a["adapted_tokens"], 3 + a["retained"])
        self.assertEqual(a["start"] + 3 + a["retained"], a["seq_len"])
        self.assertGreater(a["retained"], 0)

    def test_template_removed_by_truncation_is_not_an_activation_failure(self):
        a = self.an(row(user="word " * 3000))
        self.assertEqual(a["class"], "fully_masked_template_cut")
        self.assertEqual((a["occ_full"], a["occ_trunc"], a["retained"], a["removed_by_truncation"]), (1, 0, 0, True))
        self.assertEqual(a["failures"], [])
        self.assertLess(a["seq_len"], a["full_len"])

    def test_partial_template_cut_inside_the_sequence(self):
        full = self.an(row())
        for cut in (full["start"] + 1, full["start"] + 2):          # 1 or 2 invocation tokens survive
            a = self.an(row(), max_len=cut)
            self.assertTrue(a["partial_template_cut"], cut)
            self.assertEqual((a["occ_trunc"], a["retained"], a["failures"], a["class"]), (0, 0, [], "fully_masked_template_cut"))

    def test_template_kept_but_no_target_token(self):
        full = self.an(row())
        a = self.an(row(), max_len=full["start"] + 3)                 # sequence is the last thing that survives
        self.assertEqual((a["occ_trunc"], a["retained"], a["class"], a["failures"]), (1, 0, "fully_masked_no_target_tokens", []))
        self.assertFalse(a["removed_by_truncation"])

    def test_partial_target(self):
        full = self.an(row())
        a = self.an(row(), max_len=full["start"] + 6)
        self.assertEqual((a["class"], a["retained"], a["failures"]), ("partial", 3, []))
        self.assertEqual(a["adapted_tokens"], 6)

    def test_missing_activation_is_a_failure(self):
        r = {"task_type": "create", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}
        a = self.an(r)
        self.assertIn("activation_missing_in_untruncated_row", a["failures"])
        self.assertEqual(a["occ_full"], 0)

    def test_duplicated_sequence_in_prompt_is_reported_and_last_one_wins(self):
        a = self.an(row(user="x " + INVOCATION_TEXT + " y"))
        self.assertTrue(a["duplicated"])
        self.assertEqual((a["occ_full"], a["class"], a["failures"]), (2, "complete", []))
        self.assertEqual(a["start"], a["start_full"])                  # the last occurrence is the assistant header

    def test_wrong_tokenizer_assistant_id_is_caught_by_row_analysis(self):
        self.tok = FakeTok(assistant_id=55555)
        a = self.an(row())
        self.assertIn("activation_missing_in_untruncated_row", a["failures"])

    def test_summary_separates_no_supervision_from_failures(self):
        recs = [self.an(row()), self.an(row(user="word " * 3000)), self.an(row(), max_len=self.an(row())["start"] + 3),
                self.an({"task_type": "fix", "messages": [{"role": "user", "content": "u"}]})]
        s = C.summarise_rows(recs)
        self.assertEqual(s["rows_without_supervised_tokens"], 3)
        self.assertEqual(s["removed_by_truncation"], 1)
        self.assertEqual(s["template_kept_but_no_target_token"], 1)
        self.assertEqual(s["missing_untruncated"], 1)
        self.assertEqual(s["activation_failure_rows"], 1)             # only the row with no sequence at all
        self.assertEqual(s["first_failure_rows"], [3])

    def test_eval_prompt_analysis(self):
        ids = [1, 2, 3] + INV
        self.assertEqual(C.analyse_eval_prompt(ids), {"len": 6, "occurrences": 1, "start": 3, "at_end": True})
        self.assertFalse(C.analyse_eval_prompt(INV + [9])["at_end"])
        self.assertEqual(C.analyse_eval_prompt([1, 2])["occurrences"], 0)
        self.assertEqual(C.analyse_eval_prompt(INV + [4] + INV)["occurrences"], 2)


def write_snapshot(d, dims_override=None):
    cfg = {"architectures": ["GraniteForCausalLM"], "model_type": "granite", "num_hidden_layers": 40, "hidden_size": 2560, "num_attention_heads": 40, "num_key_value_heads": 8,
           "intermediate_size": 8192, "vocab_size": 100352, "max_position_embeddings": 131072, "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": True}
    cfg.update(dims_override or {})
    snap = os.path.join(d, "snapshots", C.REVISION)
    os.makedirs(snap)
    with open(os.path.join(snap, "config.json"), "w") as f:
        json.dump(cfg, f)
    for fn in C.SNAPSHOT_FILE_SHA256:
        with open(os.path.join(snap, fn), "w") as f:
            f.write(f"synthetic {fn}")
    hdr = {k: {**v, "data_offsets": [0, 0]} for k, v in TestPureFunctions.tensors().items()}
    raw = json.dumps(hdr).encode()
    with open(os.path.join(snap, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
    return snap


def write_inputs(d, n=20, long_row=True):
    rows = [row(user=f"Make JSON number {i}", answer=json.dumps({"k": i, "v": [i, i + 1]})) for i in range(n)]
    if long_row:
        rows[3] = row(user="word " * 3000)                     # template removed by truncation
    lines = [json.dumps(r).encode() for r in rows]
    inputs = os.path.join(d, "r1_inputs")
    os.makedirs(inputs)
    path = os.path.join(inputs, "r1_train_test.jsonl")
    with open(path, "wb") as f:
        f.write(b"\n".join(lines) + b"\n")
    n_train = int(n * 0.9)
    with open(os.path.join(inputs, "r1_manifest.json"), "w") as f:
        json.dump({"data_file": "r1_train_test.jsonl", "data_sha256": C.sha256_file(path), "n_train": n_train, "n_val": n - n_train}, f)
    return inputs


@unittest.skipUnless(os.path.isfile(R0_PRED), "recorded predictions not present")
class TestEndToEndWithSyntheticSnapshot(unittest.TestCase):
    def run_check(self, tok=None, dims_override=None, long_row=True):
        d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        snap = write_snapshot(d, dims_override)
        shas = {fn: C.sha256_file(os.path.join(snap, fn)) for fn in C.SNAPSHOT_FILE_SHA256}
        out = os.path.join(d, "out", "summary.json")
        argv = ["--repo", ROOT, "--snapshot-dir", snap, "--inputs-dir", write_inputs(d, long_row=long_row), "--eval-predictions", R0_PRED, "--out", out]
        stub = lambda lists, inv=C.INVOCATION_IDS: ({"peft_version": "0.19.1", "rows_compared": len(lists), "rows_different": 0}, [])  # noqa: E731
        env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        buf = io.StringIO()
        with mock.patch.dict(C.SNAPSHOT_FILE_SHA256, shas), mock.patch.dict(os.environ, env), mock.patch.object(C, "peft_crosscheck", stub), redirect_stdout(buf):
            args = _parse(argv)
            code = C.run(args, tokenizer_factory=lambda s: tok or FakeTok(), versions={"transformers": "5.9.0", "tokenizers": "0.22.2"})
        return code, json.load(open(out)), buf.getvalue(), out

    def test_pass_and_summary_content(self):
        code, s, text, out = self.run_check()
        self.assertEqual(code, 0, [c for c in s["checks"] if c["status"] == "FAIL"])
        self.assertEqual(s["verdict"], "PASS")
        self.assertEqual(s["lora"]["trainable_parameters"], 31_129_600)
        self.assertEqual(s["lora"]["adapted_modules"], 280)
        self.assertEqual(s["data"]["train"]["rows"], 18)
        self.assertEqual(s["data"]["train"]["removed_by_truncation"], 1)
        self.assertEqual(s["data"]["train"]["activation_failure_rows"], 0)
        self.assertEqual(s["data"]["train"]["rows_without_supervised_tokens"], 1)
        self.assertEqual(s["eval"]["prompt_hash_matches"], 450)
        self.assertEqual(s["eval"]["occurrences"], {"1": 450})
        self.assertEqual(s["eval"]["ending_with_sequence"], 450)
        self.assertEqual(s["eval"]["start_from_end"], [3])
        self.assertIn("limitations_requiring_gpu_smoke", s)
        self.assertIn("verdict: PASS", text)
        self.assertLess(os.path.getsize(out), 60_000)                  # a small summary

    def test_wrong_activation_tokens_fail_closed(self):
        code, s, text, _ = self.run_check(tok=FakeTok(assistant_id=55555))
        self.assertEqual(code, 2)
        self.assertEqual(s["verdict"], "FAIL")
        self.assertIn("TOK01", s["failed_checks"])

    def test_architecture_mismatch_fails_closed(self):
        code, s, _, _ = self.run_check(dims_override={"num_key_value_heads": 40})
        self.assertEqual(code, 2)
        self.assertIn("ARCH01", s["failed_checks"])
        self.assertNotIn("data", s)                                    # nothing else is trusted once the architecture is not verified

    def test_prompt_hash_mismatch_fails(self):
        class Tok(FakeTok):
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, continue_final_message=False):
                s = super().apply_chat_template(messages, tokenize, add_generation_prompt, continue_final_message)
                return s.replace("<|end_of_text|>\n<|start_of_role|>assistant", "<|end_of_text|>\n\n<|start_of_role|>assistant") if add_generation_prompt else s
        code, s, _, _ = self.run_check(tok=Tok())
        self.assertEqual(code, 2)
        self.assertIn("EVAL02", s["failed_checks"])

    def test_existing_output_is_never_overwritten(self):
        d = tempfile.mkdtemp()
        out = os.path.join(d, "o.json")
        open(out, "w").write("keep")
        self.assertEqual(C.main(["--repo", ROOT, "--inputs-dir", d, "--eval-predictions", R0_PRED, "--out", out]), 3)
        self.assertEqual(open(out).read(), "keep")


def _parse(argv):
    import argparse
    ns = argparse.Namespace(repo=ROOT, train_lora=TRAIN_LORA, snapshot_dir=None, inputs_dir=None, eval_predictions=None, adapter_dir=None, out=None, limit=None, allow_online_env=False)
    it = iter(argv)
    for k in it:
        ns.__dict__[k.lstrip("-").replace("-", "_")] = next(it)
    return ns


class TestStaticSafety(unittest.TestCase):
    def test_script_is_read_only_and_offline(self):
        src = open(SCRIPT).read()
        for bad in ("subprocess", "os.remove", "os.unlink", "shutil", "rmtree", "urlopen", "requests", "from_pretrained(snap, local_files_only=False", "torch.cuda", ".to(\"cuda"):
            self.assertNotIn(bad, src, bad)
        self.assertIn("local_files_only=True", src)
        self.assertEqual(len(re.findall(r"open\([^)]*['\"](?:w|x|a|wb)['\"]", src)), 1)   # the single exclusive-create write of the summary
        self.assertIn('open(args.out, "x"', src)

    def test_sbatch_cpu_only_offline_no_install_no_writes_to_inputs(self):
        s = open(SBATCH).read()
        code = [l for l in s.splitlines() if l.strip() and not l.lstrip().startswith("#")]
        body = "\n".join(code)
        self.assertNotIn("--gres", s)
        self.assertNotIn("gpu", body.lower())
        for bad in ("pip ", "uv ", "conda", "curl", "wget", "git ", "rm ", "mv ", "cp ", "huggingface-cli", "snapshot_download"):
            self.assertNotIn(bad, body, bad)
        self.assertIsNone(re.search(r"^\s*(srun|sbatch|salloc)\b", body, re.M))        # the job does not submit anything itself
        for need in ("HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "SLURM_JOB_ID", "r2_alora_cpu_check.py", "--cpus-per-task", "--output=", "exit 10"):
            self.assertIn(need, s, need)
        self.assertNotIn("--gres", s)
        for m in re.finditer(r"^#SBATCH --(\S+?)=", s, re.M):
            self.assertNotIn(m.group(1), ("gres", "gpus", "gpus-per-task"))
        self.assertIn('[ ! -e "$OUT_JSON" ]', s)                      # refuses to overwrite

    def test_script_has_no_dependency_on_r0_r1_modification(self):
        src = open(SCRIPT).read()
        self.assertNotIn("r0_runs", src)
        self.assertNotIn("original_training/scripts/train_lora.py\", \"w", src)


if __name__ == "__main__":
    unittest.main()
