#!/usr/bin/env python3
"""R2 (aLoRA) bounded GPU smoke: smoke inputs, run-location isolation, fail-closed guards and the PURE verification functions used by the GPU runner.

Import-time stdlib only (transformers / torch are imported only inside `prepare`, on a BGU CPU node). This module never trains, downloads, deletes or overwrites anything; every file it writes is created
exclusively. It changes no R0 / R1 file, dataset, manifest, adapter or frozen baseline: the R1 inputs are only READ and the smoke rows are byte-identical copies of real R1 rows.

WHAT THE SMOKE IS (and is not)
  An engineering check of the aLoRA mechanism, NOT a result: never mix its outputs with R0 / R1 numbers. It trains the SAME protocol as R1 (original train_lora.py unmodified, corrected ZeroSafeTrainer via the
  R0Trainer kernel, adamw_torch, 3 epochs, batch 2 x 8, LR 2e-4 cosine, warmup 5%, max length 2048, LoRA r16 / alpha 32 / dropout 0.05 on the seven modules) on a SMALL FILE of 54 + 6 real R1 rows
  (54 / 2 = 27 micro-batches = 4 optimizer steps per epoch = 12 steps). The only difference from R1's LoraConfig is `alora_invocation_tokens=[100264, 78191, 100265]`, injected by a recorded wrapper
  around `peft.LoraConfig` (the original script is not edited). The bound is the FILE SIZE: there is no max_steps / epoch / LR override, and this runner has no full-training mode at all.

COMMAND (BGU CPU node, training environment, no GPU)
  python r2_smoke.py prepare --r1-inputs-dir ~/ibm-benchson/r1_inputs_v1 --out-dir ~/ibm-benchson/r2_smoke_inputs_v1 --repo <transfer root>
"""
import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r1_plan as Q  # noqa: E402  (stdlib only; steps_for, split_arithmetic_ok)
import r2_alora_cpu_check as C  # noqa: E402  (stdlib only at import; original tokenize_and_mask extraction + row analysis)
import smoke_plan as P  # noqa: E402

PURPOSE = "r2_alora_smoke"
INVOCATION_IDS = list(C.INVOCATION_IDS)
SMOKE_N_TRAIN, SMOKE_N_VAL = 54, 6
SMOKE_MAX_STEPS = 16
EPOCHS = Q.EPOCHS
SMOKE_OUT_DIRNAME = "r2_smoke_runs"
SMOKE_RUN_PREFIX = "r2smoke-"
RUN_ID_RE = re.compile(r"^r2smoke-[1-9][0-9]*-r(0|[1-9][0-9]{0,5})$")
FORBIDDEN_RUN_DIRS = ("r0_runs", "r1_runs", "r1_smoke_runs", "r0_smoke", "eval_runs", "eval_runs_r1", "r2_runs", "r2_full_runs")
TRAIN_QUOTA = (("complete", 30), ("partial", 12), ("fully_masked_template_cut", 10), ("fully_masked_no_target_tokens", 2))
VAL_QUOTA = (("complete", SMOKE_N_VAL),)
ORIGINAL_ARGS = ("--data_path", "--output_dir", "--model_name")        # the ONLY flags that may reach the original script
N_ADAPTED_MODULES = 280
EXPECTED_ADAPTER_TENSORS = 560   # 280 adapted modules x (lora_A, lora_B)
TRAINER_SPEC = "r2_smoke_trainer:R2SmokeTrainer"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
SCRIPTS_HASHED = ("r2_smoke.py", "r2_smoke_trainer.py", "run_r2_smoke.py", "r2_lmeval_probe.py", "r2_alora_cpu_check.py", "r1_plan.py", "r0_trainer.py", "smoke_trainer.py", "zero_safe_core.py",
                  "zero_safe_trainer.py", "run_train_lora.py", "smoke_plan.py", "eval_r0_plan.py")


class Refused(Exception):
    pass


# ------------------------------------------------------------------ selection (pure, deterministic)
def row_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def round_robin(cands, quota):
    """cands: dicts {index, task, cls, sha}. Takes `quota` of them, cycling through the tasks in sorted order, each task's rows ordered by the sha256 of the raw row (a fixed, seed-free order)."""
    by_task = {}
    for c in sorted(cands, key=lambda c: (c["sha"], c["index"])):
        by_task.setdefault(c["task"], []).append(c)
    out, tasks = [], sorted(by_task)
    while len(out) < quota and any(by_task[t] for t in tasks):
        for t in tasks:
            if by_task[t] and len(out) < quota:
                out.append(by_task[t].pop(0))
    return out


def select_rows(train_cands, val_cands, n_train=SMOKE_N_TRAIN, n_val=SMOKE_N_VAL, train_quota=TRAIN_QUOTA, val_quota=VAL_QUOTA):
    """Returns (train indices, val indices, shortfalls). A class with fewer rows than its quota is topped up from `complete` rows (recorded as a shortfall); fewer than n rows overall is an error."""
    chosen, used, short = [], set(), {}
    for cls, q in train_quota:
        got = round_robin([c for c in train_cands if c["cls"] == cls and c["index"] not in used], q)
        if len(got) < q:
            short[cls] = {"wanted": q, "found": len(got)}
        chosen += got
        used |= {c["index"] for c in got}
    missing = n_train - len(chosen)
    if missing > 0:
        extra = round_robin([c for c in train_cands if c["cls"] == "complete" and c["index"] not in used], missing)
        chosen += extra
        used |= {c["index"] for c in extra}
    if len(chosen) != n_train:
        raise P.SmokeError(f"cannot select {n_train} training rows (found {len(chosen)})")
    vchosen = []
    for cls, q in val_quota:
        vchosen += round_robin([c for c in val_cands if c["cls"] == cls], q)
    if len(vchosen) != n_val:
        raise P.SmokeError(f"cannot select {n_val} validation rows (found {len(vchosen)})")
    return sorted(c["index"] for c in chosen), sorted(c["index"] for c in vchosen), short


# ------------------------------------------------------------------ manifest / data checks (pure)
def smoke_steps():
    return Q.steps_for(SMOKE_N_TRAIN, EPOCHS)


def manifest_problems(m, data_sha256=None):
    """The smoke runner accepts ONLY a smoke manifest of exactly this size; the full R1 manifest (6250 rows, 1173 steps) and any other manifest are refused."""
    probs = []
    if m.get("smoke") is not True or m.get("mode") != PURPOSE:
        probs.append(f"manifest is not an R2 smoke manifest (smoke: true, mode: {PURPOSE})")
    if data_sha256 is not None and m.get("data_sha256") != data_sha256:
        probs.append("smoke data file sha256 differs from the manifest")
    if (m.get("n_train"), m.get("n_val")) != (SMOKE_N_TRAIN, SMOKE_N_VAL) or not Q.split_arithmetic_ok(m.get("n_train", 0), m.get("n_val", 0)):
        probs.append(f"smoke must have {SMOKE_N_TRAIN} train / {SMOKE_N_VAL} validation rows, found {m.get('n_train')} / {m.get('n_val')}")
    s = smoke_steps()
    for k in ("steps_per_epoch", "total_steps", "microbatches_per_epoch"):
        if m.get(k) != s[k]:
            probs.append(f"manifest {k} {m.get(k)} != {s[k]}")
    if not (isinstance(m.get("total_steps"), int) and 0 < m["total_steps"] <= SMOKE_MAX_STEPS):
        probs.append(f"smoke total_steps must be 1..{SMOKE_MAX_STEPS}, found {m.get('total_steps')}")
    if m.get("epochs") != EPOCHS or m.get("model") != P.MODEL or m.get("revision") != P.REVISION:
        probs.append("smoke epochs / model / revision differ from the R1 protocol (no smoke-only overrides are allowed)")
    if m.get("overrides") != {}:
        probs.append(f"smoke manifest must state overrides = {{}}, found {m.get('overrides')!r}")
    if m.get("invocation_ids") != INVOCATION_IDS:
        probs.append(f"manifest invocation ids {m.get('invocation_ids')} != {INVOCATION_IDS}")
    for k in ("test_rows_used", "r1_artifacts_modified"):
        if m.get(k) is not False:
            probs.append(f"manifest must state {k} = false")
    par = m.get("parent") or {}
    if not (HEX64.match(str(par.get("manifest_sha256"))) and HEX64.match(str(par.get("data_sha256")))):
        probs.append("smoke manifest does not record the parent manifest and data sha256")
    sel = par.get("selection") or {}
    if len(sel.get("train_file_rows", [])) != SMOKE_N_TRAIN or len(sel.get("val_file_rows", [])) != SMOKE_N_VAL:
        probs.append("smoke manifest does not record the selected parent rows")
    if len(par.get("selected_row_sha256", [])) != SMOKE_N_TRAIN + SMOKE_N_VAL:
        probs.append("smoke manifest does not record the sha256 of every selected row")
    return probs


def data_problems(lines, m, parent_lines=None):
    """lines: raw lines (bytes, no newline) of the smoke data file. With parent_lines also proves every row is BYTE-IDENTICAL to the recorded parent row."""
    n_t, n_v = m["n_train"], m["n_val"]
    if len(lines) != n_t + n_v:
        return [f"expected {n_t + n_v} rows, found {len(lines)}"]
    probs = []
    if int(len(lines) * 0.9) != n_t:
        probs.append("the original script's 90/10 split would not give the manifest's training size")
    par = m["parent"]
    rows = par["selection"]["train_file_rows"] + par["selection"]["val_file_rows"]
    shas = par["selected_row_sha256"]
    for i, l in enumerate(lines):
        try:
            r = json.loads(l)
        except ValueError:
            return [f"row {i} is not JSON"]
        if sorted(r) != ["messages", "task_type"]:
            probs.append(f"row {i} keys {sorted(r)}")
            break
        if row_sha(l) != shas[i]:
            probs.append(f"row {i} sha256 differs from the manifest")
            break
        if parent_lines is not None and parent_lines[rows[i]] != l:
            probs.append(f"row {i} is not byte-identical to parent row {rows[i]}")
            break
    return probs


def run_location_problems(out_base, run_id):
    probs = []
    base = os.path.abspath(out_base)
    if os.path.basename(base.rstrip("/")) != SMOKE_OUT_DIRNAME:
        probs.append(f"the output base directory must be named {SMOKE_OUT_DIRNAME!r}, got {os.path.basename(base)!r}")
    parts = set(base.split(os.sep))
    for bad in FORBIDDEN_RUN_DIRS:
        if bad in parts:
            probs.append(f"the output path contains {bad!r}: R0/R1/full-run directories are never used by the R2 smoke")
    if not RUN_ID_RE.match(run_id or ""):
        probs.append(f"run id {run_id!r} must look like {SMOKE_RUN_PREFIX}<job>-r<attempt>")
    return probs


def wrapper_argv(snapshot_dir, data_path, output_dir, report_json):
    """Identical to R1's wrapper argv except for the trainer class: ONLY data path, output dir and model path reach the original train_lora.py."""
    return ["--protocol", "corrected", "--trainer-class", TRAINER_SPEC, "--report-json", report_json, "--", "--data_path", data_path, "--output_dir", output_dir, "--model_name", snapshot_dir]


def argv_problems(argv):
    probs = []
    if "--" not in argv:
        return ["wrapper argv has no '--' separator"]
    pre, post = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    if pre[:2] != ["--protocol", "corrected"]:
        probs.append("the smoke must use the corrected protocol (ZeroSafeTrainer)")
    if "--trainer-class" not in pre or pre[pre.index("--trainer-class") + 1] != TRAINER_SPEC:
        probs.append(f"the trainer class must be {TRAINER_SPEC}")
    flags = [a for a in post if a.startswith("--")]
    if sorted(flags) != sorted(ORIGINAL_ARGS):
        probs.append(f"only {ORIGINAL_ARGS} may reach the original script, found {flags} (no epoch / step / learning-rate override is allowed)")
    return probs


def guard_problems(manifest, out_base, run_id, argv):
    """Everything that must hold before a GPU is touched. A non-empty list means: refuse, create nothing."""
    return manifest_problems(manifest) + run_location_problems(out_base, run_id) + argv_problems(argv)


# ------------------------------------------------------------------ the config injected into the original script's LoraConfig
ORIGINAL_LORA_KWARGS = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none", "task_type": "CAUSAL_LM",
                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


def injected_config_problems(kwargs):
    """kwargs the ORIGINAL script passed to peft.LoraConfig. Anything but the recorded original recipe means the wrapper must not inject (fail closed)."""
    probs = []
    for k, v in ORIGINAL_LORA_KWARGS.items():
        got = kwargs.get(k)
        got = getattr(got, "value", got)
        if got != v:
            probs.append(f"original LoraConfig {k} = {got!r}, expected {v!r}")
    extra = sorted(set(kwargs) - set(ORIGINAL_LORA_KWARGS))
    if extra:
        probs.append(f"original LoraConfig has unexpected keyword(s) {extra}")
    return probs


def saved_config_problems(cfg):
    """adapter_config.json written by save_model / save_pretrained."""
    probs = []
    if cfg.get("alora_invocation_tokens") != INVOCATION_IDS:
        probs.append(f"alora_invocation_tokens = {cfg.get('alora_invocation_tokens')!r}, expected {INVOCATION_IDS}")
    if str(cfg.get("peft_type")).split(".")[-1] != "LORA":
        probs.append(f"peft_type = {cfg.get('peft_type')!r}, expected LORA (aLoRA is a LoRA variant, not AdaLoRA)")
    for k in ("r", "lora_alpha", "lora_dropout", "bias"):
        if cfg.get(k) != ORIGINAL_LORA_KWARGS[k]:
            probs.append(f"adapter_config {k} = {cfg.get(k)!r}, expected {ORIGINAL_LORA_KWARGS[k]!r}")
    if sorted(cfg.get("target_modules") or []) != sorted(ORIGINAL_LORA_KWARGS["target_modules"]):
        probs.append(f"adapter_config target_modules = {cfg.get('target_modules')!r}")
    return probs


# ------------------------------------------------------------------ pure verifications of what the GPU run observed
def expected_offset(ids, inv=INVOCATION_IDS):
    """PEFT's definition: seq_len - start of the LAST occurrence; None when absent. Computed independently of PEFT."""
    occ = C.find_occurrences(ids, inv)
    return (len(ids) - occ[-1]) if occ else None


def forward_record_problems(rec, n_modules=N_ADAPTED_MODULES):
    """rec: one real forward pass. {T, B, n_calls, offsets (as PEFT passed them), input_ids (list of rows), first_supervised (per row or None), distinct_offset_lists}."""
    probs = []
    exp = [expected_offset(r) for r in rec["input_ids"]]
    if rec["n_calls"] != n_modules:
        probs.append(f"the aLoRA variant ran {rec['n_calls']} times, expected {n_modules} (one per adapted module): aLoRA was not applied everywhere")
    if rec["distinct_offset_lists"] != 1:
        probs.append(f"PEFT passed {rec['distinct_offset_lists']} different offset lists within one forward pass")
    if list(rec["offsets"]) != exp:
        probs.append(f"offsets seen by PEFT {rec['offsets']} != independently computed {exp}")
    for i, fs in enumerate(rec.get("first_supervised", [])):
        o = rec["offsets"][i] if i < len(rec["offsets"]) else None
        if fs is None:
            continue                                      # a row without supervised tokens: not an activation failure
        if o is None:
            probs.append(f"row {i} has supervised tokens but PEFT activated nothing for it")
        elif fs < rec["T"] - o + len(INVOCATION_IDS):
            probs.append(f"row {i}: first supervised position {fs} is inside the invocation or before the activation start {rec['T'] - o}")
    return probs


def delta_problems(delta_norms, start, T):
    """delta_norms: per-position norm of (module output with adapter - without) for one row after training. Zero before `start`, positive from `start`."""
    probs = []
    if len(delta_norms) != T:
        return [f"delta has {len(delta_norms)} positions, expected {T}"]
    pre = delta_norms[:start]
    post = delta_norms[start:]
    if any(d != 0.0 for d in pre):
        probs.append(f"the adapter changed {sum(1 for d in pre if d != 0.0)} position(s) before the invocation start {start}")
    if not post or sum(1 for d in post if d > 0.0) < 0.99 * len(post):
        probs.append(f"the adapter changed only {sum(1 for d in post if d > 0.0)}/{len(post)} positions from the invocation start")
    return probs


def prefix_problems(prefix_diff, suffix_diff, noise_floor, start):
    """Logit comparison aLoRA-vs-base on the SAME input. prefix: positions < start; suffix: positions >= start."""
    probs = []
    if prefix_diff > noise_floor + 1e-6:
        probs.append(f"logits before the invocation differ from the base model by {prefix_diff:.3g} (noise floor {noise_floor:.3g})")
    if not suffix_diff > max(10 * noise_floor, 1e-3):
        probs.append(f"logits from the invocation start do not differ from the base model (max abs diff {suffix_diff:.3g}): the adapter has no effect after activation")
    if start < 1:
        probs.append("invocation start must leave a non-empty prefix")
    return probs


def broken_invocation_problems(diff_vs_base, noise_floor):
    """With the invocation sequence destroyed PEFT passes offset None and the output must equal the base model everywhere."""
    return [] if diff_vs_base <= noise_floor + 1e-6 else [f"with the invocation destroyed the adapter model still differs from the base model by {diff_vs_base:.3g}"]


def generation_problems(g):
    """g: {active_tokens, base_tokens, broken_tokens, broken_base_tokens, first_logit_diff_active_vs_base, uncached_first_token_equal, uncached_full_equal}."""
    probs = []
    if g["broken_tokens"] != g["broken_base_tokens"]:
        probs.append("greedy generation with the invocation destroyed differs from the base model on the same input")
    if not g["first_logit_diff_active_vs_base"] > 1e-3:
        probs.append("greedy generation with activation shows no difference from the base model in the first-step logits")
    if not g["uncached_first_token_equal"]:
        probs.append("the first token of cached generate() differs from the uncached full-forward greedy step")
    return probs


def grad_problems(steps, expected_steps, n_trainable_tensors=2 * N_ADAPTED_MODULES):
    """steps: SmokeObserver records (before each optimizer step)."""
    probs = []
    if len(steps) != expected_steps:
        probs.append(f"{len(steps)} optimizer steps observed, expected {expected_steps}")
    for i, s in enumerate(steps):
        if s.get("n_grads") != n_trainable_tensors:
            probs.append(f"step {i}: {s.get('n_grads')} LoRA tensors had a gradient, expected {n_trainable_tensors} (lora_A and lora_B of {N_ADAPTED_MODULES} modules)")
        if not s.get("grad_finite"):
            probs.append(f"step {i}: non-finite gradient")
        if not s.get("weights_finite"):
            probs.append(f"step {i}: non-finite LoRA weights after the step")
    if steps and not (steps[0].get("grad_norm") or 0) > 0:
        probs.append("the first optimizer step had a zero gradient norm")
    return probs


def weight_change_problems(w):
    """w: {n_tensors, n_B_tensors, n_B_changed, n_A_tensors, n_A_changed, max_abs_change_B, max_abs_change_A, B_initially_zero}."""
    probs = []
    if w["n_B_tensors"] != N_ADAPTED_MODULES or w["n_A_tensors"] != N_ADAPTED_MODULES:
        probs.append(f"{w['n_A_tensors']} lora_A and {w['n_B_tensors']} lora_B tensors, expected {N_ADAPTED_MODULES} of each")
    if w["n_B_changed"] != w["n_B_tensors"]:
        probs.append(f"only {w['n_B_changed']}/{w['n_B_tensors']} lora_B tensors changed after the optimizer steps")
    if w["n_A_changed"] == 0:
        probs.append("no lora_A tensor changed")
    if not w.get("B_initially_zero"):
        probs.append("lora_B was not zero at initialisation (the PEFT default); the activation proof after training would be ambiguous")
    return probs


def reload_problems(r):
    """r: {config_tokens, config_tokens_reloaded, offsets_reloaded, offsets_expected, logit_diff_vs_trained, noise_floor}."""
    probs = []
    if r["config_tokens"] != INVOCATION_IDS or r["config_tokens_reloaded"] != INVOCATION_IDS:
        probs.append(f"alora_invocation_tokens before/after reload: {r['config_tokens']} / {r['config_tokens_reloaded']}")
    if r["offsets_reloaded"] != r["offsets_expected"]:
        probs.append(f"offsets after reload {r['offsets_reloaded']} != expected {r['offsets_expected']}")
    if r["logit_diff_vs_trained"] > r["noise_floor"] + 1e-3:
        probs.append(f"the reloaded adapter's logits differ from the trained in-memory model by {r['logit_diff_vs_trained']:.3g}")
    return probs


def compare_state_dicts(a, b, diff_fn):
    """Exact comparison of two {name: tensor-like} adapter state dicts. diff_fn(x, y) -> (max_abs_diff, n_nonfinite) is supplied by the caller (torch on BGU, a stub in the local tests)."""
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    dtype_mismatch, n_diff, max_d, nonfinite = [], 0, 0.0, 0
    for k in sorted(set(a) & set(b)):
        if str(a[k].dtype) != str(b[k].dtype):
            dtype_mismatch.append(f"{k}: {a[k].dtype} vs {b[k].dtype}")
        d, nf = diff_fn(a[k], b[k])
        nonfinite += nf
        n_diff += d > 0
        max_d = max(max_d, d)
    return {"n_a": len(a), "n_b": len(b), "only_a": only_a[:5], "only_b": only_b[:5], "n_only_a": len(only_a), "n_only_b": len(only_b), "dtype_mismatch": dtype_mismatch[:5],
            "n_dtype_mismatch": len(dtype_mismatch), "n_differing": int(n_diff), "max_abs_diff": max_d, "n_nonfinite": nonfinite}


def weight_roundtrip_problems(w, label):
    """Two adapter state dicts that must be IDENTICAL (same keys, dtypes, values): the in-memory trained adapter vs the saved file, or the saved file vs the reloaded model. No tolerance: an fp32 save/load is exact."""
    probs = []
    if w["n_a"] != EXPECTED_ADAPTER_TENSORS or w["n_b"] != EXPECTED_ADAPTER_TENSORS:
        probs.append(f"{label}: {w['n_a']} / {w['n_b']} tensors, expected {EXPECTED_ADAPTER_TENSORS} each")
    if w["n_only_a"] or w["n_only_b"]:
        probs.append(f"{label}: keys only in the first {w['n_only_a']} (e.g. {w['only_a'][:2]}), only in the second {w['n_only_b']} (e.g. {w['only_b'][:2]})")
    if w["n_dtype_mismatch"]:
        probs.append(f"{label}: {w['n_dtype_mismatch']} dtype mismatches (e.g. {w['dtype_mismatch'][:1]})")
    if w["n_differing"]:
        probs.append(f"{label}: {w['n_differing']} tensors differ, max abs diff {w['max_abs_diff']:.3g}")
    if w["n_nonfinite"]:
        probs.append(f"{label}: {w['n_nonfinite']} non-finite values")
    return probs


def control_problems(c):
    """c: {logit_diff, noise_floor}. A FRESH model instance that is given the in-memory adapter weights must reproduce the in-memory logits within the same tolerance S02 uses (noise floor + 1e-3, unchanged)."""
    if c["logit_diff"] > c["noise_floor"] + 1e-3:
        return [f"a fresh base-model instance carrying the in-memory adapter weights differs from the in-memory model by {c['logit_diff']:.3g}"]
    return []


def classify_s02(f):
    """Maps measured facts to the failure modes that can explain 'reloaded logits != in-memory logits'. Returns a list of labels (never empty).
    f keys (None = not measured): mem_vs_file_equal, file_vs_reloaded_equal, control_diff, reload_diff, noise_floor, reload_vs_base, memory_vs_base, saved_equals_best, saved_equals_last, best_equals_last."""
    tol = (f.get("noise_floor") or 0.0) + 1e-3
    out = []
    if f.get("reload_diff") is not None and f["reload_diff"] <= tol:
        return ["S02_NOT_REPRODUCED: reloaded logits equal the in-memory logits within the S02 tolerance"]
    if f.get("mem_vs_file_equal") is False:
        out.append("SAVED_FILE_DIFFERS_FROM_IN_MEMORY_ADAPTER")
        if f.get("saved_equals_best") is True and f.get("saved_equals_last") is False:
            out.append("saved adapter equals the BEST checkpoint, not the last optimizer step (load_best_model_at_end)")
    if f.get("file_vs_reloaded_equal") is False:
        out.append("RELOADED_MODEL_DOES_NOT_HOLD_THE_SAVED_WEIGHTS")
    if f.get("reload_vs_base") is not None and f["reload_vs_base"] <= tol and (f.get("memory_vs_base") or 0.0) > tol:
        out.append("ADAPTER_INERT_AFTER_RELOAD: the reloaded model equals the base model")
    if f.get("mem_vs_file_equal") is True and f.get("file_vs_reloaded_equal") is True and f.get("control_diff") is not None:
        out.append("NUMERICAL_INSTANCE_DIFFERENCE: identical weights give different logits in a fresh instance (not a save/load fault)" if f["control_diff"] > tol
                   else "WEIGHTS_AND_CONTROL_EQUAL_BUT_S02_DIFFERS: unexplained, inspect the comparison itself")
    return out or ["UNEXPLAINED: not enough facts measured"]


def regime_verdict(f):
    """Attribution of the S02 gap to the EXECUTION REGIME of the post-training instance. Accelerate's prepare_model() replaces `model.forward` of the Trainer's model with a bf16-autocast wrapper
    (+ convert_outputs_to_fp32) that stays on the instance; a freshly loaded model has no such wrapper, so identical weights are executed differently (fp32 LoRA branch vs autocast bf16).
    f: {noise_floor, mem_patched_vs_fresh_plain (== the S02 quantity), mem_raw_vs_fresh_plain (in-memory, class forward, no wrapper), mem_patched_vs_fresh_autocast, trained_repeat}.
    Same tolerance as S02 (noise floor + 1e-3); nothing is relaxed."""
    tol = (f.get("noise_floor") or 0.0) + 1e-3
    if f["trained_repeat"] > tol:
        return "TRAINED_INSTANCE_NONDETERMINISTIC: repeating the same forward on the trained instance changes the logits"
    if f["mem_patched_vs_fresh_plain"] <= tol:
        return "S02_NOT_REPRODUCED: patched in-memory forward equals the fresh model"
    if f["mem_raw_vs_fresh_plain"] <= tol and f["mem_patched_vs_fresh_autocast"] <= tol:
        return "ROOT_CAUSE_EXECUTION_REGIME: the trained instance runs under the Accelerate autocast wrapper; with the regime matched in either direction the logits agree"
    if f["mem_raw_vs_fresh_plain"] <= tol:
        return "REGIME_PARTIAL: without the wrapper the instances agree, but a fresh model under autocast does not reproduce the wrapped one"
    return "NOT_EXECUTION_REGIME: the instances differ even without the wrapper; inspect base parameters, buffers, configuration and per-layer activations"


def autocast_replica_verdict(r):
    """Offline test of the same hypothesis on a SAVED adapter (the in-memory model of a finished run is gone). The failed run recorded: reload_diff (S02), memory_vs_base (in-memory model vs its adapter-disabled self),
    reload_vs_base. If the in-memory model really ran under autocast and the reloaded one did not, a single fresh model run both ways on the SAME row must reproduce these three recorded numbers EXACTLY
    (deterministic kernels, identical weights). r: {ac_vs_plain, vs_base_ac, vs_base_plain, recorded_reload_diff, recorded_memory_vs_base, recorded_reload_vs_base, noise_floor}."""
    tol = (r.get("noise_floor") or 0.0) + 1e-3
    if r["ac_vs_plain"] <= tol:
        return "AUTOCAST_NOT_RELEVANT: autocast and plain execution of the same weights agree within the S02 tolerance"
    pairs = {"reload_diff": (r["ac_vs_plain"], r.get("recorded_reload_diff")), "memory_vs_base": (r["vs_base_ac"], r.get("recorded_memory_vs_base")), "reload_vs_base": (r["vs_base_plain"], r.get("recorded_reload_vs_base"))}
    known = {k: v for k, v in pairs.items() if v[1] is not None}
    if not known:
        return "AUTOCAST_CHANGES_LOGITS_BUT_NO_RECORDED_NUMBERS_TO_MATCH"
    bad = [f"{k}: replica {a!r} vs recorded {b!r}" for k, (a, b) in known.items() if a != b]
    return "AUTOCAST_REPLICA_MATCHES_RECORDED_RUN_EXACTLY" if not bad else "AUTOCAST_CHANGES_LOGITS_BUT_DOES_NOT_MATCH_RECORDED: " + "; ".join(bad)


def regime_match_problems(records, forward_untouched):
    """S02h (mandatory): S02 and S02c must compare the trained and the fresh instances under IDENTICAL numerical execution: every compared forward goes through the plain class forward (no instance-level
    wrapper) with no autocast context, which is how the real evaluation runs (lm-eval HFLM, mixed_precision_dtype=None; the eval model_args guard rejects any other key).
    records: {name: {wrapper_bypassed, autocast_active}} for every forward that entered S02 / S02c. forward_untouched: the trained instance's own `forward` attribute is the same object before and after
    the verification (it is bypassed, never replaced). An empty `records` is itself a failure (nothing was verified)."""
    probs = []
    if not records:
        probs.append("no execution regime was recorded")
    for name, r in sorted(records.items()):
        if not r.get("wrapper_bypassed"):
            probs.append(f"{name}: the comparison ran through an instance-level forward wrapper")
        if r.get("autocast_active"):
            probs.append(f"{name}: a torch.autocast context was active during the comparison")
    if not forward_untouched:
        probs.append("the trained instance's forward attribute changed during the verification")
    return probs


def wrapper_state_problems(rt_mem, rt_fresh, cross_regime_diff, tol):
    """S02g (informational): does the recorded runtime state show the suspected mechanism? The Trainer's model carries an instance-level `forward` (Accelerate's autocast wrapper, `_original_forward` kept), the
    fresh model does not, and the wrapped-vs-plain logits differ by more than the S02 tolerance."""
    probs = []
    if not rt_mem.get("instance_forward_attr"):
        probs.append("the trained instance has no instance-level forward wrapper")
    if not rt_mem.get("has_original_forward"):
        probs.append("the trained instance has no _original_forward (Accelerate's marker)")
    if rt_fresh.get("instance_forward_attr") or rt_fresh.get("has_original_forward"):
        probs.append("the fresh instance unexpectedly carries a forward wrapper")
    if cross_regime_diff <= tol:
        probs.append(f"wrapped vs plain logits differ by only {cross_regime_diff:.3g}, the wrapper has no measurable effect")
    return probs


def combine_verdicts(facts, replica_verdict):
    """One report from what was measured. Separates (1) the reproduced primary cause, (2) the serialization-equivalence facts, and (3) the historical in-memory measurements that are UNAVAILABLE (the in-memory
    model of a finished run is gone) so that missing data is never shown as an unexplained discrepancy. facts: as classify_s02 (None = not measured)."""
    needed = {"mem_vs_file_equal": "adapter file vs in-memory tensors", "file_vs_reloaded_equal": "reloaded tensors vs file", "control_diff": "fresh instance carrying the in-memory weights"}
    unavailable = sorted(v for k, v in needed.items() if facts.get(k) is None)
    explained = replica_verdict.startswith("AUTOCAST_REPLICA_MATCHES_RECORDED_RUN_EXACTLY")
    labels = [l for l in classify_s02(facts) if not l.startswith("UNEXPLAINED")]
    return {"primary_cause": ("EXECUTION_REGIME_MISMATCH_REPRODUCED: " + replica_verdict) if explained else "NOT_ESTABLISHED: " + replica_verdict,
            "serialization_equivalence": labels or (["NOT_ASSESSABLE_FROM_THIS_RUN: no serialization measurement available"] if unavailable else ["NO_SERIALIZATION_FAULT_INDICATED"]),
            "historical_in_memory_measurements_unavailable": unavailable,
            "note": "unavailable historical measurements are not a discrepancy; they are reported separately from the reproduced cause"}


def probe_problems(p):
    """p: lm-eval probe summary. {adapter: {docs, prefill_calls: [{T, offsets, prompt_tokens}], decode_calls_total, variant_calls}, base: {variant_calls}, ...}"""
    probs = []
    a = p["adapter"]
    if a["docs"] < 1:
        probs.append("the lm-eval probe evaluated no document")
    if a["prefill_records"] != a["docs"]:
        probs.append(f"{a['prefill_records']} prefill passes recorded for {a['docs']} documents")
    for i, r in enumerate(a["prefill"]):
        if r["offsets"] != [len(INVOCATION_IDS)]:
            probs.append(f"doc {i}: prefill offsets {r['offsets']}, expected [{len(INVOCATION_IDS)}] (prompt ends with the invocation)")
        if r["T"] != r["prompt_tokens"]:
            probs.append(f"doc {i}: prefill length {r['T']} != prompt tokens {r['prompt_tokens']}")
    if a["decode_calls_with_offset"] < 1:
        probs.append("no decode step reached the aLoRA variant")
    if a["decode_offsets_not_3"]:
        probs.append(f"{a['decode_offsets_not_3']} decode call(s) carried offsets other than [3]")
    if p["base"]["variant_calls"] != 0:
        probs.append(f"the base-model control reached the aLoRA variant {p['base']['variant_calls']} times")
    return probs


def decode_record_problems(prefill_offsets, decode_offsets, n_decode_calls, n_generated):
    """What generate() passed to the aLoRA variant: the prefill and every decode step carry offsets [3] (PEFT computes them once from the prompt and passes them on)."""
    want = {repr([len(INVOCATION_IDS)])}
    probs = []
    if set(prefill_offsets) != want:
        probs.append(f"prefill offsets {sorted(prefill_offsets)}, expected {sorted(want)}")
    if n_generated > 1:
        if n_decode_calls < N_ADAPTED_MODULES * (n_generated - 1):
            probs.append(f"{n_decode_calls} decode calls reached the aLoRA variant, expected at least {N_ADAPTED_MODULES * (n_generated - 1)}")
        if set(decode_offsets) != want:
            probs.append(f"decode offsets {sorted(decode_offsets)}, expected {sorted(want)}")
    return probs


def gate_problems(status, meta, probe, manifest_sha256, hashes_now):
    """The condition under which a FULL R2 run may EVER be considered (no full R2 runner exists yet; this is the gate it will have to call): a COMPLETED smoke run with exit code 0 on this exact manifest and
    these exact scripts, plus a PASSING lm-eval probe."""
    probs = []
    if status.get("status") not in ("COMPLETED", "COMPLETED_WITH_WARNINGS") or status.get("exit_code") != 0 or status.get("purpose") != PURPOSE:
        probs.append(f"smoke run is not a completed {PURPOSE} run (status {status.get('status')!r})")
    if status.get("manifest_sha256") != manifest_sha256:
        probs.append("smoke run used a different manifest")
    rec = (meta or {}).get("script_sha256") or {}
    for n, h in hashes_now.items():
        if n in rec and rec[n] != h:
            probs.append(f"{n} changed since the smoke run")
    if not rec:
        probs.append("the smoke run recorded no script hashes")
    if not probe or probe.get("verdict") != "PASS":
        probs.append("the lm-eval activation probe did not PASS")
    return probs


# ------------------------------------------------------------------ prepare (CPU node)
def current_hashes():
    out = {}
    for n in SCRIPTS_HASHED:
        p = os.path.join(HERE, n)
        if os.path.exists(p):
            out[n] = P.sha256_file(p)
    return out


def read_lines(path):
    return C.read_lines(path)


def prepare(args):
    r1 = os.path.abspath(args.r1_inputs_dir)
    out = os.path.abspath(args.out_dir)
    if os.path.exists(out):
        raise P.SmokeError(f"output directory already exists: {out} (never overwritten)")
    with open(os.path.join(r1, "r1_manifest.json"), encoding="utf-8") as f:
        pm = json.load(f)
    if (pm.get("n_train"), pm.get("n_val"), pm.get("total_steps")) != (6250, 695, 1173) or pm.get("smoke"):
        raise P.SmokeError("the parent must be the FULL R1 manifest (6250 / 695 rows, 1173 steps)")
    data_path = os.path.join(r1, pm["data_file"])
    dsha = P.sha256_file(data_path)
    if dsha != pm["data_sha256"]:
        raise P.SmokeError("R1 data file sha256 differs from its manifest")
    lines = read_lines(data_path)
    if len(lines) != pm["n_train"] + pm["n_val"]:
        raise P.SmokeError("R1 data file row count differs from its manifest")
    from transformers import AutoTokenizer
    snap = args.snapshot_dir or C.default_snapshot_dir()
    if os.path.basename(os.path.abspath(snap)) != C.REVISION:
        raise P.SmokeError("snapshot directory is not the pinned revision")
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    tmam, template, _ = C.load_original(os.path.join(args.repo, "original_training", "scripts", "train_lora.py"))
    if C.sha256_file(os.path.join(args.repo, "original_training", "scripts", "train_lora.py")) != C.ORIGINAL_TRAIN_SHA256 or template != C.INVOCATION_TEXT:
        raise P.SmokeError("original train_lora.py differs from the recorded hash / template")
    n_train = pm["n_train"]
    train_c, val_c, bad = [], [], 0
    for k, l in enumerate(lines):
        a = C.analyse_row(json.loads(l), tok, tmam, INVOCATION_IDS, C.MAX_LENGTH)
        if a["failures"]:
            bad += 1
            continue
        (train_c if k < n_train else val_c).append({"index": k, "task": a["task"], "cls": a["class"], "sha": row_sha(l)})
    t_idx, v_idx, short = select_rows(train_c, val_c)
    sel = t_idx + v_idx
    smoke_lines = [lines[i] for i in sel]
    cls_of = {c["index"]: c["cls"] for c in train_c + val_c}
    task_of = {c["index"]: c["task"] for c in train_c + val_c}
    steps = smoke_steps()
    manifest = {
        "smoke": True, "mode": PURPOSE, "note": "R2 aLoRA bounded GPU smoke inputs: byte-identical rows of the R1 data file; an engineering check, not a result",
        "data_file": "r2_smoke_data.jsonl", "n_train": SMOKE_N_TRAIN, "n_val": SMOKE_N_VAL, "epochs": EPOCHS, **steps,
        "model": P.MODEL, "revision": P.REVISION, "overrides": {}, "invocation_ids": INVOCATION_IDS, "test_rows_used": False, "r1_artifacts_modified": False,
        "chat_template_sha256": P.CHAT_TEMPLATE_SHA256, "original_train_lora_sha256": C.ORIGINAL_TRAIN_SHA256,
        "parent": {"manifest_sha256": P.sha256_file(os.path.join(r1, "r1_manifest.json")), "data_sha256": dsha, "data_file": pm["data_file"],
                   "selection": {"train_file_rows": t_idx, "val_file_rows": v_idx}, "selected_row_sha256": [row_sha(l) for l in smoke_lines],
                   "rows_excluded_by_activation_analysis": bad},
        "classes": {"train": _count([cls_of[i] for i in t_idx]), "val": _count([cls_of[i] for i in v_idx])},
        "tasks": {"train": _count([task_of[i] for i in t_idx]), "val": _count([task_of[i] for i in v_idx])},
        "expected_row_class": [cls_of[i] for i in sel], "quota_shortfalls": short, "script_sha256": current_hashes(),
    }
    probs = manifest_problems(manifest) + data_problems(smoke_lines, manifest, parent_lines=lines)
    if probs:
        raise P.SmokeError("; ".join(probs))
    os.makedirs(out)
    with open(os.path.join(out, "r2_smoke_data.jsonl"), "xb") as f:
        f.write(b"\n".join(smoke_lines) + b"\n")
    manifest["data_sha256"] = P.sha256_file(os.path.join(out, "r2_smoke_data.jsonl"))
    P.write_json_exclusive(os.path.join(out, "r2_smoke_manifest.json"), manifest)
    print(json.dumps({"out_dir": out, "n_train": SMOKE_N_TRAIN, "n_val": SMOKE_N_VAL, "total_steps": steps["total_steps"], "classes": manifest["classes"], "tasks": manifest["tasks"],
                      "quota_shortfalls": short, "data_sha256": manifest["data_sha256"]}, indent=1))


def _count(xs):
    d = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--r1-inputs-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--snapshot-dir", default=None)
    a = ap.parse_args(argv)
    try:
        prepare(a)
    except P.SmokeError as e:
        print(f"R2 SMOKE PREPARE REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
