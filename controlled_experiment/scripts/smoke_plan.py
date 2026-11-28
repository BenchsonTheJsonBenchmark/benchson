"""Pure-stdlib planning, validation and verification logic for the R0 GPU engineering smoke test (no torch / transformers needed).

The smoke test is an ENGINEERING validation of the training stack, the corrected loss protocol, checkpointing and adapter reload.
It is NOT a scientific experiment; nothing it produces may be mixed with R0 or A/B results.

Everything that decides pass/fail lives here so it can be unit-tested locally; the BGU-only scripts (build_smoke_inputs.py,
smoke_preflight.py, smoke_trainer.py, run_smoke.py) only collect facts and hand them to these functions.

Design (see SMOKE_TEST_R0.md):
  * 89 rows of the original R0 conversion (prepare_original_3k.jsonl, sha 7f1e9a8c...), raw lines untouched, none filtered or edited.
  * the ORIGINAL script splits int(0.9*89)=80 train / 9 eval: 80 train rows = 5 accumulation windows of 16 (2 x 8), 1 epoch = 5 optimizer steps;
    9 eval rows = batches of 8 + 1.
  * the Trainer shuffles train rows (seed 42); the builder reads the real sampler order on BGU and lays rows out so that
    window 0,1,3,4 are valid and window 2 has ZERO supervised targets (window 2, not 0, because warmup makes the first lr 0).
  * eval batch 2 is a single fully masked row, so the corrected eval aggregation is exercised on the real model.
  * after the run, observed per-micro-batch supervised counts are compared with the plan: that proves the order, it is not assumed.
"""
import hashlib
import json
import math
import os
import re
import struct

MODEL = "ibm-granite/granite-4.1-3b"
REVISION = "c0650403e44e78ec0262dab1c90914c65b196c4e"
CHAT_TEMPLATE_SHA256 = "fed2756d2d24e127b951dcf139d0b03ab7db8ef23a456128ebc9c2db4901d476"
SOURCE_SHA256 = "7f1e9a8cfff24ea75b14e42dca668ba35b1c5b66bee12fdd345091287472b945"   # prepare_original_3k.jsonl
SOURCE_ROWS = 3000
ORIGINAL_TRAIN_SHA256 = "da2fb654291706e590a86e7074350b412cc19b442dfd13b0e728858a31845154"
SEED = 42
MAX_LEN = 2048
PER_DEVICE_BS = 2
GRAD_ACC = 8
WINDOW = PER_DEVICE_BS * GRAD_ACC          # 16 rows per optimizer step
EVAL_BS = 8                                 # TrainingArguments default; the original does not set it
N_TRAIN, N_EVAL = 80, 9
N_TOTAL = N_TRAIN + N_EVAL                  # 89: int(89 * 0.9) == 80
N_WINDOWS = N_TRAIN // WINDOW               # 5 optimizer steps
ZERO_WINDOW = 2
VALID_WINDOW_TEMPLATE = ("m", "m", "c", "c", "p", "c", "c", "c", "c", "c", "c", "p", "c", "c", "c", "c")   # 2 masked, 12 complete, 2 partial
EXPECTED_VERSIONS = {"torch": "2.9.1+cu128", "transformers": "5.9.0", "peft": "0.19.1", "accelerate": "1.16.0"}
EXPECTED_ARGS = {"per_device_train_batch_size": 2, "gradient_accumulation_steps": 8, "learning_rate": 2e-4, "lr_scheduler_type": "cosine",
                 "warmup_steps": 0.05, "bf16": True, "logging_steps": 20, "eval_strategy": "epoch", "save_strategy": "epoch",
                 "save_total_limit": 2, "load_best_model_at_end": True, "metric_for_best_model": "eval_loss", "seed": 42,
                 "gradient_checkpointing": False, "num_train_epochs": 1}   # num_train_epochs 1 (original: 3) is the one allowed smoke deviation
EXPECTED_LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none",
                 "target_modules": ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]}
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


class SmokeError(Exception):
    """A planning/validation failure that must stop the smoke test (never silently skipped)."""


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ row selection and layout
def bucket(cls):
    if cls == "complete":
        return "complete"
    if cls == "partial":
        return "partial"
    if isinstance(cls, str) and cls.startswith("fully_masked"):
        return "masked"
    return None   # anomaly classes are never selected


def _interleave(rows):
    """Round-robin over tasks (sorted by name), each task in source-index order: deterministic, task-balanced."""
    by_task = {}
    for r in sorted(rows, key=lambda r: r["index"]):
        by_task.setdefault(r["task"], []).append(r)
    out, tasks = [], sorted(by_task)
    while any(by_task[t] for t in tasks):
        for t in tasks:
            if by_task[t]:
                out.append(by_task[t].pop(0))
    return out


def select_rows(table, buckets, n, lo, hi, exclude=()):
    pool = [r for r in table if lo <= r["index"] < hi and bucket(r["class"]) in buckets and r["index"] not in set(exclude)]
    ordered = _interleave(pool)
    if len(ordered) < n:
        raise SmokeError(f"need {n} rows of {sorted(buckets)} in source rows [{lo},{hi}) but only {len(ordered)} exist")
    return ordered[:n]


def check_permutation(perm, n):
    if sorted(perm) != list(range(n)):
        raise SmokeError(f"sampler order is not a permutation of 0..{n - 1}")


def plan_smoke(table, perm, line_sha_by_index):
    """table: per-source-row dicts {index, task, class, seq_len, retained}; perm[p] = train-file row seen at sampler position p.
    Returns the plan (rows in file order + manifest body). Deterministic: same inputs -> identical plan."""
    if len(table) != SOURCE_ROWS or [r["index"] for r in table] != list(range(SOURCE_ROWS)):
        raise SmokeError(f"expected the {SOURCE_ROWS} original-converter rows in order")
    check_permutation(perm, N_TRAIN)
    n_orig_train = int(SOURCE_ROWS * 0.9)   # the original script's own split: rows [0,2700) train, [2700,3000) eval
    n_valid = N_WINDOWS - 1
    per_valid = {k: VALID_WINDOW_TEMPLATE.count(k) for k in "cpm"}
    want = {"c": per_valid["c"] * n_valid, "p": per_valid["p"] * n_valid, "m": per_valid["m"] * n_valid + WINDOW}
    queues = {"c": select_rows(table, {"complete"}, want["c"], 0, n_orig_train),
              "p": select_rows(table, {"partial"}, want["p"], 0, n_orig_train),
              "m": select_rows(table, {"masked"}, want["m"], 0, n_orig_train)}
    desired = []                                        # row for each sampler position
    for w in range(N_WINDOWS):
        kinds = ("m",) * WINDOW if w == ZERO_WINDOW else VALID_WINDOW_TEMPLATE
        for k in kinds:
            desired.append((w, k, queues[k].pop(0)))
    if any(queues.values()):
        raise SmokeError("internal: unused selected rows")
    train_file = [None] * N_TRAIN                       # file row j is read by the sampler at the position p with perm[p] == j
    for p, (w, k, row) in enumerate(desired):
        train_file[perm[p]] = (p, w, row)
    eval_pool = select_rows(table, {"complete", "partial"}, N_EVAL - 1, n_orig_train, SOURCE_ROWS)
    eval_masked = select_rows(table, {"masked"}, 1, n_orig_train, SOURCE_ROWS)
    eval_rows = [(None, None, r) for r in eval_pool + eval_masked]   # eval is sequential: batch 1 = rows 0-7 (targets), batch 2 = the masked row
    rows = []
    for j, (p, w, r) in enumerate(train_file + eval_rows):
        rows.append({"file_row": j, "role": "train" if j < N_TRAIN else "eval", "source_index": r["index"], "sampler_position": p, "window": w,
                     "task": r["task"], "class": r["class"], "seq_len": r["seq_len"], "retained": r["retained"],
                     "line_sha256": line_sha_by_index[r["index"]]})
    if len({r["source_index"] for r in rows}) != N_TOTAL:
        raise SmokeError("a source row was selected twice")
    return {"rows": rows, "permutation": list(perm), "expected": expected_facts(rows, perm)}


def expected_facts(rows, perm):
    train = rows[:N_TRAIN]
    by_pos = {r["sampler_position"]: r for r in train}
    mb = [by_pos[2 * m]["retained"] + by_pos[2 * m + 1]["retained"] for m in range(N_TRAIN // PER_DEVICE_BS)]
    win = [sum(mb[w * GRAD_ACC:(w + 1) * GRAD_ACC]) for w in range(N_WINDOWS)]
    ev = rows[N_TRAIN:]
    eb = [sum(r["retained"] for r in ev[i:i + EVAL_BS]) for i in range(0, len(ev), EVAL_BS)]
    return {"microbatch_supervised": mb, "window_supervised": win, "optimizer_steps": N_WINDOWS,
            "zero_windows": [w for w, v in enumerate(win) if v == 0], "eval_batch_supervised": eb,
            "counters": {"train_zero_count_substitutions": sum(1 for w, v in enumerate(win) if v == 0) * GRAD_ACC,
                         "train_microbatches_without_targets": sum(1 for v in mb if v == 0),
                         "eval_batches_total": len(eb), "eval_batches_without_targets": sum(1 for v in eb if v == 0)}}


def build_manifest(plan, source_info, smoke_sha256, tokenizer_info):
    rows = plan["rows"]
    cls = {}
    for r in rows:
        cls.setdefault(r["role"], {}).setdefault(bucket(r["class"]), 0)
        cls[r["role"]][bucket(r["class"])] += 1
    return {"schema_version": 1, "purpose": "engineering smoke test of the training stack; NOT a scientific experiment; never mix with R0/A/B results",
            "model": MODEL, "revision": REVISION, "max_length": MAX_LEN, "sampler_seed": SEED,
            "source": source_info, "smoke_file_sha256": smoke_sha256, "tokenizer": tokenizer_info,
            "layout": {"n_train": N_TRAIN, "n_eval": N_EVAL, "windows": N_WINDOWS, "zero_window": ZERO_WINDOW, "window_rows": WINDOW,
                       "valid_window_template": list(VALID_WINDOW_TEMPLATE), "bucket_counts": cls},
            "permutation": plan["permutation"], "expected": plan["expected"], "rows": rows}


def validate_manifest(manifest, smoke_lines):
    """Re-derives everything checkable offline from the manifest and the raw smoke file lines. Raises SmokeError."""
    rows = manifest["rows"]
    if len(rows) != N_TOTAL or len(smoke_lines) != N_TOTAL:
        raise SmokeError(f"smoke file must have {N_TOTAL} rows (manifest {len(rows)}, file {len(smoke_lines)})")
    if int(len(smoke_lines) * 0.9) != N_TRAIN:
        raise SmokeError("the original 90/10 split of this file would not give the planned train rows")
    if manifest.get("model") != MODEL or manifest.get("revision") != REVISION:
        raise SmokeError("manifest model/revision differ from the pinned ones")
    if manifest["source"].get("sha256") != SOURCE_SHA256:
        raise SmokeError("manifest source sha256 is not the original-converter 3K render")
    for r, line in zip(rows, smoke_lines):
        if sha256_bytes(line) != r["line_sha256"]:
            raise SmokeError(f"smoke file row {r['file_row']} does not match its manifest hash")
        if r["seq_len"] > MAX_LEN:
            raise SmokeError(f"row {r['file_row']} longer than max_length")
    check_permutation(manifest["permutation"], N_TRAIN)
    for p, j in enumerate(manifest["permutation"]):
        if rows[j]["sampler_position"] != p or rows[j]["window"] != p // WINDOW:
            raise SmokeError(f"row {j} is not where the planned sampler order puts it")
    exp = expected_facts(rows, manifest["permutation"])
    if exp != manifest["expected"]:
        raise SmokeError("expected facts do not follow from the manifest rows")
    if exp["zero_windows"] != [ZERO_WINDOW] or exp["eval_batch_supervised"][0] <= 0 or exp["eval_batch_supervised"][-1] != 0:
        raise SmokeError("layout does not exercise the zero-target window and the target-less eval batch as designed")
    kinds = {bucket(r["class"]) for r in rows[:N_TRAIN]}
    if kinds != {"complete", "partial", "masked"}:
        raise SmokeError(f"train rows must contain complete, partial and fully masked responses (found {sorted(kinds)})")
    return True


# ------------------------------------------------------------------ safe output paths
def create_run_dir(base, run_id):
    """Creates <base>/<run_id> with mkdir (fails if it exists). Never deletes or overwrites anything."""
    if not RUN_ID_RE.match(run_id or ""):
        raise SmokeError(f"invalid run id {run_id!r}")
    if not os.path.isabs(base) or not os.path.isdir(base):
        raise SmokeError(f"output base must be an existing absolute directory: {base!r}")
    path = os.path.join(base, run_id)
    os.mkdir(path)
    return path


def write_json_exclusive(path, obj):
    with open(path, "x") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


# ------------------------------------------------------------------ model snapshot completeness (stdlib only)
def safetensors_problem(path):
    """None if the file is a structurally complete safetensors file (size == 8 + header + max data offset), else the reason."""
    try:
        size = os.path.getsize(path)           # follows the HF cache symlink to the blob
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return "shorter than 8 bytes"
            (n,) = struct.unpack("<Q", raw)
            if n <= 0 or 8 + n > size:
                return "header length exceeds file size"
            header = json.loads(f.read(n))
    except (OSError, ValueError) as e:
        return f"unreadable: {e!r}"
    end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
    if 8 + n + end != size:
        return f"truncated or padded: file is {size} bytes, header says {8 + n + end}"
    return None


def snapshot_problems(snapshot_dir):
    """Everything missing/incomplete in the local HF snapshot. Empty list = complete. Never downloads."""
    probs = []
    if os.path.basename(os.path.normpath(snapshot_dir)) != REVISION:
        probs.append(f"snapshot directory name is not the pinned revision {REVISION}")
    if not os.path.isdir(snapshot_dir):
        return probs + [f"snapshot directory does not exist: {snapshot_dir}"]
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        p = os.path.join(snapshot_dir, name)
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            probs.append(f"missing or empty: {name}")
    index = os.path.join(snapshot_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        try:
            with open(index) as f:
                idx = json.load(f)
            shards = sorted(set(idx["weight_map"].values()))
            total = idx.get("metadata", {}).get("total_size")
        except (OSError, ValueError, KeyError) as e:
            return probs + [f"unreadable model.safetensors.index.json: {e!r}"]
    else:
        shards, total = ["model.safetensors"], None
    got = 0
    for s in shards:
        p = os.path.join(snapshot_dir, s)
        if not os.path.exists(p):
            probs.append(f"missing weight file: {s}")
            continue
        bad = safetensors_problem(p)
        if bad:
            probs.append(f"incomplete weight file {s}: {bad}")
        else:
            got += os.path.getsize(p)
    if total is not None and not probs and got < total:
        probs.append(f"weight files hold {got} bytes, index declares {total}")
    return probs


# ------------------------------------------------------------------ preflight checks (facts are collected elsewhere)
def check(name, ok, detail=""):
    return {"name": name, "ok": bool(ok), "detail": detail}


def gpu_checks(f, expect_name="RTX PRO 6000"):
    return [check("exactly one CUDA device visible", f.get("device_count") == 1, f"device_count={f.get('device_count')}"),
            check("GPU model", expect_name.lower() in str(f.get("name", "")).lower(), f"name={f.get('name')!r}, expected substring {expect_name!r}"),
            check("compute capability 12.0 (sm_120)", tuple(f.get("capability") or ()) == (12, 0), f"capability={f.get('capability')}"),
            check("torch build contains sm_120", "sm_120" in (f.get("arch_list") or []), f"arch_list={f.get('arch_list')}"),
            check("CUDA available", f.get("cuda_available") is True, ""),
            check("bf16 supported", f.get("bf16_supported") is True, "")]


def version_checks(v):
    out = [check(f"{k} == {want}", v.get(k) == want, f"found {v.get(k)}") for k, want in EXPECTED_VERSIONS.items()]
    out.append(check("python 3.13", str(v.get("python", "")).startswith("3.13."), f"found {v.get('python')}"))
    return out


def input_checks(manifest_path, smoke_path, train_script_path):
    out = []
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
        lines = _lines(smoke_path)
        out.append(check("smoke file sha256 equals manifest", sha256_file(smoke_path) == manifest["smoke_file_sha256"], ""))
        validate_manifest(manifest, lines)
        out.append(check("manifest consistent with smoke file (rows, hashes, order plan, zero window, eval batch)", True, ""))
    except (OSError, ValueError, KeyError, SmokeError) as e:
        out.append(check("smoke inputs valid", False, repr(e)))
    out.append(check("original train_lora.py sha256", os.path.exists(train_script_path) and sha256_file(train_script_path) == ORIGINAL_TRAIN_SHA256, train_script_path))
    return out


def _lines(path):
    with open(path, "rb") as f:
        lines = f.read().split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    return lines


# ------------------------------------------------------------------ wrapper integration
def wrapper_argv(snapshot_dir, data_path, output_dir, report_json, init_seed=SEED):
    """Exact argv for run_train_lora.py. Original train_lora.py flags are passed at the original values (num_train_epochs=1 is the smoke bound)."""
    return ["--protocol", "corrected", "--init-seed", str(init_seed), "--trainer-class", "smoke_trainer:SmokeTrainer", "--report-json", report_json,
            "--", "--data_path", data_path, "--output_dir", output_dir, "--model_name", snapshot_dir, "--num_train_epochs", "1",
            "--per_device_train_batch_size", str(PER_DEVICE_BS), "--gradient_accumulation_steps", str(GRAD_ACC),
            "--learning_rate", repr(EXPECTED_ARGS["learning_rate"]), "--max_seq_length", str(MAX_LEN)]


def args_problems(args, expected=None):
    """args: Trainer's TrainingArguments as a plain dict (enums already reduced to values)."""
    probs = []
    for k, want in (EXPECTED_ARGS if expected is None else expected).items():
        got = args.get(k)
        ok = math.isclose(got, want, rel_tol=0, abs_tol=1e-12) if isinstance(want, float) and isinstance(got, (int, float)) else got == want
        if not ok:
            probs.append(f"{k}: expected {want!r}, found {got!r}")
    return probs


def lora_problems(cfg):
    probs = []
    for k, want in EXPECTED_LORA.items():
        got = sorted(cfg.get(k)) if k == "target_modules" and cfg.get(k) is not None else cfg.get(k)
        if got != want:
            probs.append(f"LoRA {k}: expected {want!r}, found {got!r}")
    return probs


# ------------------------------------------------------------------ digest comparison for adapter reload
def digest_problems(before, after):
    """before/after: {tensor name: sha256 of its raw bytes}. Exact equality required."""
    if not before or not after:
        return ["no adapter tensors were digested"]
    probs = []
    if set(before) != set(after):
        probs.append(f"tensor names differ: only-before={sorted(set(before) - set(after))[:3]} only-after={sorted(set(after) - set(before))[:3]}")
    probs += [f"tensor changed after save/reload: {k}" for k in sorted(set(before) & set(after)) if before[k] != after[k]][:5]
    return probs


# ------------------------------------------------------------------ comparability of the two models in the reload check
FACTS_MUST_MATCH = ("training", "param_dtypes", "devices", "attn_implementation", "use_cache_config", "active_adapters", "lora_dropout")


def facts_problems(a, b):
    """a = in-memory (or first reload), b = reloaded. forward_patched_by_accelerate, peft_inference_mode and use_cache_before_normalization
    may differ and are informational (Trainer.__init__ sets config.use_cache=False on the trained model; a fresh load has the Granite default True)."""
    if not a or not b:
        return ["model facts missing"]
    probs = [f"{k}: {a.get(k)!r} vs {b.get(k)!r}" for k in FACTS_MUST_MATCH if a.get(k) != b.get(k)]
    for name, f in (("first", a), ("second", b)):
        if f.get("use_cache_config") is not False:
            probs.append(f"{name} model config.use_cache is {f.get('use_cache_config')!r}, not the explicit False of the comparison")
        if f.get("training") is not False:
            probs.append(f"{name} model is not in eval mode")
        if f.get("dropout_modules_training") != 0:
            probs.append(f"{name} model has dropout modules in training mode")
    return probs


# ------------------------------------------------------------------ run verification
def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def verify_run(manifest, o, logit_atol=1e-3):
    """o: observations collected on BGU (see smoke_trainer.py / run_smoke.py). Returns a list of checks; any not-ok check fails the smoke test.
    Nothing is hidden: non-finite values are failures, never filtered."""
    exp = manifest["expected"]
    mbs = o.get("train_microbatches", [])
    steps = o.get("steps", [])
    c = []
    c.append(check("train micro-batch count", len(mbs) == len(exp["microbatch_supervised"]), f"{len(mbs)} vs {len(exp['microbatch_supervised'])}"))
    got_mb = [m.get("shifted") for m in mbs]
    c.append(check("observed supervised tokens per micro-batch equal the plan (proves sampler order)", got_mb == exp["microbatch_supervised"],
                   f"first mismatch at {next((i for i, (a, b) in enumerate(zip(got_mb, exp['microbatch_supervised'])) if a != b), None)}"))
    wins = [mbs[w * GRAD_ACC:(w + 1) * GRAD_ACC] for w in range(N_WINDOWS)]
    c.append(check("num_items_in_batch handed to the loss equals the planned window count",
                   all(m.get("nib") == exp["window_supervised"][w] for w, ws in enumerate(wins) for m in ws), ""))
    c.append(check("every training micro-batch loss is finite", bool(mbs) and all(_finite(m.get("loss")) for m in mbs), ""))
    for w in exp["zero_windows"]:
        ws = wins[w] if w < len(wins) else []
        c.append(check(f"zero-target window {w}: loss exactly 0.0 in every micro-batch", bool(ws) and all(m.get("loss") == 0.0 for m in ws), ""))
        st = steps[w] if w < len(steps) else {}
        c.append(check(f"zero-target window {w}: gradient finite and exactly 0.0", st.get("grad_finite") is True and st.get("grad_norm") == 0.0, f"{st}"))
    valid = [w for w in range(N_WINDOWS) if w not in exp["zero_windows"]]
    c.append(check("valid windows: positive finite loss", all(w < len(wins) and _finite(sum(m.get("loss", float("nan")) for m in wins[w])) and sum(m["loss"] for m in wins[w]) > 0 for w in valid), ""))
    c.append(check("valid windows: finite, positive gradient norm", all(w < len(steps) and steps[w].get("grad_finite") is True and _finite(steps[w].get("grad_norm")) and steps[w]["grad_norm"] > 0 for w in valid), ""))
    c.append(check("actual optimizer steps == planned and == trainer global_step", len(steps) == exp["optimizer_steps"] == o.get("global_step"),
                   f"callbacks={len(steps)} planned={exp['optimizer_steps']} global_step={o.get('global_step')}"))
    c.append(check("LoRA weights finite after every step", len(steps) == exp["optimizer_steps"] and all(s.get("weights_finite") is True for s in steps), ""))
    c.append(check("zero-target counters equal the plan", o.get("zero_stats") == exp["counters"], f"observed {o.get('zero_stats')} planned {exp['counters']}"))
    ev = o.get("eval_microbatches", [])
    c.append(check("eval batches: supervised counts equal the plan", [e.get("shifted") for e in ev] == exp["eval_batch_supervised"], f"{[e.get('shifted') for e in ev]}"))
    em = o.get("eval_metrics", {})
    first_valid = next((e for e in ev if e.get("shifted")), None)
    c.append(check("eval_loss finite and equals the loss of the only eval batch with targets",
                   _finite(em.get("eval_loss")) and first_valid is not None and math.isclose(em["eval_loss"], first_valid["loss"], rel_tol=1e-5, abs_tol=1e-6),
                   f"eval_loss={em.get('eval_loss')}"))
    c.append(check("eval_batches_without_targets metric reported", em.get("eval_batches_without_targets") == exp["counters"]["eval_batches_without_targets"], f"{em.get('eval_batches_without_targets')}"))
    c.append(check("model on exactly one GPU", set(o.get("param_devices", [])) == {"cuda:0"} and set(o.get("hf_device_map_values", [0])) <= {0, "cuda:0"}, f"{o.get('param_devices')}"))
    c.append(check("peak GPU memory recorded", _finite(o.get("peak_allocated_bytes")) and o["peak_allocated_bytes"] > 0, f"{o.get('peak_allocated_bytes')}"))
    pa = args_problems(o.get("training_args", {}))
    c.append(check("TrainingArguments equal the original (epochs=1 only smoke bound)", not pa, "; ".join(pa)))
    lp = lora_problems(o.get("lora_config", {}))
    c.append(check("LoRA configuration equals the original", not lp, "; ".join(lp)))
    c.append(check("checkpoint directory with adapter weights created", bool(o.get("checkpoint_files")) and any(f.endswith("adapter_model.safetensors") for f in o["checkpoint_files"]), f"{o.get('checkpoint_files')}"))
    c.append(check("final adapter files saved", {"adapter_config.json", "adapter_model.safetensors"} <= set(o.get("adapter_files", [])), f"{o.get('adapter_files')}"))
    dp = digest_problems(o.get("adapter_digests_before"), o.get("adapter_digests_after"))
    c.append(check("adapter tensors identical after PeftModel.from_pretrained", not dp, "; ".join(dp)))
    for mode, key in (("plain forward", "logit_max_abs_diff_plain"), ("explicit bf16 autocast forward", "logit_max_abs_diff_autocast")):
        d = o.get(key)
        c.append(check(f"logits on the fixed input, trained in-memory vs reloaded, {mode} (<= {logit_atol})", _finite(d) and d <= logit_atol, f"max_abs_diff={d}"))
    fp = facts_problems(o.get("model_facts_in_memory"), o.get("model_facts_reloaded"))
    c.append(check("in-memory and reloaded models are in the same inference state (eval, no active dropout, same dtypes/device/attention/adapters)", not fp, "; ".join(fp)))
    e = o.get("adapter_effect_max_abs_diff")
    c.append(check("trained adapter changes the logits relative to the base model", _finite(e) and e > 0, f"{e}"))
    c.append(check("trained LoRA B matrices are non-zero (weights were actually updated)", _finite(o.get("lora_b_abs_sum")) and o["lora_b_abs_sum"] > 0, f"{o.get('lora_b_abs_sum')}"))
    return c


def final_status(phase_results):
    """phase_results: ordered {phase: None | error string}. Returns (status, exit_code). The first failing phase decides."""
    codes = {"preflight": ("FAILED_PREFLIGHT", 2), "training": ("FAILED_TRAINING", 3), "verification": ("FAILED_VERIFICATION", 4), "reload": ("FAILED_RELOAD", 5)}
    for phase, err in phase_results.items():
        if err:
            return codes.get(phase, ("FAILED", 1))
    return ("PASSED", 0)
