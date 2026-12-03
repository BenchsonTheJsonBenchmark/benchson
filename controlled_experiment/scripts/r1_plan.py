"""Pure-stdlib logic for R1 (controlled scale-only experiment: R0's 2,700 training rows + new rows from the Scale-Only 7K release).

R1 is R0 plus data, nothing else: same pinned base model and tokenizer, same ORIGINAL train_lora.py (unmodified, it still splits the file 90/10 with
`int(0.9 * len(records))`), same LoRA / optimizer / batch / epochs / precision, same R0Trainer corrections, same evaluation protocol. What changes is the data file, and
therefore (by arithmetic, not by choice) the number of optimizer steps and the size of the validation tail. Nothing here touches R0 artifacts, the datasets or the Test set;
the builder only READS inputs and returns lists; r1_preflight.py writes the outputs into a new directory.

Split rule (all of it is checked again by `split_problems`):
  train = R0 train rows (render of original 3K rows 0..2699, byte-identical) + new rows that survive the filters
  val   = R0 validation rows (render rows 2700..2999: the last 300 original Modify rows, byte-identical) + extension rows taken from the NEW rows
  file  = train rows then val rows, so that the original script's `n_train = int(0.9 * N)` reproduces exactly this split.
Filters on the new rows (in this order): schema content shared with a Test row -> dropped; input identical to an earlier row's (same task, same schema content, same input) -> dropped.
Group rule: a validation row's (task, schema content) never occurs among training rows of the SAME task (R0 satisfied it; R0's cross-task sharing is inherited unchanged).
Forced validation rows: new Modify rows whose schema content equals one of R0's validation schemas (they would otherwise leak R0's validation set into training).
Extension: whole (task, schema) groups of new rows without any original R0-train row of the same task; create/fix first, seeded and deterministic.
Size relation: with train T and validation V, int(0.9 * (T + V)) == T  <=>  T <= 9 V <= T + 9. If the groups cannot hit it exactly, the shortfall is trimmed from the END of the new training rows.
"""
import csv
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict

import r0_plan as R
import smoke_plan as P

TASKS = ("create", "fix", "modify")
GOLD = {"create": "reference_json", "fix": "valid_json", "modify": "ground_truth"}
TASK_OFFSET = {"create": 0, "fix": 1000, "modify": 2000}          # row offsets of the original 3K render
R0_N_TRAIN, R0_N_VAL = R.N_TRAIN, R.N_EVAL
SEED = 0
# pinned inputs (sha256 recorded by the 2026-11-20 split preparation and the token analysis; the 3K render is R0's own training file)
RENDER_3K_SHA256 = R.SOURCE_SHA256
RENDER_7K_SHA256 = "2dde3ce42bfe52cda108965f802e8bcb2ba7e61afc7a8ec89656ae3c6446804d"
RELEASE_TRAIN_SHA256 = {"create": "11e3ba40804cd3e7f168299beaa3d1248495a931935ec0090bfb4abe3b59d4ee", "fix": "ba8dbf0ef6a347e04d8dc8e490c1408deb2115c163a0c7765bea70ed059d586e",
                        "modify": "2b4f978fc1e6ba9f4d0e94669b3d4fbe61c8122ad9177d9ea5caf7c55850cba8"}
TEST_SHA256 = {"create": "fd00290eec86a10495f93532770857511b87a9666253e210b612f6f87cd524dd", "fix": "26cb2ce11fb653bbd255523e1dd00356a5a596f252abcf8d02e9724e1542af1b",
               "modify": "a77be98191a72cef974647fc288082ac4d6c05152daf56cfde661ffaa2084b82"}
ROW_ORIGIN_SHA256 = "0bd864e3a6f431f0c515d0c6d09b4ff5e5ad9b552dc17929b91a2723c54cad4c"
RELEASE_ROWS = {"create": 2334, "fix": 2333, "modify": 2333}
ORIGINAL_ROWS = {"create": 1000, "fix": 1000, "modify": 1000}
NEW_ROWS = {"create": 1334, "fix": 1333, "modify": 1333}
TEST_ROWS_PER_TASK = 150
EPOCHS = R.EPOCHS
DIFFERENCES_FROM_R0 = (
    "DATA ONLY: train = R0's 2,700 rows (byte-identical) + the surviving new rows; validation = R0's 300 rows (byte-identical) + extension rows from the new rows. "
    "Everything else (model revision, tokenizer, LoRA, optimizer kernel, LR, schedule shape, batch 2 x 8, 3 epochs, max length 2048, masking, precision, seed 42, "
    "per-epoch evaluation and best-checkpoint selection, zero-target correction, original script bytes) is R0's.",
    "VALIDATION SIZE: the original script takes the last 10% of the file, so the validation set grows from 300 to about 700 rows. It contains R0's 300 rows (all Modify, tiers "
    "schemas / Kubernetes / Snowplow only) plus new-row extension rows, so R1's eval_loss is NOT numerically comparable with R0's eval_loss.",
    "OPTIMIZER STEPS: the epoch count is unchanged, so the number of optimizer steps and the supervised tokens seen scale with the data (see the manifest). Dataset size and training compute "
    "are confounded in this run by construction; the compute-matched control (R0 data, same steps) separates them.",
    "NEW-ROW FILTERS: rows sharing schema content with a Test row, rows repeating an earlier row's (task, schema, input), and new Modify rows sharing a schema with R0's validation rows are not "
    "used for training. The first two are dropped; the third kind (and the extension rows) form part of the validation set.",
)


# ------------------------------------------------------------------ small helpers
def schema_hash(schema_text):
    """Canonical schema-content hash: identical to data_generation.published.schema_hash applied to the PARSED schema (sorted keys, compact, ensure_ascii False, sha256)."""
    obj = json.loads(schema_text) if isinstance(schema_text, str) else schema_text
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def input_key(task, row):
    inp = {"create": row.get("description"), "fix": row.get("erroneous_json"), "modify": (row.get("data"), row.get("instructions"))}[task]
    return (task, schema_hash(row["schema"]), json.dumps(inp, sort_keys=True))


def tier(row):
    return row.get("subset") or "schemas"            # JSONSchemaStore rows carry subset None


def target_ext(n_kept_new):
    """Smallest number of new rows that must move to validation so that int(0.9 * N) == T (derivation in the module docstring)."""
    return -(-n_kept_new // 10)


def split_arithmetic_ok(t, v):
    return int(0.9 * (t + v)) == t


# ------------------------------------------------------------------ the builder
def build_split(rows7, render3, test_hashes, seed=SEED):
    """rows7: one dict per row of the 7K render, in render order: {task, line, origin ('original'|'new'), row (decoded release row), render (bytes)}.
    render3: the 3,000 rendered lines of R0's data file. test_hashes: schema contents of the 450 Test rows. Returns a dict; raises P.SmokeError on any structural mismatch."""
    err = []
    if len(rows7) != sum(RELEASE_ROWS.values()) or len(render3) != R.SOURCE_ROWS:
        raise P.SmokeError(f"expected {sum(RELEASE_ROWS.values())} release rows and {R.SOURCE_ROWS} R0 rows, found {len(rows7)} / {len(render3)}")
    seen_orig = Counter()
    for i, r in enumerate(rows7):
        if r["origin"] == "original":
            j = seen_orig[r["task"]]
            seen_orig[r["task"]] += 1
            if j >= ORIGINAL_ROWS[r["task"]] or r["render"] != render3[TASK_OFFSET[r["task"]] + j]:
                err.append(f"original row {r['task']}#{j} differs from R0's render")
        if json.loads(r["render"])["task_type"] != r["task"]:
            err.append(f"render row {i} is not a {r['task']} row")
    if err:
        raise P.SmokeError("; ".join(err[:5]))
    orig_idx = {t: [i for i, r in enumerate(rows7) if r["task"] == t and r["origin"] == "original"] for t in TASKS}
    new_idx = [i for i, r in enumerate(rows7) if r["origin"] == "new"]
    h = [schema_hash(r["row"]["schema"]) for r in rows7]
    # R0 train / validation, expressed in rows7 indices (render rows 0..2699 / 2700..2999)
    r0_train = [orig_idx[t][j] for t in TASKS for j in range(ORIGINAL_ROWS[t]) if TASK_OFFSET[t] + j < R0_N_TRAIN]
    r0_val = [orig_idx[t][j] for t in TASKS for j in range(ORIGINAL_ROWS[t]) if TASK_OFFSET[t] + j >= R0_N_TRAIN]
    if len(r0_train) != R0_N_TRAIN or len(r0_val) != R0_N_VAL or {rows7[i]["task"] for i in r0_val} != {"modify"}:
        raise P.SmokeError("R0 validation rows are not the last 300 original Modify rows")
    r0_train_task_h = {t: {h[i] for i in r0_train if rows7[i]["task"] == t} for t in TASKS}
    val_task_h = {(rows7[i]["task"], h[i]) for i in r0_val}
    # filters on the new rows
    seen = {input_key(rows7[i]["task"], rows7[i]["row"]) for i in r0_train + r0_val}
    excluded, kept = [], []
    for i in new_idx:
        t = rows7[i]["task"]
        k = input_key(t, rows7[i]["row"])
        if h[i] in test_hashes:
            excluded.append((i, "test_schema_content"))
        elif k in seen:
            excluded.append((i, "duplicate_input"))
        else:
            seen.add(k)
            kept.append(i)
    forced = [i for i in kept if (rows7[i]["task"], h[i]) in val_task_h]
    forced_set = set(forced)
    n_ext = target_ext(len(kept))
    if len(forced) > n_ext:
        raise P.SmokeError(f"{len(forced)} forced validation rows exceed the {n_ext} the 90/10 rule allows")
    need = n_ext - len(forced)
    pool = defaultdict(list)
    for i in kept:
        t = rows7[i]["task"]
        if i not in forced_set and h[i] not in r0_train_task_h[t]:
            pool[(t, h[i])].append(i)
    rng = random.Random(seed)
    chosen = []

    def take(tasks, quota):
        got = 0
        keys = sorted(k for k in pool if k[0] in tasks and not any(i in chosen_set for i in pool[k]))
        rng.shuffle(keys)
        for k in keys:
            if got + len(pool[k]) <= quota:
                chosen.extend(pool[k])
                chosen_set.update(pool[k])
                got += len(pool[k])
        return got
    chosen_set = set()
    got = take(("create",), -(-need // 2)) + take(("fix",), need // 2)
    for tasks in (("create", "fix"), ("modify",)):
        if got < need:
            got += take(tasks, need - got)
    ext = sorted(forced + chosen)
    ext_set = set(ext)
    new_train = [i for i in kept if i not in ext_set]
    v = R0_N_VAL + len(ext)
    t_rows = R0_N_TRAIN + len(new_train)
    trim = max(0, t_rows - 9 * v)
    trimmed = new_train[len(new_train) - trim:] if trim else []
    if trim:
        new_train = new_train[:len(new_train) - trim]
    t_rows -= trim
    if not split_arithmetic_ok(t_rows, v):
        raise P.SmokeError(f"cannot satisfy int(0.9 * N) == T with T={t_rows}, V={v}")
    train_idx = r0_train + new_train
    val_idx = r0_val + ext
    lines = [rows7[i]["render"] for i in train_idx + val_idx]
    return {"train_idx": train_idx, "val_idx": val_idx, "lines": lines, "n_train": len(train_idx), "n_val": len(val_idx),
            "excluded": [(i, why) for i, why in excluded] + [(i, "trimmed_for_90_10") for i in trimmed],
            "forced_val": forced, "extension_val": sorted(chosen), "r0_train": r0_train, "r0_val": r0_val, "new_train": new_train, "schema_hash": h,
            "unused_new": [], "seed": seed, "trimmed": trimmed}


def split_problems(res, rows7, test_hashes, known_test_leak=(R.LEAK_ROWS_IN_TRAIN, R.LEAK_ROWS_IN_EVAL)):
    """Independent re-check of a built split (used by the tests and by `prepare`). Empty list = every invariant holds."""
    probs = []
    h, tr, va = res["schema_hash"], res["train_idx"], res["val_idx"]
    if len(res["lines"]) != len(tr) + len(va) or res["lines"] != [rows7[i]["render"] for i in tr + va]:
        probs.append("file lines are not train rows followed by validation rows")
    if not split_arithmetic_ok(len(tr), len(va)):
        probs.append(f"the original script's int(0.9 * N) would give {int(0.9 * len(res['lines']))} train rows, not {len(tr)}")
    if set(tr) & set(va) or len(set(tr)) != len(tr) or len(set(va)) != len(va):
        probs.append("a row is used twice or in both splits")
    if tr[:R0_N_TRAIN] != res["r0_train"] or [rows7[i]["render"] for i in tr[:R0_N_TRAIN]] != [rows7[i]["render"] for i in res["r0_train"]]:
        probs.append("R0's training rows are not the first training rows, unchanged")
    if va[:R0_N_VAL] != res["r0_val"]:
        probs.append("R0's validation rows are not the first validation rows, unchanged")
    for t in TASKS:
        a = {h[i] for i in tr if rows7[i]["task"] == t}
        b = {h[i] for i in va if rows7[i]["task"] == t}
        if a & b:
            probs.append(f"{t}: {len(a & b)} schema contents occur in both training and validation rows of the same task")
    new_rows = [i for i in tr + va if rows7[i]["origin"] == "new"]
    if any(h[i] in test_hashes for i in new_rows):
        probs.append("a new row shares schema content with a Test row")
    leak_tr = sum(1 for i in tr if h[i] in test_hashes)
    leak_va = sum(1 for i in va if h[i] in test_hashes)
    if (leak_tr, leak_va) != tuple(known_test_leak):
        probs.append(f"rows sharing schema content with Test: train {leak_tr}, validation {leak_va}; R0's known original rows are {tuple(known_test_leak)}")
    keys = Counter(input_key(rows7[i]["task"], rows7[i]["row"]) for i in tr + va)
    dup_new = [k for k, c in keys.items() if c > 1]
    orig_dup = Counter(input_key(rows7[i]["task"], rows7[i]["row"]) for i in tr + va if rows7[i]["origin"] == "original")
    if len(dup_new) != sum(1 for c in orig_dup.values() if c > 1):
        probs.append("a new row repeats the (task, schema, input) of another used row")
    if any(rows7[i]["origin"] != "new" for i in res["forced_val"] + res["extension_val"] + res["new_train"]):
        probs.append("a non-new row among the new-row lists")
    return probs


def split_summary(res, rows7):
    def by(idx, f):
        return dict(sorted(Counter(f(rows7[i]) for i in idx).items(), key=lambda kv: str(kv[0])))
    new_val = res["forced_val"] + res["extension_val"]
    steps = steps_for(res["n_train"])
    return {"n_total": len(res["lines"]), "n_train": res["n_train"], "n_val": res["n_val"],
            "train_by_task": by(res["train_idx"], lambda r: r["task"]), "val_by_task": by(res["val_idx"], lambda r: r["task"]),
            "train_by_task_origin": by(res["train_idx"], lambda r: f"{r['task']}/{r['origin']}"), "val_by_task_origin": by(res["val_idx"], lambda r: f"{r['task']}/{r['origin']}"),
            "train_by_tier": by(res["train_idx"], lambda r: tier(r["row"])), "val_by_tier": by(res["val_idx"], lambda r: tier(r["row"])),
            "r0_train_rows": len(res["r0_train"]), "r0_val_rows": len(res["r0_val"]), "new_in_train": len(res["new_train"]),
            "new_in_val": len(new_val), "forced_val_rows": len(res["forced_val"]), "extension_val_rows": len(res["extension_val"]),
            "excluded_by_reason": dict(Counter(w for _, w in res["excluded"])), "trimmed_rows": len(res["trimmed"]),
            "new_rows_total": sum(NEW_ROWS.values()), "seed": res["seed"], **steps}


def steps_for(n_train, epochs=EPOCHS):
    mb = -(-n_train // P.PER_DEVICE_BS)
    spe = -(-mb // P.GRAD_ACC)
    return {"microbatches_per_epoch": mb, "steps_per_epoch": spe, "total_steps": spe * epochs, "last_window_microbatches": mb - (spe - 1) * P.GRAD_ACC}


# ------------------------------------------------------------------ reading the pinned inputs
def source_paths(root):
    """Layout under `root` (all inputs are read-only):
    prepare_original_3k.jsonl      R0's data file (original converter render of the original 3K)
    prepare_release_7k.jsonl       the same converter run on the Scale-Only 7K release
    release_7k/<task>/train.jsonl  and  release_7k/<task>/test.jsonl, release_7k/row_origin.tsv"""
    j = os.path.join
    return {"render3": j(root, "prepare_original_3k.jsonl"), "render7": j(root, "prepare_release_7k.jsonl"), "origin": j(root, "release_7k", "row_origin.tsv"),
            "train": {t: j(root, "release_7k", t, "train.jsonl") for t in TASKS}, "test": {t: j(root, "release_7k", t, "test.jsonl") for t in TASKS}}


def source_hash_problems(paths):
    want = [(paths["render3"], RENDER_3K_SHA256), (paths["render7"], RENDER_7K_SHA256), (paths["origin"], ROW_ORIGIN_SHA256)]
    want += [(paths["train"][t], RELEASE_TRAIN_SHA256[t]) for t in TASKS] + [(paths["test"][t], TEST_SHA256[t]) for t in TASKS]
    probs = []
    for p, sha in want:
        if not os.path.isfile(p):
            probs.append(f"missing {p}")
        elif P.sha256_file(p) != sha:
            probs.append(f"sha256 of {os.path.basename(p)} differs from the pinned value")
    return probs


def _raw_lines(path):
    with open(path, "rb") as f:
        lines = f.read().split(b"\n")
    return lines[:-1] if lines and lines[-1] == b"" else lines


def load_sources(paths):
    """Returns (rows7, render3, test_hashes). Raises P.SmokeError if a pinned hash, a count, the row origin table or the render alignment is wrong."""
    probs = source_hash_problems(paths)
    if probs:
        raise P.SmokeError("; ".join(probs))
    render7, render3 = _raw_lines(paths["render7"]), _raw_lines(paths["render3"])
    origin = {}
    with open(paths["origin"], newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] == "train":
                origin[(r["task"], int(r["line"]))] = r["origin"]
    rows7, k = [], 0
    for t in TASKS:
        raw = _raw_lines(paths["train"][t])
        if len(raw) != RELEASE_ROWS[t]:
            raise P.SmokeError(f"{t}: expected {RELEASE_ROWS[t]} release rows, found {len(raw)}")
        for line, l in enumerate(raw, 1):
            if (t, line) not in origin:
                raise P.SmokeError(f"row_origin.tsv has no entry for {t} line {line}")
            rows7.append({"task": t, "line": line, "origin": origin[(t, line)], "row": json.loads(l), "render": render7[k]})
            k += 1
    if k != len(render7):
        raise P.SmokeError(f"the 7K render has {len(render7)} rows, the release has {k}")
    if Counter((r["task"], r["origin"]) for r in rows7) != Counter({**{(t, "original"): ORIGINAL_ROWS[t] for t in TASKS}, **{(t, "new"): NEW_ROWS[t] for t in TASKS}}):
        raise P.SmokeError("origin counts differ from 1000 original + 1334/1333/1333 new")
    test_hashes = set()
    for t in TASKS:
        raw = _raw_lines(paths["test"][t])
        if len(raw) != TEST_ROWS_PER_TASK:
            raise P.SmokeError(f"{t} test split has {len(raw)} rows")
        test_hashes |= {schema_hash(json.loads(l)["schema"]) for l in raw}
    return rows7, render3, test_hashes


# ------------------------------------------------------------------ manifest / input checks
def manifest_problems(m, data_sha256=None):
    probs = []
    if m.get("data_sha256") != data_sha256 and data_sha256 is not None:
        probs.append("data file sha256 differs from the manifest")
    s = steps_for(m.get("n_train", 0), m.get("epochs", 0) or EPOCHS)
    for k in ("steps_per_epoch", "total_steps", "microbatches_per_epoch"):
        if m.get(k) != s[k]:
            probs.append(f"manifest {k} {m.get(k)} != {s[k]}")
    if not split_arithmetic_ok(m.get("n_train", 0), m.get("n_val", 0)):
        probs.append("manifest split does not satisfy the original script's 90/10 rule")
    if m.get("epochs") != EPOCHS or m.get("model") != P.MODEL or m.get("revision") != P.REVISION:
        probs.append("manifest epochs / model / revision differ from the R0 protocol")
    for k in ("test_rows_used", "ab_split_used"):
        if m.get(k) is not False:
            probs.append(f"manifest must state {k} = false")
    if m.get("r0_train_rows_included") != R0_N_TRAIN or m.get("r0_val_rows_included") != R0_N_VAL:
        probs.append("manifest does not state that R0's 2700 training and 300 validation rows are included unchanged")
    return probs


def data_file_problems(lines, m):
    """lines: raw lines of the R1 data file (bytes). Checks the file against the manifest without any tokenizer."""
    probs = []
    if len(lines) != m["n_train"] + m["n_val"]:
        return [f"expected {m['n_train'] + m['n_val']} rows, found {len(lines)}"]
    if int(len(lines) * 0.9) != m["n_train"]:
        probs.append("the original script's 90/10 split would not give the manifest's training size")
    for i, l in enumerate(lines):
        try:
            r = json.loads(l)
        except ValueError:
            return [f"row {i} is not JSON"]
        if sorted(r) != ["messages", "task_type"]:
            probs.append(f"row {i} keys {sorted(r)}")
            break
    sha = hashlib.sha256(b"".join(l + b"\n" for l in lines[:R0_N_TRAIN])).hexdigest() if len(lines) >= R0_N_TRAIN else None
    if sha != m.get("r0_train_rows_sha256"):
        probs.append("the first 2700 rows are not R0's training rows (sha256 of the line block differs)")
    vs = m["n_train"]
    vsha = hashlib.sha256(b"".join(l + b"\n" for l in lines[vs:vs + R0_N_VAL])).hexdigest()
    if vsha != m.get("r0_val_rows_sha256"):
        probs.append("the first validation rows are not R0's validation rows (sha256 of the line block differs)")
    return probs


# ------------------------------------------------------------------ post-run verification (R0's checks, parameterised by the manifest)
def verify_r1_run(prediction, o, m):
    c2 = R.check2
    n_train, n_val, epochs = m["n_train"], m["n_val"], m["epochs"]
    mb_epoch, total = m["microbatches_per_epoch"], m["total_steps"]
    mbs, steps, ev = o.get("train_microbatches", []), o.get("steps", []), o.get("eval_microbatches", [])
    c = [c2(f"optimizer steps == {total} == global_step", len(steps) == total == o.get("global_step") == prediction["optimizer_steps"], f"{len(steps)} / {o.get('global_step')}"),
         c2(f"train micro-batches == {epochs} x {mb_epoch}", len(mbs) == epochs * mb_epoch, f"{len(mbs)}")]
    rows_per_epoch = [sum(x["rows"] for x in mbs[e * mb_epoch:(e + 1) * mb_epoch]) for e in range(epochs)]
    c.append(c2(f"every epoch sees exactly the {n_train} training rows (nothing skipped or filtered)", rows_per_epoch == [n_train] * epochs, f"{rows_per_epoch}"))
    sup = [sum(x["shifted"] for x in mbs[e * mb_epoch:(e + 1) * mb_epoch]) for e in range(epochs)]
    c.append(c2("supervised tokens per epoch equal the independently tokenized total (data, masking, truncation identity)", sup == [prediction["train_supervised_per_epoch"]] * epochs, f"{sup} vs {prediction['train_supervised_per_epoch']}"))
    c.append(c2("all training losses finite", bool(mbs) and all(R._finite(x.get("loss")) for x in mbs), ""))
    c.append(c2("all gradients finite", len(steps) == total and all(s.get("grad_finite") is True and R._finite(s.get("grad_norm")) for s in steps), ""))
    c.append(c2("LoRA weights finite after every step", len(steps) == total and all(s.get("weights_finite") is True for s in steps), ""))
    c.append(c2(f"trainer datasets: {n_train} train / {n_val} eval (the original script's 90/10 split of the R1 file)", o.get("dataset_sizes") == {"train": n_train, "eval": n_val}, f"{o.get('dataset_sizes')}"))
    c.append(c2("trainable / total parameters equal the June log", (o.get("trainable_params"), o.get("all_params")) == (R.TRAINABLE_PARAMS, R.ALL_PARAMS), f"{o.get('trainable_params')} / {o.get('all_params')}"))
    pa = P.args_problems(o.get("training_args", {}), R.R0_EXPECTED_ARGS)
    c.append(c2("TrainingArguments equal the original (epochs 3, nothing else changed)", not pa, "; ".join(pa)))
    rt = o.get("training_args", {})
    rp = [f"{k}: expected {v}, found {rt.get(k)}" for k, v in R.RUNTIME_DEFAULTS.items() if rt.get(k) != v]
    if rt.get("optim") not in R.OPTIM_ACCEPTED:
        rp.append(f"optim {rt.get('optim')!r} not in {R.OPTIM_ACCEPTED}")
    c.append(c2("optimizer family AdamW, no weight decay, clip 1.0, betas (0.9, 0.999)", not rp, "; ".join(rp)))
    of = o.get("optimizer_facts") or {}
    op = []
    if of.get("class") != R.OPTIMIZER_CLASS:
        op.append(f"class {of.get('class')!r}")
    if of.get("fused") not in (False, None):
        op.append(f"fused={of.get('fused')!r}")
    if of.get("param_group_weight_decays") != [0.0] or of.get("numel_by_effective_weight_decay") != {"0.0": of.get("trainable_numel_in_optimizer")}:
        op.append(f"effective weight decay: groups {of.get('param_group_weight_decays')!r}")
    if not of.get("trainable_numel_in_optimizer"):
        op.append("no trainable parameters in the optimizer")
    if of.get("betas") != [0.9, 0.999] or of.get("eps") != 1e-8 or of.get("amsgrad") not in (False, None) or of.get("lr") != P.EXPECTED_ARGS["learning_rate"]:
        op.append(f"betas/eps/amsgrad/lr {of.get('betas')!r}/{of.get('eps')!r}/{of.get('amsgrad')!r}/{of.get('lr')!r}")
    c.append(c2("effective optimizer object is the original non-fused torch AdamW (read from the instantiated optimizer)", not op, "; ".join(op) or "missing optimizer_facts"))
    lp = P.lora_problems(o.get("lora_config", {}))
    c.append(c2("LoRA configuration equals the original", not lp, "; ".join(lp)))
    c.append(c2("single GPU, no offload", set(o.get("param_devices", [])) == {"cuda:0"} and set(o.get("hf_device_map_values", [0])) <= {0, "cuda:0"}, f"{o.get('param_devices')}"))
    em = o.get("eval_metrics_history", [])
    c.append(c2(f"{epochs} evaluations, all eval_loss finite", len(em) == epochs and all(R._finite(x.get("eval_loss")) for x in em), f"{[x.get('eval_loss') for x in em]}"))
    nb = len(prediction["eval_batch_supervised"])
    esup = [sum(e["shifted"] for e in ev[i * nb:(i + 1) * nb]) for i in range(epochs)]
    c.append(c2("supervised tokens in each evaluation equal the independently tokenized total", esup == [prediction["eval_supervised"]] * epochs, f"{esup} vs {prediction['eval_supervised']}"))
    c.append(c2("best checkpoint recorded and final adapter files saved", bool(o.get("best_model_checkpoint")) and {"adapter_config.json", "adapter_model.safetensors"} <= set(o.get("adapter_files", [])), f"{o.get('best_model_checkpoint')}"))
    c.append(c2("peak GPU memory recorded", R._finite(o.get("peak_allocated_bytes")) and o["peak_allocated_bytes"] > 0, ""))
    snaps = o.get("epoch_adapter_snapshots")
    c.append(c2(f"per-epoch adapter snapshots kept ({epochs}) for the data-vs-compute analysis", isinstance(snaps, list) and len(snaps) == epochs, f"{snaps}", essential=False))
    got = [x["shifted"] for x in mbs]
    want = [v for p in prediction["per_epoch"] for v in p["microbatch_supervised"]]
    c.append(c2("observed micro-batch order equals the predicted sampler order (3 epochs)", got == want, "see observations", essential=False))
    c.append(c2("zero-target counters equal the prediction", o.get("zero_stats") == prediction["counters"], f"observed {o.get('zero_stats')} predicted {prediction['counters']}", essential=False))
    return c


def class_problems_7k(table, results):
    """table: per-row dicts {class, retained, origin} for all 7000 rows in render order. results: token_stats.json["results"]. Class counts must equal the committed analysis for the
    original 3K (R0's own anchor), the new 4K and the combined 7K."""
    probs = R.class_problems([r for r in table if r["origin"] == "original"], results["original_3k"]["all"])
    for name, rows in (("new_4k", [r for r in table if r["origin"] == "new"]), ("combined_7k", table)):
        stats = results[name]["all"]
        got = dict(Counter(r["class"] for r in rows))
        if got != stats["classes"]:
            probs.append(f"{name}: classes {got} != committed {stats['classes']}")
        want = stats.get("supervised_tokens_retained")
        if want is not None and sum(r["retained"] for r in rows) != want:
            probs.append(f"{name}: supervised tokens retained {sum(r['retained'] for r in rows)} != {want}")
    return probs


def r1_wrapper_argv(snapshot_dir, data_path, output_dir, report_json):
    """Identical to R0's: ONLY data path, output dir and model path reach the original train_lora.py; trainer class R1Trainer (= R0Trainer + epoch snapshots)."""
    return ["--protocol", "corrected", "--trainer-class", "r1_trainer:R1Trainer", "--report-json", report_json, "--", "--data_path", data_path, "--output_dir", output_dir, "--model_name", snapshot_dir]


def r1_final_status(phases, checks):
    return R.r0_final_status(phases, checks)
