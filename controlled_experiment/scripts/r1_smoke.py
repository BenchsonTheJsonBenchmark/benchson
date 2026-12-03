#!/usr/bin/env python3
"""R1: bounded GPU smoke inputs, run-location isolation, the smoke-before-full gate, the ZeroSafeTrainer identity checks and the recorded script update.

Import-time stdlib only (torch / transformers are imported only inside `prepare-smoke`, on a BGU CPU node). This module never trains, downloads or deletes anything, and every file it writes is
created exclusively (a new directory or a new file). It does NOT change r1_plan.py (the data-defining code and its recorded hash) nor any R1 dataset, manifest or split.

WHY A SMOKE THAT IS BOUNDED BY ITS DATA, NOT BY OVERRIDES
  The original train_lora.py takes only --data_path / --output_dir / --model_name, and the R1 wrapper passes nothing else. The smoke therefore trains the SAME protocol (3 epochs, batch 2 x GA 8,
  LR 2e-4 cosine, max length 2048, bf16, LoRA, R0Trainer kernel, ZeroSafeTrainer correction, per-epoch evaluation, best-checkpoint selection) on a SMALL FILE: 144 training rows + 16 validation rows
  taken from the real R1 data file at evenly spaced positions (all 3 tasks, original and new rows, R0 and extension validation rows). 144 rows = 72 micro-batches per epoch = 9 optimizer steps per epoch =
  27 optimizer steps in total (full R1: 1173). The bound is the file size: there is NO max_steps, no epoch or learning-rate override anywhere (the smoke manifest states `overrides: {}` and the
  checks fail otherwise), so the full 1,173-step experiment cannot start from the smoke inputs, and the smoke inputs are refused by the full runner (and the other way round).

COMMANDS (BGU, CPU node, training environment)
  python r1_smoke.py prepare-smoke --inputs-dir r1_inputs_v1 --out-dir r1_smoke_inputs_v1
  python r1_smoke.py record-script-update --inputs-dir r1_inputs_v1        # only needed once, after r1_preflight.py / run_r1.py were updated since `prepare`
  python r1_smoke.py gate --inputs-dir r1_inputs_v1 --smoke-run-dir <r1_smoke_runs/r1smoke-...>
"""
import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r0_plan as R  # noqa: E402
import r1_plan as Q  # noqa: E402
import smoke_plan as P  # noqa: E402

FULL_N_TRAIN, FULL_N_VAL, FULL_TOTAL_STEPS = 6250, 695, 1173
SMOKE_N_TRAIN = 144
SMOKE_MAX_STEPS = 40
FULL_OUT_DIRNAME, SMOKE_OUT_DIRNAME = "r1_runs", "r1_smoke_runs"
FULL_RUN_PREFIX, SMOKE_RUN_PREFIX = "r1-", "r1smoke-"
GATE_OK_STATUS = ("COMPLETED", "COMPLETED_WITH_WARNINGS")       # the latter means: every essential check passed, only non-essential ones warned
SCRIPT_UPDATE_ALLOWED = ("r1_preflight.py", "run_r1.py")        # the only scripts allowed to differ from the hashes recorded by `prepare` (they hold no data-defining logic)
SCRIPTS_HASHED = ("r1_plan.py", "r1_preflight.py", "run_r1.py", "r1_trainer.py", "r1_smoke.py", "r0_plan.py", "r0_preflight.py", "run_r0.py", "r0_trainer.py", "smoke_plan.py", "smoke_trainer.py",
                  "zero_safe_core.py", "zero_safe_trainer.py", "run_train_lora.py", "analyze_tokens.py")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha_lines(lines):
    return hashlib.sha256(b"".join(l + b"\n" for l in lines)).hexdigest()


# ------------------------------------------------------------------ smoke selection (pure)
def smoke_val_rows(n_train):
    return -(-n_train // 9)


def select_smoke_rows(n_train_full, n_val_full, t=SMOKE_N_TRAIN):
    """Evenly spaced rows of the real R1 file. Returns (train file rows, validation file rows); validation file rows are offset by n_train_full."""
    v = smoke_val_rows(t)
    if not Q.split_arithmetic_ok(t, v):
        raise P.SmokeError(f"{t} training + {v} validation rows would not be split {t}/{v} by the original script's 90/10 rule")
    if n_train_full < t or n_val_full < v:
        raise P.SmokeError("the R1 file is smaller than the smoke selection")
    return [(i * n_train_full) // t for i in range(t)], [n_train_full + (j * n_val_full) // v for j in range(v)]


# ------------------------------------------------------------------ manifest / data checks (pure)
def full_manifest_problems(m):
    """The FULL R1 runner accepts only the full R1 manifest, never a smoke manifest."""
    probs = []
    if m.get("smoke") or m.get("mode") == "smoke":
        probs.append("this is a SMOKE manifest; the full runner only accepts the full R1 manifest")
    if (m.get("n_train"), m.get("n_val"), m.get("total_steps")) != (FULL_N_TRAIN, FULL_N_VAL, FULL_TOTAL_STEPS):
        probs.append(f"full R1 must have {FULL_N_TRAIN} train / {FULL_N_VAL} validation rows and {FULL_TOTAL_STEPS} steps, found {m.get('n_train')} / {m.get('n_val')} / {m.get('total_steps')}")
    return probs


def smoke_manifest_problems(m, data_sha256=None):
    probs = []
    if m.get("smoke") is not True or m.get("mode") != "smoke":
        probs.append("manifest is not a smoke manifest (smoke: true, mode: smoke)")
    if data_sha256 is not None and m.get("data_sha256") != data_sha256:
        probs.append("smoke data file sha256 differs from the manifest")
    n = m.get("n_train", 0)
    if n != SMOKE_N_TRAIN or m.get("n_val") != smoke_val_rows(SMOKE_N_TRAIN) or not Q.split_arithmetic_ok(n, m.get("n_val", 0)):
        probs.append(f"smoke must have {SMOKE_N_TRAIN} train / {smoke_val_rows(SMOKE_N_TRAIN)} validation rows, found {m.get('n_train')} / {m.get('n_val')}")
    s = Q.steps_for(n or 1, m.get("epochs") or Q.EPOCHS)
    for k in ("steps_per_epoch", "total_steps", "microbatches_per_epoch"):
        if m.get(k) != s[k]:
            probs.append(f"manifest {k} {m.get(k)} != {s[k]}")
    if not (isinstance(m.get("total_steps"), int) and 0 < m["total_steps"] <= SMOKE_MAX_STEPS):
        probs.append(f"smoke total_steps must be 1..{SMOKE_MAX_STEPS}, found {m.get('total_steps')}")
    if m.get("epochs") != Q.EPOCHS or m.get("model") != P.MODEL or m.get("revision") != P.REVISION:
        probs.append("smoke epochs / model / revision differ from the R0/R1 protocol (no smoke-only overrides are allowed)")
    if m.get("overrides") != {}:
        probs.append(f"smoke manifest must state overrides = {{}} (no hyperparameter is changed), found {m.get('overrides')!r}")
    for k in ("test_rows_used", "ab_split_used"):
        if m.get(k) is not False:
            probs.append(f"manifest must state {k} = false")
    par = m.get("parent") or {}
    if not (HEX64.match(str(par.get("manifest_sha256"))) and HEX64.match(str(par.get("data_sha256")))):
        probs.append("smoke manifest does not record the parent manifest and data sha256")
    sel = par.get("selection") or {}
    if len(sel.get("train_file_rows", [])) != SMOKE_N_TRAIN or len(sel.get("val_file_rows", [])) != smoke_val_rows(SMOKE_N_TRAIN):
        probs.append("smoke manifest does not record the selected parent rows")
    return probs


def smoke_data_problems(lines, m, parent_lines=None):
    """lines: raw lines (bytes) of the smoke data file. With parent_lines also proves every row is byte-identical to the recorded parent row."""
    n_t, n_v = m["n_train"], m["n_val"]
    if len(lines) != n_t + n_v:
        return [f"expected {n_t + n_v} rows, found {len(lines)}"]
    probs = []
    if int(len(lines) * 0.9) != n_t:
        probs.append("the original script's 90/10 split would not give the manifest's training size")
    for i, l in enumerate(lines):
        try:
            r = json.loads(l)
        except ValueError:
            return [f"row {i} is not JSON"]
        if sorted(r) != ["messages", "task_type"]:
            probs.append(f"row {i} keys {sorted(r)}")
            break
    sel = (m.get("parent") or {}).get("selection") or {}
    rows = list(sel.get("train_file_rows", [])) + list(sel.get("val_file_rows", []))
    if parent_lines is not None:
        if len(rows) != len(lines) or any(r >= len(parent_lines) or parent_lines[r] != l for r, l in zip(rows, lines)):
            probs.append("smoke rows are not byte-identical to the recorded rows of the parent R1 data file")
        if sha_lines(parent_lines) != (m.get("parent") or {}).get("data_sha256"):
            probs.append("parent data file sha256 differs from the one recorded in the smoke manifest")
    return probs


# ------------------------------------------------------------------ run location isolation (pure)
def run_location_problems(mode, out_base, run_id):
    """full -> <...>/r1_runs/r1-<job>-r<n>; smoke -> <...>/r1_smoke_runs/r1smoke-<job>-r<n>. Neither may be written into the other's location."""
    base = os.path.basename(os.path.abspath(out_base).rstrip("/"))
    if mode == "full":
        want_dir, want_pre, other = FULL_OUT_DIRNAME, FULL_RUN_PREFIX, SMOKE_RUN_PREFIX
    elif mode == "smoke":
        want_dir, want_pre, other = SMOKE_OUT_DIRNAME, SMOKE_RUN_PREFIX, FULL_RUN_PREFIX
    else:
        return [f"unknown mode {mode!r}"]
    probs = []
    if base != want_dir:
        probs.append(f"{mode} runs must be written under a directory named {want_dir}, not {base!r}")
    if not str(run_id).startswith(want_pre) or (mode == "full" and str(run_id).startswith(other.rstrip("-"))):
        probs.append(f"{mode} run ids must start with {want_pre!r}, got {run_id!r}")
    return probs


# ------------------------------------------------------------------ smoke-before-full gate (pure)
def gate_problems(status, meta, full_manifest_sha256, current_script_sha256):
    probs = []
    if (status or {}).get("mode") != "smoke":
        probs.append("the given run is not a smoke run (status.json mode != smoke)")
    if (status or {}).get("status") not in GATE_OK_STATUS or (status or {}).get("exit_code") != 0:
        probs.append(f"smoke run did not complete: status {(status or {}).get('status')!r}, exit code {(status or {}).get('exit_code')!r}")
    if (status or {}).get("parent_manifest_sha256") != full_manifest_sha256:
        probs.append("the smoke run was made from a different full-R1 manifest than the one about to be trained")
    ss = (meta or {}).get("script_sha256") or {}
    need = {"run_r1.py", "r1_preflight.py", "r1_smoke.py", "r1_plan.py", "r1_trainer.py"}
    if not need <= set(ss):
        probs.append(f"smoke run_metadata does not record the hashes of {sorted(need - set(ss))}")
    drift = sorted(n for n, h in ss.items() if n in current_script_sha256 and current_script_sha256[n] != h)
    if drift:
        probs.append(f"scripts changed since the smoke run (the smoke did not test this code): {drift}")
    return probs


# ------------------------------------------------------------------ ZeroSafeTrainer identity (pure)
def trainer_identity_checks(facts, wrapper_report):
    """facts: what run_r1 read from the Trainer object after training; wrapper_report: wrapper_report.json written by run_train_lora.py."""
    c2 = R.check2
    facts, wr = facts or {}, wrapper_report or {}
    mro = facts.get("mro", [])
    return [
        c2("wrapper protocol is `corrected` (transformers.Trainer replaced by ZeroSafeTrainer)", wr.get("protocol") == "corrected", f"{wr.get('protocol')!r}"),
        c2("wrapper trainer class is r1_trainer:R1Trainer", wr.get("trainer_class") == "r1_trainer:R1Trainer", f"{wr.get('trainer_class')!r}"),
        c2("the Trainer the original script built is r1_trainer.R1Trainer and derives from zero_safe_trainer.ZeroSafeTrainer (and R0Trainer)",
           facts.get("class") == "r1_trainer:R1Trainer" and "zero_safe_trainer.ZeroSafeTrainer" in mro and "r0_trainer.R0Trainer" in mro, f"{facts.get('class')!r}; mro {mro}"),
        c2("exactly one ZeroSafeTrainer instance was created in the process", facts.get("instances") == 1, f"{facts.get('instances')!r}"),
        c2("zero-target counters were reported by the trainer (the correction was active, not bypassed)", isinstance(facts.get("zero_target_report"), dict) and bool(facts.get("zero_target_report")),
           f"{facts.get('zero_target_report')!r}"),
    ]


# ------------------------------------------------------------------ recorded script update (pure)
def update_path(inputs_dir):
    return os.path.abspath(inputs_dir).rstrip("/") + ".script_update.json"


def build_script_update(manifest, manifest_sha256, current):
    recorded = manifest.get("script_sha256", {})
    changed, unchanged, probs = {}, [], []
    for n, old in sorted(recorded.items()):
        cur = current.get(n)
        if cur is None:
            probs.append(f"{n} is missing")
        elif cur == old:
            unchanged.append(n)
        elif n in SCRIPT_UPDATE_ALLOWED:
            changed[n] = {"previous": old, "current": cur}
        else:
            probs.append(f"{n} differs from the hash recorded by `prepare`, and it holds data-defining logic: its hash may not be superseded")
    return ({"format": "r1-script-update/1", "supersedes_manifest_sha256": manifest_sha256, "allowed_scripts": list(SCRIPT_UPDATE_ALLOWED), "changed": changed,
             "unchanged_verified": unchanged, "reason": "run_r1.py / r1_preflight.py were extended (smoke mode, gates, trainer-identity checks); r1_plan.py, the split, the data file and the manifest are untouched"},
            probs)


def effective_script_hashes(manifest, manifest_sha256, update):
    """Hashes a `check` must enforce: the manifest's, with the validated update applied. Returns (expected, problems)."""
    expected = dict(manifest.get("script_sha256", {}))
    if update is None:
        return expected, []
    probs = []
    if update.get("format") != "r1-script-update/1" or update.get("supersedes_manifest_sha256") != manifest_sha256:
        probs.append("script update record does not belong to this manifest")
    for n, v in (update.get("changed") or {}).items():
        if n not in SCRIPT_UPDATE_ALLOWED:
            probs.append(f"script update tries to change {n}")
        elif expected.get(n) != v.get("previous") or not HEX64.match(str(v.get("current"))):
            probs.append(f"script update for {n} does not start from the hash recorded by `prepare`")
        else:
            expected[n] = v["current"]
    return expected, probs


def load_update(inputs_dir):
    p = update_path(inputs_dir)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def current_hashes(names=SCRIPTS_HASHED):
    return {n: P.sha256_file(os.path.join(HERE, n)) for n in names if os.path.exists(os.path.join(HERE, n))}


# ------------------------------------------------------------------ commands (BGU)
def _load_parent(inputs_dir):
    mp = os.path.join(inputs_dir, "r1_manifest.json")
    with open(mp, encoding="utf-8") as f:
        pm = json.load(f)
    data = os.path.join(inputs_dir, pm["data_file"])
    lines = P._lines(data)
    probs = Q.manifest_problems(pm, P.sha256_file(data)) + full_manifest_problems(pm) + Q.data_file_problems(lines, pm)
    return pm, P.sha256_file(mp), lines, probs


def prepare_smoke(a):
    import r0_preflight as RP0
    pm, pm_sha, lines, probs = _load_parent(a.inputs_dir)
    tsv = os.path.join(a.inputs_dir, "r1_row_manifest.tsv")
    if probs:
        raise SystemExit("R1 PREPARE-SMOKE STOPPED: the parent R1 inputs are not intact:\n  " + "\n  ".join(probs))
    if not os.path.isfile(tsv) or P.sha256_file(tsv) != pm.get("row_manifest_sha256"):
        raise SystemExit("R1 PREPARE-SMOKE STOPPED: r1_row_manifest.tsv missing or differs from the manifest")
    with open(tsv, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        rows = [dict(zip(header, l.rstrip("\n").split("\t"))) for l in f]
    tr, va = select_smoke_rows(pm["n_train"], pm["n_val"])
    sel_lines = [lines[i] for i in tr + va]
    for i in tr:
        assert rows[i]["split"] == "train" and int(rows[i]["file_row"]) == i
    for i in va:
        assert rows[i]["split"] == "val" and int(rows[i]["file_row"]) == i
    train_ret, val_ret = [int(rows[i]["retained_tokens"]) for i in tr], [int(rows[i]["retained_tokens"]) for i in va]
    steps = Q.steps_for(len(tr))
    orders = RP0.probe_orders(len(tr), Q.EPOCHS)
    pred = R.predict_events(train_ret, orders, val_ret)
    if pred["optimizer_steps"] != steps["total_steps"] or steps["total_steps"] > SMOKE_MAX_STEPS:
        raise SystemExit(f"R1 PREPARE-SMOKE STOPPED: predicted {pred['optimizer_steps']} steps, expected {steps['total_steps']} (max {SMOKE_MAX_STEPS})")
    import accelerate
    import torch
    import transformers
    os.mkdir(a.out_dir)
    name = f"r1_smoke_{len(sel_lines)}.jsonl"
    path = os.path.join(a.out_dir, name)
    with open(path, "xb") as f:
        for l in sel_lines:
            f.write(l + b"\n")
    from collections import Counter
    m = {"schema_version": 1, "mode": "smoke", "smoke": True, "overrides": {},
         "purpose": "bounded GPU engineering smoke of the R1 pipeline: real rows of the R1 data file, the unchanged R0/R1 protocol, bounded ONLY by the size of this file; not a result",
         "model": P.MODEL, "revision": P.REVISION, "data_file": name, "data_sha256": P.sha256_file(path), "epochs": Q.EPOCHS, "n_train": len(tr), "n_val": len(va), **steps,
         "ab_split_used": False, "test_rows_used": False,
         "parent": {"manifest_sha256": pm_sha, "data_sha256": pm["data_sha256"], "n_train": pm["n_train"], "n_val": pm["n_val"], "selection": {"train_file_rows": tr, "val_file_rows": va},
                    "rule": "train rows i*n_train//144, validation rows n_train + j*n_val//16 (evenly spaced, deterministic)"},
         "selected_task_counts": {"train": dict(Counter(rows[i]["task"] for i in tr)), "val": dict(Counter(rows[i]["task"] for i in va))},
         "selected_origin_counts": {"train": dict(Counter(rows[i]["origin"] for i in tr)), "val": dict(Counter(rows[i]["origin"] for i in va))},
         "selected_class_counts": {"train": dict(Counter(rows[i]["class"] for i in tr)), "val": dict(Counter(rows[i]["class"] for i in va))},
         "prediction": pred, "sampler_orders_sha256": [hashlib.sha256(json.dumps(o).encode()).hexdigest() for o in orders],
         "supervised_tokens": {"train_per_epoch": pred["train_supervised_per_epoch"], "val": pred["eval_supervised"]},
         "probe_versions": {"torch": torch.__version__, "transformers": transformers.__version__, "accelerate": accelerate.__version__},
         "original_train_lora_sha256": P.ORIGINAL_TRAIN_SHA256, "script_sha256": current_hashes()}
    mp = smoke_manifest_problems(m, m["data_sha256"]) + smoke_data_problems(sel_lines, m, lines)
    if mp:
        raise SystemExit("R1 PREPARE-SMOKE STOPPED: smoke manifest self-check failed:\n  " + "\n  ".join(mp))
    P.write_json_exclusive(os.path.join(a.out_dir, "r1_manifest.json"), m)
    c = pred["counters"]
    print(f"R1 smoke inputs written to {a.out_dir}: train {len(tr)} / val {len(va)}, {steps['steps_per_epoch']} steps per epoch, {steps['total_steps']} total (full R1: {FULL_TOTAL_STEPS})")
    print(f"tasks {m['selected_task_counts']}; origins {m['selected_origin_counts']}")
    print(f"PREDICTED correction events: zero-target windows {pred['zero_windows']}, micro-batches without targets {c['train_microbatches_without_targets']}")


def record_script_update(a):
    pm, pm_sha, lines, probs = _load_parent(a.inputs_dir)
    if probs:
        raise SystemExit("R1 RECORD-SCRIPT-UPDATE STOPPED: the parent R1 inputs are not intact:\n  " + "\n  ".join(probs))
    upd, probs = build_script_update(pm, pm_sha, current_hashes(tuple(pm.get("script_sha256", {}))))
    if probs:
        raise SystemExit("R1 RECORD-SCRIPT-UPDATE STOPPED:\n  " + "\n  ".join(probs))
    path = update_path(a.inputs_dir)
    with open(path, "x", encoding="utf-8") as f:
        json.dump(upd, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"wrote {path}: changed {sorted(upd['changed'])}, unchanged and verified {len(upd['unchanged_verified'])} (r1_plan.py included: {'r1_plan.py' in upd['unchanged_verified']})")


def gate(a):
    mp = os.path.join(a.inputs_dir, "r1_manifest.json")
    sha = P.sha256_file(mp)
    with open(os.path.join(a.smoke_run_dir, "status.json"), encoding="utf-8") as f:
        status = json.load(f)
    with open(os.path.join(a.smoke_run_dir, "run_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    probs = gate_problems(status, meta, sha, current_hashes())
    for p in probs:
        print("GATE FAIL " + p)
    print("SMOKE GATE", "OK" if not probs else "FAILED")
    return 0 if not probs else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare-smoke")
    p.add_argument("--inputs-dir", required=True)
    p.add_argument("--out-dir", required=True)
    u = sub.add_parser("record-script-update")
    u.add_argument("--inputs-dir", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--inputs-dir", required=True)
    g.add_argument("--smoke-run-dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare-smoke":
        prepare_smoke(a)
        return 0
    if a.cmd == "record-script-update":
        record_script_update(a)
        return 0
    return gate(a)


if __name__ == "__main__":
    sys.exit(main())
