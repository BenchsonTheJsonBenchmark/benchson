"""R1 evaluation: which adapter is evaluated, where the results may be written, and proof that the lm-eval command equals R0's. Stdlib only, pure functions, no model, no network.

The R0 evaluation (eval_r0_plan / eval_r0_preflight / run_eval_r0 / verify_eval_run) is reused UNCHANGED: it is adapter-agnostic (--mode r0 simply means "an adapter is attached"). Everything R1-specific is here:
  * the adapter must be the FINAL adapter written by the completed full R1 training job (directory <r1_runs>/r1-<job>-r<k>/train_output), never a checkpoint-*, an epoch snapshot, the smoke adapter or R0's;
  * its sha256 is frozen in an identity record (new file) before the GPU job and re-checked at the start of the job (adapter unchanged between the two);
  * results go only under a directory named eval_runs_r1 with run ids eval-r1-<job>-r<n> (never eval_runs, where the R0 evaluation lives);
  * the planned lm-eval command equals R0's recorded command except for the adapter path, the task directory and the output path (R0 ran with the revision pinned: so does R1).
"""
import hashlib
import json
import os
import re

import eval_r0_plan as E
import smoke_plan as P

R1_TRAIN_JOB = "25046669"
R0_ADAPTER_SHA256 = "09c1a1c4df847133178598baddb9436800a45500753be1548be276861ad05c6e"
R0_TRAIN_JOB = "24563938"
FULL_N_TRAIN, FULL_N_VAL, FULL_TOTAL_STEPS = 6250, 695, 1173
TRAIN_OUT_DIRNAME = "r1_runs"
EVAL_OUT_DIRNAME, EVAL_RUN_PREFIX = "eval_runs_r1", "eval-r1-"
OK_TRAIN_STATUS = ("COMPLETED", "COMPLETED_WITH_WARNINGS")
IDENTITY_FORMAT = "r1-adapter-identity/1"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
RUN_NAME = re.compile(r"^r1-([1-9][0-9]*)-r(0|[1-9][0-9]*)$")


# ------------------------------------------------------------------ which adapter
def adapter_location_problems(adapter_dir, train_run_dir, job=R1_TRAIN_JOB):
    """The adapter must be exactly <train run dir>/train_output of the FULL R1 run of `job`."""
    probs = []
    real, run = os.path.realpath(adapter_dir), os.path.realpath(train_run_dir)
    if real != os.path.join(run, "train_output"):
        probs.append(f"adapter dir must be exactly <train run dir>/train_output (got {adapter_dir!r} for run dir {train_run_dir!r})")
    if os.path.basename(os.path.dirname(run)) != TRAIN_OUT_DIRNAME:
        probs.append(f"the training run must live under a directory named {TRAIN_OUT_DIRNAME} (a smoke or R0 run is refused)")
    m = RUN_NAME.match(os.path.basename(run))
    if not m or m.group(1) != job:
        probs.append(f"training run directory must be r1-{job}-r<k>, got {os.path.basename(run)!r}")
    for part in real.split(os.sep):
        if "smoke" in part or part.startswith("checkpoint-") or part in ("epoch_snapshots", "r0_runs"):
            probs.append(f"path component {part!r}: smoke / checkpoint / epoch-snapshot / R0 adapters are never evaluated here")
    return probs


def train_run_problems(status, meta, adapter_dir, run_name):
    """status.json / run_metadata.json of the training run: it must be the completed FULL R1 run."""
    st, me = status or {}, meta or {}
    probs = []
    if st.get("mode") != "full" or me.get("mode") != "full":
        probs.append(f"training run mode is {st.get('mode')!r}/{me.get('mode')!r}, expected full")
    if st.get("status") not in OK_TRAIN_STATUS or st.get("exit_code") != 0:
        probs.append(f"training run status {st.get('status')!r}, exit code {st.get('exit_code')!r}")
    if any((st.get("phases") or {}).values()):
        probs.append(f"training run recorded failed phases: {st.get('phases')}")
    if (st.get("n_train"), st.get("n_val"), st.get("total_steps")) != (FULL_N_TRAIN, FULL_N_VAL, FULL_TOTAL_STEPS):
        probs.append(f"training run sizes {st.get('n_train')}/{st.get('n_val')}/{st.get('total_steps')}, expected {FULL_N_TRAIN}/{FULL_N_VAL}/{FULL_TOTAL_STEPS}")
    if st.get("run_id") != run_name or me.get("run_id") != run_name:
        probs.append("run id recorded in status.json / run_metadata.json differs from the directory name")
    argv = me.get("wrapper_argv") or []
    out = argv[argv.index("--output_dir") + 1] if "--output_dir" in argv and argv.index("--output_dir") + 1 < len(argv) else None
    if out is None or os.path.realpath(out) != os.path.realpath(adapter_dir):
        probs.append(f"the training wrapper's --output_dir ({out!r}) is not the adapter directory")
    return probs


# ------------------------------------------------------------------ identity record (frozen before the GPU job, re-checked inside it)
def build_identity(train_run_dir, adapter_dir, adapter_files_sha256, adapter_config, train_status, train_meta, observations, epoch_snapshot_names):
    obs = observations or {}
    return {"format": IDENTITY_FORMAT, "train_job": R1_TRAIN_JOB, "train_run_dir": os.path.realpath(train_run_dir), "adapter_dir": os.path.realpath(adapter_dir),
            "adapter_files_sha256": dict(sorted(adapter_files_sha256.items())), "adapter_model_sha256": adapter_files_sha256.get("adapter_model.safetensors"),
            "adapter_config": {k: adapter_config.get(k) for k in ("peft_type", "r", "lora_alpha", "lora_dropout", "target_modules", "task_type", "use_dora", "base_model_name_or_path")},
            "train_status": {k: (train_status or {}).get(k) for k in ("status", "exit_code", "mode", "run_id", "n_train", "n_val", "total_steps")},
            "train_manifest_sha256": (train_meta or {}).get("manifest_sha256"), "train_data_sha256": (train_meta or {}).get("data_sha256"),
            "best_model_checkpoint": obs.get("best_model_checkpoint"), "best_metric": obs.get("best_metric"), "global_step": obs.get("global_step"),
            "epoch_snapshot_dirs_present": sorted(epoch_snapshot_names), "differs_from_r0_adapter": adapter_files_sha256.get("adapter_model.safetensors") != R0_ADAPTER_SHA256,
            "note": "the adapter evaluated is the training run's final adapter (train_output root), exactly as for R0: load_best_model_at_end selects the best-eval-loss checkpoint; see best_model_checkpoint"}


def identity_problems(identity, current_files_sha256, adapter_dir):
    """Re-check at the start of the evaluation job: the record is well formed and the adapter on disk is byte-identical to the frozen one."""
    i = identity or {}
    probs = []
    if i.get("format") != IDENTITY_FORMAT or i.get("train_job") != R1_TRAIN_JOB:
        probs.append("identity record has the wrong format or belongs to another training job")
    frozen = i.get("adapter_files_sha256") or {}
    if not frozen or not all(HEX64.match(str(v)) for v in frozen.values()) or "adapter_model.safetensors" not in frozen or "adapter_config.json" not in frozen:
        probs.append("identity record lacks well-formed adapter file hashes")
    if os.path.realpath(adapter_dir) != i.get("adapter_dir"):
        probs.append("the adapter directory differs from the one frozen in the identity record")
    if frozen != current_files_sha256:
        probs.append("the adapter files on disk differ from the frozen identity record (file set or sha256)")
    if frozen.get("adapter_model.safetensors") == R0_ADAPTER_SHA256:
        probs.append("this is the R0 adapter, not the R1 adapter")
    if i.get("differs_from_r0_adapter") is not True:
        probs.append("identity record does not state that the adapter differs from R0's")
    if (i.get("train_status") or {}).get("total_steps") != FULL_TOTAL_STEPS:
        probs.append("identity record is not from the full 1173-step run")
    return probs


def existing_identity_problems(existing, fresh):
    """Retry of the CPU preflight: an identity record that already exists is reused only if it equals, field for field, the record that would be written now (same training run, adapter hashes,
    training manifest and data hashes, best checkpoint, planned lm-eval configuration, ...). Anything else, including a corrupted or non-object record, is a problem; nothing is ever overwritten."""
    if not isinstance(existing, dict):
        return ["the existing identity record is not a JSON object (corrupted)"]
    if existing.get("format") != IDENTITY_FORMAT:
        return [f"the existing identity record has format {existing.get('format')!r}, expected {IDENTITY_FORMAT!r}"]
    keys = sorted(set(existing) | set(fresh))
    diff = [k for k in keys if existing.get(k, "<missing>") != fresh.get(k, "<missing>")]
    return [f"the existing identity record differs from the current state in: {diff}"] if diff else []


# ------------------------------------------------------------------ where results go
def eval_location_problems(out_base, run_id):
    probs = []
    if os.path.basename(os.path.abspath(out_base).rstrip("/")) != EVAL_OUT_DIRNAME:
        probs.append(f"R1 evaluation results must be written under a directory named {EVAL_OUT_DIRNAME} (never eval_runs, which holds R0's), not {out_base!r}")
    if not re.match(r"^eval-r1-[1-9][0-9]*-r[0-9]+$", str(run_id)):
        probs.append(f"R1 evaluation run ids must look like {EVAL_RUN_PREFIX}<job>-r<n>, got {run_id!r}")
    return probs


# ------------------------------------------------------------------ same protocol as R0
def r1_lm_eval_argv(adapter_dir, tasks_dir, out_dir):
    """Built by R0's own function with R0's settings: revision pinned (R0 ran with it, refs/main being absent from the cache), no --limit."""
    return E.lm_eval_argv(E.model_args(adapter_dir, True), tasks_dir, out_dir, None)


def _normalised(argv, adapter_dir):
    out, i = [], 0
    a = list(argv)
    while i < len(a):
        tok = a[i]
        if tok == "--model_args":
            kv = [x for x in a[i + 1].split(",")]
            out += [tok, ",".join("peft=<ADAPTER>" if x.startswith("peft=") else x for x in kv)]
            i += 2
        elif tok in ("--include_path", "--output_path"):
            out += [tok, "<PATH>"]
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def protocol_problems(r1_argv, r0_recorded_cmd):
    """r0_recorded_cmd: the `cmd` list R0's run recorded in command.json ([python, -m, lm_eval, ...]). Equal except adapter, task directory and output path."""
    if not r0_recorded_cmd or list(r0_recorded_cmd[1:3]) != ["-m", "lm_eval"]:
        return ["R0's recorded command is not a `python -m lm_eval` command"]
    a, b = _normalised(r1_argv, None), _normalised(r0_recorded_cmd[3:], None)
    return [] if a == b else [f"planned R1 lm-eval arguments differ from R0's: R1 {a} vs R0 {b}"]


def r1_expected_cmd_facts():
    return {"model": "hf", "tasks": "benchson_tiers", "apply_chat_template": True, "log_samples": True, "batch_size": E.BATCH_SIZE, "device": "cuda:0", "limit": None,
            "revision_pinned": True, "lm_eval_version": E.LM_EVAL_VERSION, "gen_kwargs": E.GEN_KWARGS}


# ------------------------------------------------------------------ post-run: stricter than R0's verification
def promote_task_hash_check(checks):
    """verify_eval treats `task_hashes equal June's` as a warning (it passed for R0). For R1 it is essential: it is the proof that the same 450 documents, prompts and targets were evaluated."""
    out = []
    for c in checks:
        c = dict(c)
        if c["name"].startswith("task_hashes equal June's (same test docs"):
            c["essential"] = True
        out.append(c)
    return out


def sha256_file(path):
    return P.sha256_file(path)


def files_sha256(directory):
    return E.adapter_snapshot(directory)
