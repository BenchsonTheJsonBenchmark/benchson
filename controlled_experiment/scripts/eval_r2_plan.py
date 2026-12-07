"""R2 evaluation: which adapter is evaluated, where results may be written, proof that the lm-eval command equals R0's/R1's, and the aLoRA activation audit of the evaluation itself.
Stdlib only, pure functions, no model, no network.

The R0 evaluation (eval_r0_plan / eval_r0_preflight / run_eval_r0 / verify_eval) and the R1 helpers (eval_r1_plan) are reused UNCHANGED. The only R0 guard that cannot apply to R2 is
`eval_r0_plan.adapter_problems`, which rejects any adapter carrying alora_invocation_tokens; run_eval_r2.py / eval_r2_preflight.py replace it, in memory, by `adapter_problems` below, which is the same
check with the aLoRA condition inverted (the tokens must be exactly [100264, 78191, 100265]). Everything else R2-specific is here:
  * the adapter must be the FINAL adapter of the completed FULL R2 training job (<r2_runs>/r2-<job>-r<k>/train_output), whose status, checks, checksums and gate record are verified; never a checkpoint,
    an epoch snapshot, the smoke adapter, R0's or R1's;
  * results go only under a directory named eval_runs_r2 with run ids eval-r2-<job>-r<n>;
  * the lm-eval arguments equal R0's / R1's (adapter path, task directory, output path aside);
  * the activation observer of the evaluation run (r2_lm_eval_entry.py) must show that PEFT passed offsets [3] to the aLoRA variant for EVERY prefill row and every decode step, and never None.
"""
import copy
import json
import os
import re

import eval_r0_plan as E
import eval_r1_plan as Q
import r2_full as F
import r2_retro_verify as RV
import r2_smoke as S
import smoke_plan as P

R2_TRAIN_JOB = "25101417"
TRAIN_OUT_DIRNAME = "r2_runs"
EVAL_OUT_DIRNAME, EVAL_RUN_PREFIX = "eval_runs_r2", "eval-r2-"
IDENTITY_FORMAT = "r2-adapter-identity/1"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
RUN_NAME = re.compile(r"^r2-([1-9][0-9]*)-r(0|[1-9][0-9]*)$")
INV = list(S.INVOCATION_IDS)
N_MODULES = S.N_ADAPTED_MODULES
EXPECTED_OFFSET = len(INV)
REQUIRED_TRAIN_CHECKS = tuple(f"R2T0{i}" for i in range(1, 9)) + ("D01", "D02", "D03", "G01", "G02", "S01", "S02", "S02a", "S02b", "S02c", "S02h")


# ------------------------------------------------------------------ the aLoRA-aware adapter guard (replaces eval_r0_plan.adapter_problems for R2 only)
def adapter_problems(adapter_dir, out_dirs=()):
    probs = []
    if not os.path.isdir(adapter_dir):
        return [f"adapter directory missing: {adapter_dir}"]
    real = os.path.realpath(adapter_dir)
    for d in out_dirs:
        r = os.path.realpath(d)
        if real == r or real.startswith(r + os.sep) or r.startswith(real + os.sep):
            probs.append(f"adapter directory overlaps an output directory: {d}")
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        if not os.path.isfile(os.path.join(adapter_dir, f)):
            probs.append(f"missing {f}")
    if probs:
        return probs
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    probs += P.lora_problems(cfg)
    if cfg.get("peft_type") != "LORA" or cfg.get("modules_to_save") is not None or cfg.get("use_dora"):
        probs.append("adapter_config is not the LoRA family of the original recipe (peft_type LORA, no modules_to_save, no DoRA)")
    if list(cfg.get("alora_invocation_tokens") or []) != INV:
        probs.append(f"alora_invocation_tokens {cfg.get('alora_invocation_tokens')} != {INV}")
    probs += S.saved_config_problems(cfg)
    if os.path.basename(str(cfg.get("base_model_name_or_path", "")).rstrip("/")) != P.REVISION:
        probs.append("adapter base_model_name_or_path is not the pinned model revision")
    bad = P.safetensors_problem(os.path.join(adapter_dir, "adapter_model.safetensors"))
    if bad:
        probs.append(f"adapter_model.safetensors: {bad}")
    return probs


# ------------------------------------------------------------------ which adapter
def adapter_location_problems(adapter_dir, train_run_dir, job=R2_TRAIN_JOB):
    probs = []
    real, run = os.path.realpath(adapter_dir), os.path.realpath(train_run_dir)
    if real != os.path.join(run, "train_output"):
        probs.append(f"adapter dir must be exactly <train run dir>/train_output (got {adapter_dir!r} for run dir {train_run_dir!r})")
    if os.path.basename(os.path.dirname(run)) != TRAIN_OUT_DIRNAME:
        probs.append(f"the training run must live under a directory named {TRAIN_OUT_DIRNAME} (a smoke, R0 or R1 run is refused)")
    m = RUN_NAME.match(os.path.basename(run))
    if not m or m.group(1) != job:
        probs.append(f"training run directory must be r2-{job}-r<k>, got {os.path.basename(run)!r}")
    for part in real.split(os.sep):
        if "smoke" in part or part.startswith("checkpoint-") or part in ("epoch_snapshots", "r0_runs", "r1_runs"):
            probs.append(f"path component {part!r}: smoke / checkpoint / epoch-snapshot / R0 / R1 adapters are never evaluated here")
    return probs


def train_run_problems(status, meta, checks, checksums, adapter_files_sha256, adapter_dir, run_name, gate=None, retro=None, run_dir=None):
    """The completed FULL R2 training run: exactly COMPLETED (no warnings), every recorded check passing, the required checks present, adapter bytes equal to the recorded checksums.
    ONE documented exception: a run whose ONLY failure is the historical R2T05 clause (job 25101417) is accepted when `retro` is a valid retrospective verification record that this function re-derives from the
    run's own files (r2_retro_verify.recheck_problems). Any other failure, any change since the verification and any invalid record keep the run refused."""
    st, me = status or {}, meta or {}
    probs = []
    use_retro = retro is not None and st.get("status") != "COMPLETED"
    retro_probs = []
    if use_retro:
        retro_probs = RV.recheck_problems(retro, run_dir, adapter_dir) if run_dir else ["no run directory was given to re-derive the retrospective verification"]
        probs += [f"retrospective verification: {p}" for p in retro_probs]
    historical = use_retro and not retro_probs
    if st.get("purpose") != F.PURPOSE or me.get("purpose") != F.PURPOSE:
        probs.append(f"not an R2 full training run (purpose {st.get('purpose')!r}/{me.get('purpose')!r})")
    if not historical and (st.get("status") != "COMPLETED" or st.get("exit_code") != 0):
        probs.append(f"training run status {st.get('status')!r}, exit code {st.get('exit_code')!r}; only a clean COMPLETED run is evaluated")
    if st.get("warnings"):
        probs.append(f"training run reported warnings: {st.get('warnings')}")
    if not historical and (not isinstance(st.get("phases"), dict) or any(st["phases"].values())):
        probs.append(f"training run recorded failed phases: {st.get('phases')}")
    if (st.get("n_train"), st.get("n_val"), st.get("total_steps")) != (Q.FULL_N_TRAIN, Q.FULL_N_VAL, Q.FULL_TOTAL_STEPS):
        probs.append(f"training run sizes {st.get('n_train')}/{st.get('n_val')}/{st.get('total_steps')}, expected {Q.FULL_N_TRAIN}/{Q.FULL_N_VAL}/{Q.FULL_TOTAL_STEPS}")
    if st.get("evaluated") is not False:
        probs.append("status.json does not state evaluated = false")
    if st.get("run_id") != run_name or me.get("run_id") != run_name:
        probs.append("run id recorded in status.json / run_metadata.json differs from the directory name")
    if (me.get("only_intended_change") or {}).get("alora_invocation_tokens") != INV:
        probs.append(f"run_metadata does not record the aLoRA invocation tokens {INV} as the only intended change")
    argv = me.get("wrapper_argv") or []
    out = argv[argv.index("--output_dir") + 1] if "--output_dir" in argv and argv.index("--output_dir") + 1 < len(argv) else None
    if out is None or os.path.realpath(out) != os.path.realpath(adapter_dir):
        probs.append(f"the training wrapper's --output_dir ({out!r}) is not the adapter directory")
    if argv[:4] != ["--protocol", "corrected", "--trainer-class", F.TRAINER_SPEC]:
        probs.append("the training wrapper did not use the corrected protocol with r2_trainer:R2Trainer")
    if not isinstance(checks, list) or not checks:
        probs.append("the training run recorded no checks")
    else:
        failed = [c.get("name") for c in checks if c.get("ok") is not True and not (historical and str(c.get("name", "")).startswith("R2T05 "))]
        if failed:
            probs.append(f"{len(failed)} training check(s) did not pass: {failed[:3]}")
        codes = {str(c.get("name", "")).split(" ")[0] for c in checks}
        missing = [c for c in REQUIRED_TRAIN_CHECKS if c not in codes]
        if missing:
            probs.append(f"required training checks missing: {missing}")
    rec = (checksums or {}).get("sha256") or {}
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        key = f"train_output/{f}"
        if rec.get(key) != (adapter_files_sha256 or {}).get(f):
            probs.append(f"{f} on disk differs from checksums.json of the training run")
    if gate is not None and gate.get("verdict") != "PASS":
        probs.append("the training run's gate record is not PASS")
    return probs


# ------------------------------------------------------------------ identity record (frozen before the GPU job, re-checked inside it)
def build_identity(train_run_dir, adapter_dir, files_sha256, adapter_config, train_status, train_meta, observations, epoch_snapshot_names, best_checkpoint_adapter_sha256, retro_record_sha256=None):
    obs = observations or {}
    ident = {"format": IDENTITY_FORMAT, "train_job": R2_TRAIN_JOB, "train_run_dir": os.path.realpath(train_run_dir), "adapter_dir": os.path.realpath(adapter_dir),
            "adapter_files_sha256": dict(sorted(files_sha256.items())), "adapter_model_sha256": files_sha256.get("adapter_model.safetensors"),
            "adapter_config": {k: adapter_config.get(k) for k in ("peft_type", "r", "lora_alpha", "lora_dropout", "target_modules", "task_type", "use_dora", "base_model_name_or_path", "alora_invocation_tokens")},
            "train_status": {k: (train_status or {}).get(k) for k in ("status", "exit_code", "purpose", "run_id", "n_train", "n_val", "total_steps")},
            "train_manifest_sha256": (train_meta or {}).get("manifest_sha256"), "train_data_sha256": (train_meta or {}).get("data_sha256"), "smoke_run": (train_meta or {}).get("smoke_run"),
            "best_model_checkpoint": obs.get("best_model_checkpoint"), "best_metric": obs.get("best_metric"), "global_step": obs.get("global_step"),
            "best_checkpoint_adapter_sha256": best_checkpoint_adapter_sha256, "epoch_snapshot_dirs_present": sorted(epoch_snapshot_names),
            "differs_from_r0_adapter": files_sha256.get("adapter_model.safetensors") != Q.R0_ADAPTER_SHA256,
            "note": "the adapter evaluated is the training run's final adapter (train_output root): load_best_model_at_end selected the best-eval-loss checkpoint, see best_model_checkpoint"}
    if retro_record_sha256:
        ident["retro_verification"] = {"record_sha256": retro_record_sha256, "pattern_id": RV.PATTERN_ID, "note": "the training run's own status is FAILED_VERIFICATION (historical R2T05 clause); it is accepted only through this record"}
    return ident


def best_checkpoint_problems(identity):
    """The final adapter equals the adapter of the checkpoint the Trainer reported as best, when that checkpoint directory is still present (save_total_limit keeps the best one)."""
    i = identity or {}
    best = i.get("best_checkpoint_adapter_sha256")
    if best is None:
        return []                                     # checkpoint directory not present: recorded as null in the identity, not a failure
    return [] if best == i.get("adapter_model_sha256") else ["the final adapter differs from the adapter of the best checkpoint recorded by the Trainer"]


def identity_problems(identity, current_files_sha256, adapter_dir, retro_record_sha256=None):
    i = identity or {}
    probs = []
    if (i.get("train_status") or {}).get("status") != "COMPLETED":
        bound = (i.get("retro_verification") or {}).get("record_sha256")
        if not bound or bound != retro_record_sha256:
            probs.append("the training run is not COMPLETED and the identity record is not bound to the retrospective verification record that was supplied")
    if i.get("format") != IDENTITY_FORMAT or i.get("train_job") != R2_TRAIN_JOB:
        probs.append("identity record has the wrong format or belongs to another training job")
    frozen = i.get("adapter_files_sha256") or {}
    if not frozen or not all(HEX64.match(str(v)) for v in frozen.values()) or "adapter_model.safetensors" not in frozen or "adapter_config.json" not in frozen:
        probs.append("identity record lacks well-formed adapter file hashes")
    if os.path.realpath(adapter_dir) != i.get("adapter_dir"):
        probs.append("the adapter directory differs from the one frozen in the identity record")
    if frozen != current_files_sha256:
        probs.append("the adapter files on disk differ from the frozen identity record (file set or sha256)")
    if i.get("differs_from_r0_adapter") is not True or frozen.get("adapter_model.safetensors") == Q.R0_ADAPTER_SHA256:
        probs.append("the adapter is R0's (or the record does not state that it differs)")
    if (i.get("train_status") or {}).get("total_steps") != Q.FULL_TOTAL_STEPS or i.get("global_step") != Q.FULL_TOTAL_STEPS:
        probs.append("identity record is not from the full 1173-step run")
    if (i.get("adapter_config") or {}).get("alora_invocation_tokens") != INV:
        probs.append("identity record does not carry the aLoRA invocation tokens")
    return probs + best_checkpoint_problems(i)


def existing_identity_problems(existing, fresh):
    if not isinstance(existing, dict):
        return ["the existing identity record is not a JSON object (corrupted)"]
    if existing.get("format") != IDENTITY_FORMAT:
        return [f"the existing identity record has format {existing.get('format')!r}, expected {IDENTITY_FORMAT!r}"]
    diff = [k for k in sorted(set(existing) | set(fresh)) if existing.get(k, "<missing>") != fresh.get(k, "<missing>")]
    return [f"the existing identity record differs from the current state in: {diff}"] if diff else []


# ------------------------------------------------------------------ where results go
def eval_location_problems(out_base, run_id):
    probs = []
    if os.path.basename(os.path.abspath(out_base).rstrip("/")) != EVAL_OUT_DIRNAME:
        probs.append(f"R2 evaluation results must be written under a directory named {EVAL_OUT_DIRNAME} (never eval_runs or eval_runs_r1), not {out_base!r}")
    if not re.match(r"^eval-r2-[1-9][0-9]*-r[0-9]+$", str(run_id)):
        probs.append(f"R2 evaluation run ids must look like {EVAL_RUN_PREFIX}<job>-r<n>, got {run_id!r}")
    return probs


# ------------------------------------------------------------------ same protocol as R0 / R1
def r2_lm_eval_argv(adapter_dir, tasks_dir, out_dir):
    return Q.r1_lm_eval_argv(adapter_dir, tasks_dir, out_dir)


protocol_problems = Q.protocol_problems


def executed_cmd_problems(recorded_cmd, executed_cmd, entry_path):
    """The executed command is `python r2_lm_eval_entry.py <args>` = `python -m lm_eval <args>` plus the activation observer: the arguments must be identical to the ones R0's runner recorded."""
    if not recorded_cmd or list(recorded_cmd[1:3]) != ["-m", "lm_eval"]:
        return ["R0's runner did not record a `python -m lm_eval` command"]
    if not executed_cmd or list(executed_cmd[1:2]) != [entry_path]:
        return ["the executed command does not go through the observer entry point"]
    return [] if list(executed_cmd[2:]) == list(recorded_cmd[3:]) else ["the lm-eval arguments actually executed differ from the recorded ones"]


# ------------------------------------------------------------------ activation audit of the evaluation run
BATCH_SIZE = int(E.BATCH_SIZE)


def prefill_geometry(obs):
    """From the observer counters: prefill passes (calls / modules), rows, the distinct padded lengths T, the distinct batch sizes B, the padded positions (sum of B*T over passes)."""
    calls = [c for c in (obs or {}).get("calls", []) if c.get("phase") == "prefill"]
    passes = sum(c["n"] for c in calls) / N_MODULES if calls else 0
    return {"passes": passes, "rows": sum(c["B"] * c["n"] for c in calls) / N_MODULES, "T_values": sorted({c["T"] for c in calls}), "B_values": sorted({c["B"] for c in calls}),
            "positions": sum(c["B"] * c["T"] * c["n"] for c in calls) / N_MODULES}


def observer_problems(obs, n_rows=E.TEST_ROWS, n_modules=N_MODULES, expected_offset=EXPECTED_OFFSET, batch_size=BATCH_SIZE):
    """obs: {"installed": bool, "calls": [{"phase": "prefill"|"decode", "offsets": [..] | None, "B": batch rows, "T": padded length, "n": calls}]} written by r2_lm_eval_entry.py (counters only).
    Every prefill pass must carry one offset per batch row (len(offsets) == B <= batch size), each equal to the expected one, and the prefill passes must cover every document exactly once in each of the
    280 adapted modules (calls per entry a multiple of 280; sum of B x calls = n_rows x 280); decode steps must carry the same offsets; None never."""
    o = obs or {}
    if not o.get("installed") or not isinstance(o.get("calls"), list) or not o["calls"]:
        return ["the activation observer recorded nothing (not installed, or the variant never ran)"]
    probs = []
    calls = o["calls"]
    for c in calls:
        if not all(k in c for k in ("phase", "offsets", "B", "T", "n")):
            return [f"observer entry without phase/offsets/B/T/n: {c}"]
    none_calls = sum(c["n"] for c in calls if c["offsets"] is None)
    if none_calls:
        probs.append(f"{none_calls} aLoRA call(s) received no offsets: the adapter was inactive for them")
    wrong = [c for c in calls if c["offsets"] is not None and any(x != expected_offset for x in c["offsets"])]
    if wrong:
        probs.append(f"{sum(c['n'] for c in wrong)} call(s) carried offsets other than {expected_offset}: {[(c['phase'], c['offsets']) for c in wrong[:3]]}")
    badlen = [c for c in calls if c["offsets"] is not None and len(c["offsets"]) != c["B"]]
    if badlen:
        probs.append(f"{sum(c['n'] for c in badlen)} call(s) carried an offset list whose length differs from the batch rows: {[(c['phase'], c['B'], c['offsets']) for c in badlen[:3]]}")
    big = [c for c in calls if c["B"] > batch_size or c["B"] < 1]
    if big:
        probs.append(f"batch rows outside 1..{batch_size}: {[c['B'] for c in big[:3]]}")
    pre = [c for c in calls if c["phase"] == "prefill"]
    if any(c["n"] % n_modules for c in pre):
        probs.append(f"a prefill entry has a call count that is not a multiple of {n_modules} modules: some module did not run in that pass")
    pre_rows = sum(c["B"] * c["n"] for c in pre)
    if pre_rows != n_rows * n_modules:
        probs.append(f"prefill covered {pre_rows} (row, module) pairs, expected {n_rows} rows x {n_modules} modules = {n_rows * n_modules}")
    dec = [c for c in calls if c["phase"] == "decode"]
    if sum(c["n"] for c in dec) < n_modules:
        probs.append("no decode step reached the aLoRA variant")
    elif not {c["B"] for c in dec} <= {c["B"] for c in pre}:
        probs.append("decode steps ran with a batch size that no prefill pass had")
    return probs


def mutation_selftest(obs, n_rows, **kw):
    """Corrupt a REAL observer record in the ways a genuine activation fault would and require observer_problems to notice each. {name: detected}. A verifier that cannot fail is not a verifier."""
    out = {}

    def check(name, mutate):
        m = copy.deepcopy(obs)
        mutate(m)
        out[name] = bool(observer_problems(m, n_rows=n_rows, **kw))
    pre = lambda m: next(c for c in m["calls"] if c["phase"] == "prefill")  # noqa: E731
    dec = lambda m: next(c for c in m["calls"] if c["phase"] == "decode")   # noqa: E731
    check("one module skipped in one prefill pass", lambda m: pre(m).update(n=pre(m)["n"] - 1))
    check("one whole prefill pass missing", lambda m: pre(m).update(n=pre(m)["n"] - N_MODULES))
    check("one prefill pass counted twice", lambda m: pre(m).update(n=pre(m)["n"] + N_MODULES))
    check("prefill offsets None (adapter inactive)", lambda m: pre(m).update(offsets=None))
    check("one prefill row with a wrong offset", lambda m: pre(m).update(offsets=[x + (1 if i == 0 else 0) for i, x in enumerate(pre(m)["offsets"])]))
    check("offset list shorter than the batch rows", lambda m: pre(m).update(offsets=pre(m)["offsets"][:-1]))
    check("decode offsets None", lambda m: dec(m).update(offsets=None))
    check("decode offsets wrong", lambda m: dec(m).update(offsets=[0] * len(dec(m)["offsets"])))
    check("no decode steps", lambda m: m.update(calls=[c for c in m["calls"] if c["phase"] != "decode"]))
    check("observer not installed", lambda m: m.update(installed=False))
    check("decode batch size that no prefill had", lambda m: dec(m).update(B=dec(m)["B"] + 100, offsets=[3] * (dec(m)["B"] + 100)))
    return out


def compare_samples(observed, plain):
    """The same documents, with and without the observer: lm-eval's request arguments (prompt and generation arguments) and the generated responses must be identical. Rows: dicts with task, doc_id, arguments, resps."""
    key = lambda r: (r["task"], r["doc_id"])  # noqa: E731
    a, b = {key(r): r for r in observed}, {key(r): r for r in plain}
    probs = []
    if set(a) != set(b):
        probs.append(f"the two runs did not evaluate the same documents ({len(set(a) ^ set(b))} differ)")
    common = sorted(set(a) & set(b))
    arg_diff = [k for k in common if json.dumps(a[k]["arguments"], sort_keys=True) != json.dumps(b[k]["arguments"], sort_keys=True)]
    out_diff = [k for k in common if json.dumps(a[k]["resps"], sort_keys=True) != json.dumps(b[k]["resps"], sort_keys=True)]
    if arg_diff:
        probs.append(f"request arguments differ for {len(arg_diff)} documents (first {arg_diff[0]}): the instrumentation changed the prompt or generation arguments")
    if out_diff:
        probs.append(f"generated responses differ for {len(out_diff)} documents (first {out_diff[0]}): the instrumentation changed the model output (or the run is not deterministic)")
    return probs, {"docs_compared": len(common), "arguments_equal": not arg_diff, "responses_equal": not out_diff}


BATCH_PROBE_LIMIT = 2                                        # documents per task: 21 tasks x 2 = 42 documents, 5 full batches of 8 and one of 2
BATCH_PROBE_DOCS = BATCH_PROBE_LIMIT * 21
SELFTEST_NAMES = ("one module skipped in one prefill pass", "one whole prefill pass missing", "one prefill pass counted twice", "prefill offsets None (adapter inactive)",
                  "one prefill row with a wrong offset", "offset list shorter than the batch rows", "decode offsets None", "decode offsets wrong", "no decode steps", "observer not installed",
                  "decode batch size that no prefill had")


def batch_probe_problems(rec):
    """Verdict on a batch-8 activation probe record (written by r2_eval_batch_probe.py). Recomputed from the raw record; the stored verdict is never trusted."""
    r = rec or {}
    a, bc = r.get("adapter") or {}, r.get("base_control") or {}
    samples = a.get("samples") or []
    obs = a.get("observer")
    probs = []
    if r.get("batch_size") != BATCH_SIZE or r.get("limit") != BATCH_PROBE_LIMIT:
        probs.append(f"the probe ran with batch size {r.get('batch_size')!r} and limit {r.get('limit')!r}, expected {BATCH_SIZE} and {BATCH_PROBE_LIMIT}")
    if len(samples) != BATCH_PROBE_DOCS:
        probs.append(f"the probe evaluated {len(samples)} documents, expected {BATCH_PROBE_DOCS} (21 tasks x {BATCH_PROBE_LIMIT})")
    if len({(s["task"], s["doc_id"]) for s in samples}) != len(samples):
        probs.append("a document appears twice in the probe samples")
    probs += observer_problems(obs, n_rows=len(samples))
    geo = prefill_geometry(obs)
    toks = [s["prompt_tokens"] for s in samples if s.get("prompt_tokens")]
    if len(toks) != len(samples):
        probs.append("prompt token counts missing for some documents")
    elif geo["T_values"]:
        if len(geo["T_values"]) < 3 or max(toks) == min(toks):
            probs.append(f"the probe did not exercise varying prompt lengths (padded lengths {geo['T_values']}, prompt tokens {min(toks)}..{max(toks)})")
        if max(geo["T_values"]) != max(toks):
            probs.append(f"longest padded batch {max(geo['T_values'])} != longest prompt {max(toks)}")
        if min(geo["T_values"]) < min(toks):
            probs.append(f"a padded length {min(geo['T_values'])} below the shortest prompt {min(toks)}")
        if geo["positions"] <= sum(toks):
            probs.append(f"no padding was observed (padded positions {geo['positions']} <= prompt tokens {sum(toks)}): batching with different lengths was not exercised")
    if len(samples) % BATCH_SIZE and not any(b < BATCH_SIZE for b in geo["B_values"]):
        probs.append("no partial batch was observed although the document count is not a multiple of the batch size")
    if BATCH_SIZE not in geo["B_values"]:
        probs.append(f"no prefill pass used the full batch size {BATCH_SIZE}")
    bad = [s for s in samples if s.get("ends_with_invocation_text") is not True or s.get("last_ids") != INV]
    if bad:
        probs.append(f"{len(bad)} prompt(s) do not end with the invocation sequence {INV} (first {bad[0].get('task')}/{bad[0].get('doc_id')}): aLoRA would not activate where it should")
    pv = r.get("plain_vs_observed") or {}
    if pv.get("docs_compared") != len(samples) or pv.get("arguments_equal") is not True or pv.get("responses_equal") is not True:
        probs.append(f"the observed run is not identical to the plain `python -m lm_eval` run: {pv}")
    if bc.get("observer", {}).get("installed") is not True or bc.get("variant_calls") != 0 or not observer_problems(bc.get("observer"), n_rows=bc.get("docs", 0) or 1):
        probs.append("the base-model control (no adapter) did not show zero aLoRA calls AND a failing activation verdict: a missing activation is not proven detectable on the real pipeline")
    st = r.get("verifier_selftest") or {}
    missing = [n for n in SELFTEST_NAMES if st.get(n) is not True]
    if missing:
        probs.append(f"the activation verifier failed to detect these injected faults on the real record: {missing}")
    return probs


def probe_binding_problems(rec, adapter_model_sha256, adapter_config_sha256, hashes_now):
    """A probe record may unlock the full evaluation only for the exact adapter, with the exact instrumentation code, and only if it still verifies."""
    r = rec or {}
    probs = [f"batch probe: {p}" for p in batch_probe_problems(r)]
    if r.get("verdict") != "PASS":
        probs.append(f"batch probe verdict is {r.get('verdict')!r}")
    if r.get("adapter_model_sha256") != adapter_model_sha256 or r.get("adapter_config_sha256") != adapter_config_sha256:
        probs.append("the batch probe evaluated a different adapter than the one about to be evaluated")
    rec_h = r.get("script_sha256") or {}
    for n, h in hashes_now.items():
        if rec_h.get(n) != h:
            probs.append(f"{n} changed since the batch probe: the probe did not test this code")
    return probs


PROBE_SCRIPTS = ("eval_r2_plan.py", "r2_lm_eval_entry.py", "r2_eval_batch_probe.py")
