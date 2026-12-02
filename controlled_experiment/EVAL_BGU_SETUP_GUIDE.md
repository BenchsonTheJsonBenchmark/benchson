# R0 evaluation: BGU setup and preflight guide

Scope: transfer, isolated environment, CPU checks, preflight job, small smoke. It does NOT start the full evaluation.
Evidence labels: [V] verified from files or the adapter config, [I] inferred, [U] unverified: confirm with the read-only commands below before acting.
Nothing here modifies `~/.venvs/benchson-train`, the R0 adapter, existing run directories, or downloads model weights. Every command that creates something uses a new path and fails if it exists.

## 0. Corrections made to the evaluation code (before this guide)
1. Offline loading by hub id needs `refs/main` in the HF cache. June used `revision=main`; training read the cache snapshot directly [V, adapter_config `base_model_name_or_path`]. `refs/main` was never checked. Now checked; if absent or different, the preflight fails and `PIN_REVISION=1` (documented deviation) is the way out.
2. The cache snapshot was only checked when `SNAPSHOT_DIR` was given. The runner now always checks the default cache location (HF_HUB_CACHE, then HF_HOME/hub, then ~/.cache/huggingface/hub).
3. The chat-template check read `tokenizer_config.json` only; the template may live in `chat_template.jinja`. It now loads the tokenizer offline from the snapshot and hashes `tokenizer.chat_template`.
4. The preflight Slurm job skipped the GPU check. It now runs it, including a real bf16 kernel launch, so a torch build lacking sm_120 fails in the 20-minute job and not inside the smoke.
5. `TaskManager.all_tasks` was assumed (lm-eval 0.4.10 API unverified [U]); falls back to `task_index`.
6. The sbatch samples GPU memory/utilisation every 30 s to `~/ibm-benchson/eval_runs/gpu-<run-id>.csv` (evidence for the resource estimate).

## 1. Facts that shape the environment
- lm-eval 0.4.10 (released 2026-01-27) is the June version [V results_v2.json]. Since 0.4.10 the base package no longer installs torch/transformers; the `[hf]` extra does (release notes). Therefore install torch/transformers/peft/accelerate FIRST at the pinned versions and install `lm_eval==0.4.10` WITHOUT extras, so pip cannot replace torch. [I from release notes; the dry-run below is the proof]
- June evaluation: transformers 5.9.0, torch 2.6.0+cu124, Python 3.12.11, A100 [V]. BGU: RTX PRO 6000 (sm_120) needs a cu128 torch. The training env has torch 2.9.1+cu128, transformers 5.9.0, peft 0.19.1, accelerate 1.16.0, Python 3.13.18 [V from the R0 preflight constants]. The evaluation env copies those versions and adds lm_eval 0.4.10. The torch/Python/GPU difference from June is unavoidable and is logged.
- jsonschema and deepdiff affect scoring; June's versions are unrecorded [U]. The repo's `uv.lock` resolves jsonschema 4.26.0 and deepdiff 9.1.0 [V in uv.lock]; the guide pins those and records them. That is the best available evidence, not proof of June's versions.
- lm-eval 0.4.10 supports the old CLI form without the `run` subcommand (release notes) [I]; June's run used the same flags [V].
- Python 3.13 compatibility of every lm-eval 0.4.10 dependency is [U]. The dry-run in section B2 decides. If it fails, ask for a Python 3.12 interpreter (`which python3.12`) and recreate the new venv with it; do not touch benchson-train.

## A. Mac: transfer only what the evaluation needs

Files (44): the 4 scripts, the sbatch, the test file, the protocol doc, 3 June result JSONs, the published manifest, the 3 TEST files, and all 30 files of `lm_eval_tasks/`. No train data, no `original_training/scripts`, no results from other runs.

```bash
cd /Users/bar/PycharmProjects/benchson
BGU=<the ssh target you already use for BGU>        # not assumed here
LIST=/tmp/eval_root_files.txt
{
  printf '%s\n' controlled_experiment/scripts/{smoke_plan,eval_r0_plan,eval_r0_preflight,run_eval_r0}.py \
    controlled_experiment/slurm/eval_r0.sbatch controlled_experiment/tests/test_eval_r0_plan.py \
    controlled_experiment/EVAL_R0_PROTOCOL.md controlled_experiment/EVAL_BGU_SETUP_GUIDE.md \
    original_training/reference/results_{base,v2,alora}.json \
    data_published/7962b0947f7d/published_manifest.json \
    data_published/7962b0947f7d/original_files/{create,fix,modify}/test.jsonl
  find lm_eval_tasks -type f -not -path '*/__pycache__/*' -not -name '.DS_Store' | sort
} > "$LIST"
wc -l "$LIST"                                         # expect 45 (the guide itself adds one)
while read -r f; do [ -f "$f" ] || echo "MISSING $f"; done < "$LIST"     # expect no output
grep -E '/train\.jsonl|/validation\.jsonl|checkpoint|\.safetensors' "$LIST" || echo "no train/validation data or weights in list"
shasum -a 256 $(cat "$LIST") > /tmp/eval_root.sha256
git rev-parse HEAD; git status --short controlled_experiment lm_eval_tasks | head -20   # record: new files are untracked, the hashes are the record
```

Transfer (fails if the target exists; creates it empty first):

```bash
ssh "$BGU" 'set -e; [ ! -e ~/ibm-benchson/eval_root ] || { echo "eval_root already exists"; exit 1; }; mkdir -p ~/ibm-benchson/eval_root'
COPYFILE_DISABLE=1 tar -cf - -T "$LIST" | ssh "$BGU" 'tar -xf - -C ~/ibm-benchson/eval_root'
scp /tmp/eval_root.sha256 "$BGU":ibm-benchson/eval_root/eval_root.sha256
ssh "$BGU" 'cd ~/ibm-benchson/eval_root && sha256sum -c eval_root.sha256 | grep -vc ": OK$"; find . -type f | wc -l'
```
Expect `0` (no non-OK lines) and `46` files (45 + the sha file). Any other number: stop.

## B. BGU: read-only inspection first (no assumptions about paths)

```bash
cd ~/ibm-benchson
ls; ls ~/.venvs
HUB=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}; echo "HUB=$HUB"
M=$HUB/models--ibm-granite--granite-4.1-3b
ls -la $M $M/refs $M/snapshots; cat $M/refs/main 2>&1; echo
ls -laL $M/snapshots/c0650403e44e78ec0262dab1c90914c65b196c4e | head -30
ADAPTER=$HOME/ibm-benchson/r0_runs/r0-24563938-r0/train_output
ls -la $ADAPTER
sha256sum $ADAPTER/adapter_model.safetensors $ADAPTER/checkpoint-507/adapter_model.safetensors
(cd $ADAPTER && sha256sum $(find . -maxdepth 1 -type f | sort)) > ~/ibm-benchson/r0_adapter_before_eval.sha256
cat ~/ibm-benchson/r0_adapter_before_eval.sha256
readlink -f ~/.venvs/benchson-train/bin/python; ~/.venvs/benchson-train/bin/python -V
which python3.12 python3.13 2>&1
```
Read the output before continuing:
- `refs/main` must print `c0650403e44e78ec0262dab1c90914c65b196c4e`. If missing or different: use `PIN_REVISION=1` in every sbatch call below and record it as a deviation (do not edit the cache).
- Snapshot must list `config.json`, `tokenizer.json`, `tokenizer_config.json` and the weight shards (symlinks into `blobs/`); the preflight verifies their structure.
- The adapter directory must hold `adapter_config.json` and `adapter_model.safetensors`. The two sha256 lines for the top-level and checkpoint-507 weights are expected equal [U: depends on load_best_model_at_end]; if they differ, tell me before evaluating, because "the R0 adapter" is then ambiguous.
- The hash file is the pre-evaluation record; the runner re-hashes the top-level files before and after the run.

## B2. BGU: isolated environment (new venv; benchson-train untouched)

Needs internet from the node you use [U]. If it is blocked, stop; do not work around it.

```bash
PY=$(readlink -f ~/.venvs/benchson-train/bin/python)
[ ! -e ~/.venvs/benchson-eval ] && "$PY" -m venv ~/.venvs/benchson-eval && echo created
source ~/.venvs/benchson-eval/bin/activate
which python; python -V; python -m pip --version        # pip must be >= 22.2 for --dry-run
export PYTHONNOUSERSITE=1

# 1) torch first, same build as the training env. Look at the dry-run before the real install.
python -m pip install --dry-run --extra-index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128" | tail -5
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128"

# 2) everything else pinned; torch must NOT appear in this dry-run
python -m pip install --dry-run transformers==5.9.0 peft==0.19.1 accelerate==1.16.0 lm_eval==0.4.10 jsonschema==4.26.0 deepdiff==9.1.0 2>&1 | tee /tmp/eval_dry.txt | tail -8
grep -iE 'torch|nvidia|triton' /tmp/eval_dry.txt && echo "STOP: pip wants to change torch" || echo "dry-run OK: torch untouched"
```
Only if the last line says `dry-run OK`:

```bash
python -m pip install transformers==5.9.0 peft==0.19.1 accelerate==1.16.0 lm_eval==0.4.10 jsonschema==4.26.0 deepdiff==9.1.0
python -m pip check
python -m pip freeze > ~/ibm-benchson/benchson-eval-freeze.txt
python - <<'PY'
import importlib.metadata as m
for p in ("torch","transformers","peft","accelerate","lm_eval","datasets","jsonschema","deepdiff","numpy"):
    print(p, m.version(p))
PY
deactivate
```
Expected: torch 2.9.1+cu128, transformers 5.9.0, peft 0.19.1, accelerate 1.16.0, lm_eval 0.4.10, jsonschema 4.26.0, deepdiff 9.1.0; `pip check` reports no broken requirements. If the dry-run fails on Python 3.13 or wants another torch/transformers: stop and send me `/tmp/eval_dry.txt`.
(`datasets` and `numpy` come from lm_eval's own requirements and are not pinned; their versions are recorded, June's are unrecorded [U].)

## C. BGU: CPU-only checks (no GPU requested; login node or an interactive CPU allocation as your cluster rules allow)

```bash
cd ~/ibm-benchson/eval_root
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
export HF_DATASETS_CACHE=$HOME/ibm-benchson/eval_prep/datasets_cache; mkdir -p "$HF_DATASETS_CACHE"     # the local-json dataset build writes its Arrow cache here
source ~/.venvs/benchson-eval/bin/activate
python -m unittest discover -s controlled_experiment/tests -p "test_eval_r0_plan.py" 2>&1 | tail -4        # expect OK
python controlled_experiment/scripts/eval_r0_preflight.py prepare \
  --out-dir ~/ibm-benchson/eval_prep/prep-$(date +%Y%m%d-%H%M%S) \
  --adapter-dir "$HOME/ibm-benchson/r0_runs/r0-24563938-r0/train_output" \
  --default-snapshot --load-tasks --require-runtime 2>&1 | cut -c1-230
deactivate
```
(Add `--pin-revision` here only if section B showed refs/main missing.) Each `prepare` needs a fresh `--out-dir`.
Success = every line PASS and `EVAL PREFLIGHT OK`. The lines you must see:
- June headline recomputed = 0.684 / 0.474 / 0.772 / 0.806, task_hashes identical across the 3 June runs, protocol equals the repo YAML, June's embedded scoring code equals `utils.py` (21 tasks).
- TEST split only: 3 x 150 rows, sha256 equals the manifest (create fd00290e..., fix 26cb2ce1..., modify a77be981...), tier counts equal June's `n-samples` (21 tiers, 450 rows).
- Derived task directory differs from `lm_eval_tasks` only in the 3 dataset blocks.
- Adapter: plain LoRA r=16/alpha 32/dropout 0.05, 7 target modules, base revision c0650403, complete safetensors.
- Every `!function` / `include:` in the derived task directory resolves to an existing file defining the function (new; the smoke 24658811 failed on `tiers/utils.py`), and lm-eval builds the 21 tier tasks from the derived directory with June's per-tier doc counts (this one imports every task module and loads the local TEST json, so it is the closest CPU-only rehearsal of what the GPU job does first).
- Snapshot complete, `refs/main` OK, tokenizer chat-template sha256 equals June's, `lm_eval == 0.4.10`, offline env, jsonschema/deepdiff versions printed, lm-eval resolves `benchson_tiers` and its 21 tasks.
Any FAIL: stop, send me the output. The nine published-comparison tasks are Github_medium, Github_hard, schemas x create/fix/modify; the preflight prints them from the June config, and the run scores all 21 tiers and reports the nine separately.

## D. BGU: preflight-only Slurm job (1 GPU, 20 min, no model loaded)

```bash
cd ~/ibm-benchson/eval_root && mkdir -p eval_logs
sbatch --time=00:20:00 --export=ALL,EVAL_PREFLIGHT_ONLY=1 controlled_experiment/slurm/eval_r0.sbatch     # add PIN_REVISION=1 to --export if B required it
squeue -u $USER
```
When finished (`<ID>` = the job id sbatch printed):
```bash
sacct -j <ID> --format=JobID,State,ExitCode,Elapsed
cat eval_logs/r0-eval-<ID>.out | cut -c1-230
grep '"status"' ~/ibm-benchson/eval_runs/eval-r0-<ID>-*/status.json
```
Success: State COMPLETED, ExitCode 0:0, last log lines `PREFLIGHT_ONLY_OK`, the check "one CUDA device with bf16, and a bf16 kernel runs on it" PASS showing an RTX PRO 6000 with capability (12, 0) and `sm_120` in arch_list. If the kernel check fails, the torch build does not support this GPU: stop.

## E. BGU: small smoke (only after D succeeded)

5 rows per task, 21 tasks: 103 rows expected [V computed from June n-samples]. NOT comparable to June.
```bash
cd ~/ibm-benchson/eval_root
sbatch --time=01:00:00 --export=ALL,EVAL_SMOKE_LIMIT=5 controlled_experiment/slurm/eval_r0.sbatch       # PIN_REVISION=1 if needed
```
The 1 h limit is a guess [U]; the point of the smoke is to measure the time. After it finishes:
```bash
R=$(ls -dt ~/ibm-benchson/eval_runs/eval-r0-*-smoke5 | head -1); echo $R
python3 -c "import json;s=json.load(open('$R/status.json'));print(s['status']);[print(('PASS' if c['ok'] else 'FAIL/WARN'),c['name']) for c in s['checks']]"
wc -l $R/predictions.jsonl                    # expect 103
python3 -c "import json;t=set(json.loads(l)['task'] for l in open('$R/predictions.jsonl'));print(len(t),'tasks')"      # expect 21
cat $R/command.json | head -20
(cd ~/ibm-benchson/r0_runs/r0-24563938-r0/train_output && sha256sum -c ~/ibm-benchson/r0_adapter_before_eval.sha256)
sacct -j <ID> --format=JobID,State,Elapsed,MaxRSS,ReqMem; sort -t, -k2 -n ~/ibm-benchson/eval_runs/gpu-*smoke5.csv | tail -2
grep -c Traceback $R/lm_eval.log
```
Success: status `SMOKE_ONLY_COMPLETED`, 103 rows, 21 tasks, adapter hashes `OK`, 0 tracebacks. Then read 3 to 5 predictions by eye (valid JSON, stops before 4 blank lines). Send me status.json, the sacct line and the GPU peak; they replace the unmeasured estimate for the full run.
What the smoke cannot show: (a) that the local test rows equal the Hub rows: only `task_hashes` of the full run prove it (the smoke warns on that check by design); (b) comparability with June.

## F. Stop conditions
Stop and report if: file count/hash mismatch after transfer; refs/main differs and you did not decide on PIN_REVISION; pip dry-run touches torch; `pip check` fails; any FAIL in C or D; any traceback in the smoke; an adapter hash changes (should be impossible; the run would fail with exit 4).
To undo everything created here (your decision, not scripted): `~/.venvs/benchson-eval`, `~/ibm-benchson/eval_root`, `~/ibm-benchson/eval_prep`, `~/ibm-benchson/eval_runs`. Nothing else was written.
