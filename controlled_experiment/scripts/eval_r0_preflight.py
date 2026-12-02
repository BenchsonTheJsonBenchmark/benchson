"""R0 evaluation preflight. CPU only, no weights, no network, no lm-eval import unless --load-tasks. Never writes outside --out-dir, never touches originals.

  prepare : run every static check, derive the local task directory (TEST split only) and write prepare.json.
  check   : re-verify a previously prepared directory (derived files unchanged, originals unchanged).
Exit 0 = every essential check passed; 2 = a check failed.
"""
import argparse
import json
import os
import sys

import smoke_plan as P
import eval_r0_plan as E

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def paths(repo=REPO):
    d = os.path.join(repo, "data_published", E.PUBLISHED_REVISION[:12])
    return {"repo": repo, "tasks_src": os.path.join(repo, "lm_eval_tasks"), "utils": os.path.join(repo, "lm_eval_tasks", "utils.py"),
            "ref": {n: os.path.join(repo, "original_training", "reference", f"results_{n}.json") for n in ("base", "v2", "alora")},
            "manifest": os.path.join(d, "published_manifest.json"), "test": {f: os.path.join(d, "original_files", f, "test.jsonl") for f in E.FAMILIES}}


def default_snapshot_dir():
    """<HF hub cache>/models--ibm-granite--granite-4.1-3b/snapshots/<pinned revision>. Stdlib only; same resolution order as huggingface_hub (HF_HUB_CACHE, HF_HOME/hub, ~/.cache/huggingface/hub).
    The R0 adapter's base_model_name_or_path shows training read exactly this location."""
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    return os.path.join(hub, "models--" + P.MODEL.replace("/", "--"), "snapshots", P.REVISION)


def refs_problems(snapshot_dir, pin_revision=False):
    """Offline loading of pretrained=<hub id> (June's model_args) resolves revision 'main' through refs/main. If it is absent or points elsewhere, loading fails or silently uses another snapshot."""
    ref = os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(snapshot_dir))), "refs", "main")
    try:
        got = E._read(ref).strip()
    except OSError:
        got = None
    if got == P.REVISION:
        return []
    if pin_revision:
        return []
    return [f"refs/main is {got!r}, not the pinned revision (offline loading of the hub id would fail or use another snapshot); rerun with --pin-revision, a documented deviation"]


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def static_checks(repo=REPO, adapter_dir=None, snapshot_dir=None, out_dirs=(), pin_revision=False):
    """Returns (checks, facts). Each check = {name, ok, detail}. Missing original artifacts are reported, never replaced by guesses."""
    p = paths(repo)
    checks, facts = [], {}
    missing = [x for x in list(p["ref"].values()) + [p["manifest"], p["utils"]] + list(p["test"].values()) if not os.path.isfile(x)]
    checks.append(P.check("all original artifacts present (June results x3, published manifest, utils.py, 3 test files)", not missing, "missing: " + ", ".join(missing)))
    if missing:
        return checks, facts
    ref = {k: _load(v) for k, v in p["ref"].items()}
    june = ref["v2"]
    probs = E.baseline_problems(june)
    checks.append(P.check("June v2 headline recomputed from per-tier counts equals the README (0.684 / 0.474 / 0.772 / 0.806)", not probs, "; ".join(probs)))
    facts["baseline_v2"] = E.june_baseline(june)
    facts["baseline_base"] = E.june_baseline(ref["base"])
    facts["baseline_alora"] = E.june_baseline(ref["alora"])
    th = [ref[k]["task_hashes"] for k in ("base", "v2", "alora")]
    checks.append(P.check("task_hashes identical across the June base / v2 / aLoRA runs (docs and prompts independent of the adapter)", th[0] == th[1] == th[2], ""))
    probs = E.protocol_problems(E.june_protocol(june))
    checks.append(P.check("June protocol matches the repo YAML (greedy, 2048 new tokens, 4x newline stop, 0-shot, test split, bf16, pinned revision, batch 8, no --limit)", not probs, "; ".join(probs)))
    utils_src = E._read(p["utils"])
    probs = E.embedded_code_problems(june, utils_src)
    checks.append(P.check("doc_to_text / doc_to_target / process_results embedded in June's results equal lm_eval_tasks/utils.py (21 tasks)", not probs, "; ".join(probs[:3])))
    for fam in E.FAMILIES:
        probs = E.yaml_generation_problems(E._read(os.path.join(p["tasks_src"], f"benchson_{fam}.yaml")))
        checks.append(P.check(f"benchson_{fam}.yaml carries the original generation settings", not probs, "; ".join(probs)))
    jn = {t: v["effective"] for t, v in june["n-samples"].items()}
    probs = E.data_problems(p["test"], jn, _load(p["manifest"]))
    checks.append(P.check("TEST split only: 3 x 150 rows, sha256 = published manifest, tier counts = June n-samples", not probs, "; ".join(probs)))
    facts["test_sha256"] = {f: P.sha256_file(p["test"][f]) for f in E.FAMILIES}
    facts["tier_sources"] = E.source_of_tiers({f: [json.loads(l) for l in E.sha_lines(p["test"][f])] for f in E.FAMILIES})
    facts["hard_tasks"] = E.hard_tasks()
    if adapter_dir:
        probs = E.adapter_problems(adapter_dir, out_dirs)
        checks.append(P.check("adapter: plain LoRA of the original recipe, complete safetensors, pinned base revision, outside every output directory", not probs, "; ".join(probs)))
        if not probs:
            facts["adapter_sha256"] = E.adapter_snapshot(adapter_dir)
    if snapshot_dir:
        probs = P.snapshot_problems(snapshot_dir)
        checks.append(P.check("base model snapshot complete in the local HF cache (pinned revision)", not probs, "; ".join(probs)))
        if not probs:
            probs = refs_problems(snapshot_dir, pin_revision)
            checks.append(P.check("HF cache refs/main points to the pinned revision (or --pin-revision is used)", not probs, "; ".join(probs)))
    return checks, facts


def _leaf_tasks(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_leaf_tasks(v))
        else:
            out[str(k)] = v
    return out


def resolve_tasks_check(tm, tasks_dir, expected_counts):
    """What `lm_eval` does before generating anything: build the 21 tier tasks (imports every !function, loads the local TEST json, applies the tier filter) and count the docs.
    A missing module, an unloadable dataset or a wrong tier filter fails here, on CPU, instead of inside the GPU job."""
    name = "lm-eval builds the 21 tier tasks from the derived directory: functions import, local TEST json loads, per-tier doc counts equal June's n-samples"
    try:
        from lm_eval.tasks import get_task_dict
        leaves = _leaf_tasks(get_task_dict(["benchson_tiers"], tm))
        got = {}
        for t, task in leaves.items():
            docs = getattr(task, "eval_docs", None)
            got[t] = len(docs) if docs is not None else None
    except Exception as e:                                               # noqa: BLE001
        return P.check(name, False, f"{type(e).__name__}: {e}")
    probs = []
    if sorted(got) != sorted(E.all_tasks()):
        probs.append(f"tasks built: {len(got)}, expected the 21 benchson_<family>_<tier> tasks")
    if expected_counts:
        bad = {t: (got.get(t), n) for t, n in expected_counts.items() if got.get(t) != n}
        if bad:
            probs.append("doc counts differ (built, June): " + ", ".join(f"{t} {a} vs {b}" for t, (a, b) in sorted(bad.items())[:4]))
    return P.check(name, not probs, "; ".join(probs))


def runtime_checks(load_tasks=False, gpu=False, tasks_dir=None, require_runtime=False, snapshot_dir=None, expected_counts=None):
    checks = []
    env_ok = os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("HF_DATASETS_OFFLINE") == "1"
    checks.append(P.check("offline mode (HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1): nothing can be downloaded", env_ok, ""))
    try:
        import importlib.metadata as md
        v = md.version("lm_eval")
        checks.append(P.check(f"lm_eval == {E.LM_EVAL_VERSION} (June's version)", v == E.LM_EVAL_VERSION, f"found {v}"))
    except Exception as e:                                                   # noqa: BLE001 - absence is a reported finding
        checks.append(P.check(f"lm_eval == {E.LM_EVAL_VERSION}", False, f"not importable: {e!r}"))
    for mod in ("jsonschema", "deepdiff"):
        try:
            import importlib.metadata as md
            checks.append(P.check(f"{mod} installed (June's version unrecorded)", True, md.version(mod)))
        except Exception as e:                                               # noqa: BLE001
            checks.append(P.check(f"{mod} installed", False, repr(e)))
    if load_tasks and tasks_dir:
        try:
            from lm_eval.tasks import TaskManager
            tm = TaskManager(include_path=tasks_dir)
            want = set(E.all_tasks()) | {"benchson_tiers", "benchson_hard"}
            have = set(getattr(tm, "all_tasks", None) or getattr(tm, "task_index", {}))
            checks.append(P.check("lm-eval resolves benchson_tiers and its 21 tasks from the derived directory", bool(have) and want <= have, f"missing {sorted(want - have)[:3]}" if have else "TaskManager exposes neither all_tasks nor task_index"))
            checks.append(resolve_tasks_check(tm, tasks_dir, expected_counts))
        except Exception as e:                                               # noqa: BLE001
            checks.append(P.check("lm-eval task loading", False, repr(e)))
    if snapshot_dir:
        try:
            import hashlib
            from transformers import AutoTokenizer
            tpl = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True).chat_template
            probs = E.template_problems(tpl) if isinstance(tpl, str) else ["tokenizer has no string chat_template"]
            checks.append(P.check("tokenizer loaded offline from the snapshot: chat template sha256 equals June's", not probs, "; ".join(probs) + (f" (got {hashlib.sha256(tpl.encode()).hexdigest()})" if isinstance(tpl, str) and probs else "")))
        except Exception as e:                                               # noqa: BLE001
            checks.append(P.check("tokenizer chat template check", False, repr(e)))
    if gpu:
        try:
            import torch
            ok = torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
            kernel = False
            if ok:                                                            # a real kernel launch: a torch build without this GPU's architecture fails here, not 10 minutes into the run
                kernel = float((torch.ones(4, device="cuda:0", dtype=torch.bfloat16) * 2).sum().item()) == 8.0
            checks.append(P.check("one CUDA device with bf16, and a bf16 kernel runs on it", ok and kernel,
                                  f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}, capability {torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None}, "
                                  f"torch {torch.__version__}, arch_list {torch.cuda.get_arch_list()}"))
        except Exception as e:                                               # noqa: BLE001
            checks.append(P.check("CUDA check", False, repr(e)))
    for c in checks:
        c["essential"] = bool(require_runtime) or c["name"].startswith(("one CUDA", "CUDA check"))
    return checks


def prepare(out_dir, repo=REPO, adapter_dir=None, snapshot_dir=None, pin_revision=False, **rt):
    out_dir = os.path.abspath(out_dir)
    checks, facts = static_checks(repo, adapter_dir, snapshot_dir, out_dirs=(out_dir,), pin_revision=pin_revision)
    p = paths(repo)
    ok_static = all(c["ok"] for c in checks)
    derived = None
    if ok_static:
        os.makedirs(out_dir, exist_ok=True)
        derived = os.path.join(out_dir, "tasks")
        try:
            table = E.derive_task_dir(p["tasks_src"], derived, p["test"])
        except (P.SmokeError, OSError) as e:
            checks.append(P.check("derived task directory could be created", False, str(e)))
            derived = None
        else:
            probs = E.derived_problems(p["tasks_src"], derived, table)
            checks.append(P.check("derived task directory differs from lm_eval_tasks only in the 3 dataset blocks (hub -> local TEST json) plus one added byte-identical copy of utils.py in tiers/", not probs, "; ".join(probs)))
            facts["derived_files"] = table
            facts["function_references"] = len(E.function_references(derived))
            probs = E.function_reference_problems(derived)
            checks.append(P.check("every !function / include in the derived task directory resolves to an existing file that defines the function (lm-eval 0.4.x rule: <yaml dir>/<module>.py)", not probs, "; ".join(probs[:3])))
    expected = {t: v["n"] for t, v in facts["baseline_v2"]["per_task"].items()} if "baseline_v2" in facts else None
    checks += runtime_checks(tasks_dir=derived, snapshot_dir=snapshot_dir, expected_counts=expected, **rt)
    report = {"ok": all(c["ok"] for c in checks if c.get("essential", True)), "checks": checks, "facts": facts, "tasks_dir": derived, "repo": repo}
    if os.path.isdir(out_dir):
        with open(os.path.join(out_dir, "prepare.json"), "x") as f:
            json.dump(report, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--out-dir", required=True, help="must not contain prepare.json yet (a fresh directory)")
    a.add_argument("--adapter-dir")
    a.add_argument("--snapshot-dir")
    a.add_argument("--default-snapshot", action="store_true", help="use the HF cache location resolved from HF_HUB_CACHE / HF_HOME / ~/.cache (never downloads)")
    a.add_argument("--pin-revision", action="store_true", help="accept a missing or different refs/main; the run must then use --pin-revision as well")
    a.add_argument("--load-tasks", action="store_true")
    a.add_argument("--gpu", action="store_true")
    a.add_argument("--require-runtime", action="store_true", help="BGU: missing lm_eval 0.4.10 / offline env / jsonschema / deepdiff become failures")
    a.add_argument("--repo", default=REPO)
    c = sub.add_parser("check")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--repo", default=REPO)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        snap = args.snapshot_dir or (default_snapshot_dir() if args.default_snapshot else None)
        rep = prepare(args.out_dir, args.repo, args.adapter_dir, snap, args.pin_revision, load_tasks=args.load_tasks, gpu=args.gpu, require_runtime=args.require_runtime)
    else:
        rep0 = _load(os.path.join(args.out_dir, "prepare.json"))
        p = paths(args.repo)
        probs = E.derived_problems(p["tasks_src"], rep0["tasks_dir"], rep0["facts"]["derived_files"])
        checks, _ = static_checks(args.repo)
        checks.append(P.check("prepared task directory still intact", not probs, "; ".join(probs)))
        rep = {"ok": all(c["ok"] for c in checks), "checks": checks}
    for c in rep["checks"]:
        print(("PASS " if c["ok"] else ("FAIL " if c.get("essential", True) else "WARN ")) + c["name"] + ("" if c["ok"] or not c["detail"] else f"  -> {c['detail']}"))
    print("EVAL PREFLIGHT OK" if rep["ok"] else "EVAL PREFLIGHT FAILED")
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
