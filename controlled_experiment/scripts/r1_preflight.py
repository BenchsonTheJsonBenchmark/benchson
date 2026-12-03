#!/usr/bin/env python3
"""R1 preflight. Two subcommands; neither trains, downloads or deletes anything, and neither writes outside --out-dir (new) / --json (new).

  prepare  (BGU CPU node, training env)  Read the pinned inputs (sha256 checked), build the R1 split with r1_plan.build_split, re-check every invariant (split_problems), tokenize all
           7,000 rows with the ORIGINAL tokenize_and_mask and compare class counts with the committed analysis (3K, new 4K, combined 7K), read the REAL Trainer sampler order for 3 epochs of the
           R1 train set (CPU, dummy model, no weights) and predict where the zero-target correction can trigger. Writes <out-dir>/r1_train_<N>.jsonl, r1_manifest.json,
           r1_row_manifest.tsv, r1_excluded_rows.tsv (new directory only).
  check    (also at job start, add --gpu inside the GPU allocation)  Re-verify the manifest, the data file, the original script, the snapshot, the environment and optionally the GPU.

  python r1_preflight.py prepare --sources-dir r1_sources --snapshot-dir $SNAP --token-stats controlled_experiment/results/token_analysis/token_stats.json --out-dir r1_inputs_v1
  python r1_preflight.py check --inputs-dir r1_inputs_v1 [--gpu]
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r0_plan as R  # noqa: E402
import r0_preflight as RP  # noqa: E402
import r1_plan as Q  # noqa: E402
import r1_smoke as RS  # noqa: E402
import smoke_plan as P  # noqa: E402
import smoke_preflight as PF  # noqa: E402

TRAIN_LORA = RP.TRAIN_LORA
SCRIPTS = ("r1_plan.py", "r1_preflight.py", "run_r1.py", "r1_trainer.py", "r1_smoke.py", "r0_plan.py", "r0_preflight.py", "run_r0.py", "r0_trainer.py", "smoke_plan.py", "smoke_trainer.py",
           "zero_safe_core.py", "zero_safe_trainer.py", "run_train_lora.py", "analyze_tokens.py")


def _sha_block(lines):
    return hashlib.sha256(b"".join(l + b"\n" for l in lines)).hexdigest()


def prepare(a):
    import analyze_tokens as AT
    probs = [p for p in P.snapshot_problems(a.snapshot_dir) if "weight" not in p]
    probs += R.original_source_problems(open(TRAIN_LORA, encoding="utf-8").read())
    if P.sha256_file(TRAIN_LORA) != P.ORIGINAL_TRAIN_SHA256:
        probs.append("original train_lora.py sha256 differs")
    if probs:
        raise SystemExit("R1 PREPARE STOPPED:\n  " + "\n  ".join(probs))
    try:
        rows7, render3, test_hashes = Q.load_sources(Q.source_paths(a.sources_dir))
        res = Q.build_split(rows7, render3, test_hashes)
    except P.SmokeError as e:
        raise SystemExit(f"R1 PREPARE STOPPED: {e}")
    sp = Q.split_problems(res, rows7, test_hashes)
    if sp:
        raise SystemExit("R1 PREPARE STOPPED: split invariants violated:\n  " + "\n  ".join(sp))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.snapshot_dir, local_files_only=True)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    tids = tok.encode(AT.RESPONSE_TEMPLATE, add_special_tokens=False)
    prov = AT.tokenizer_provenance(tok, P.MODEL, P.REVISION)
    if prov["chat_template_sha256"] != P.CHAT_TEMPLATE_SHA256:
        raise SystemExit("chat template differs from the analysed tokenizer")
    table = []
    for i, r in enumerate(rows7):
        m = AT.measure(r["render"], tok, tids, P.MAX_LEN)
        table.append({"index": i, "task": m["task"], "class": m["class"], "seq_len": m["seq_len"], "retained": m["retained"], "origin": r["origin"]})
    with open(a.token_stats) as f:
        stats = json.load(f)["results"]
    cp = Q.class_problems_7k(table, stats)
    if cp:
        raise SystemExit("R1 PREPARE STOPPED: token statistics differ from the committed analysis:\n  " + "\n  ".join(cp))
    train_ret = [table[i]["retained"] for i in res["train_idx"]]
    val_ret = [table[i]["retained"] for i in res["val_idx"]]
    steps = Q.steps_for(res["n_train"])
    orders = RP.probe_orders(res["n_train"], Q.EPOCHS)
    pred = R.predict_events(train_ret, orders, val_ret)
    if pred["optimizer_steps"] != steps["total_steps"]:
        raise SystemExit(f"predicted {pred['optimizer_steps']} optimizer steps, expected {steps['total_steps']}")
    import accelerate, torch, transformers
    os.mkdir(a.out_dir)
    name = f"r1_train_{len(res['lines'])}.jsonl"
    data_path = os.path.join(a.out_dir, name)
    with open(data_path, "xb") as f:
        for l in res["lines"]:
            f.write(l + b"\n")
    lines = res["lines"]
    role = {}
    for i in res["r0_train"]:
        role[i] = ("train", "r0_train")
    for i in res["new_train"]:
        role[i] = ("train", "new_train")
    for i in res["r0_val"]:
        role[i] = ("val", "r0_val")
    for i in res["forced_val"]:
        role[i] = ("val", "new_val_forced")
    for i in res["extension_val"]:
        role[i] = ("val", "new_val_extension")
    rows_tsv = os.path.join(a.out_dir, "r1_row_manifest.tsv")
    with open(rows_tsv, "x") as f:
        f.write("file_row\tsplit\trole\ttask\tsource_line\torigin\ttier\tschema_content_sha256\tclass\tretained_tokens\trendered_line_sha256\n")
        for k, i in enumerate(res["train_idx"] + res["val_idx"]):
            r = rows7[i]
            f.write("\t".join(map(str, (k, role[i][0], role[i][1], r["task"], r["line"], r["origin"], Q.tier(r["row"]), res["schema_hash"][i], table[i]["class"], table[i]["retained"],
                                        hashlib.sha256(r["render"]).hexdigest()))) + "\n")
    ex_tsv = os.path.join(a.out_dir, "r1_excluded_rows.tsv")
    with open(ex_tsv, "x") as f:
        f.write("task\tsource_line\treason\tschema_content_sha256\n")
        for i, why in res["excluded"]:
            f.write(f"{rows7[i]['task']}\t{rows7[i]['line']}\t{why}\t{res['schema_hash'][i]}\n")
    by = lambda idx: dict(sorted(Counter(f"{table[i]['task']}/{table[i]['class']}" for i in idx).items()))   # noqa: E731
    summary = Q.split_summary(res, rows7)
    manifest = {"schema_version": 1, "purpose": "R1 = controlled scale-only experiment: R0's training rows + new rows; every non-data setting is R0's",
                "model": P.MODEL, "revision": P.REVISION, "data_file": name, "data_sha256": P.sha256_file(data_path), "epochs": Q.EPOCHS,
                "n_train": res["n_train"], "n_val": res["n_val"], **steps, "split_summary": summary,
                "r0_train_rows_included": Q.R0_N_TRAIN, "r0_val_rows_included": Q.R0_N_VAL,
                "r0_train_rows_sha256": _sha_block(lines[:Q.R0_N_TRAIN]), "r0_val_rows_sha256": _sha_block(lines[res["n_train"]:res["n_train"] + Q.R0_N_VAL]),
                "ab_split_used": False, "test_rows_used": False, "new_rows_used": len(res["new_train"]) + len(res["forced_val"]) + len(res["extension_val"]),
                "split_rule": Q.__doc__.split("Split rule", 1)[1].split('"""')[0].strip(), "differences_from_r0": list(Q.DIFFERENCES_FROM_R0),
                "pinned_inputs": {"render_3k_sha256": Q.RENDER_3K_SHA256, "render_7k_sha256": Q.RENDER_7K_SHA256, "release_train_sha256": Q.RELEASE_TRAIN_SHA256,
                                  "test_sha256": Q.TEST_SHA256, "row_origin_sha256": Q.ROW_ORIGIN_SHA256},
                "row_manifest_sha256": P.sha256_file(rows_tsv), "excluded_rows_sha256": P.sha256_file(ex_tsv),
                "class_counts": {"train": by(res["train_idx"]), "val": by(res["val_idx"]), "all_7000": dict(Counter(r["class"] for r in table))},
                "supervised_tokens": {"train_per_epoch": pred["train_supervised_per_epoch"], "val": pred["eval_supervised"], "r0_train_per_epoch": 231477, "r0_val": 21452},
                "prediction": pred, "sampler_orders_sha256": [hashlib.sha256(json.dumps(o).encode()).hexdigest() for o in orders],
                "tokenizer": {"chat_template_sha256": prov["chat_template_sha256"], "revision_verified_by_snapshot_dir": prov.get("revision_verified_by_snapshot_dir")},
                "probe_versions": {"torch": torch.__version__, "transformers": transformers.__version__, "accelerate": accelerate.__version__},
                "original_train_lora_sha256": P.ORIGINAL_TRAIN_SHA256,
                "script_sha256": {n: P.sha256_file(os.path.join(HERE, n)) for n in SCRIPTS if os.path.exists(os.path.join(HERE, n))}}
    mp = Q.manifest_problems(manifest, manifest["data_sha256"]) + Q.data_file_problems(lines, manifest)
    if mp:
        raise SystemExit("R1 PREPARE STOPPED: manifest self-check failed:\n  " + "\n  ".join(mp))
    P.write_json_exclusive(os.path.join(a.out_dir, "r1_manifest.json"), manifest)
    c = pred["counters"]
    print(f"R1 inputs written to {a.out_dir}: train {res['n_train']} / val {res['n_val']}, {steps['steps_per_epoch']} steps per epoch, {steps['total_steps']} total (R0: 507)")
    print(f"supervised tokens per epoch: R1 {pred['train_supervised_per_epoch']} (R0 231477); validation {pred['eval_supervised']} (R0 21452)")
    print(f"classes (train): {by(res['train_idx'])}")
    print(f"PREDICTED correction events: zero-target windows {pred['zero_windows']}, train micro-batches without targets {c['train_microbatches_without_targets']}, "
          f"eval batches without targets per evaluation {sum(1 for v in pred['eval_batch_supervised'] if v == 0)} of {len(pred['eval_batch_supervised'])}")
    print("corrected protocol can trigger:", pred["corrected_protocol_can_trigger"])


def run_checks(inputs_dir, snapshot, gpu, mode="full", parent_inputs_dir=None):
    """mode "full": the full R1 inputs (6250 / 695 rows, 1173 steps; a smoke manifest is refused). mode "smoke": the bounded smoke inputs made by `r1_smoke.py prepare-smoke`
    (a full manifest is refused); with parent_inputs_dir every smoke row is also proved byte-identical to the parent R1 row it was taken from."""
    if mode not in ("full", "smoke"):
        raise ValueError(f"unknown mode {mode!r}")
    checks = []
    manifest_path = os.path.join(inputs_dir, "r1_manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    data_path = os.path.join(inputs_dir, manifest["data_file"])
    have = os.path.isfile(data_path)
    sha = P.sha256_file(data_path) if have else "missing"
    if mode == "full":
        probs = Q.manifest_problems(manifest, sha) + RS.full_manifest_problems(manifest)
        probs += Q.data_file_problems(P._lines(data_path), manifest) if have else [f"missing {data_path}"]
        checks.append(P.check("R1 data file: sha256, row count, 90/10 split equals the manifest, R0's 2700 train and 300 validation rows unchanged, test/A-B unused, FULL size (not smoke)", not probs, "; ".join(probs)))
        for k in ("row_manifest_sha256", "excluded_rows_sha256"):
            fn = "r1_row_manifest.tsv" if k.startswith("row") else "r1_excluded_rows.tsv"
            p = os.path.join(inputs_dir, fn)
            checks.append(P.check(f"{fn} unchanged since prepare", os.path.isfile(p) and P.sha256_file(p) == manifest.get(k), ""))
    else:
        probs = RS.smoke_manifest_problems(manifest, sha)
        parent_lines = None
        if parent_inputs_dir:
            _, parent_sha, parent_lines, pprobs = RS._load_parent(parent_inputs_dir)
            probs += pprobs
            if parent_sha != (manifest.get("parent") or {}).get("manifest_sha256"):
                probs.append("the parent R1 manifest is not the one this smoke was made from")
        else:
            probs.append("--parent-inputs-dir is required in smoke mode")
        probs += RS.smoke_data_problems(P._lines(data_path), manifest, parent_lines) if have else [f"missing {data_path}"]
        checks.append(P.check("R1 SMOKE data file: bounded size, no overrides, rows byte-identical to the parent R1 rows, test/A-B unused, sha256 equals the manifest", not probs, "; ".join(probs)))
    sp = R.original_source_problems(open(TRAIN_LORA, encoding="utf-8").read()) if os.path.exists(TRAIN_LORA) else ["original train_lora.py missing"]
    checks.append(P.check("original train_lora.py: every protocol assumption verified in the code", not sp, "; ".join(sp)))
    checks.append(P.check("original train_lora.py sha256", os.path.exists(TRAIN_LORA) and P.sha256_file(TRAIN_LORA) == P.ORIGINAL_TRAIN_SHA256, ""))
    pred = manifest.get("prediction", {})
    checks.append(P.check(f"prediction covers {manifest['epochs']} epochs / {manifest['total_steps']} steps", pred.get("optimizer_steps") == manifest["total_steps"] and len(pred.get("per_epoch", [])) == manifest["epochs"], ""))
    expected, uprobs = RS.effective_script_hashes(manifest, P.sha256_file(manifest_path), RS.load_update(inputs_dir) if mode == "full" else None)
    drift = [n for n, h in expected.items() if os.path.exists(os.path.join(HERE, n)) and P.sha256_file(os.path.join(HERE, n)) != h]
    checks.append(P.check("scripts unchanged since `prepare` (or since the validated, recorded script update; r1_plan.py never)", not drift and not uprobs, f"changed: {drift}; {uprobs}"))
    probs = P.snapshot_problems(snapshot)
    checks.append(P.check("model snapshot complete in the local cache (pinned revision, all shards structurally complete)", not probs, "; ".join(probs)))
    checks.append(P.check("progress bars disabled", os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1" and os.environ.get("TQDM_DISABLE") == "1", ""))
    checks.append(P.check("offline mode", os.environ.get("HF_HUB_OFFLINE") == "1", ""))
    out = {"versions": None, "gpu": None}
    if gpu:
        out["versions"], out["gpu"] = PF.collect_versions(), PF.collect_gpu_facts()
        checks += P.version_checks(out["versions"]) + P.gpu_checks(out["gpu"])
    return manifest, checks, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--sources-dir", required=True)
    p.add_argument("--snapshot-dir", default=None)
    p.add_argument("--token-stats", required=True)
    p.add_argument("--out-dir", required=True)
    c = sub.add_parser("check")
    c.add_argument("--inputs-dir", required=True)
    c.add_argument("--snapshot-dir", default=None)
    c.add_argument("--gpu", action="store_true")
    c.add_argument("--mode", choices=("full", "smoke"), default="full")
    c.add_argument("--parent-inputs-dir", default=None, help="smoke mode: the full R1 inputs the smoke rows were taken from")
    c.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "prepare":
        a.snapshot_dir = a.snapshot_dir or PF.default_snapshot_dir()
        prepare(a)
        return
    _, checks, facts = run_checks(a.inputs_dir, a.snapshot_dir or PF.default_snapshot_dir(), a.gpu, a.mode, a.parent_inputs_dir)
    for ch in checks:
        print(("PASS " if ch["ok"] else "FAIL ") + ch["name"] + (f"  [{ch['detail']}]" if ch["detail"] and not ch["ok"] else ""))
    ok = all(ch["ok"] for ch in checks)
    if a.json:
        P.write_json_exclusive(a.json, {"checks": checks, "ok": ok, **facts})
    print("R1 PREFLIGHT", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
