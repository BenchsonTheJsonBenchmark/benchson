#!/usr/bin/env python3
"""R0 preflight. Two subcommands; neither trains, downloads or deletes anything.

  prepare  (BGU CPU node, training env)  Verify the original 3K file and the original script, tokenize all 3000 rows with the ORIGINAL tokenize_and_mask, compare the
           class counts and supervised-token total with the committed analysis, read the REAL Trainer sampler order for 3 epochs (CPU, dummy model, no weights) and predict
           exactly where the zero-target correction can trigger. Writes <out-dir>/r0_train_3000.jsonl (byte-identical copy) and r0_manifest.json (new directory only).
  check    (also run at job start, add --gpu inside the GPU allocation)  Re-verify the inputs, the original script, the snapshot, the environment and optionally the GPU.

  python r0_preflight.py prepare --source smoke_src/prepare_original_3k.jsonl --snapshot-dir $SNAP --token-stats controlled_experiment/results/token_analysis/token_stats.json --out-dir r0_inputs_v1
  python r0_preflight.py check --inputs-dir r0_inputs_v1 [--gpu]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r0_plan as R  # noqa: E402
import smoke_plan as P  # noqa: E402
import smoke_preflight as PF  # noqa: E402

TRAIN_LORA = os.path.abspath(os.path.join(HERE, "..", "..", "original_training", "scripts", "train_lora.py"))
SCRIPTS = ("r0_plan.py", "r0_preflight.py", "run_r0.py", "smoke_plan.py", "smoke_trainer.py", "r0_trainer.py", "zero_safe_core.py", "zero_safe_trainer.py", "run_train_lora.py", "analyze_tokens.py")


def probe_orders(n, epochs):
    """Row order the real Trainer (seed 42, batch 2, GA 8, no data_seed) reads an n-row train set in each epoch (CPU, tiny dummy model)."""
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(1, 1)

        def forward(self, **kw):
            raise RuntimeError("never called")

    def collate(features):
        return {"idx": torch.tensor([f["idx"] for f in features])}

    with tempfile.TemporaryDirectory() as tmp:
        args = TrainingArguments(output_dir=tmp, per_device_train_batch_size=P.PER_DEVICE_BS, gradient_accumulation_steps=P.GRAD_ACC, seed=P.SEED, use_cpu=True,
                                 report_to="none", remove_unused_columns=False, dataloader_num_workers=0, num_train_epochs=epochs)
        trainer = Trainer(model=Dummy(), args=args, train_dataset=Dataset.from_dict({"idx": list(range(n))}), data_collator=collate)
        dl = trainer.get_train_dataloader()
        orders = []
        for e in range(epochs):
            if hasattr(dl, "set_epoch"):
                dl.set_epoch(e)                      # the Trainer does exactly this at the start of every epoch
            orders.append([int(i) for batch in dl for i in batch["idx"]])
    R.check_orders(orders, n)
    return orders


def prepare(a):
    import analyze_tokens as AT
    probs = [p for p in P.snapshot_problems(a.snapshot_dir) if "weight" not in p]
    probs += R.original_source_problems(open(TRAIN_LORA, encoding="utf-8").read())
    if P.sha256_file(TRAIN_LORA) != P.ORIGINAL_TRAIN_SHA256:
        probs.append("original train_lora.py sha256 differs")
    if P.sha256_file(a.source) != R.SOURCE_SHA256:
        probs.append("source sha256 is not the original-converter render of the original 3K")
    lines = P._lines(a.source)
    probs += R.row_problems(lines)
    if probs:
        raise SystemExit("R0 PREPARE STOPPED:\n  " + "\n  ".join(probs))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.snapshot_dir, local_files_only=True)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    tids = tok.encode(AT.RESPONSE_TEMPLATE, add_special_tokens=False)
    prov = AT.tokenizer_provenance(tok, P.MODEL, P.REVISION)
    if prov["chat_template_sha256"] != P.CHAT_TEMPLATE_SHA256:
        raise SystemExit("chat template differs from the analysed tokenizer")
    table = []
    for i, l in enumerate(lines):
        r = AT.measure(l, tok, tids, P.MAX_LEN)
        table.append({"index": i, "task": r["task"], "class": r["class"], "seq_len": r["seq_len"], "retained": r["retained"]})
    with open(a.token_stats) as f:
        stats = json.load(f)["results"]["original_3k"]["all"]
    cp = R.class_problems(table, stats)
    if cp:
        raise SystemExit("R0 PREPARE STOPPED: token statistics differ from the committed analysis:\n  " + "\n  ".join(cp))
    orders = probe_orders(R.N_TRAIN, R.EPOCHS)
    pred = R.predict_events([r["retained"] for r in table[:R.N_TRAIN]], orders, [r["retained"] for r in table[R.N_TRAIN:]])
    if pred["optimizer_steps"] != R.TOTAL_STEPS:
        raise SystemExit(f"predicted {pred['optimizer_steps']} optimizer steps, expected {R.TOTAL_STEPS}")
    from collections import Counter
    by = lambda rows: dict(sorted(Counter((r["task"], r["class"]) .__str__() for r in rows).items()))   # noqa: E731
    import accelerate, torch, transformers
    os.mkdir(a.out_dir)
    data_path = os.path.join(a.out_dir, "r0_train_3000.jsonl")
    with open(a.source, "rb") as src, open(data_path, "xb") as dst:
        shutil.copyfileobj(src, dst)
    manifest = {"schema_version": 1, "purpose": "R0 = reproduction baseline of the ORIGINAL IBM LoRA run; not the controlled 3K-vs-7K comparison",
                "model": P.MODEL, "revision": P.REVISION, "data_file": "r0_train_3000.jsonl", "data_sha256": P.sha256_file(data_path),
                "source": {"file": R.SOURCE_FILE, "sha256": R.SOURCE_SHA256, "converter": "original_training/scripts/prepare_benchson_data.py (unmodified logic)"},
                "n_train": R.N_TRAIN, "n_eval": R.N_EVAL, "epochs": R.EPOCHS, "total_steps": R.TOTAL_STEPS,
                "ab_split_used": False, "new_4k_rows_used": False, "test_rows_used": False,
                "split": "original script: first int(0.9*3000)=2700 rows train, last 300 rows eval (all modify), no shuffle",
                "class_counts": {"train": by(table[:R.N_TRAIN]), "eval": by(table[R.N_TRAIN:]), "all": dict(Counter(r["class"] for r in table))},
                "supervised_tokens": {"train": pred["train_supervised_per_epoch"], "eval": pred["eval_supervised"]},
                "known_leak_rows": {"in_train": R.LEAK_ROWS_IN_TRAIN, "in_eval": R.LEAK_ROWS_IN_EVAL, "note": "same schema content as a Test record; kept as in the original"},
                "prediction": pred, "sampler_orders_sha256": [hashlib.sha256(json.dumps(o).encode()).hexdigest() for o in orders],
                "tokenizer": {"chat_template_sha256": prov["chat_template_sha256"], "revision_verified_by_snapshot_dir": prov.get("revision_verified_by_snapshot_dir")},
                "probe_versions": {"torch": torch.__version__, "transformers": transformers.__version__, "accelerate": accelerate.__version__},
                "original_train_lora_sha256": P.ORIGINAL_TRAIN_SHA256, "deviations": list(R.DEVIATIONS),
                "script_sha256": {n: P.sha256_file(os.path.join(HERE, n)) for n in SCRIPTS if os.path.exists(os.path.join(HERE, n))}}
    P.write_json_exclusive(os.path.join(a.out_dir, "r0_manifest.json"), manifest)
    c = pred["counters"]
    print(f"R0 inputs written to {a.out_dir}: train {R.N_TRAIN} / eval {R.N_EVAL}, {R.TOTAL_STEPS} steps")
    print(f"classes (all 3000): {dict(Counter(r['class'] for r in table))}")
    print(f"PREDICTED correction events: zero-target windows {pred['zero_windows']}, train micro-batches without targets {c['train_microbatches_without_targets']}, "
          f"eval batches without targets per evaluation {sum(1 for v in pred['eval_batch_supervised'] if v == 0)} of {len(pred['eval_batch_supervised'])}")
    print("corrected protocol can trigger:", pred["corrected_protocol_can_trigger"], "(False = R0 is numerically identical to the plain Trainer)")


def run_checks(inputs_dir, snapshot, gpu):
    checks = []
    with open(os.path.join(inputs_dir, "r0_manifest.json")) as f:
        manifest = json.load(f)
    ip = R.input_problems(os.path.join(inputs_dir, manifest["data_file"]), manifest)
    checks.append(P.check("R0 data file: original 3K render (sha256), 3000 rows, order, split 2700/300, last 300 = modify, A/B-4K-Test unused", not ip, "; ".join(ip)))
    sp = R.original_source_problems(open(TRAIN_LORA, encoding="utf-8").read()) if os.path.exists(TRAIN_LORA) else ["original train_lora.py missing"]
    checks.append(P.check("original train_lora.py: every R0 assumption verified in the code", not sp, "; ".join(sp)))
    checks.append(P.check("original train_lora.py sha256", os.path.exists(TRAIN_LORA) and P.sha256_file(TRAIN_LORA) == P.ORIGINAL_TRAIN_SHA256, ""))
    pred = manifest.get("prediction", {})
    checks.append(P.check("prediction covers 3 epochs / 507 steps", pred.get("optimizer_steps") == R.TOTAL_STEPS and len(pred.get("per_epoch", [])) == R.EPOCHS, ""))
    drift = [n for n, h in manifest.get("script_sha256", {}).items() if os.path.exists(os.path.join(HERE, n)) and P.sha256_file(os.path.join(HERE, n)) != h]
    checks.append(P.check("scripts unchanged since `prepare`", not drift, f"changed: {drift}"))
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
    p.add_argument("--source", required=True)
    p.add_argument("--snapshot-dir", default=None)
    p.add_argument("--token-stats", required=True)
    p.add_argument("--out-dir", required=True)
    c = sub.add_parser("check")
    c.add_argument("--inputs-dir", required=True)
    c.add_argument("--snapshot-dir", default=None)
    c.add_argument("--gpu", action="store_true")
    c.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "prepare":
        a.snapshot_dir = a.snapshot_dir or PF.default_snapshot_dir()
        prepare(a)
        return
    _, checks, facts = run_checks(a.inputs_dir, a.snapshot_dir or PF.default_snapshot_dir(), a.gpu)
    for ch in checks:
        print(("PASS " if ch["ok"] else "FAIL ") + ch["name"] + (f"  [{ch['detail']}]" if ch["detail"] and not ch["ok"] else ""))
    ok = all(ch["ok"] for ch in checks)
    if a.json:
        P.write_json_exclusive(a.json, {"checks": checks, "ok": ok, **facts})
    print("R0 PREFLIGHT", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
