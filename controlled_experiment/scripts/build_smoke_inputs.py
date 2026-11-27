#!/usr/bin/env python3
"""Build the R0 GPU smoke inputs (89 raw rows of the original 3K conversion + manifest). CPU only; run on BGU in the training env.

Needs: the unmodified original-converter output prepare_original_3k.jsonl (sha256 verified) and the LOCAL pinned model snapshot
(tokenizer files only are read; nothing is downloaded: local_files_only). It tokenizes with the ORIGINAL tokenize_and_mask (via
analyze_tokens.measure), classifies every row, reads the REAL Trainer sampler order for 80 rows (same code path as the training run,
no GPU, no weights) and lays the selected rows out so that optimizer window 2 has zero supervised targets. Rows are copied byte-for-byte;
none is edited or filtered. Outputs are written with exclusive create into --out-dir (which must not exist).

  python build_smoke_inputs.py --prepare-jsonl prepare_original_3k.jsonl --snapshot-dir <.../snapshots/c0650403...> --out-dir smoke_inputs_v1
"""
import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_tokens as AT  # noqa: E402
import smoke_plan as P  # noqa: E402


def probe_sampler_order(n=P.N_TRAIN):
    """Order in which the real Trainer (seed 42, batch 2, GA 8, no data_seed) reads an n-row train set in epoch 0. CPU, tiny dummy model."""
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
        args = TrainingArguments(output_dir=tmp, per_device_train_batch_size=P.PER_DEVICE_BS, gradient_accumulation_steps=P.GRAD_ACC,
                                 seed=P.SEED, use_cpu=True, report_to="none", remove_unused_columns=False, dataloader_num_workers=0,
                                 num_train_epochs=1)
        ds = Dataset.from_dict({"idx": list(range(n))})
        trainer = Trainer(model=Dummy(), args=args, train_dataset=ds, data_collator=collate)
        order = [int(i) for batch in trainer.get_train_dataloader() for i in batch["idx"]]
    P.check_permutation(order, n)
    return order


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare-jsonl", required=True)
    ap.add_argument("--snapshot-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    problems = P.snapshot_problems(a.snapshot_dir)
    tok_files = [p for p in problems if "weight" not in p]   # only the tokenizer/config files matter here
    if tok_files:
        raise SystemExit("snapshot incomplete for tokenizer use:\n  " + "\n  ".join(tok_files))
    if P.sha256_file(a.prepare_jsonl) != P.SOURCE_SHA256:
        raise SystemExit("prepare_original_3k.jsonl sha256 differs from the expected original-converter render")
    lines = AT.read_lines(a.prepare_jsonl)
    if len(lines) != P.SOURCE_ROWS:
        raise SystemExit(f"expected {P.SOURCE_ROWS} rows, found {len(lines)}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.snapshot_dir, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    template_ids = tok.encode(AT.RESPONSE_TEMPLATE, add_special_tokens=False)
    prov = AT.tokenizer_provenance(tok, P.MODEL, P.REVISION)
    if prov["chat_template_sha256"] != P.CHAT_TEMPLATE_SHA256:
        raise SystemExit(f"chat template sha256 {prov['chat_template_sha256']} differs from the analysed tokenizer")

    table = []
    for i, line in enumerate(lines):
        r = AT.measure(line, tok, template_ids, P.MAX_LEN)
        table.append({"index": i, "task": r["task"], "class": r["class"], "seq_len": r["seq_len"], "retained": r["retained"]})
    perm = probe_sampler_order()
    plan = P.plan_smoke(table, perm, {i: P.sha256_bytes(l) for i, l in enumerate(lines)})
    ordered = [lines[r["source_index"]] for r in plan["rows"]]

    os.mkdir(a.out_dir)
    smoke_path = os.path.join(a.out_dir, "smoke_r0_89rows.jsonl")
    with open(smoke_path, "xb") as f:
        for l in ordered:
            f.write(l + b"\n")
    import accelerate, torch, transformers
    manifest = P.build_manifest(plan, {"file": os.path.basename(a.prepare_jsonl), "sha256": P.SOURCE_SHA256, "rows": P.SOURCE_ROWS,
                                       "converter": "original_training/scripts/prepare_benchson_data.py (unmodified)"},
                                P.sha256_file(smoke_path),
                                {"chat_template_sha256": prov["chat_template_sha256"], "revision_verified_by_snapshot_dir": prov.get("revision_verified_by_snapshot_dir")})
    manifest["sampler_probe"] = {"torch": torch.__version__, "transformers": transformers.__version__, "accelerate": accelerate.__version__,
                                 "note": "order read from the real Trainer dataloader (CPU); verified again against the GPU run via observed per-micro-batch counts"}
    P.validate_manifest(manifest, P._lines(smoke_path))   # the same validator the preflight uses
    P.write_json_exclusive(os.path.join(a.out_dir, "smoke_manifest.json"), manifest)
    ex = manifest["expected"]
    print(f"rows={P.N_TOTAL} train={P.N_TRAIN} eval={P.N_EVAL} windows={P.N_WINDOWS} zero_windows={ex['zero_windows']} counters={ex['counters']}")
    print("smoke file sha256:", manifest["smoke_file_sha256"])


if __name__ == "__main__":
    main()
