#!/usr/bin/env python3
"""Preflight for the R0 GPU smoke test. Collects facts (needs torch for the GPU part), then applies smoke_plan checks. Read-only:
no download, no training, nothing deleted. Exit 0 only if every check passes.

  python smoke_preflight.py --snapshot-dir <...snapshots/c0650403...> --inputs-dir smoke_inputs_v1 [--json out.json]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import smoke_plan as P  # noqa: E402

TRAIN_LORA = os.path.abspath(os.path.join(HERE, "..", "..", "original_training", "scripts", "train_lora.py"))


def default_snapshot_dir():
    """<HF hub cache>/models--ibm-granite--granite-4.1-3b/snapshots/<pinned revision>  (path only; existence is checked, never created)."""
    from huggingface_hub import constants
    return os.path.join(constants.HF_HUB_CACHE, "models--" + P.MODEL.replace("/", "--"), "snapshots", P.REVISION)


def collect_gpu_facts():
    import torch
    f = {"cuda_available": bool(torch.cuda.is_available()), "device_count": torch.cuda.device_count(),
         "arch_list": list(torch.cuda.get_arch_list()), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch_cuda": torch.version.cuda}
    if f["device_count"] >= 1:
        prop = torch.cuda.get_device_properties(0)
        f.update({"name": prop.name, "capability": list(torch.cuda.get_device_capability(0)), "total_memory_bytes": prop.total_memory,
                  "bf16_supported": bool(torch.cuda.is_bf16_supported())})
    return f


def collect_versions():
    import accelerate, peft, torch, transformers
    return {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "accelerate": accelerate.__version__}


def run_preflight(snapshot_dir, inputs_dir):
    checks = []
    versions, gpu = collect_versions(), collect_gpu_facts()
    checks += P.version_checks(versions)
    checks += P.gpu_checks(gpu)
    probs = P.snapshot_problems(snapshot_dir)
    checks.append(P.check("model snapshot complete in the local HF cache (pinned revision, all weight shards structurally complete)", not probs, "; ".join(probs)))
    checks += P.input_checks(os.path.join(inputs_dir, "smoke_manifest.json"), os.path.join(inputs_dir, "smoke_r0_89rows.jsonl"), TRAIN_LORA)
    env_ok = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1" and os.environ.get("TQDM_DISABLE") == "1"
    checks.append(P.check("progress bars disabled (HF_HUB_DISABLE_PROGRESS_BARS=1, TQDM_DISABLE=1)", env_ok, ""))
    checks.append(P.check("offline mode (HF_HUB_OFFLINE=1): nothing can be downloaded", os.environ.get("HF_HUB_OFFLINE") == "1", ""))
    return {"versions": versions, "gpu": gpu, "snapshot_dir": snapshot_dir, "checks": checks, "ok": all(c["ok"] for c in checks)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot-dir", default=None)
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rep = run_preflight(a.snapshot_dir or default_snapshot_dir(), a.inputs_dir)
    for c in rep["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["name"] + (f"  [{c['detail']}]" if c["detail"] and not c["ok"] else ""))
    if a.json:
        P.write_json_exclusive(a.json, rep)
    print("PREFLIGHT", "OK" if rep["ok"] else "FAILED")
    sys.exit(0 if rep["ok"] else 2)


if __name__ == "__main__":
    main()
