#!/usr/bin/env bash
# READ-ONLY environment inspection for a BGU GPU COMPUTE node. Installs/updates/deletes nothing, writes nothing
# (redirect stdout yourself), prints no tokens or environment dumps, touches no environment other than importing packages.
# Usage (inside a GPU allocation):  bash bgu_env_check.sh > ~/ibm-benchson/env_check/env_check_$(date +%Y%m%d_%H%M%S).txt 2>&1
# Optional: CUDA_PROBE=1 also runs one tiny bf16 matmul on GPU 0 in each environment that has a CUDA torch (default: off).
set -u
sect() { printf '\n===== %s =====\n' "$1"; }

sect "node / allocation"
hostname; date -u +%FT%TZ
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset} SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-unset} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
case "$(hostname)" in *login*) echo "WARNING: hostname looks like a login node; this check is meant for a GPU compute node";; esac
[ -n "${SLURM_JOB_ID:-}" ] || echo "WARNING: no SLURM_JOB_ID, you are probably not inside an allocation"
command -v scontrol >/dev/null && scontrol show node "${SLURMD_NODENAME:-$(hostname -s)}" 2>/dev/null | grep -Ei "CfgTRES|Gres=|RealMemory|CPUTot" | sed 's/^ *//'

sect "GPU / driver"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv
  nvidia-smi | sed -n '1,4p'     # header line shows the highest CUDA version the driver supports
else echo "nvidia-smi not found"; fi

sect "python / system"
command -v python3 && python3 --version
ls -d /usr/bin/python3* 2>/dev/null | tr '\n' ' '; echo
echo "module avail python/cuda (if lmod exists):"; (command -v module >/dev/null && module avail 2>&1 | grep -Ei "python|cuda" | head -20) || echo "no module command"

sect "disk / scratch"
for d in "$HOME" /tmp "${TMPDIR:-}" "${SLURM_TMPDIR:-}" /scratch /scratch/$USER /localscratch; do
  [ -n "$d" ] && [ -d "$d" ] && df -h "$d" | tail -1 | awk -v d="$d" '{print d": size "$2" used "$3" avail "$4" use% "$5" ("$1")"}'
done
(command -v quota >/dev/null && quota -s 2>/dev/null | head -5) || true
echo "HF cache (names/sizes only; token present? $( [ -n "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}" ] && echo yes-in-env || echo no-in-env)):"
echo "HF_HOME=${HF_HOME:-unset}"; ls -d "${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--* 2>/dev/null | sed 's|.*/||' | head -20
du -sh "${HF_HOME:-$HOME/.cache/huggingface}" 2>/dev/null | head -1

sect "existing environments (read-only import check)"
PROBE='
import sys, importlib
def v(m):
    try: return importlib.import_module(m).__version__
    except Exception as e: return "MISSING" if isinstance(e, ImportError) else "ERR:"+type(e).__name__
print("  python", sys.version.split()[0])
for m in ("torch","transformers","peft","accelerate","datasets","tokenizers","huggingface_hub","safetensors"):
    print("  %-16s %s" % (m, v(m)))
try:
    import torch
    print("  torch.version.cuda =", torch.version.cuda)
    al = torch.cuda.get_arch_list()
    print("  arch_list =", al, "| sm_120 supported:", any(a in ("sm_120","compute_120") for a in al))
    print("  cuda available =", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("  device0 =", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0), "bf16 supported:", torch.cuda.is_bf16_supported())
        import os
        if os.environ.get("CUDA_PROBE") == "1":
            a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16); print("  bf16 matmul finite:", bool(torch.isfinite(a @ a).all()))
except ImportError:
    print("  (no torch)")
'
for py in "$HOME"/.venvs/*/bin/python "$HOME"/.conda/envs/*/bin/python; do
  [ -x "$py" ] || continue
  echo "--- $py"
  "$py" -I -c "$PROBE" 2>&1 | head -20
done
sect "done (nothing was installed or modified)"
