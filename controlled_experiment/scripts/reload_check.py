"""Shared torch helpers for the adapter save/reload verification (run_smoke.py and verify_reload_only.py). Needs torch/transformers/peft (BGU).

Root cause this module removes (found by reading transformers 5.9.0 Trainer and accelerate): with bf16=True and a model whose hf_device_map is a
single device, Trainer calls `accelerator.prepare(model)`, which REPLACES `model.forward` in place by a bf16-autocast wrapper that also converts the
outputs to fp32 (accelerate/accelerator.py: `model._original_forward = model.forward; model.forward = ...autocast...convert_outputs_to_fp32`).
`trainer.model(...)` therefore runs under torch.autocast, while a freshly loaded `PeftModel` runs plain (fp32 LoRA path on a bf16 base). The first
smoke run compared those two different numerical paths. Here both models are always evaluated in the SAME two explicit modes:
  plain          : no autocast
  autocast_bf16  : explicit torch.autocast(cuda, bfloat16) == what Trainer's wrapper applied during training
by calling the unwrapped forward (`_original_forward` if accelerate patched it), under torch.inference_mode(), use_cache=False.
"""
import contextlib
import hashlib
import json
import os

MODES = ("plain", "autocast_bf16")


def tensor_digest(t):
    import torch
    return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def adapter_digests(model):
    from peft import get_peft_model_state_dict
    return {k: tensor_digest(v) for k, v in sorted(get_peft_model_state_dict(model).items())}


def load_base(snapshot):
    import torch
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
    except TypeError:   # older keyword name
        return AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)


def load_fixed_input(inputs_dir, manifest, snapshot, device):
    """First eval row with targets, tokenized by the ORIGINAL tokenize_and_mask (same call as training). Returns ((input_ids, attention_mask), file_row)."""
    import torch
    from transformers import AutoTokenizer
    import analyze_tokens as AT
    import smoke_plan as P
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    tids = tok.encode(AT.RESPONSE_TEMPLATE, add_special_tokens=False)
    row = next(r for r in manifest["rows"] if r["role"] == "eval" and r["retained"] > 0)
    with open(os.path.join(inputs_dir, "smoke_r0_89rows.jsonl"), "rb") as f:
        example = json.loads(f.read().split(b"\n")[row["file_row"]])
    out = AT.tokenize_and_mask(example, tok, P.MAX_LEN, tids)
    return (torch.tensor([out["input_ids"]], device=device), torch.tensor([out["attention_mask"]], device=device)), row["file_row"]


def normalize_inference_config(model):
    """Make `config.use_cache` explicit (False) before the comparison and return the value found.
    Why they differ: transformers 5.9.0 `Trainer.__init__` ends with `model.config.use_cache = args.use_cache` (TrainingArguments.use_cache defaults to False), so the
    trained in-memory model has use_cache=False, while a freshly loaded base takes Granite's default (True) from config.json. It is configuration only (no weights,
    no numerics: every forward below passes use_cache=False explicitly); the original-training Trainer does the same thing. Both models are set to the same value,
    and `model_facts` still checks it, so a model that was not normalized fails the inference-state check."""
    cfg = model.config
    before = getattr(cfg, "use_cache", None)
    cfg.use_cache = False
    if getattr(model.config, "use_cache", None) is not False:
        raise RuntimeError("could not set config.use_cache=False")
    return before


def forward_logits(model, batch, mode, tail=256):
    """Last `tail` positions of the logits as CPU float32. Same procedure for every model and mode (see module docstring)."""
    import torch
    if mode not in MODES:
        raise ValueError(mode)
    model.eval()
    fwd = model.__dict__.get("_original_forward", model.forward)   # bypass accelerate's implicit autocast + fp32-output wrapper; the context is explicit below
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if mode == "autocast_bf16" else contextlib.nullcontext()
    with torch.inference_mode(), ctx:
        out = fwd(input_ids=batch[0], attention_mask=batch[1], use_cache=False)
    return out.logits[:, -tail:, :].float().cpu()


def max_abs_diff(a, b):
    return float((a - b).abs().max())


def model_facts(model, use_cache_before_normalization=None):
    """State that could make two models behave differently on the same input. Collected AFTER the forward passes (which call eval())."""
    import torch
    cfg = getattr(model, "config", None)
    pc = model.peft_config["default"]
    try:
        active = sorted(model.active_adapters)
    except Exception:
        active = None
    drop = [m for m in model.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    return {"training": bool(model.training),
            "param_dtypes": {"lora": sorted({str(p.dtype) for n, p in model.named_parameters() if "lora_" in n}),
                             "base": sorted({str(p.dtype) for n, p in model.named_parameters() if "lora_" not in n})},
            "devices": sorted({str(p.device) for p in model.parameters()}),
            "attn_implementation": getattr(cfg, "_attn_implementation", None), "use_cache_config": getattr(cfg, "use_cache", None), "use_cache_before_normalization": use_cache_before_normalization,
            "active_adapters": active, "lora_dropout": pc.lora_dropout, "dropout_modules": len(drop),
            "dropout_modules_training": sum(1 for m in drop if m.training),
            "forward_patched_by_accelerate": "_original_forward" in model.__dict__, "peft_inference_mode": bool(pc.inference_mode)}
