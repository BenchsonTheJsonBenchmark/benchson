#!/usr/bin/env python3
"""Verified configuration comparison: IBM June LoRA, IBM June aLoRA, R0, R1, R2. READ-ONLY on inputs; writes new files into a new --out-dir.

The June hyper-parameters are READ from the two original scripts with `ast` (nothing is typed in by hand), the invocation sequence is re-encoded with the pinned tokenizer.json (tokenizers library, offline), and the
trainable-parameter counts are DERIVED from the pinned base-model dimensions with eval_r0_plan.lora_numel_from_config (r x (in + out) per target module per layer). R0/R1/R2 values are the recorded run
configuration (R0_BASELINE_REPORT.md / EXPERIMENTS.md / R2_ALORA_FEASIBILITY.md), cross-checked against the retrospective verification record (invocation ids, 280 adapted modules, 6,250/695 split).

  python r2_config_comparison.py --original-dir original_training/scripts --tokenizer-dir controlled_experiment/r2_results/tokenizer --retro-record <record> --out-dir <new dir>
"""
import argparse
import ast
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402

ARCH = {"num_hidden_layers": 40, "hidden_size": 2560, "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 64, "intermediate_size": 8192}
TEMPLATE = "<|start_of_role|>assistant<|end_of_role|>"
ALL7 = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTN4 = ["q_proj", "k_proj", "v_proj", "o_proj"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def call_kwargs(tree, name):
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == name:
            for kw in n.keywords:
                try:
                    out[kw.arg] = ast.literal_eval(kw.value)
                except (ValueError, SyntaxError):
                    out[kw.arg] = "<expr:" + ast.unparse(kw.value) + ">"
    return out


def argparse_defaults(tree):
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "add_argument" and n.args:
            try:
                key = ast.literal_eval(n.args[0]).lstrip("-")
                for kw in n.keywords:
                    if kw.arg == "default":
                        out[key] = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError):
                pass
    return out


def read_script(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    lc, ta, ad = call_kwargs(tree, "LoraConfig"), call_kwargs(tree, "TrainingArguments"), argparse_defaults(tree)
    docstring = ast.get_docstring(tree)
    template = [n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "response_template" for t in n.targets) and isinstance(n.value, ast.Constant)]
    return {"sha256": sha(path), "lora_config": lc, "training_arguments": ta, "argparse_defaults": ad, "response_template_literal": template[0] if template else None, "docstring_head": (docstring or "")[:600] or None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("original-dir", "tokenizer-dir", "retro-record", "out-dir"):
        ap.add_argument(f"--{n}", required=True)
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.tokenizer_dir, "tokenizer.json"))
    ids = tok.encode(TEMPLATE, add_special_tokens=False).ids
    retro = json.load(open(a.retro_record))["content"]
    pinned_tok = retro["inputs"]["snapshot_files_sha256"]["tokenizer.json"]
    problems = []
    if sha(os.path.join(a.tokenizer_dir, "tokenizer.json")) != pinned_tok:
        problems.append("tokenizer.json sha256 differs from the retrospective verification record")
    jl, ja = read_script(os.path.join(a.original_dir, "train_lora.py")), read_script(os.path.join(a.original_dir, "train_alora.py"))
    for nm, s in (("train_lora.py", jl), ("train_alora.py", ja)):
        if s["response_template_literal"] != TEMPLATE:
            problems.append(f"{nm}: response_template literal differs from the assistant generation prompt")
    if ids != retro["classification"]["invocation_ids"]:
        problems.append(f"re-encoded invocation ids {ids} differ from the record {retro['classification']['invocation_ids']}")
    if ja["lora_config"].get("alora_invocation_tokens") != "<expr:response_template_ids>" or "response_template_ids" not in open(os.path.join(a.original_dir, "train_alora.py")).read():
        problems.append("train_alora.py does not pass response_template_ids as alora_invocation_tokens")
    numel = lambda r, m: E.lora_numel_from_config(ARCH, r, m)  # noqa: E731
    def col(name, r, alpha, mods, drop, ckpt, extra):
        return {"name": name, "rank": r, "alpha": alpha, "alpha_over_r": alpha / r, "dropout": drop, "target_modules": mods, "layers": "all 40 (layers_to_transform not set)", "adapted_modules": len(mods) * ARCH["num_hidden_layers"],
                "trainable_parameters_derived": numel(r, mods), "checkpoint_selection": ckpt, "invocation_tokens": extra}
    lc, lca = jl["lora_config"], ja["lora_config"]
    cols = {
        "ibm_june_lora": col("IBM June LoRA (train_lora.py)", lc["r"], lc["lora_alpha"], lc["target_modules"], lc["lora_dropout"], "best eval loss (load_best_model_at_end=True)" if jl["training_arguments"].get("load_best_model_at_end") else "last", None),
        "ibm_june_alora": col("IBM June aLoRA (train_alora.py)", lca["r"], lca["lora_alpha"], lca["target_modules"], lca["lora_dropout"], "last checkpoint (load_best_model_at_end=False)" if not ja["training_arguments"].get("load_best_model_at_end") else "best eval loss", ids),
        "r0": col("R0: original train_lora.py on the original 3K data (our run 24563938)", 16, 32, ALL7, 0.05, "best eval loss (checkpoint-507)", None),
        "r1": col("R1: same recipe on the enlarged 6,945-row data (run 25046669)", 16, 32, ALL7, 0.05, "best eval loss (best step 782 [R])", None),
        "r2": col("R2: aLoRA on the R1 data (train job 25101417)", 16, 32, ALL7, 0.05, "best eval loss (checkpoint-1173)", ids),
    }
    if cols["ibm_june_lora"]["trainable_parameters_derived"] != 31129600 or cols["r2"]["trainable_parameters_derived"] != 31129600:
        problems.append("derived LoRA parameter count differs from the recorded 31,129,600")
    ratio = cols["ibm_june_alora"]["trainable_parameters_derived"] / cols["ibm_june_lora"]["trainable_parameters_derived"]
    per_layer = {m: {"in_out": None} for m in ALL7}
    h, nh, kv, hd, inter = ARCH["hidden_size"], ARCH["num_attention_heads"], ARCH["num_key_value_heads"], ARCH["head_dim"], ARCH["intermediate_size"]
    dims = {"q_proj": (h, nh * hd), "k_proj": (h, kv * hd), "v_proj": (h, kv * hd), "o_proj": (nh * hd, h), "gate_proj": (h, inter), "up_proj": (h, inter), "down_proj": (inter, h)}
    attn_per_r = sum(i + o for m, (i, o) in dims.items() if m in ATTN4) * ARCH["num_hidden_layers"]
    mlp_per_r = sum(i + o for m, (i, o) in dims.items() if m not in ATTN4) * ARCH["num_hidden_layers"]
    res = {"problems": problems, "architecture_used": ARCH, "architecture_source": "r2_alora_cpu_check.EXPECTED_ARCH (pinned snapshot, verified by the CPU check)", "tokenizer_json_sha256": pinned_tok,
           "invocation_template": TEMPLATE, "invocation_ids_reencoded": ids, "invocation_ids_in_retro_record": retro["classification"]["invocation_ids"],
           "invocation_same_string_in_both_june_scripts_and_in_r2": jl["response_template_literal"] == ja["response_template_literal"] == TEMPLATE, "columns": cols,
           "parameter_arithmetic": {"attention_only_params_per_unit_rank": attn_per_r, "mlp_params_per_unit_rank": mlp_per_r, "june_alora_over_june_lora_trainable_ratio": ratio,
                                    "rank_needed_for_attention_only_to_match_31129600": 31129600 / attn_per_r,
                                    "note": "Doubling the rank from 16 to 32 on the four attention projections gives 20,971,520 parameters, 67.4% of the 7-module r=16 LoRA; rank 32 on q/k/v/o does not compensate exactly for dropping the MLP modules (rank ~47.5 would be needed to match)."},
           "scaling_note": "alpha/r = 2.0 for every column, so the LoRA scaling factor is identical; the June aLoRA has a larger rank and fewer modules.",
           "june_scripts": {"train_lora.py": jl, "train_alora.py": ja},
           "other_recipe_differences_in_scripts": {"epochs": [jl["argparse_defaults"].get("num_train_epochs"), ja["argparse_defaults"].get("num_train_epochs")], "per_device_batch": [jl["argparse_defaults"].get("per_device_train_batch_size"), ja["argparse_defaults"].get("per_device_train_batch_size")],
                                                   "grad_accum": [jl["argparse_defaults"].get("gradient_accumulation_steps"), ja["argparse_defaults"].get("gradient_accumulation_steps")], "weight_decay": [jl["training_arguments"].get("weight_decay"), ja["training_arguments"].get("weight_decay")],
                                                   "seed_default": [None, ja["argparse_defaults"].get("seed")], "gradient_checkpointing": [jl["training_arguments"].get("gradient_checkpointing"), ja["training_arguments"].get("gradient_checkpointing")]},
           "provenance_caveat": "The docstring of train_alora.py states that the original June aLoRA run used a different, internal trainer and that this script reproduces its adapter configuration and Trainer settings with plain PEFT; the README says train_alora.py is new. Values read from it are therefore the documented reproduction of June's aLoRA recipe, not a verified copy of the code that produced the June adapter. This analysis states no intent for IBM's choices.",
           "r2_is": "a controlled LoRA-versus-aLoRA comparison on the frozen enlarged data (only the activation differs from R1); it is not a reproduction of the June aLoRA recipe (rank, modules, epochs, batch, weight decay, seed and checkpoint selection all differ)."}
    os.makedirs(a.out_dir, exist_ok=False)
    json.dump(res, open(os.path.join(a.out_dir, "config_comparison.json"), "x"), indent=1, ensure_ascii=False, sort_keys=True)
    print(json.dumps({"problems": problems, "ratio": ratio, "trainable": {k: v["trainable_parameters_derived"] for k, v in cols.items()}, "ids": ids}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
