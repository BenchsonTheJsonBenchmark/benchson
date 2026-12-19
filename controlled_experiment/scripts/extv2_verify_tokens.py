"""BGU verification of the frozen length groups with the ACTUAL evaluation tokenizer and prompt path (run before any inference; CPU only, offline, loads no model).

For every one of the 2,100 examples it renders the prompt with `tokenizer.apply_chat_template(..., add_generation_prompt=True)` (what lm-eval's --apply_chat_template does) from the base-model snapshot,
checks that this string equals the one the stratification used, counts tokens with truncation disabled and special tokens as lm-eval does (add_special_tokens=False), compares with the frozen counts and
re-derives the length groups. It also checks the effective evaluation context window (HFLM order: config max_position_embeddings, then tokenizer.model_max_length) against the longest prompt plus the
V2 generation budget. Writes token_verification.json (new file); ok is true only if nothing differs.

  python extv2_verify_tokens.py --dataset-dir D --features-jsonl features.jsonl --groups-manifest groups_manifest.json --snapshot-dir S --repo R --out token_verification.json
  --tokenizer-json F   LOCAL TESTING ONLY: count with a bare tokenizer.json (no transformers); the chat-template string check is then NOT performed and `ok` is false.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extv2_eval as X  # noqa: E402
import smoke_plan as P  # noqa: E402

WRAP = "<|start_of_role|>user<|end_of_role|>{}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
GEN = X.GEN_TOKS_V2


def length_group(n):
    return "short" if n <= 1024 else "medium" if n <= 2048 else "long"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--features-jsonl", required=True)
    ap.add_argument("--groups-manifest", required=True)
    ap.add_argument("--snapshot-dir")
    ap.add_argument("--tokenizer-json")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    spec = importlib.util.spec_from_file_location("bu", os.path.join(a.repo, "lm_eval_tasks", "utils.py"))
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    feats = {r["example_id"]: r for r in map(json.loads, open(a.features_jsonl, encoding="utf-8"))}
    emap = X.example_map(a.dataset_dir)
    probs, rep = [], {"dataset_revision": X.DATASET_REVISION, "groups_manifest_sha256": P.sha256_file(a.groups_manifest), "features_sha256": P.sha256_file(a.features_jsonl)}
    probs += X.dataset_problems(a.dataset_dir)
    max_len_cfg = None
    if a.snapshot_dir:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.snapshot_dir, local_files_only=True)
        count = lambda s: len(tok(s, add_special_tokens=False, truncation=False)["input_ids"])           # noqa: E731
        render = lambda user: tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)   # noqa: E731
        cfg = json.load(open(os.path.join(a.snapshot_dir, "config.json"), encoding="utf-8"))
        mp = cfg.get("max_position_embeddings")
        mm = getattr(tok, "model_max_length", None)
        max_len_cfg = mp if mp else (mm if mm and mm < 10 ** 9 else 2048)
        rep.update({"tokenizer_class": type(tok).__name__, "tokenizer_json_sha256": P.sha256_file(os.path.join(a.snapshot_dir, "tokenizer.json")), "chat_template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
                    "max_position_embeddings": mp, "tokenizer_model_max_length": str(mm), "effective_max_length_assumed": max_len_cfg, "chat_template_check_performed": True})
    else:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(a.tokenizer_json)
        t.no_truncation()
        count = lambda s: len(t.encode(s, add_special_tokens=False).ids)                                # noqa: E731
        render = None
        rep.update({"chat_template_check_performed": False, "tokenizer_json_sha256": P.sha256_file(a.tokenizer_json)})
        probs.append("local test mode: the chat template was not applied through transformers")
    rows = {}
    for fam in X.FAMILIES:
        for line_no, d in enumerate(X._jl(os.path.join(a.dataset_dir, fam, "test.jsonl"))):
            rows[(fam, line_no)] = d
    diff_tokens, diff_text, diff_group, longest = 0, 0, 0, 0
    for m in emap:
        d = rows[(m["family"], m["family_line"])]
        user = getattr(U, f"doc_to_text_{m['family']}")(d)
        frozen = WRAP.format(user)
        if render is not None and render(user) != frozen:
            diff_text += 1
        n = count(frozen if render is None else render(user))
        f = feats[m["example_id"]]
        diff_tokens += n != f["prompt_tokens"]
        diff_group += length_group(n) != length_group(f["prompt_tokens"])
        longest = max(longest, n)
    man = json.load(open(a.groups_manifest, encoding="utf-8"))
    rep.update({"rows": len(emap), "prompt_text_mismatches_vs_frozen_rendering": diff_text, "token_count_mismatches": diff_tokens, "length_group_changes": diff_group, "longest_prompt_tokens": longest,
                "required_context": longest + GEN, "max_gen_toks": GEN, "frozen_manifest_dataset_revision": man.get("dataset_revision")})
    if diff_text:
        probs.append(f"{diff_text} prompts differ between apply_chat_template and the frozen rendering")
    if diff_tokens:
        probs.append(f"{diff_tokens} token counts differ ({diff_group} length-group changes): recompute and re-freeze the groups before inference")
    if man.get("dataset_revision") != X.DATASET_REVISION:
        probs.append("groups manifest belongs to another dataset revision")
    if max_len_cfg is not None and longest + GEN > max_len_cfg:
        probs.append(f"longest prompt {longest} + {GEN} new tokens exceeds the effective context {max_len_cfg}")
    rep["problems"], rep["ok"] = probs, not probs
    P.write_json_exclusive(a.out, rep)
    print(json.dumps({k: rep[k] for k in ("ok", "token_count_mismatches", "length_group_changes", "longest_prompt_tokens", "problems")}, indent=1))
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
