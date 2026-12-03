#!/usr/bin/env python3
"""R2 aLoRA bounded GPU SMOKE runner (BGU, ONE GPU, about 12 optimizer steps). An engineering check, NOT a result. There is NO full-training mode in this file.

What it does, in order (a failure of any phase is recorded, nothing is retried, nothing is deleted or overwritten):
  1. REFUSALS (before anything is created): smoke manifest of exactly 54 + 6 rows / 12 steps / overrides {}, rows byte-identical to the recorded rows of the real R1 data file, run directory named
     r2_smoke_runs/r2smoke-<job>-r<n>, wrapper argv limited to --data_path / --output_dir / --model_name, original train_lora.py hash, pinned snapshot, one visible GPU.
  2. TRAINING through the UNMODIFIED original train_lora.py via run_train_lora.py --protocol corrected --trainer-class r2_smoke_trainer:R2SmokeTrainer (ZeroSafeTrainer + R0 optimizer kernel + read-only
     observers). The only difference from R1's LoraConfig is alora_invocation_tokens=[100264, 78191, 100265], injected by a recorded wrapper around peft.LoraConfig.
  3. VERIFICATION OF THE TRAINING: PEFT's offsets and call count in every real forward pass (train and eval), supervised tokens inside the active window, finite gradients on all 560 LoRA tensors in
     every step, LoRA weights changed, parameter count 31,129,600, TrainingArguments equal R1's.
  4. DIAGNOSTICS on the trained adapter (3 real rows): the adapter changes module outputs only from the invocation start; logits before the invocation equal the base model's (noise floor measured);
     with the invocation destroyed the adapter model equals the base model; greedy generation with / without activation; uncached full-forward greedy vs cached generate(); save -> reload keeps
     alora_invocation_tokens and gives the same logits and offsets.
  The lm-eval activation probe runs separately (r2_lmeval_probe.py, evaluation environment) on the adapter this run saves.
Files in the run directory: run_metadata.json, wrapper_report.json, observations.json, diagnostics.json, checks.json, status.json, train_output/.
Exit codes: 0 completed, 2 refused (nothing created), 3 training failed, 4 verification failed. status.json is always written once the run directory exists.
"""
import argparse
import contextlib
import gc
import json
import os
import platform
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r0_plan as R  # noqa: E402
import r2_alora_cpu_check as C  # noqa: E402
import r2_smoke as S  # noqa: E402
import smoke_plan as P  # noqa: E402
import smoke_preflight as PF  # noqa: E402

INV = S.INVOCATION_IDS
GEN_TOKENS = 16
EXPECTED_TRAINABLE = C.EXPECTED_TRAINABLE


def chk(name, probs, essential=True, detail_ok=""):
    probs = [probs] if isinstance(probs, str) else list(probs)
    return {"name": name, "ok": not probs, "essential": essential, "detail": "; ".join(probs[:6]) if probs else detail_ok}


def final_status(phases, checks):
    codes = {"training": ("FAILED_TRAINING", 3), "verification": ("FAILED_VERIFICATION", 4)}
    for ph, err in phases.items():
        if err:
            return codes[ph]
    if any(not c["ok"] and c["essential"] for c in checks):
        return codes["verification"]
    return ("COMPLETED_WITH_WARNINGS", 0) if any(not c["ok"] for c in checks) else ("COMPLETED", 0)


def refusals(A, manifest, parent_manifest, lines, parent_lines, snapshot, argv):
    ref = S.guard_problems(manifest, A.out_base, A.run_id, argv)
    ref += S.data_problems(lines, manifest, parent_lines)
    if P.sha256_file(os.path.join(A.parent_inputs_dir, "r1_manifest.json")) != manifest["parent"]["manifest_sha256"]:
        ref.append("the parent R1 manifest differs from the one the smoke rows were taken from")
    if parent_manifest.get("data_sha256") != manifest["parent"]["data_sha256"] or parent_manifest.get("smoke"):
        ref.append("the parent R1 data differs from the recorded parent, or is a smoke manifest")
    ref += P.snapshot_problems(snapshot)
    if P.sha256_file(os.path.join(HERE, "..", "..", "original_training", "scripts", "train_lora.py")) != P.ORIGINAL_TRAIN_SHA256:
        ref.append("original train_lora.py differs from the recorded sha256")
    return ref


# ------------------------------------------------------------------ diagnostics on the trained adapter
def probe_rows(lines, manifest, tok, tmam, n=3):
    rows = []
    for k in range(manifest["n_train"]):
        if manifest["expected_row_class"][k] != "complete":
            continue
        ids = list(tmam(json.loads(lines[k]), tok, C.MAX_LENGTH, list(INV))["input_ids"])
        occ = C.find_occurrences(ids, INV)
        if len(occ) == 1 and len(ids) <= 1200:
            rows.append({"file_row": k, "ids": ids, "start": occ[0]})
        if len(rows) == n:
            break
    return rows


def diagnostics(trainer, snapshot, out_dir, rows, eos_id, RT):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    dev = torch.device("cuda:0")
    model = trainer.model
    model.eval()
    rec = RT.RECORDER
    mods = {}
    for n, m in model.named_modules():
        if hasattr(m, "lora_A") and (n.endswith("layers.0.self_attn.q_proj") or n.endswith("layers.39.mlp.down_proj")):
            mods[n.split("layers.")[-1]] = m
    d, checks = {"probe_rows": [{"file_row": r["file_row"], "length": len(r["ids"]), "start": r["start"]} for r in rows], "per_row": []}, []

    @torch.no_grad()
    def fwd(m, ids, disable=False):
        t = torch.tensor([ids], device=dev)
        with (m.disable_adapter() if disable else contextlib.nullcontext()):
            return m(input_ids=t).logits.float()

    def gen(m, prompt, disable=False):
        t = torch.tensor([prompt], device=dev)
        with torch.no_grad(), (m.disable_adapter() if disable else contextlib.nullcontext()):
            out = m.generate(input_ids=t, attention_mask=torch.ones_like(t), max_new_tokens=GEN_TOKENS, do_sample=False, pad_token_id=eos_id)
        return out[0, len(prompt):].tolist()

    prefix_probs, delta_probs, broken_probs, gen_probs, dec_probs = [], [], [], [], []
    for r in rows:
        ids, start, T = r["ids"], r["start"], len(r["ids"])
        rec.delta_ids = {id(m) for m in mods.values()}
        rec.reset()
        la = fwd(model, ids)
        offs = rec.calls[0][3] if rec.calls else None
        deltas = {k: rec.delta[id(m)][0].tolist() for k, m in mods.items() if id(m) in rec.delta}
        rec.delta_ids = set()
        lb1, lb2 = fwd(model, ids, True), fwd(model, ids, True)
        noise = float((lb1 - lb2).abs().max())
        pre = float((la[0, :start] - lb1[0, :start]).abs().max()) if start > 0 else 0.0
        suf = float((la[0, start:] - lb1[0, start:]).abs().max())
        prefix_probs += S.prefix_problems(pre, suf, noise, start)
        if offs != [T - start]:
            prefix_probs.append(f"row {r['file_row']}: offsets {offs} != [{T - start}]")
        for k, dn in deltas.items():
            delta_probs += [f"row {r['file_row']} {k}: {p}" for p in S.delta_problems(dn, start, T)]
        if len(deltas) != len(mods):
            delta_probs.append(f"row {r['file_row']}: delta captured for {len(deltas)} of {len(mods)} modules")
        broken = list(ids)
        broken[start] = eos_id                                           # destroys the (single) invocation sequence
        rec.reset()
        lbr, lbb = fwd(model, broken), fwd(model, broken, True)
        broken_offs = rec.calls[0][3] if rec.calls else None
        bdiff = float((lbr - lbb).abs().max())
        broken_probs += [f"row {r['file_row']}: {p}" for p in S.broken_invocation_problems(bdiff, noise)]
        if broken_offs != [None]:
            broken_probs.append(f"row {r['file_row']}: offsets with the invocation destroyed were {broken_offs}, expected [None]")
        prompt = ids[:start + len(INV)]
        rec.reset()
        ta = gen(model, prompt)
        calls = list(rec.calls)
        pre_offs = {repr(c[3]) for c in calls if c[2] == len(prompt)}
        dec_calls = [c for c in calls if c[2] == 1]
        dec_offs = {repr(c[3]) for c in dec_calls}
        dec_probs += [f"row {r['file_row']}: {p}" for p in S.decode_record_problems(pre_offs, dec_offs, len(dec_calls), len(ta))]
        tb = gen(model, prompt, True)
        pb = prompt[:-len(INV)] + [eos_id] + prompt[-len(INV) + 1:]
        tbr, tbb = gen(model, pb), gen(model, pb, True)
        la_last, lb_last = fwd(model, prompt)[0, -1], fwd(model, prompt, True)[0, -1]
        cur, unc = list(prompt), []
        for _ in range(len(ta)):
            nxt = int(fwd(model, cur)[0, -1].argmax())
            unc.append(nxt)
            cur.append(nxt)
        g = {"active_tokens": ta, "base_tokens": tb, "broken_tokens": tbr, "broken_base_tokens": tbb, "first_logit_diff_active_vs_base": float((la_last - lb_last).abs().max()),
             "uncached_first_token_equal": bool(ta and unc and ta[0] == unc[0]), "uncached_full_equal": ta == unc[:len(ta)]}
        gen_probs += [f"row {r['file_row']}: {p}" for p in S.generation_problems(g)]
        d["per_row"].append({"file_row": r["file_row"], "T": T, "start": start, "offsets": offs, "noise_floor": noise, "prefix_max_abs_diff": pre, "suffix_max_abs_diff": suf,
                             "delta_positions_nonzero": {k: sum(1 for x in v if x > 0) for k, v in deltas.items()}, "delta_positions_zero_before_start": {k: all(x == 0.0 for x in v[:start]) for k, v in deltas.items()},
                             "broken_diff_vs_base": bdiff, "generation": {**g, "tokens_active_differ_from_base": ta != tb}, "decode_calls": len(dec_calls), "decode_offsets": sorted(dec_offs)})
    checks += [chk("D01 adapter output changes only from the invocation start (layer 0 q_proj, layer 39 down_proj, per position)", delta_probs),
               chk("D02 logits before the invocation equal the base model's, logits from it differ", prefix_probs),
               chk("D03 with the invocation destroyed PEFT activates nothing and the model equals the base model", broken_probs),
               chk("G01 greedy generation: destroyed invocation == base; activation changes the first-step logits; first token == uncached full-forward step", gen_probs),
               chk("G02 generate() passes offsets [3] to the prefill and to every decode step", dec_probs)]
    checks.append(chk("G03 uncached full-forward greedy equals cached generate() for all tokens (bf16 may flip an argmax; reported, not essential)",
                      [] if all(p["generation"]["uncached_full_equal"] for p in d["per_row"]) else ["token sequences differ"], essential=False))
    checks.append(chk("G04 greedy tokens with activation differ from the base model for at least one row (12 smoke steps can leave them equal; reported, not essential)",
                      [] if any(p["generation"]["tokens_active_differ_from_base"] for p in d["per_row"]) else ["identical tokens for every probe row"], essential=False))
    # save -> reload
    with open(os.path.join(out_dir, "adapter_config.json")) as f:
        saved = json.load(f)
    checks.append(chk("S01 saved adapter_config.json: alora_invocation_tokens, LoRA recipe, peft_type LORA", S.saved_config_problems(saved)))
    r0 = rows[0]
    base2 = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.bfloat16, device_map={"": 0})
    m2 = PeftModel.from_pretrained(base2, out_dir)
    m2.eval()
    rec.reset()
    l2 = fwd(m2, r0["ids"])
    off2 = rec.calls[0][3] if rec.calls else None
    l1 = fwd(model, r0["ids"])
    nf = d["per_row"][0]["noise_floor"]
    # ---- execution-regime attribution (after job 25100223: identical weights, fresh instance, still 0.89 apart). S02 and S02c are compared in the REAL evaluation regime (plain, no autocast); the wrapped regime is kept as informational diagnostics.
    regime_log = {}

    @torch.no_grad()
    def fwd2(m_, ids_, disable=False, raw=False, ac=False, tag=None):
        t_ = torch.tensor([ids_], device=dev)
        with (m_.disable_adapter() if disable else contextlib.nullcontext()), (torch.autocast("cuda", dtype=torch.bfloat16) if ac else contextlib.nullcontext()):
            if tag:
                regime_log[tag] = {"wrapper_bypassed": bool(raw or vars(m_).get("forward") is None), "autocast_active": bool(torch.is_autocast_enabled("cuda")), "raw_class_forward": bool(raw), "autocast_requested": bool(ac)}
            out_ = type(m_).forward(m_, input_ids=t_) if raw else m_(input_ids=t_)       # raw = the class forward, bypassing any wrapper stored on the instance (the instance is never modified)
        return out_.logits.float()

    def runtime_state(m_):
        mods = list(m_.modules())
        fw = vars(m_).get("forward")
        return {"instance_forward_attr": fw is not None, "forward_repr": repr(m_.forward)[:160], "has_original_forward": hasattr(m_, "_original_forward"), "training": bool(m_.training),
                "attn_implementation": getattr(m_.get_base_model().config, "_attn_implementation", None), "use_cache": getattr(m_.get_base_model().config, "use_cache", None),
                "gradient_checkpointing": getattr(m_.get_base_model(), "is_gradient_checkpointing", None), "hf_device_map": bool(getattr(m_, "hf_device_map", None)),
                "n_forward_hooks": sum(len(x._forward_hooks) for x in mods), "n_forward_pre_hooks": sum(len(x._forward_pre_hooks) for x in mods), "n_hf_hooks": sum(1 for x in mods if hasattr(x, "_hf_hook")),
                "active_adapters": list(m_.active_adapters), "peft_config_keys": sorted(m_.peft_config),
                "param_dtypes_base": sorted({str(p_.dtype) for n_, p_ in m_.named_parameters() if "lora_" not in n_}), "param_dtypes_lora": sorted({str(p_.dtype) for n_, p_ in m_.named_parameters() if "lora_" in n_})}
    fw_before = vars(model).get("forward")
    ids0 = r0["ids"]
    # S02 and S02c use the REAL evaluation regime: plain class forward, no autocast, on BOTH instances (lm-eval HFLM runs the PEFT model without autocast: mixed_precision_dtype=None)
    l1_plain = fwd2(model, ids0, raw=True, tag="trained_plain")
    regime_log["reloaded_plain"] = {"wrapper_bypassed": vars(m2).get("forward") is None, "autocast_active": bool(torch.is_autocast_enabled("cuda")), "raw_class_forward": False, "autocast_requested": False}
    # S02 decomposition (added after job 25099974 failed S02): WHERE does the difference come from? Exact weight comparisons first, then a control instance.
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from peft.utils import load_peft_weights

    def tdiff(x, y):
        xf, yf = x.detach().float().cpu(), y.detach().float().cpu()
        return float((xf - yf).abs().max()) if xf.shape == yf.shape else float("inf"), int((~torch.isfinite(xf)).sum() + (~torch.isfinite(yf)).sum())
    mem_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    file_sd = {k: v.cpu() for k, v in load_peft_weights(out_dir, device="cpu").items()}
    re_sd = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(m2).items()}
    w_mem_file, w_file_re = S.compare_state_dicts(mem_sd, file_sd, tdiff), S.compare_state_dicts(file_sd, re_sd, tdiff)
    lb2 = fwd(m2, r0["ids"], True)
    reload_vs_base = float((l2 - lb2).abs().max())
    set_peft_model_state_dict(m2, mem_sd)                               # the in-memory adapter weights, put into the FRESH instance without touching any file
    l3 = fwd2(m2, ids0, tag="fresh_with_memory_weights_plain")
    ctl = {"logit_diff": float((l1_plain - l3).abs().max()), "noise_floor": nf}
    pm, pf = dict(model.named_parameters()), dict(m2.named_parameters())
    bm, bf = {n_: b_ for n_, b_ in model.named_buffers() if "lora_" not in n_}, {n_: b_ for n_, b_ in m2.named_buffers() if "lora_" not in n_}
    base_names = sorted(n_ for n_ in set(pm) & set(pf) if "lora_" not in n_)
    bad_p = [n_ for n_ in base_names if pm[n_].dtype != pf[n_].dtype or not torch.equal(pm[n_], pf[n_])]
    bad_b = [n_ for n_ in sorted(set(bm) & set(bf)) if bm[n_].dtype != bf[n_].dtype or not torch.equal(bm[n_], bf[n_])]
    cfg_a, cfg_b = model.get_base_model().config.to_dict(), m2.get_base_model().config.to_dict()
    t_ref = fwd2(model, ids0)
    f_plain, f_ac = fwd2(m2, ids0), fwd2(m2, ids0, ac=True)
    mx_ = lambda a_, b_: float((a_ - b_).abs().max())
    reg = {"mem_patched_vs_fresh_plain": mx_(t_ref, f_plain), "mem_raw_vs_fresh_plain": mx_(fwd2(model, ids0, raw=True), f_plain), "mem_patched_vs_fresh_autocast": mx_(t_ref, f_ac),
           "mem_raw_vs_mem_patched": mx_(fwd2(model, ids0, raw=True), t_ref), "trained_repeat": mx_(t_ref, fwd2(model, ids0)), "noise_floor": nf,
           "base_only": {"mem_patched_vs_fresh_plain": mx_(fwd2(model, ids0, True), fwd2(m2, ids0, True)), "mem_raw_vs_fresh_plain": mx_(fwd2(model, ids0, True, raw=True), fwd2(m2, ids0, True)),
                         "fresh_autocast_vs_fresh_plain": mx_(fwd2(m2, ids0, True, ac=True), fwd2(m2, ids0, True))}}
    reg["verdict"] = S.regime_verdict(reg)
    d["s02_regime"] = {"numbers": reg, "runtime_state": {"in_memory": runtime_state(model), "fresh": runtime_state(m2)},
                       "base_parameters": {"compared": len(base_names), "differing": len(bad_p), "differing_names": bad_p[:5], "only_in_memory": sorted(set(pm) - set(pf))[:3], "only_in_fresh": sorted(set(pf) - set(pm))[:3]},
                       "base_buffers": {"compared": len(set(bm) & set(bf)), "differing": len(bad_b), "differing_names": bad_b[:5]},
                       "config_keys_differing": sorted(k for k in set(cfg_a) | set(cfg_b) if cfg_a.get(k) != cfg_b.get(k) and k != "transformers_version")}
    tol_ = nf + 1e-3
    checks.append(chk("S02d regime control: a fresh model under bf16 autocast equals the wrapped (autocast) in-memory model (same tolerance as S02; informational)", S.control_problems({"logit_diff": reg["mem_patched_vs_fresh_autocast"], "noise_floor": nf}), essential=False))
    checks.append(chk("S02e cross-regime discrepancy: wrapped (autocast) in-memory model vs fresh plain model, RECORDED, not a serialization gate (nonzero is the expected effect of the wrapper)", [], essential=False,
                      detail_ok=f"max abs diff {reg['mem_patched_vs_fresh_plain']:.6g} (tolerance {tol_:.3g})"))
    checks.append(chk("S02f frozen base parameters and buffers identical between the trained instance and the fresh instance (exact)", ([] if not bad_p else [f"{len(bad_p)} base parameters differ, e.g. {bad_p[:2]}"]) + ([] if not bad_b else [f"{len(bad_b)} base buffers differ, e.g. {bad_b[:2]}"]), essential=False))
    checks.append(chk("S02a saved adapter file == in-memory trained adapter (keys, dtypes, values, exact)", S.weight_roundtrip_problems(w_mem_file, "memory vs file")))
    checks.append(chk("S02b reloaded model holds exactly the saved weights (exact)", S.weight_roundtrip_problems(w_file_re, "file vs reloaded model")))
    checks.append(chk("S02c control: a fresh instance carrying the in-memory adapter weights reproduces the in-memory logits (same tolerance as S02)", S.control_problems(ctl)))
    forward_untouched = vars(model).get("forward") is fw_before
    rt_mem, rt_fresh = d["s02_regime"]["runtime_state"]["in_memory"], d["s02_regime"]["runtime_state"]["fresh"]
    d["s02_regime"]["regime_log"], d["s02_regime"]["forward_untouched"] = regime_log, forward_untouched
    d["s02_regime"]["s02_comparison"] = {"s02_and_s02c_quantity": "trained instance via the plain class forward vs fresh instance (plain), no autocast on either", "trained_plain_repeat": mx_(l1_plain, fwd2(model, ids0, raw=True))}
    checks.append(chk("S02g mechanism: the trained instance carries an instance-level forward wrapper (Accelerate autocast), the fresh one does not, and the wrapper changes the logits (informational)",
                      S.wrapper_state_problems(rt_mem, rt_fresh, reg["mem_patched_vs_fresh_plain"], tol_), essential=False, detail_ok=f"wrapper: {rt_mem['forward_repr'][:90]}"))
    checks.append(chk("S02h S02 and S02c compared identical execution regimes: plain class forward on both instances, no autocast, the trained instance's forward attribute untouched",
                      S.regime_match_problems({k: regime_log[k] for k in ("trained_plain", "reloaded_plain", "fresh_with_memory_weights_plain") if k in regime_log}, forward_untouched)))
    d["s02_decomposition"] = {"memory_vs_file": w_mem_file, "file_vs_reloaded": w_file_re, "control": ctl, "reload_vs_base_max_abs_diff": reload_vs_base,
                              "memory_vs_base_max_abs_diff": max(d["per_row"][0]["prefix_max_abs_diff"], d["per_row"][0]["suffix_max_abs_diff"]), "dtypes": {"memory": sorted({str(v.dtype) for v in mem_sd.values()}), "file": sorted({str(v.dtype) for v in file_sd.values()})},
                              "model_training_flag": bool(model.training), "reloaded_training_flag": bool(m2.training)}
    rl = {"config_tokens": list(model.peft_config["default"].alora_invocation_tokens or []), "config_tokens_reloaded": list(m2.peft_config["default"].alora_invocation_tokens or []),
          "offsets_reloaded": off2, "offsets_expected": [len(r0["ids"]) - r0["start"]], "logit_diff_vs_trained": float((l1_plain - l2).abs().max()), "noise_floor": nf}
    d["reload"] = rl
    checks.append(chk("S02 reload: alora_invocation_tokens preserved, offsets correct, logits equal the trained model's", S.reload_problems(rl)))
    del m2, base2
    gc.collect()
    torch.cuda.empty_cache()
    return d, checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs-dir", required=True, help="the R2 smoke inputs (r2_smoke_inputs_v1)")
    ap.add_argument("--parent-inputs-dir", required=True, help="the full R1 inputs the smoke rows were taken from (read only)")
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir", default=None)
    A = ap.parse_args()
    snapshot = A.snapshot_dir or PF.default_snapshot_dir()
    ref = []
    try:
        with open(os.path.join(A.inputs_dir, "r2_smoke_manifest.json")) as f:
            manifest = json.load(f)
        with open(os.path.join(A.parent_inputs_dir, "r1_manifest.json")) as f:
            parent_manifest = json.load(f)
        lines = C.read_lines(os.path.join(A.inputs_dir, manifest["data_file"]))
        parent_lines = C.read_lines(os.path.join(A.parent_inputs_dir, parent_manifest["data_file"]))
        out_dir_planned = os.path.join(os.path.abspath(A.out_base), A.run_id, "train_output")
        argv = S.wrapper_argv(snapshot, os.path.join(A.inputs_dir, manifest["data_file"]), out_dir_planned, os.path.join(os.path.abspath(A.out_base), A.run_id, "wrapper_report.json"))
        ref = refusals(A, manifest, parent_manifest, lines, parent_lines, snapshot, argv)
        if P.sha256_file(os.path.join(A.inputs_dir, manifest["data_file"])) != manifest.get("data_sha256"):
            ref.append("smoke data file sha256 differs from its manifest")
        if not os.path.isdir(os.path.abspath(A.out_base)):
            ref.append(f"output base does not exist: {A.out_base}")
        import torch
        gf = PF.collect_gpu_facts()
        if not gf.get("cuda_available") or gf.get("device_count") != 1:
            ref.append(f"exactly one visible CUDA device is required, found {gf.get('device_count')}")
    except (OSError, ValueError, KeyError) as e:
        ref.append(f"cannot read the inputs: {e}")
    if ref:
        print("R2 SMOKE REFUSED (nothing was created):\n  " + "\n  ".join(ref), file=sys.stderr)
        sys.exit(2)

    import torch
    import transformers
    import peft
    import r2_smoke_trainer as RT
    import run_r0 as RR
    run_dir = P.create_run_dir(os.path.abspath(A.out_base), A.run_id)
    out_dir = os.path.join(run_dir, "train_output")
    phases, checks, o, diag, t0, trainer = {"training": None, "verification": None}, [], {}, {}, time.time(), None
    try:
        P.write_json_exclusive(os.path.join(run_dir, "run_metadata.json"), {
            "run_id": A.run_id, "purpose": S.PURPOSE, "started_unix": t0, "host": platform.node(), "python": sys.version, "gpu": gf,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}, "wrapper_argv": argv,
            "manifest_sha256": P.sha256_file(os.path.join(A.inputs_dir, "r2_smoke_manifest.json")), "data_sha256": manifest["data_sha256"], "script_sha256": S.current_hashes(),
            "invocation_ids": INV, "snapshot": snapshot, "lora_init_seeded": False, "torch_initial_seed_at_start": torch.initial_seed(),
            "env": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_RESTART_COUNT", "SLURM_JOB_NODELIST", "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE")}})
        RT.install_recorder()
        RT.install_lora_config_patch()
        import run_train_lora
        from zero_safe_trainer import ZeroSafeTrainer
        if ZeroSafeTrainer.instances:
            raise RuntimeError("a Trainer already exists in this process")
        torch.cuda.reset_peak_memory_stats(0)
        old = sys.argv
        sys.argv = ["run_train_lora.py"] + argv
        try:
            run_train_lora.main()
        except (Exception, SystemExit) as e:
            phases["training"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            sys.argv = old
        trainer = ZeroSafeTrainer.instances[-1] if ZeroSafeTrainer.instances else None
        if phases["training"] is None and trainer is None:
            phases["training"] = "no trainer instance was created"
        if phases["training"] is None:
            o = RR.collect(trainer, out_dir)
            r2 = trainer.r2
            checks.append(chk("T01 alora_invocation_tokens injected into the ORIGINAL LoraConfig recipe, nothing else changed", [] if RT.INJECTION["injected"] else ["no injection happened"]
                              + S.injected_config_problems(RT.INJECTION["seen"] or {}), detail_ok=json.dumps(RT.INJECTION["seen"], sort_keys=True)))
            facts = {"class": f"{type(trainer).__module__}:{type(trainer).__name__}", "mro": [f"{c.__module__}.{c.__name__}" for c in type(trainer).__mro__], "instances": len(ZeroSafeTrainer.instances),
                     "zero_target_report": trainer.zero_target_report()}
            o["trainer_facts"] = facts
            names = {c.rpartition(".")[2] for c in facts["mro"]}
            checks.append(chk("T02 the Trainer is R2SmokeTrainer < R0Trainer < SmokeTrainer < ZeroSafeTrainer (corrected protocol), exactly one instance",
                              [] if {"R2SmokeTrainer", "R0Trainer", "SmokeTrainer", "ZeroSafeTrainer"} <= names and facts["instances"] == 1 else [f"mro {sorted(names)}, instances {facts['instances']}"]))
            pa = P.args_problems(o["training_args"], R.R0_EXPECTED_ARGS) + [f"{k}: expected {v}, found {o['training_args'].get(k)}" for k, v in R.RUNTIME_DEFAULTS.items() if o["training_args"].get(k) != v]
            checks.append(chk("T03 TrainingArguments equal R1's (3 epochs, batch 2 x 8, LR 2e-4 cosine, warmup 0.05, bf16, adamw_torch, clip 1.0, no weight decay)", pa))
            of = o.get("optimizer_facts") or {}
            checks.append(chk("T04 optimizer is the non-fused torch AdamW", [] if of.get("class") == R.OPTIMIZER_CLASS and of.get("fused") in (False, None) else [f"{of.get('class')} fused={of.get('fused')}"]))
            steps = S.smoke_steps()["total_steps"]
            tp = [] if o["global_step"] == steps else [f"global_step {o['global_step']} != {steps}"]
            tp += [] if o["dataset_sizes"] == {"train": S.SMOKE_N_TRAIN, "eval": S.SMOKE_N_VAL} else [f"dataset sizes {o['dataset_sizes']}"]
            checks.append(chk(f"T05 {steps} optimizer steps, 54 / 6 rows", tp))
            cfg = trainer.model.peft_config["default"]
            cp = [] if o["trainable_params"] == EXPECTED_TRAINABLE else [f"trainable parameters {o['trainable_params']:,} != {EXPECTED_TRAINABLE:,}"]
            cp += [] if list(cfg.alora_invocation_tokens or []) == INV else [f"model config tokens {cfg.alora_invocation_tokens}"]
            cp += P.lora_problems(o["lora_config"])
            checks.append(chk("T06 the model carries the aLoRA config, the original LoRA recipe and 31,129,600 trainable parameters", cp))
            for name, key in (("T07 every real TRAINING forward pass", "train_forwards"), ("T08 every real EVALUATION forward pass", "eval_forwards")):
                probs = []
                for i, f in enumerate(r2[key]):
                    probs += [f"forward {i}: {p}" for p in S.forward_record_problems(f)]
                checks.append(chk(f"{name}: PEFT passed the independently computed offsets to all 280 modules; supervised tokens lie inside the active window ({len(r2[key])} passes)", probs))
            checks.append(chk("T09 forward passes were observed (not vacuous)", [] if len(r2["train_forwards"]) >= 3 * S.SMOKE_N_TRAIN // 2 and r2["eval_forwards"] else ["too few recorded forward passes"]))
            checks.append(chk("T10 finite gradients on all 560 LoRA tensors and finite weights after every optimizer step", S.grad_problems(o["steps"], steps)))
            checks.append(chk("T11 LoRA A/B weights changed after the optimizer steps", S.weight_change_problems(r2["weights"])))
            ev = o.get("eval_metrics_history") or []
            checks.append(chk("T12 evaluation loss finite in every epoch", [] if ev and all(isinstance(h.get("eval_loss"), float) and h["eval_loss"] == h["eval_loss"] and abs(h["eval_loss"]) != float("inf") for h in ev) else ["missing or non-finite eval loss"]))
            fw = r2["train_forwards"]
            o["aLoRA_forward_summary"] = {"train_forwards": len(fw), "eval_forwards": len(r2["eval_forwards"]), "rows_with_supervision": sum(1 for f in fw for x in f["first_supervised"] if x is not None),
                                          "rows_without_supervision": sum(1 for f in fw for x in f["first_supervised"] if x is None),
                                          "rows_without_activation_offset": sum(1 for f in fw for x in f["offsets"] if x is None), "weights": r2["weights"]}
            for f in fw + r2["eval_forwards"]:
                f.pop("input_ids")
            o["aLoRA_forward_records"] = {"train": fw, "eval": r2["eval_forwards"]}
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
            tok.pad_token, tok.padding_side = tok.eos_token, "right"
            tmam, _, _ = C.load_original(os.path.join(HERE, "..", "..", "original_training", "scripts", "train_lora.py"))
            prow = probe_rows(lines, manifest, tok, tmam)
            if len(prow) < 3:
                phases["verification"] = f"only {len(prow)} usable probe rows"
            else:
                diag, dchecks = diagnostics(trainer, snapshot, out_dir, prow, tok.eos_token_id, RT)
                checks += dchecks
            bad = [c["name"] for c in checks if not c["ok"] and c["essential"]]
            if bad:
                phases["verification"] = f"{len(bad)} essential check(s) failed: " + "; ".join(bad)
    except (Exception, SystemExit) as e:
        phases["training" if not o else "verification"] = f"unexpected {type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        try:
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
        status, code = final_status(phases, checks)
        warnings = [c["name"] for c in checks if not c["ok"] and not c["essential"]]
        for name, obj in (("observations.json", o), ("diagnostics.json", diag), ("checks.json", checks),
                          ("status.json", {"status": status, "exit_code": code, "phases": phases, "warnings": warnings, "run_id": A.run_id, "purpose": S.PURPOSE,
                                           "manifest_sha256": P.sha256_file(os.path.join(A.inputs_dir, "r2_smoke_manifest.json")), "wall_seconds": round(time.time() - t0, 1),
                                           "lmeval_probe_required_before_full_r2": True,
                                           "note": "R2 aLoRA bounded GPU SMOKE (engineering check, not a result); the lm-eval activation probe is a separate step"})):
            try:
                P.write_json_exclusive(os.path.join(run_dir, name), obj)
            except (OSError, TypeError) as e:
                print(f"could not write {name}: {e}", file=sys.stderr)
        for c in checks:
            print(("PASS " if c["ok"] else ("FAIL " if c["essential"] else "WARN ")) + c["name"] + ("" if c["ok"] else f"  [{c['detail']}]"))
        print(f"R2 SMOKE STATUS: {status} (exit {code}); run dir {run_dir}")
    sys.exit(code)


if __name__ == "__main__":
    main()
