#!/usr/bin/env python3
"""READ-ONLY diagnosis of the S02 failure of an existing R2 smoke run (job 25099974: reloaded adapter logits differed from the in-memory trained model by 1.25). Needs torch + transformers + peft + safetensors and
ONE GPU (BGU, via r2_s02_diagnose.sbatch). It never trains and never writes into the smoke run: the run directory is only read, results go to a NEW directory (created exclusively, refused if it exists).

The in-memory model of that run no longer exists, so this script measures what survives: the saved adapter file, every saved checkpoint, and the recorded diagnostics.json of the run. It answers, with numbers:
  W. Is the top-level saved adapter the BEST checkpoint or the LAST one? Do the saved files differ from each other, in dtype, keys, finiteness, or B-initialisation (B all zero would mean untrained)?
  L. On the same probe row as S02: how far is each saved adapter (top-level, best, last) from the base model, how reproducible is a reload (two independent loads), and how does that compare with the RECORDED
     in-memory-vs-base difference of the run (diagnostics.json per_row[0])?
The verdict labels come from r2_smoke.classify_s02 (pure, tested). Exit 0 always once the output directory exists (this is a diagnosis, not a gate); exit 2 if refused (nothing written).
"""
import argparse
import contextlib
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_alora_cpu_check as C  # noqa: E402
import r2_smoke as S  # noqa: E402
import smoke_plan as P  # noqa: E402

RUN_RE = re.compile(r"^r2smoke-[1-9][0-9]*-r(0|[1-9][0-9]{0,5})$")


def refusals(A):
    ref = []
    run = os.path.abspath(A.run_dir)
    out = os.path.abspath(A.out_dir)
    if not RUN_RE.match(os.path.basename(run)) or os.path.basename(os.path.dirname(run)) != S.SMOKE_OUT_DIRNAME:
        ref.append(f"the run directory must be {S.SMOKE_OUT_DIRNAME}/r2smoke-<job>-r<n>: {run}")
    if os.path.exists(out):
        ref.append(f"output directory already exists: {out}")
    if out == run or out.startswith(run + os.sep) or run.startswith(out + os.sep):
        ref.append("the output directory must be outside the smoke run directory (provenance)")
    for bad in ("r0_runs", "r1_runs", "r1_smoke_runs", "r2_runs"):
        if f"{os.sep}{bad}{os.sep}" in out + os.sep:
            ref.append(f"output under {bad} is forbidden")
    for need in ("status.json", "diagnostics.json", "observations.json", os.path.join("train_output", "adapter_model.safetensors"), os.path.join("train_output", "adapter_config.json")):
        if not os.path.isfile(os.path.join(run, need)):
            ref.append(f"missing in the run directory: {need}")
    if not ref:
        with open(os.path.join(run, "status.json")) as f:
            st = json.load(f)
        if st.get("purpose") != S.PURPOSE:
            ref.append(f"not an R2 smoke run (purpose {st.get('purpose')})")
    return ref


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="the existing smoke run directory (read only), e.g. ~/ibm-benchson/r2_smoke_runs/r2smoke-25099974-r0")
    ap.add_argument("--inputs-dir", required=True, help="the R2 smoke inputs the run used (r2_smoke_inputs_v1)")
    ap.add_argument("--out-dir", required=True, help="NEW directory for diagnosis.json")
    ap.add_argument("--snapshot-dir", default=None)
    A = ap.parse_args()
    ref = refusals(A)
    if ref:
        print("S02 DIAGNOSIS REFUSED (nothing was written):\n  " + "\n  ".join(ref), file=sys.stderr)
        sys.exit(2)

    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import smoke_preflight as PF
    import run_r2_smoke as RS
    run, snapshot = os.path.abspath(A.run_dir), A.snapshot_dir or PF.default_snapshot_dir()
    train_out = os.path.join(run, "train_output")
    load = lambda p: json.load(open(p))
    obs, diag, status = load(os.path.join(run, "observations.json")), load(os.path.join(run, "diagnostics.json")), load(os.path.join(run, "status.json"))
    os.makedirs(os.path.abspath(A.out_dir), exist_ok=False)
    rep = {"run_dir": run, "run_status": status.get("status"), "best_model_checkpoint": obs.get("best_model_checkpoint"), "best_metric": obs.get("best_metric"), "global_step": obs.get("global_step"),
           "eval_loss_history": [{"epoch": h.get("epoch"), "step": h.get("step"), "eval_loss": h.get("eval_loss")} for h in obs.get("eval_metrics_history", [])],
           "recorded_reload": diag.get("reload"), "recorded_row0": {k: diag["per_row"][0].get(k) for k in ("file_row", "T", "start", "noise_floor", "prefix_max_abs_diff", "suffix_max_abs_diff")},
           "recorded_s02_decomposition_present": "s02_decomposition" in diag}

    # ---------- W: weights only
    tdiff = lambda x, y: (float((x.float() - y.float()).abs().max()) if x.shape == y.shape else float("inf"), int((~torch.isfinite(x.float())).sum() + (~torch.isfinite(y.float())).sum()))
    ckpts = sorted(glob.glob(os.path.join(train_out, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    files = {"saved": os.path.join(train_out, "adapter_model.safetensors")}
    files.update({os.path.basename(c): os.path.join(c, "adapter_model.safetensors") for c in ckpts if os.path.isfile(os.path.join(c, "adapter_model.safetensors"))})
    sds = {k: load_file(v, device="cpu") for k, v in files.items()}
    rep["files"] = {k: {"n_tensors": len(v), "dtypes": sorted({str(t.dtype) for t in v.values()}), "n_B_all_zero": sum(1 for n, t in v.items() if "lora_B" in n and not bool(t.float().any())),
                        "n_nonfinite": sum(int((~torch.isfinite(t.float())).sum()) for t in v.values())} for k, v in sds.items()}
    rep["saved_vs_checkpoint"] = {k: S.compare_state_dicts(sds["saved"], v, tdiff) for k, v in sds.items() if k != "saved"}
    best_name = os.path.basename(obs["best_model_checkpoint"]) if obs.get("best_model_checkpoint") else None
    last_name = ckpts and os.path.basename(ckpts[-1])
    eq = lambda k: (rep["saved_vs_checkpoint"][k]["n_differing"] == 0 and not rep["saved_vs_checkpoint"][k]["n_only_a"] and not rep["saved_vs_checkpoint"][k]["n_only_b"]) if k in rep["saved_vs_checkpoint"] else None
    rep["saved_equals_best"], rep["saved_equals_last"] = (eq(best_name) if best_name else None), (eq(last_name) if last_name else None)
    rep["best_checkpoint_is_last_checkpoint"] = bool(best_name and best_name == last_name)

    # ---------- L: logits on the S02 probe row
    with open(os.path.join(A.inputs_dir, "r2_smoke_manifest.json")) as f:
        manifest = json.load(f)
    lines = C.read_lines(os.path.join(A.inputs_dir, manifest["data_file"]))
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    tmam, _, _ = C.load_original(os.path.join(HERE, "..", "..", "original_training", "scripts", "train_lora.py"))
    row = RS.probe_rows(lines, manifest, tok, tmam)[0]
    rep["probe_row"] = {"file_row": row["file_row"], "length": len(row["ids"]), "start": row["start"], "matches_recorded_row0": row["file_row"] == diag["per_row"][0]["file_row"]}
    dev = torch.device("cuda:0")
    base = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.bfloat16, device_map={"": 0})
    m = PeftModel.from_pretrained(base, train_out, adapter_name="saved")
    m.eval()
    names = {"saved": train_out}
    for c in ckpts:
        n = os.path.basename(c)
        if os.path.isfile(os.path.join(c, "adapter_model.safetensors")):
            m.load_adapter(c, adapter_name=n)
            names[n] = c
    m.load_adapter(train_out, adapter_name="saved_again")
    names["saved_again"] = train_out
    m.eval()
    ids = torch.tensor([row["ids"]], device=dev)

    @torch.no_grad()
    def logits(adapter=None):
        with (m.disable_adapter() if adapter is None else contextlib.nullcontext()):
            if adapter is not None:
                m.set_adapter(adapter)
            return m(input_ids=ids).logits.float()
    lb1, lb2 = logits(None), logits(None)
    noise = float((lb1 - lb2).abs().max())
    L = {k: logits(k) for k in names}
    mx = lambda a, b: float((a - b).abs().max())
    rep["logits"] = {"noise_floor_base_twice": noise, "vs_base": {k: mx(v, lb1) for k, v in L.items()}, "saved_vs_saved_again": mx(L["saved"], L["saved_again"]),
                     "saved_vs_checkpoint": {k: mx(L["saved"], v) for k, v in L.items() if k.startswith("checkpoint-")},
                     "recorded_in_memory_vs_base": max(diag["per_row"][0]["prefix_max_abs_diff"], diag["per_row"][0]["suffix_max_abs_diff"]), "recorded_reload_vs_in_memory": diag["reload"]["logit_diff_vs_trained"]}
    # ---------- R: execution-regime replica. The failed runs' in-memory model was the post-training model, whose forward Accelerate replaced by a bf16-autocast wrapper; a fresh model is not wrapped.
    # One fresh model, the saved adapter, the SAME row, executed both ways, must reproduce the recorded numbers EXACTLY if that is the whole story.
    @torch.no_grad()
    def regime_logits(adapter, ac):
        with (m.disable_adapter() if adapter is None else contextlib.nullcontext()), (torch.autocast("cuda", dtype=torch.bfloat16) if ac else contextlib.nullcontext()):
            if adapter is not None:
                m.set_adapter(adapter)
            return m(input_ids=ids).logits.float()
    pl, ac_ = regime_logits("saved", False), regime_logits("saved", True)
    bpl, bac = regime_logits(None, False), regime_logits(None, True)
    dec = diag.get("s02_decomposition") or {}
    rr = {"ac_vs_plain": mx(ac_, pl), "vs_base_ac": mx(ac_, bac), "vs_base_plain": mx(pl, bpl), "base_ac_vs_base_plain": mx(bac, bpl), "plain_repeat": mx(pl, regime_logits("saved", False)), "ac_repeat": mx(ac_, regime_logits("saved", True)),
          "recorded_reload_diff": diag["reload"]["logit_diff_vs_trained"], "recorded_memory_vs_base": dec.get("memory_vs_base_max_abs_diff", rep["logits"]["recorded_in_memory_vs_base"]),
          "recorded_reload_vs_base": dec.get("reload_vs_base_max_abs_diff"), "noise_floor": diag["reload"]["noise_floor"]}
    rr["verdict"] = S.autocast_replica_verdict(rr)
    rep["autocast_replica"] = rr
    # first layer where the two regimes diverge (decoder-layer outputs, kept on the CPU, one pass each; 40 x [1,T,H] bf16 is a few hundred MB at most)
    layers = {int(mm.group(1)): mod for n, mod in m.named_modules() for mm in [re.search(r"\.layers\.(\d+)$", n)] if mm}
    store, hooks = {}, []
    for i, mod in layers.items():
        hooks.append(mod.register_forward_hook(lambda _m, _i, out, i=i: store.__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach().to("cpu", copy=True))))
    try:
        regime_logits("saved", False)
        plain_layers, store_ac = dict(store), {}
        store.clear()
        regime_logits("saved", True)
        store_ac = dict(store)
    finally:
        for h in hooks:
            h.remove()
    st = row["start"]
    per_layer = []
    for i in sorted(plain_layers):
        a, b = plain_layers[i].float(), store_ac[i].float()
        per_layer.append({"layer": i, "max_abs_diff": float((a - b).abs().max()), "before_invocation": float((a[:, :st] - b[:, :st]).abs().max()) if st > 0 else 0.0, "from_invocation": float((a[:, st:] - b[:, st:]).abs().max())})
    rep["layerwise_autocast_vs_plain"] = {"n_layers": len(per_layer), "first_layer_with_difference": next((p_["layer"] for p_ in per_layer if p_["max_abs_diff"] > 0), None),
                                           "first_layer_with_difference_before_invocation": next((p_["layer"] for p_ in per_layer if p_["before_invocation"] > 0), None), "layers": per_layer}
    del plain_layers, store_ac, store
    # facts about the serialization links: taken from the RECORDED decomposition of the run when it has one (job 25100223 onwards); otherwise they stay None = unavailable, not "unexplained"
    ok_w = lambda w, lab: not S.weight_roundtrip_problems(w, lab)
    facts = {"mem_vs_file_equal": ok_w(dec["memory_vs_file"], "m") if dec.get("memory_vs_file") else None, "file_vs_reloaded_equal": ok_w(dec["file_vs_reloaded"], "r") if dec.get("file_vs_reloaded") else None,
             "control_diff": (dec.get("control") or {}).get("logit_diff"), "reload_diff": diag["reload"]["logit_diff_vs_trained"], "noise_floor": diag["reload"]["noise_floor"],
             "reload_vs_base": rep["logits"]["vs_base"]["saved"], "memory_vs_base": rep["logits"]["recorded_in_memory_vs_base"], "saved_equals_best": rep["saved_equals_best"],
             "saved_equals_last": rep["saved_equals_last"], "best_equals_last": rep["best_checkpoint_is_last_checkpoint"]}
    rep["facts"] = facts
    rep["verdict"] = S.combine_verdicts(facts, rr["verdict"])
    rep["verdict_labels"] = rep["verdict"]["serialization_equivalence"]          # kept for readers of the earlier report layout
    rep["interpretation_notes"] = ["The in-memory model of a finished run no longer exists. Measurements that need it are reported as unavailable (verdict.historical_in_memory_measurements_unavailable), never as an unexplained discrepancy; the cause is established by the autocast replica, not by them.",
                                   "reload_vs_base ~ 0 while recorded_in_memory_vs_base is clearly larger means the reloaded adapter is inert.",
                                   "If saved == last checkpoint, but best != last, the in-memory model of the failed run (best loaded) can differ from the saved file only if best_checkpoint differs from the last one."]
    P.write_json_exclusive(os.path.join(os.path.abspath(A.out_dir), "diagnosis.json"), rep)
    print(json.dumps({k: rep[k] for k in ("best_model_checkpoint", "saved_equals_best", "saved_equals_last", "best_checkpoint_is_last_checkpoint", "verdict")}, indent=1))
    print("logits:", json.dumps(rep["logits"], indent=1))
    print("autocast replica:", json.dumps({k: v for k, v in rep["autocast_replica"].items()}, indent=1))
    print("first layer with a difference (autocast vs plain):", rep["layerwise_autocast_vs_plain"]["first_layer_with_difference"], "| before the invocation:", rep["layerwise_autocast_vs_plain"]["first_layer_with_difference_before_invocation"])
    print("S02 DIAGNOSIS WRITTEN:", os.path.join(os.path.abspath(A.out_dir), "diagnosis.json"))


if __name__ == "__main__":
    main()
