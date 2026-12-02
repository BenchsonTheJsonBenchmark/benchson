#!/usr/bin/env python3
"""R0 vs June comparison, computed only from files (stdlib only, read-only on inputs; outputs go to --out-dir (regenerable, overwritten)).

  python compare_r0_june.py --june-log original_training/reference/train_log_v2.txt --r0-dir r0_results/r0-24563938-r0 --out-dir controlled_experiment/results/r0_vs_june

Writes comparison_numbers.json and comparison_tables.md. Every number is read from a file; nothing is typed in. Missing files stop the script.
"""
import argparse
import ast
import json
import math
import os
import re
import statistics as S

TOTAL, WARM_FRAC, PEAK_LR, MB_PER_WINDOW, WINDOWS_PER_EPOCH, EPOCHS = 507, 0.05, 2e-4, 8, 169, 3


def lr_formula(step):
    w = math.ceil(WARM_FRAC * TOTAL)
    return PEAK_LR * step / w if step < w else PEAK_LR * 0.5 * (1 + math.cos(math.pi * (step - w) / (TOTAL - w)))


def parse_june(path):
    txt = open(path, encoding="utf-8", errors="replace").read().replace("\r", "\n")
    grab = lambda key: [ast.literal_eval(m) for m in re.findall(r"\{'%s'.*?\}" % key, txt)]
    train = [{k: float(v) for k, v in d.items()} for d in grab("loss")]
    evals = [{k: float(v) for k, v in d.items()} for d in grab("eval_loss")]
    summ = [{k: float(v) for k, v in d.items()} for d in grab("train_runtime")]
    if len(train) != 25 or len(evals) != 3 or len(summ) != 1:
        raise SystemExit(f"unexpected June log structure: {len(train)} train, {len(evals)} eval, {len(summ)} summary")
    for i, d in enumerate(train):
        d["step"] = 20 * (i + 1)
    return train, evals, summ[0], ("warmup_ratio is deprecated" in txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--june-log", required=True)
    ap.add_argument("--r0-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    jt, je, jsum, june_warmup_ratio_warning = parse_june(a.june_log)
    obs = json.load(open(os.path.join(a.r0_dir, "observations.json")))
    state = json.load(open(os.path.join(a.r0_dir, "train_output", "checkpoint-507", "trainer_state.json")))
    state338 = json.load(open(os.path.join(a.r0_dir, "train_output", "checkpoint-338", "trainer_state.json")))
    status = json.load(open(os.path.join(a.r0_dir, "status.json")))
    checks = json.load(open(os.path.join(a.r0_dir, "checks.json")))
    meta = json.load(open(os.path.join(a.r0_dir, "run_metadata.json")))
    man = json.load(open(os.path.join(a.r0_dir, "r0_manifest.json")))
    lh = obs["log_history"]
    rt = [h for h in lh if "loss" in h and "eval_loss" not in h and "train_loss" not in h]
    re_ = [h for h in lh if "eval_loss" in h]
    rsum = [h for h in lh if "train_loss" in h][0]
    if len(rt) != 25 or len(re_) != 3:
        raise SystemExit("unexpected R0 log_history structure")
    n = {}
    n["files_consistent"] = {"trainer_state_ckpt507_log_history_is_prefix_of_observations": state["log_history"] == lh[:len(state["log_history"])],
                             "only_entry_after_ckpt507_is_the_final_train_summary": [h for h in lh[len(state["log_history"]):]] == [rsum],
                             "trainer_state_ckpt338_is_prefix": state338["log_history"] == lh[:len(state338["log_history"])],
                             "steps_in_log_equal_june_steps": [h["step"] for h in rt] == [d["step"] for d in jt]}
    rows = []
    for j, r in zip(jt, rt):
        rows.append({"step": j["step"], "epoch": round(j["epoch"], 3), "june_loss": j["loss"], "r0_loss": r["loss"], "loss_ratio": r["loss"] / j["loss"],
                     "june_grad_norm": j["grad_norm"], "r0_grad_norm": r["grad_norm"], "june_lr": j["learning_rate"], "r0_lr": r["learning_rate"],
                     "lr_formula_prev_step": lr_formula(j["step"] - 1)})
    n["per_logged_step"] = rows
    log_ratio = [math.log(r["loss_ratio"]) for r in rows]
    lj, lr0 = [math.log(r["june_loss"]) for r in rows], [math.log(r["r0_loss"]) for r in rows]
    mj, m0 = S.mean(lj), S.mean(lr0)
    corr = sum((x - mj) * (y - m0) for x, y in zip(lj, lr0)) / math.sqrt(sum((x - mj) ** 2 for x in lj) * sum((y - m0) ** 2 for y in lr0))
    n["loss_similarity"] = {"corr_of_log_loss": corr, "mean_abs_log_ratio": S.mean(abs(x) for x in log_ratio), "geomean_ratio": math.exp(S.mean(log_ratio)),
                            "mean_abs_log_ratio_first8": S.mean(abs(x) for x in log_ratio[:8]), "mean_abs_log_ratio_last9": S.mean(abs(x) for x in log_ratio[16:]),
                            "ratio_at_step_20": rows[0]["loss_ratio"]}
    seg = [(0, 8), (8, 16), (16, 25)]
    n["per_epoch_logged"] = [{"epoch": e + 1, "june_mean_loss": S.mean(r["june_loss"] for r in rows[a_:b]), "r0_mean_loss": S.mean(r["r0_loss"] for r in rows[a_:b]),
                              "june_median_grad_norm": S.median(r["june_grad_norm"] for r in rows[a_:b]), "r0_median_grad_norm": S.median(r["r0_grad_norm"] for r in rows[a_:b])}
                             for e, (a_, b) in enumerate(seg)]
    n["lr"] = {"warmup_steps": math.ceil(WARM_FRAC * TOTAL), "june_max_rel_err_vs_formula": max(abs(r["june_lr"] - r["lr_formula_prev_step"]) / r["lr_formula_prev_step"] for r in rows),
               "r0_max_rel_err_vs_formula_logged": max(abs(r["r0_lr"] - r["lr_formula_prev_step"]) / r["lr_formula_prev_step"] for r in rows),
               "r0_max_abs_err_all_507_steps": max(abs(s["lr"] - lr_formula(i)) for i, s in enumerate(obs["steps"])),
               "june_log_shows_warmup_ratio_deprecation_warning": june_warmup_ratio_warning,
               "june_lr_rounding_note": "June values carry 4 significant digits, so relative errors up to ~5e-4 are rounding"}
    n["eval"] = [{"epoch": e + 1, "june": j["eval_loss"], "r0": r["eval_loss"], "ratio": r["eval_loss"] / j["eval_loss"], "r0_minus_june": r["eval_loss"] - j["eval_loss"],
                  "june_eval_runtime_s": j["eval_runtime"], "r0_eval_runtime_s": r["eval_runtime"]} for e, (j, r) in enumerate(zip(je, re_))]
    n["eval_epoch2_to_3_change"] = {"june": je[2]["eval_loss"] / je[1]["eval_loss"] - 1, "r0": re_[2]["eval_loss"] / re_[1]["eval_loss"] - 1}
    n["best_checkpoint"] = {"june_best_by_logged_eval": 3, "r0_best_model_checkpoint": obs["best_model_checkpoint"].rsplit("/", 1)[-1], "r0_best_metric": obs["best_metric"],
                            "r0_epoch2_minus_epoch3_eval": re_[1]["eval_loss"] - re_[2]["eval_loss"]}
    n["summary"] = {"june": jsum, "r0": rsum, "train_loss_ratio": rsum["train_loss"] / jsum["train_loss"], "runtime_ratio": rsum["train_runtime"] / jsum["train_runtime"],
                    "throughput_gain_samples_per_s": rsum["train_samples_per_second"] / jsum["train_samples_per_second"] - 1}
    # R0 per-optimizer-step series rebuilt from micro-batch losses (loss path = sum over the window, as the Trainer logs it)
    mb, step_loss, i = obs["train_microbatches"], [], 0
    for _e in range(EPOCHS):
        for w in range(WINDOWS_PER_EPOCH):
            k = MB_PER_WINDOW if w < WINDOWS_PER_EPOCH - 1 else 6
            step_loss.append(sum(m["loss"] for m in mb[i:i + k]))
            i += k
    mism = sum(1 for h in rt if abs(S.mean(step_loss[h["step"] - 20:h["step"]]) - h["loss"]) > 1e-6)
    gn = [s["grad_norm"] for s in obs["steps"]]
    n["r0_step_series"] = {"windows": len(step_loss), "microbatches_used": i, "log_history_loss_equals_mean_of_20_step_losses_mismatches": mism,
                           "per_epoch": [{"epoch": e + 1, "mean_step_loss": S.mean(step_loss[e * 169:(e + 1) * 169]), "median_step_loss": S.median(step_loss[e * 169:(e + 1) * 169]),
                                          "max_step_loss": max(step_loss[e * 169:(e + 1) * 169]),
                                          "p90_over_median": sorted(step_loss[e * 169:(e + 1) * 169])[152] / S.median(step_loss[e * 169:(e + 1) * 169]),
                                          "mean_observer_grad_norm": S.mean(gn[e * 169:(e + 1) * 169]), "max_observer_grad_norm": max(gn[e * 169:(e + 1) * 169])} for e in range(3)],
                           "observer_grad_norm_note": "observer runs after clipping (values never exceed 1.0; logged grad_norm equals them where < 1)",
                           "steps_at_clip_limit(>=0.9999)": sum(g >= 0.9999 for g in gn), "last_step_at_clip_limit": max((k for k, g in enumerate(gn) if g >= 0.9999), default=None),
                           "mean_loss_last_50_steps": S.mean(step_loss[-50:]), "mean_loss_previous_50_steps": S.mean(step_loss[-100:-50]),
                           "global_max_step_loss_after_step_30": max(step_loss[30:]), "argmax_after_step_30": 30 + step_loss[30:].index(max(step_loss[30:]))}
    ws = [v for p in man["prediction"]["per_epoch"] for v in p["window_supervised"]]
    ordered = sorted(ws)
    spikes = [k for k in range(30, TOTAL) if step_loss[k] > 4 * S.median(step_loss[max(0, k - 10):k + 11])]
    n["r0_spike_analysis"] = {"definition": "step loss > 4 x median of its +-10-step neighbourhood (step >= 30)", "count": len(spikes),
                              "per_epoch": [sum(1 for k in spikes if e * 169 <= k < (e + 1) * 169) for e in range(3)],
                              "median_window_supervised_tokens_at_spikes": S.median(ws[k] for k in spikes) if spikes else None, "median_window_supervised_tokens_all": S.median(ws),
                              "fraction_of_spikes_in_lowest_quartile_token_windows": (sum(ws[k] <= ordered[len(ws) // 4] for k in spikes) / len(spikes)) if spikes else None,
                              "max_spike_step_loss": max((step_loss[k] for k in spikes), default=None)}
    n["r0_run"] = {"status": status["status"], "exit_code": status["exit_code"], "wall_seconds": status["wall_seconds"], "essential_checks_failed": [c["name"] for c in checks if not c["ok"] and c.get("essential", True)],
                   "nonessential_checks_failed": [c["name"] for c in checks if not c["ok"] and not c.get("essential", True)], "n_checks": len(checks),
                   "global_step": obs["global_step"], "dataset_sizes": obs["dataset_sizes"], "trainable_params": obs["trainable_params"], "all_params": obs["all_params"],
                   "optimizer": obs["optimizer_facts"], "training_args": obs["training_args"], "lora_config": obs["lora_config"], "zero_stats": obs["zero_stats"],
                   "peak_allocated_gib": obs["peak_allocated_bytes"] / 2 ** 30, "peak_reserved_gib": obs["peak_reserved_bytes"] / 2 ** 30, "gpu_total_gib": meta["gpu"]["total_memory_bytes"] / 2 ** 30,
                   "versions": meta["versions"], "gpu": meta["gpu"]["name"], "python": meta["python"].split()[0], "node": meta["host"].split(".")[0], "lora_init_seeded": meta["lora_init_seeded"],
                   "data_sha256": man["data_sha256"], "class_counts": man["class_counts"], "supervised_tokens": man["supervised_tokens"],
                   "predicted_counters_equal_observed": man["prediction"]["counters"] == obs["zero_stats"], "microbatches_without_targets_share": obs["zero_stats"]["train_microbatches_without_targets"] / len(mb)}
    os.makedirs(a.out_dir, exist_ok=True)       # derived, regenerable report files only; inputs are never written
    with open(os.path.join(a.out_dir, "comparison_numbers.json"), "w") as f:
        json.dump(n, f, indent=1, sort_keys=True)
    L = ["# R0 vs June: computed tables (generated by compare_r0_june.py from files)\n", "## Logged steps (every 20 optimizer steps)\n",
         "| step | epoch | June loss | R0 loss | R0/June | June grad_norm | R0 grad_norm | June lr | R0 lr |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['step']} | {r['epoch']} | {r['june_loss']:.5f} | {r['r0_loss']:.5f} | {r['loss_ratio']:.2f} | {r['june_grad_norm']:.4f} | {r['r0_grad_norm']:.4f} | {r['june_lr']:.4g} | {r['r0_lr']:.4g} |")
    L += ["", "## Validation loss (Modify only, 300 rows)\n", "| epoch | June | R0 | R0/June |", "|---|---|---|---|"]
    L += [f"| {e['epoch']} | {e['june']:.6f} | {e['r0']:.6f} | {e['ratio']:.3f} |" for e in n["eval"]]
    with open(os.path.join(a.out_dir, "comparison_tables.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(json.dumps({k: n[k] for k in ("files_consistent", "loss_similarity", "lr", "eval", "eval_epoch2_to_3_change", "best_checkpoint", "summary", "per_epoch_logged")}, indent=1))
    print(json.dumps({k: n[k] for k in ("r0_step_series", "r0_spike_analysis", "r0_run")}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
