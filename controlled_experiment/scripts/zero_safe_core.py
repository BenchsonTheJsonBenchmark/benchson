"""Zero-supervised-target safety for the transformers Trainer loss path (verified against transformers 5.9.0 source).

Root cause (read from the installed-version source, transformers 5.9.0 + peft 0.19.1):
  * `Trainer._get_num_items_in_batch` counts `labels != -100` over the WHOLE gradient-accumulation window (unshifted).
  * Granite -> `ForCausalLMLoss` -> `fixed_cross_entropy`: with `num_items_in_batch` given the loss is
    `cross_entropy(..., reduction="sum") / num_items_in_batch`. A window with zero targets gives 0 / 0 = NaN.
  * Evaluation calls the same path per batch (`prediction_step` -> `_get_num_items_in_batch([inputs])`), so one eval batch
    without targets gives NaN, and `evaluation_loop` takes a plain mean over batches, so the NaN poisons `eval_loss`.
What this module changes (and nothing else): when the count handed to the loss is 0, it hands 1 instead. The numerator is then an
empty sum (exactly 0.0, exactly zero gradient), so the micro-batch contributes nothing, mathematically what "ignore" means.
Whenever any supervised target exists the count is passed through untouched, so loss, gradient and accumulation normalization
are bit-identical to the unmodified Trainer. Eval batches without (shifted) targets are excluded from the eval mean and counted.
Nothing is skipped, reordered, clipped, or filtered by `nan_to_num`; anything inconsistent raises.
"""
import logging
import math

log = logging.getLogger("zero_safe_trainer")
IGNORE_INDEX = -100


def count_shifted_supervised(labels, ignore_index=IGNORE_INDEX):
    """Number of supervised targets after the causal shift (position 0 can never be a target). Works for tensors and nested lists."""
    if hasattr(labels, "ne"):  # torch tensor
        return int(labels[..., 1:].ne(ignore_index).sum())
    if len(labels) > 0 and isinstance(labels[0], (list, tuple)):  # batch of rows
        return sum(1 for row in labels for x in row[1:] if x != ignore_index)
    return sum(1 for x in labels[1:] if x != ignore_index)  # single 1-D row


def has_zero_count(n):
    """True if the (int or tensor) item count handed to the loss contains a zero."""
    if n is None:
        return False
    if hasattr(n, "numel"):
        return bool((n == 0).any())
    return n == 0


def replace_zero_count(n):
    """Zero -> 1 (elementwise for tensors); positive counts are returned unchanged (same object)."""
    if not has_zero_count(n):
        return n
    if hasattr(n, "numel"):
        import torch
        return torch.where(n == 0, torch.ones_like(n), n)
    return 1


def corrected_eval_loss(batch_losses_with_targets):
    """Trainer's eval_loss is an unweighted mean over batches (`losses.repeat(eval_batch_size)` then `.mean()`); same mean, valid batches only."""
    vals = list(batch_losses_with_targets)
    if not vals:
        raise RuntimeError("no evaluation batch has supervised targets: eval loss is undefined (refusing to invent a value)")
    return math.fsum(vals) / len(vals)


class ZeroSafeMixin:
    """Mix in BEFORE transformers.Trainer: `class ZeroSafeTrainer(ZeroSafeMixin, Trainer)`. Overrides only compute_loss (argument fix),
    prediction_step (observer) and evaluation_loop (exclude target-less eval batches). training_step and the loss are untouched."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not getattr(self, "model_accepts_loss_kwargs", False):
            raise RuntimeError("ZeroSafeMixin requires model_accepts_loss_kwargs=True (sum / num_items_in_batch loss path); "
                               "with the mean path an all-masked micro-batch cannot be fixed by changing the count")
        self.zero_target_stats = {"train_zero_count_substitutions": 0, "train_microbatches_without_targets": 0,
                                  "eval_batches_total": 0, "eval_batches_without_targets": 0}
        self._eval_records = []
        self._evaluating = False
        self._warned = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        nib = num_items_in_batch
        labels = inputs.get("labels") if hasattr(inputs, "get") else None
        shifted = count_shifted_supervised(labels) if labels is not None else None
        if shifted == 0 and not self._evaluating:
            self.zero_target_stats["train_microbatches_without_targets"] += 1
        if has_zero_count(nib):
            if shifted not in (None, 0):
                raise RuntimeError(f"inconsistent item count: num_items_in_batch==0 but this micro-batch has {shifted} shifted targets")
            nib = replace_zero_count(nib)
            if not self._evaluating:
                self.zero_target_stats["train_zero_count_substitutions"] += 1
            if not self._warned:
                self._warned = True
                log.warning("zero supervised targets in this window/batch: loss contribution is exactly 0 (count 0 -> 1). Counted in zero_target_stats.")
        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=nib)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        labels = inputs.get("labels") if hasattr(inputs, "get") else None
        has_targets = None if labels is None else count_shifted_supervised(labels) > 0
        self._evaluating = True
        try:
            out = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
        finally:
            self._evaluating = False
        loss = out[0]
        if loss is not None and has_targets is not None:
            self._eval_records.append((float(loss), has_targets))
        return out

    def evaluation_loop(self, *args, **kwargs):
        self._eval_records = []
        output = super().evaluation_loop(*args, **kwargs)
        prefix = kwargs.get("metric_key_prefix", args[4] if len(args) > 4 else "eval")
        recs = self._eval_records
        self.zero_target_stats["eval_batches_total"] += len(recs)
        without = [r for r in recs if not r[1]]
        self.zero_target_stats["eval_batches_without_targets"] += len(without)
        if without:
            output.metrics[f"{prefix}_loss"] = corrected_eval_loss(l for l, h in recs if h)
            output.metrics[f"{prefix}_batches_without_targets"] = len(without)
        return output

    def zero_target_report(self):
        return dict(self.zero_target_stats)
