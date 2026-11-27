"""Torch-free tests of the zero-target safety logic, using a stub that mimics the transformers 5.9.0 Trainer contract:
  compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None) -> sum(CE)/num_items (0/0 -> NaN),
  prediction_step(...) calling compute_loss with a per-batch count, evaluation_loop(...) returning an object with .metrics =
  plain mean over batches. Tensor paths and the real Trainer are covered by test_zero_safe_trainer_torch.py (needs BGU stack)."""
import ast, math, os, sys, unittest
from types import SimpleNamespace
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import zero_safe_core as Z


def unshifted_count(labels):
    return sum(1 for r in labels for x in r if x != -100)


class StubTrainer:
    model_accepts_loss_kwargs = True

    def __init__(self, *a, **k):
        self.log = []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self.log.append(num_items_in_batch)
        ce_sum = float(sum(inputs["per_token_ce"][i][j] for i, r in enumerate(inputs["labels"]) for j, x in enumerate(r) if j >= 1 and x != -100))
        if num_items_in_batch is None:
            raise AssertionError("stub models the sum path only")
        loss = ce_sum / num_items_in_batch if num_items_in_batch != 0 else float("nan")
        return (loss, "out") if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        n = unshifted_count(inputs["labels"])  # Trainer._get_num_items_in_batch([inputs]) counts unshifted labels
        loss, out = self.compute_loss(model, inputs, return_outputs=True, num_items_in_batch=n)
        return (loss, None, None)

    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix="eval"):
        losses = [self.prediction_step(None, b, prediction_loss_only, ignore_keys=ignore_keys)[0] for b in dataloader]
        return SimpleNamespace(metrics={f"{metric_key_prefix}_loss": sum(losses) / len(losses)})


class SafeStub(Z.ZeroSafeMixin, StubTrainer):
    pass


def batch(masked_rows, valid_rows, ce=0.5):
    """Each valid row: 6 tokens, labels supervised from index 3; masked row: all -100."""
    labels = [[-100] * 6 for _ in range(masked_rows)] + [[-100, -100, -100, 1, 2, 3] for _ in range(valid_rows)]
    return {"labels": labels, "per_token_ce": [[ce] * 6 for _ in labels]}


class T(unittest.TestCase):
    def test_stub_reproduces_the_failure(self):
        s = StubTrainer()
        self.assertTrue(math.isnan(s.compute_loss(None, batch(2, 0), num_items_in_batch=0)))
        self.assertTrue(math.isnan(s.evaluation_loop([batch(8, 0)], "e").metrics["eval_loss"]))

    def test_zero_window_is_exactly_zero(self):
        t = SafeStub()
        self.assertEqual(t.compute_loss(None, batch(2, 0), num_items_in_batch=0), 0.0)
        self.assertEqual(t.log, [1])
        self.assertEqual(t.zero_target_stats["train_zero_count_substitutions"], 1)
        self.assertEqual(t.zero_target_stats["train_microbatches_without_targets"], 1)

    def test_positive_counts_pass_through_untouched(self):
        for cls in (StubTrainer, SafeStub):
            t = cls()
            loss = t.compute_loss(None, batch(1, 1), num_items_in_batch=7)
            self.assertEqual((loss, t.log), (3 * 0.5 / 7, [7]))
        t = SafeStub()
        t.compute_loss(None, batch(2, 0), num_items_in_batch=5)   # fully masked micro-batch inside a valid window
        self.assertEqual((t.log, t.zero_target_stats["train_zero_count_substitutions"],
                          t.zero_target_stats["train_microbatches_without_targets"]), ([5], 0, 1))

    def test_inconsistent_count_raises(self):
        with self.assertRaises(RuntimeError):
            SafeStub().compute_loss(None, batch(1, 1), num_items_in_batch=0)

    def test_eval_valid_only_is_identical_to_original(self):
        batches = [batch(1, 1, 0.25), batch(0, 2, 0.75)]
        a = StubTrainer().evaluation_loop(batches, "e").metrics["eval_loss"]
        t = SafeStub()
        b = t.evaluation_loop(batches, "e").metrics
        self.assertEqual(a, b["eval_loss"])
        self.assertNotIn("eval_batches_without_targets", b)
        self.assertEqual(t.zero_target_stats["eval_batches_without_targets"], 0)

    def test_eval_zero_batch_is_excluded_and_counted(self):
        valid = batch(1, 1, 0.25)
        t = SafeStub()
        m = t.evaluation_loop([batch(8, 0), valid, batch(8, 0)], "e").metrics
        alone = StubTrainer().evaluation_loop([valid], "e").metrics["eval_loss"]
        self.assertTrue(math.isfinite(m["eval_loss"]))
        self.assertEqual(m["eval_loss"], alone)
        self.assertEqual(m["eval_batches_without_targets"], 2)
        self.assertEqual((t.zero_target_stats["eval_batches_total"], t.zero_target_stats["eval_batches_without_targets"]), (3, 2))
        self.assertFalse(t._evaluating)

    def test_eval_with_no_valid_batch_refuses_to_invent_a_number(self):
        with self.assertRaises(RuntimeError):
            SafeStub().evaluation_loop([batch(8, 0)], "e")

    def test_eval_metric_prefix(self):
        m = SafeStub().evaluation_loop([batch(8, 0), batch(1, 1)], "e", metric_key_prefix="test").metrics
        self.assertIn("test_loss", m)
        m2 = SafeStub().evaluation_loop([batch(8, 0), batch(1, 1)], "e", None, None, "val").metrics
        self.assertIn("val_loss", m2)

    def test_requires_sum_path(self):
        class NoKw(StubTrainer):
            model_accepts_loss_kwargs = False
        class Bad(Z.ZeroSafeMixin, NoKw):
            pass
        with self.assertRaises(RuntimeError):
            Bad()

    def test_shift_counting(self):
        self.assertEqual(Z.count_shifted_supervised([[1, -100, -100]]), 0)      # only position 0 labeled: no shifted target
        self.assertEqual(Z.count_shifted_supervised([[-100, 5, 6], [-100] * 3]), 2)
        self.assertEqual(Z.count_shifted_supervised([-100, 5, 6, -100]), 2)
        self.assertEqual(Z.count_shifted_supervised([[-100] * 4] * 3), 0)

    def test_count_helpers(self):
        self.assertTrue(Z.has_zero_count(0)); self.assertFalse(Z.has_zero_count(3)); self.assertFalse(Z.has_zero_count(None))
        self.assertEqual(Z.replace_zero_count(0), 1)
        self.assertEqual(Z.replace_zero_count(9), 9)

    def test_corrected_eval_mean(self):
        self.assertAlmostEqual(Z.corrected_eval_loss([0.1, 0.3]), 0.2)
        with self.assertRaises(RuntimeError):
            Z.corrected_eval_loss([])

    def test_source_does_not_touch_loss_or_hide_nan(self):
        with open(Z.__file__) as f:
            src = f.read()
        tree = ast.parse(src)
        names = {f.name for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "ZeroSafeMixin" for f in c.body if isinstance(f, ast.FunctionDef)}
        self.assertEqual(names, {"__init__", "compute_loss", "prediction_step", "evaluation_loop", "zero_target_report"})  # no training_step, no loss fn
        for node in ast.walk(tree):  # drop docstrings so prose cannot trip the check
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                    and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
        code = ast.unparse(tree)
        for bad in ("nan_to_num", "isnan(", "isfinite(", "clamp", "clip_grad"):
            self.assertNotIn(bad, code)


if __name__ == "__main__":
    unittest.main()
