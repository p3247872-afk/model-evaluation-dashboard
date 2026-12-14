"""Unit tests (stdlib unittest). Run: python -m unittest -v"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from dashboard import JS_CORE, build_analysis, save_html_dashboard, save_png_dashboard
from data import RANDOM_STATE, load_imbalanced_breast_cancer
from evaluation import (compute_metrics, evaluate_model, metrics_table,
                        pick_preferred_model)
from main import fit_and_evaluate
from models import build_models


class DataTests(unittest.TestCase):
    def test_imbalance_ratio_and_labels(self):
        x, y = load_imbalanced_breast_cancer(0.15)
        self.assertEqual(len(x), len(y))
        self.assertAlmostEqual(y.mean(), 0.15, delta=0.01)
        self.assertEqual(set(y.unique()), {0, 1})

    def test_deterministic(self):
        x1, y1 = load_imbalanced_breast_cancer()
        x2, y2 = load_imbalanced_breast_cancer()
        self.assertTrue(x1.equals(x2) and y1.equals(y2))

    def test_invalid_fraction(self):
        with self.assertRaises(ValueError):
            load_imbalanced_breast_cancer(0.6)


class MetricTests(unittest.TestCase):
    def test_known_values(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1])
        y_score = np.array([0.1, 0.6, 0.7, 0.9])
        m = compute_metrics(y_true, y_pred, y_score)
        self.assertAlmostEqual(m["Precision"], 2 / 3)
        self.assertAlmostEqual(m["Recall"], 1.0)
        self.assertAlmostEqual(m["F1"], 0.8)
        self.assertAlmostEqual(m["ROC-AUC"], 1.0)

    def test_no_predicted_positives_does_not_crash(self):
        m = compute_metrics(np.array([0, 1]), np.array([0, 0]), np.array([0.2, 0.4]))
        self.assertEqual(m["Precision"], 0.0)
        self.assertEqual(m["Recall"], 0.0)


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, y = load_imbalanced_breast_cancer()
        split = train_test_split(x, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE)
        cls.x_train, cls.x_test, cls.y_train, cls.y_test = split
        cls.results = fit_and_evaluate(
            build_models(True), cls.x_train, cls.y_train, cls.x_test, cls.y_test)

    def test_two_models_with_sane_metrics(self):
        self.assertGreaterEqual(len(self.results), 2)
        for r in self.results:
            self.assertGreater(r.metrics["ROC-AUC"], 0.9)
            self.assertEqual(int(r.confusion.sum()), len(self.y_test))

    def test_metrics_table_shape(self):
        table = metrics_table(self.results)
        self.assertEqual(len(table), len(self.results))
        self.assertIn("ROC-AUC", table.columns)

    def test_preferred_model_is_one_of_results(self):
        self.assertIn(pick_preferred_model(self.results), self.results)

    def test_threshold_extremes(self):
        model = build_models(True)["Logistic Regression"].fit(self.x_train, self.y_train)
        none = evaluate_model("m", model, self.x_test, self.y_test, threshold=1.01)
        every = evaluate_model("m", model, self.x_test, self.y_test, threshold=0.0)
        self.assertEqual(none.metrics["Recall"], 0.0)
        self.assertEqual(every.metrics["Recall"], 1.0)

    def test_outputs_are_written(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        analysis = build_analysis(self.results, len(self.y_test), int(self.y_test.sum()))
        save_png_dashboard(self.results, tmp / "d.png")
        save_html_dashboard(self.results, analysis, tmp / "d.html", "note")
        self.assertGreater((tmp / "d.png").stat().st_size, 10_000)
        html = (tmp / "d.html").read_text(encoding="utf-8")
        for needle in ("confusionAt", "Preferred model", "<canvas"):
            self.assertIn(needle, html)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_js_matches_python_confusion_matrix(self):
        """The slider's JS logic must agree with scikit-learn at threshold 0.5."""
        r = self.results[0]
        script = (JS_CORE + "const c = confusionAt(%s, %s, 0.5); console.log(JSON.stringify(c));"
                  % (json.dumps(r.y_true.tolist()), json.dumps(r.y_score.tolist())))
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        js = json.loads(out.stdout)
        (tn, fp), (fn, tp) = r.confusion
        self.assertEqual(js, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})


if __name__ == "__main__":
    unittest.main()
