"""Dashboard builders: static PNG, interactive HTML (threshold slider), analysis text."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: works without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation import METRIC_COLUMNS, ModelResult, metrics_table, pick_preferred_model  # noqa: E402

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
CLASS_NAMES = ["Benign", "Malignant"]

# Pure JS used by the HTML dashboard. Kept separate so tests can run it in Node.
JS_CORE = """
function confusionAt(yTrue, scores, t) {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const pred = scores[i] >= t ? 1 : 0;
    if (pred === 1 && yTrue[i] === 1) tp++;
    else if (pred === 1) fp++;
    else if (yTrue[i] === 1) fn++;
    else tn++;
  }
  return {tn: tn, fp: fp, fn: fn, tp: tp};
}
function prf(c) {
  const precision = c.tp + c.fp ? c.tp / (c.tp + c.fp) : 0;
  const recall = c.tp + c.fn ? c.tp / (c.tp + c.fn) : 0;
  const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
  return {precision: precision, recall: recall, f1: f1};
}
"""

JS_UI = """
const colors = DATA.colors;
function heat(v, max) { return 'rgba(31,119,180,' + (0.12 + 0.88 * v / Math.max(max, 1)) + ')'; }
function render() {
  const t = parseFloat(document.getElementById('thr').value);
  document.getElementById('thrval').textContent = t.toFixed(2);
  let cms = '', rows = '';
  const marks = [];
  DATA.models.forEach(function (m, idx) {
    const c = confusionAt(DATA.y_true, m.scores, t), s = prf(c);
    const mx = Math.max(c.tn, c.fp, c.fn, c.tp);
    const cell = function (v) { return '<td style="background:' + heat(v, mx) +
      ';color:' + (v / Math.max(mx, 1) > 0.5 ? '#fff' : '#000') + '">' + v + '</td>'; };
    cms += '<div class="card"><h3>' + m.name + '</h3><table class="cm"><tr><th></th>' +
      '<th>Pred Benign</th><th>Pred Malignant</th></tr>' +
      '<tr><th>True Benign</th>' + cell(c.tn) + cell(c.fp) + '</tr>' +
      '<tr><th>True Malignant</th>' + cell(c.fn) + cell(c.tp) + '</tr></table></div>';
    rows += '<tr><td>' + m.name + '</td><td>' + s.precision.toFixed(3) + '</td><td>' +
      s.recall.toFixed(3) + '</td><td>' + s.f1.toFixed(3) + '</td><td>' +
      m.roc_auc.toFixed(3) + '</td></tr>';
    marks.push({x: c.fp + c.tn ? c.fp / (c.fp + c.tn) : 0, y: s.recall, color: colors[idx]});
  });
  document.getElementById('cms').innerHTML = cms;
  document.getElementById('live').innerHTML = rows;
  drawRoc(marks);
}
function drawRoc(marks) {
  const cv = document.getElementById('roc'), g = cv.getContext('2d');
  const W = cv.width, H = cv.height, p = 40;
  const X = function (v) { return p + v * (W - 2 * p); };
  const Y = function (v) { return H - p - v * (H - 2 * p); };
  g.clearRect(0, 0, W, H);
  g.strokeStyle = '#999'; g.strokeRect(p, p, W - 2 * p, H - 2 * p);
  g.setLineDash([5, 5]); g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(1), Y(1)); g.stroke();
  g.setLineDash([]); g.fillStyle = '#333'; g.font = '13px sans-serif';
  g.fillText('False positive rate', W / 2 - 50, H - 8);
  g.fillText('TPR', 6, H / 2);
  DATA.models.forEach(function (m, idx) {
    g.strokeStyle = colors[idx]; g.lineWidth = 2; g.beginPath();
    m.fpr.forEach(function (x, i) { i ? g.lineTo(X(x), Y(m.tpr[i])) : g.moveTo(X(x), Y(m.tpr[i])); });
    g.stroke();
    g.fillStyle = colors[idx];
    g.fillText(m.name + ' (AUC ' + m.roc_auc.toFixed(3) + ')', p + 10, p + 18 + 18 * idx);
  });
  marks.forEach(function (k) {
    g.fillStyle = k.color; g.beginPath(); g.arc(X(k.x), Y(k.y), 6, 0, 7); g.fill();
    g.strokeStyle = '#000'; g.lineWidth = 1; g.stroke();
  });
}
document.getElementById('thr').addEventListener('input', render);
render();
"""

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model Evaluation Dashboard</title>
<style>
body{font-family:system-ui,sans-serif;margin:0 auto;max-width:900px;padding:12px;color:#222}
.card{border:1px solid #ddd;border-radius:8px;padding:10px;margin:10px 0;overflow-x:auto}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccc;padding:6px;text-align:center}
.cm td{font-size:1.4em;font-weight:bold}canvas{max-width:100%;height:auto}
input[type=range]{width:100%}pre{white-space:pre-wrap}
</style></head><body>
<h1>Model Evaluation Dashboard</h1>
<p>$DATASET_NOTE</p>
<div class="card"><b>Decision threshold: <span id="thrval"></span></b>
<input id="thr" type="range" min="0.05" max="0.95" step="0.01" value="0.5">
<small>Drag to see the precision/recall trade-off. Metrics below update live
(ROC-AUC does not depend on the threshold).</small></div>
<h2>Confusion matrices</h2><div id="cms"></div>
<h2>ROC curves</h2><div class="card"><canvas id="roc" width="600" height="420"></canvas>
<small>Dots mark each model at the current threshold.</small></div>
<h2>Metrics at current threshold</h2>
<div class="card"><table><thead><tr><th>Model</th><th>Precision</th><th>Recall</th>
<th>F1</th><th>ROC-AUC</th></tr></thead><tbody id="live"></tbody></table></div>
<h2>Metrics at default threshold 0.5 (static)</h2><div class="card">$STATIC_TABLE</div>
<h2>Analysis</h2><div class="card"><pre>$ANALYSIS</pre></div>
<script>const DATA = $DATA_JSON;
$JS_CORE
$JS_UI</script></body></html>
"""


def _plot_confusion(ax, result: ModelResult) -> None:
    cm = result.confusion
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix: {result.name}", fontsize=10)
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() / 2
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if dark else "black")
    ax.figure.colorbar(im, ax=ax, fraction=0.046)


def save_png_dashboard(results: list[ModelResult], path: Path) -> None:
    """Static dashboard: confusion heatmaps + ROC curves + metrics table."""
    n = len(results)
    fig = plt.figure(figsize=(5 * (n + 1), 9))
    grid = fig.add_gridspec(2, n + 1, height_ratios=[3, 1.4])
    for i, result in enumerate(results):
        _plot_confusion(fig.add_subplot(grid[0, i]), result)

    roc_ax = fig.add_subplot(grid[0, n])
    for color, result in zip(COLORS, results):
        roc_ax.plot(result.fpr, result.tpr, color=color, lw=2,
                    label=f"{result.name} (AUC={result.metrics['ROC-AUC']:.3f})")
    roc_ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate",
               title="ROC curves (test set)")
    roc_ax.legend(loc="lower right", fontsize=8)

    table_ax = fig.add_subplot(grid[1, :])
    table_ax.axis("off")
    table = metrics_table(results)
    shown = table.reset_index()
    tbl = table_ax.table(cellText=shown.values, colLabels=shown.columns,
                         loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 2)
    table_ax.set_title("Metrics comparison (threshold 0.5, positive class = malignant)")
    fig.suptitle("Model Evaluation Dashboard", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def build_analysis(results: list[ModelResult], n_test: int, n_pos: int) -> str:
    """Plain-text analysis generated from the real numbers (never hard-coded)."""
    best = pick_preferred_model(results)
    others = [r for r in results if r is not best]
    lines = [f"Test set: {n_test} samples, {n_pos} malignant (positive class).",
             f"Preferred model: {best.name} (highest F2, a recall-weighted score).", ""]
    for r in results:
        tn, fp = r.confusion[0]
        fn, tp = r.confusion[1]
        lines.append(f"- {r.name}: caught {tp}/{tp + fn} malignant cases "
                     f"(recall {r.metrics['Recall']:.3f}), {fp} false alarms "
                     f"(precision {r.metrics['Precision']:.3f}), "
                     f"F1 {r.metrics['F1']:.3f}, ROC-AUC {r.metrics['ROC-AUC']:.3f}.")
    lines.append("")
    for r in others:
        d_rec = best.metrics["Recall"] - r.metrics["Recall"]
        d_prec = best.metrics["Precision"] - r.metrics["Precision"]
        d_auc = best.metrics["ROC-AUC"] - r.metrics["ROC-AUC"]
        lines.append(f"{best.name} vs {r.name}: recall {d_rec:+.3f}, precision {d_prec:+.3f}, "
                     f"ROC-AUC {d_auc:+.3f}.")
    lines += ["",
              "Why: in cancer screening a false negative (missed cancer) is costlier than a "
              "false positive (extra follow-up test), so recall is weighted above precision. "
              f"With only {n_pos} positives in the test set, differences of one or two cases "
              "are within noise; see the cross-validation table before trusting small gaps."]
    return "\n".join(lines)


def save_html_dashboard(results: list[ModelResult], analysis: str, path: Path,
                        dataset_note: str) -> None:
    """Self-contained interactive HTML (no external libraries, works offline)."""
    payload = {
        "colors": COLORS[:len(results)],
        "y_true": [int(v) for v in results[0].y_true],
        "models": [{
            "name": r.name,
            "scores": [round(float(s), 5) for s in r.y_score],
            "fpr": [round(float(v), 4) for v in r.fpr],
            "tpr": [round(float(v), 4) for v in r.tpr],
            "roc_auc": float(r.metrics["ROC-AUC"]),
        } for r in results],
    }
    html = HTML_TEMPLATE
    for key, value in {
        "$DATASET_NOTE": dataset_note,
        "$STATIC_TABLE": metrics_table(results).to_html(),
        "$ANALYSIS": analysis,
        "$JS_CORE": JS_CORE,
        "$JS_UI": JS_UI,
        "$DATA_JSON": json.dumps(payload),
    }.items():
        html = html.replace(key, value)
    path.write_text(html, encoding="utf-8")
