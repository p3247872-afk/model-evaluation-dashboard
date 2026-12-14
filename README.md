# Evaluation Dashboard for Model Cards Using Real Data

Trains two classifiers on a real, imbalanced medical dataset and builds a
dashboard (confusion-matrix heatmaps, ROC curves, metrics table) plus a short
analysis of which model to prefer. All files are in one flat folder.

## How to run
```
pip install -r requirements.txt
python main.py             # regenerates every output file
python -m unittest -v      # runs the 11 tests
```
Then open `dashboard.html` (interactive) or `dashboard.png` (static).
No downloads or internet needed: the data ships with scikit-learn.

## Dataset and assumption
No dataset was provided, so I chose **Breast Cancer Wisconsin** (real clinical
data, 569 samples, 30 features). It is only ~37% malignant, so I **down-sampled
malignant cases to 15%** (420 samples: 357 benign, 63 malignant), mimicking
screening, where cancer is rare. This makes the imbalance artificial; the
features are real. Positive class = malignant. Seeded, so results repeat.

## Requirement -> code mapping
| Requirement | Where |
|---|---|
| Dataset with imbalanced classes, explain choice | `data.py` (`load_imbalanced_breast_cancer`), section above |
| Train 2+ classifiers with scikit-learn | `models.py` (Logistic Regression, Random Forest) |
| Handle class imbalance | `models.py` (`class_weight`), stratified split in `main.py`, ablation in `main.py` |
| Precision, recall, F1, ROC-AUC per model | `evaluation.py` (`compute_metrics`), `metrics.csv` |
| Confusion matrix heatmap | `dashboard.py` (`_plot_confusion`), `dashboard.png`, `dashboard.html` |
| ROC curves | `dashboard.py` (`save_png_dashboard`, canvas in HTML) |
| Metrics comparison table | `evaluation.py` (`metrics_table`), both dashboards |
| Brief analysis of preferred model | `dashboard.py` (`build_analysis`), `analysis.txt`, section below |
| Interactive visuals | `dashboard.html`: threshold slider updates matrices, metrics, ROC markers |
| Tests | `test_pipeline.py`, output in `test_log.txt` |

## Results (real run, `run_log.txt`)
Test set: 126 samples, 19 malignant, threshold 0.5.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.783 | 0.947 | 0.857 | 0.980 |
| Random Forest | 1.000 | 0.842 | 0.914 | 0.991 |

5-fold CV (`cv_metrics.csv`), mean ± std: LR recall 0.886 ± 0.114, precision
0.858 ± 0.094; RF recall 0.821 ± 0.171, precision 0.985 ± 0.031; ROC-AUC 0.976
vs 0.980.

## Analysis: which model?
**Logistic Regression is preferred for screening.** It caught 18 of 19
malignant cases versus 16 of 19 for Random Forest. The cost is 5 false alarms
(Random Forest had 0). A missed cancer is far costlier than an extra follow-up
test, so recall is weighted higher (F2 score picks LR: 0.909 vs 0.870).
Random Forest has the better F1 and ROC-AUC, and it is the better choice if
false alarms are expensive. Caveat: the gaps are 2-3 patients out of 19, and
the CV standard deviations are large, so the evidence is weak. The slider in
`dashboard.html` shows the trade-off can be shifted by changing the threshold.

## Honest finding: did class weights help?
Not clearly (`ablation.csv`). On this test split, **unweighted** models scored
as well or better: unweighted LR had precision 1.000, recall 0.895, ROC-AUC
0.994, versus weighted LR precision 0.783, recall 0.947, ROC-AUC 0.980.
Weighting traded precision for one extra caught case in LR and changed nothing
in RF's confusion matrix. With 15% positives the imbalance is moderate, and the
test set is small. I kept class weights because the task asks to handle
imbalance and recall matters here, but the data does not show a clear win.

## Design decisions
- Flat layout: small single-purpose modules (`data`, `models`, `evaluation`,
  `dashboard`, `main`), no folders.
- Stratified split and CV so every fold keeps the minority class.
- Accuracy is not reported as a headline metric; it is misleading here.
- HTML dashboard has no external libraries, so it works offline; its JS
  confusion-matrix logic is tested against scikit-learn using Node (skipped if
  Node is missing).
- The analysis text is generated from the real metrics, not hard-coded.
