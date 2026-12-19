# ⚙️ Machine Failure Early Warning System

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![XGBoost](https://img.shields.io/badge/model-XGBoost-orange) ![SHAP](https://img.shields.io/badge/XAI-SHAP-purple) ![Streamlit](https://img.shields.io/badge/app-Streamlit-red) ![License](https://img.shields.io/badge/license-MIT-green)

End-to-end ML project: predicts industrial machine failure from sensor readings and **explains every prediction with SHAP**, served through a Streamlit app.

![App screenshot](docs/app_screenshot.png)

Predicts whether an industrial machine is likely to fail from five sensor readings and the product quality type, and explains every prediction with **SHAP**.

| | |
|---|---|
| Task | Binary classification (`Machine failure` 0/1, only 3.39 % positives) |
| Final model | Tuned **XGBoost** inside a preprocessing `Pipeline` (scaling + one-hot + engineered `Temp_diff`, `Power`) |
| Test result (20 % hold-out, 2 000 rows, 68 failures) | Recall **0.82** · Precision **0.79** · F1 **0.81** · ROC-AUC **0.98** · PR-AUC **0.86** |
| XAI | SHAP (TreeExplainer): global summary/bar + local waterfalls (notebook and app) |
| App | Streamlit (`app.py`) with input validation, risk score, SHAP chart and plain-language explanation |

## Project structure
```
├── data/ai4i2020.csv                  # raw dataset (UCI #601)
├── notebooks/01_pipeline_and_xai.ipynb# full workflow: problem → data → EDA → models → evaluation → XAI → export
├── models/best_pipeline.joblib        # complete fitted pipeline (preprocessing + XGBoost)
├── models/model_metadata.json         # feature schema, valid ranges, categories, metrics, global importance
├── app.py  +  app_utils.py            # Streamlit app + pure validation/helper functions
├── tests/test_app.py                  # validation, schema and end-to-end app tests (pytest)
├── requirements.txt                   # pinned environment
├── README.md                          # this file (workflow, results, launch guide)
├── .github/workflows/ci.yml           # runs the tests on every push
├── LICENSE                            # MIT (dataset: CC BY 4.0)
├── docs/DISCUSSION_PREP.md            # discussion questions with answers
└── docs/app_screenshot.png
```

## Dataset provenance
**AI4I 2020 Predictive Maintenance Dataset**, UCI Machine Learning Repository (id 601), DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), license **CC BY 4.0**. Paper: S. Matzka, *Explainable Artificial Intelligence for Predictive Maintenance Applications*, AI4I 2020. 10 000 rows, 14 columns, **synthetic** data designed to resemble real predictive-maintenance data. Dropped columns: `UDI`, `Product ID` (identifiers) and `TWF, HDF, PWF, OSF, RNF` (failure-mode flags = target leakage).

## How to run (reproducible local launch)
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) (optional) regenerate the model – run all cells; ~1 minute
cd notebooks && jupyter nbconvert --to notebook --execute 01_pipeline_and_xai.ipynb --output 01_pipeline_and_xai.ipynb && cd ..
# 2) launch the app from the project root
streamlit run app.py          # opens http://localhost:8501
# 3) tests
python -m pytest -q
```
The notebook must be executed **from the `notebooks/` folder** (relative paths). The app needs `models/best_pipeline.joblib` and `models/model_metadata.json`.

**Online deployment (optional):** push the folder to GitHub (keep `models/`), then create an app on Streamlit Community Cloud with main file `app.py`; use Python 3.11+.

**Demo script (≈ 2 min video):** 1) load *Typical healthy operation* → NORMAL, near-zero score, SHAP bars all blue; 2) load *Heat-dissipation risk* → HIGH RISK, explain red bars (low speed, small temperature difference); 3) load *Overstrain risk*; 4) set process temperature below air temperature → clear error message; 5) set torque to 120 Nm → out-of-range warning; 6) open the *Global importance, performance and limitations* panel.

## Workflow summary
1. **Problem & data** – early-warning for machine failure; success criteria Recall ≥ 0.75, Precision ≥ 0.70, F1 ≥ 0.75, ROC-AUC ≥ 0.95; IDs and failure-mode flags flagged as ID/leakage.
2. **Cleaning** – no missing values or duplicates; type/range/label checks; 27 inconsistent labels (0.27 %) documented and kept; IQR + Z-score outliers kept (torque outliers fail ≈ 90 %, i.e. they carry the signal); before/after table in the notebook.
3. **EDA** – histograms, boxplots, count plot, skew/kurtosis, target boxplots, scatter plots, GroupBy tables, correlation heatmap, VIF, risk-zone and rare-category checks; six evidence-based findings (e.g. torque U-shape, tool-wear threshold at ~200 min, imbalance 3.39 %).
4. **Preprocessing** – stratified 80/20 split; all learned transforms inside the pipeline (no leakage); features created `Temp_diff`, `Power` (CV F1 0.69 → 0.82 with them); imbalance handled by class weights, not resampling.
5. **Models** – Logistic Regression, Random Forest, XGBoost; defaults first (5-fold stratified CV: F1 0.27 / 0.81 / 0.79), then tuned (no material gain – defaults already near-optimal); XGBoost chosen as a statistical tie-break with Random Forest (higher CV recall, 6.6× smaller, faster); runtime and model size reported.
6. **Evaluation** – test metrics, confusion matrix, ROC and PR curves, error analysis (missed failures are mostly random tool-wear failures; 14/15 false alarms near rule boundaries), reliability diagram + Brier score (scores are **not calibrated** → shown as "risk score"), threshold study on out-of-fold data.
7. **XAI** – SHAP summary/bar, three local waterfalls, plain-language reading, comparison with domain failure rules, bias and limitations.
8. **App** – saved pipeline + metadata, schema check against the pipeline, validation (missing, type, range, unknown category, process ≤ air), friendly errors, SHAP explanation, launch guide.

## Requirement checklist (where each item lives)
| Requirement | Evidence |
|---|---|
| 01 Problem & data understanding | Notebook §1.1–1.5 |
| 02 Cleaning | Notebook §2.1–2.4 |
| 03 EDA (A/B/C/D) | Notebook §3.1–3.4 |
| 04 Preprocessing | Notebook §4 |
| 05 Build & train models | Notebook §5.1–5.4 |
| 06 Evaluation, error analysis, reliability | Notebook §6.1–6.4 |
| 07 XAI | Notebook §7.1–7.3 |
| 08 Application & deployment | `app.py`, `app_utils.py`, `models/`, this README, `tests/` |
| Submission: source, provenance, environment | repo structure, "Dataset provenance", `requirements.txt` |
| Submission: written workflow, comparison, XAI findings | this README + notebook markdown |
| Submission: model, app, launch guide, **short demo** | `models/`, `app.py`, launch guide above, demo script (record the video yourself) |

## Limitations
Synthetic, rule-generated data (real plants will differ); only 339 failures (68 in the test set); no time/machine-ID structure; scores are not calibrated probabilities; random/wear-onset failures (TWF, RNF) are mostly undetectable from the sensors; SHAP explains the model, not causal physics; the app flags but cannot fix extrapolation outside the training ranges.

## License
Code: MIT. Dataset: CC BY 4.0 (UCI, S. Matzka) – please attribute.
