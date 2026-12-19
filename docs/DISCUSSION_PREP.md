# Discussion / viva preparation – Machine Failure Early Warning (AI4I 2020)

Use these answers to explain **why** each decision was made, not to recite code. Numbers come from the executed notebook (`random_state=42`).
Key facts: 10 000 rows · 339 failures (3.39 %) · train 8 000 / test 2 000 (68 failures in test) · final model = tuned XGBoost · test Recall 0.82, Precision 0.79, F1 0.81, ROC-AUC 0.98, PR-AUC 0.86 · confusion matrix TN 1917, FP 15, FN 12, TP 56.

## A. Problem and data
**1. What problem do you solve and for whom?** Unplanned machine failures are costly. Maintenance engineers enter current sensor readings and get a failure risk score plus an explanation, so they can inspect the right machine before it fails. It is decision support, not an automatic shut-off.

**2. Why is ML better than simple thresholds?** Failures come from *combinations* (low temperature difference *and* low speed; torque × wear; power outside a band) and from non-linear effects (U-shaped torque, wear threshold ≈ 200 min). A model learns these interactions, ranks machines by risk and can be explained with SHAP.

**3. Where does the data come from? License? Limits?** UCI #601, S. Matzka (2020), CC BY 4.0, DOI 10.24432/C5HS5C. It is **synthetic** (generated to look like industrial data) and partly rule-generated, so real-world performance must be re-validated.

**4. Why classification, and what is the target?** The output is a yes/no event: `Machine failure` (0/1). Regression/clustering would not answer "will it fail?".

**5. Which columns did you drop and why?** `UDI` (row index) and `Product ID` (unique identifier; its first letter just repeats `Type`) – no generalisable meaning, memorisation risk. `TWF, HDF, PWF, OSF, RNF` – they *define* the target (failure = any of them) and are only known after the failure → **target leakage**.

**6. What is data leakage? Where could it happen here?** Information from outside the training data (or from the future / the target) influencing training. Here: failure-mode flags as features, fitting the scaler on all data, or choosing the model on the test set. We avoided all three (columns dropped, everything inside a `Pipeline` fitted per fold, test used once).

**7. Is the target balanced?** No: 3.39 % failures. A model that always says "no failure" has 96.6 % accuracy, so accuracy is misleading; we use Precision/Recall/F1/PR-AUC, stratified splits and class weights.

## B. Cleaning
**8. What did you find in missing values / duplicates?** None (0 missing, 0 duplicates), so nothing was imputed or dropped. Dropping rows or inventing values would only add noise.

**9. Did you find invalid values or misleading labels?** Sensor values are valid (positive, plausible, process > air temperature, Type matches Product ID letter). But 27 rows (0.27 %) have a `Machine failure` label that disagrees with the failure-mode flags (18 RNF rows with label 0; 9 failures with no flag). We kept the official label and documented it as label noise.

**10. Why did you keep the outliers?** IQR flags 418 speed and 69 torque outliers (Z-score agrees). They are valid physical values and **informative**: torque outliers fail ≈ 90 % of the time vs 2.8 % elsewhere. Removing them would delete the failures we want to detect. Trees are robust to them; scaling (not capping) is used for the linear model.

## C. EDA
**11. Name three findings.** (1) Imbalance 3.39 %. (2) Torque: failures have median 53.7 vs 39.9 Nm, and a U-shaped failure rate. (3) Tool wear: failure rate ≈ 2–3 % up to 200 min and ≈ 15 % beyond. Also: temperature pair and speed/torque pair are strongly correlated (r = ±0.88); the low-temp-difference + low-speed zone and the power-outside-band zone are 100 % failures.

**12. Why VIF and what did it show?** To detect multicollinearity. Raw sensors: VIF ≈ 4.3 for the four correlated variables (moderate). Adding `Temp_diff` makes the set exactly linearly dependent (∞) and `Power` inflates torque/power VIF. Harmless for trees; acceptable for L2-regularised logistic regression but its coefficients should not be over-interpreted.

**13. What is a rare category here?** Product type H: only 10 % of rows (1 003 rows, 21 failures), so its failure-rate estimate is noisy. Some failure modes (TWF 46, RNF 19) are also rare.

## D. Preprocessing and features
**14. Which features did you create and why?** `Temp_diff = process − air` (heat dissipation) and `Power = torque × speed` (power band / overstrain). Validation: Random Forest CV F1 0.69 without → 0.82 with them.

**15. Why scale and one-hot encode inside a pipeline?** So learned parameters (mean/std, categories) come only from training folds – no leakage – and the same fitted transforms are applied at prediction time in the app. One-hot with `drop='first'` avoids an artificial order of L/M/H.

**16. Why a random stratified split?** Rows are independent products with no time or group structure (`UDI` is just an index), so a random split is valid; stratification keeps 3.39 % failures in both parts (271 train / 68 test).

**17. How did you handle imbalance without leaking?** With `class_weight='balanced'` / `scale_pos_weight` (≈ 28.5) inside the algorithms – no resampling, so no synthetic rows can enter validation folds.

## E. Models and tuning
**18. Why these three algorithms?** Different families: Logistic Regression (linear, interpretable baseline), Random Forest (bagged deep trees), XGBoost (boosted shallow trees, strong on tabular data).

**19. What did the baselines show?** CV F1: LR 0.27 (precision 0.16), RF 0.81, XGB 0.79. Logistic Regression cannot represent the non-linear effects; the tree ensembles can.

**20. What did you tune and what happened?** Small, documented grids on the training data: XGBoost (`n_estimators`, `max_depth`, `learning_rate`; 12 combinations), Random Forest (12), Logistic Regression `C` (5). No material gain: best grid points equal the defaults (XGB 0.7900 → 0.7899). So defaults were already near-optimal here.

**21. Random Forest had a higher CV F1 – why XGBoost?** The difference (+0.023) is smaller than fold noise (std ≈ 0.04; paired difference std 0.032; RF wins 3/5 folds), i.e. a statistical tie. We broke the tie with objective-related criteria: higher CV recall (0.79 vs 0.77), ~6.6× smaller model, ~4× faster. We did **not** use the test set to choose. Random Forest remains a defensible alternative.

**22. Why 5-fold stratified CV?** Stratification keeps the rare class in every fold; five folds balance bias/variance and runtime. The test set stays untouched until the end.

**23. Why F1 as the tuning metric?** It balances precision and recall on the rare class. Accuracy would reward "never fail".

## F. Evaluation, errors, reliability
**24. Explain precision, recall, F1.** Precision = TP/(TP+FP) = 56/71 = 0.79 (how many alarms are real); recall = TP/(TP+FN) = 56/68 = 0.82 (how many failures are caught); F1 = their harmonic mean = 0.81.

**25. Why ROC-AUC *and* PR-AUC?** ROC-AUC (0.98) measures ranking but is optimistic with few positives; PR-AUC (0.86 vs no-skill 0.034) focuses on the failure class.

**26. What kind of errors does the model make?** 12 missed failures and 15 false alarms. Detection per mode in the test set: HDF 28/29, PWF 13/13, OSF 16/16, but **TWF 1/10** and RNF 1/4. TWF happens at a random moment between 200 and 240 min of wear and RNF is random by design, so the sensors contain no signal for them – an information limit, not only a model weakness. 14 of 15 false alarms have no failure flag and sit near rule boundaries.

**27. Are the scores probabilities?** No. `scale_pos_weight` inflates scores on purpose; the reliability diagram is below the diagonal for mid-range scores and the mean test score (0.043) exceeds the real rate (0.034). Ranking is good (Brier 0.0125 vs 0.0328 baseline) but calibration is not, so the app calls it a "risk score".

**28. Why keep the threshold at 0.5?** On out-of-fold training data, F1 is almost flat from 0.5 to 0.8 (0.789 → 0.798, inside noise) while recall drops. With only 271 training positives and a priority on not missing failures, tuning the threshold would be unreliable. A real deployment should choose it from downtime/inspection costs.

**29. Can you claim the model is ready for a real plant?** No: synthetic data, 68 test failures (wide uncertainty), random split, no external validation, label noise. Treat it as a prototype.

**30. How did you use the test set?** Once, at the end, for the final metrics and error analysis. Selection, tuning, threshold study and calibration check on training folds only.

## G. Explainable AI
**31. Why SHAP?** The model is a tree ensemble, so TreeSHAP is exact and fast, gives global and local explanations and shows direction (raises/lowers risk).

**32. What are the most important features?** Mean |SHAP| (log-odds): tool wear 2.37, power 1.55, rotational speed 1.50, torque 0.84, temperature difference 0.64, process/air temperature ≈ 0.45, type ≈ 0.10.

**33. Does this match domain knowledge?** Yes: heat-dissipation failure (small temperature difference + low speed), power failure (power outside a band – both extremes raise risk), overstrain/tool-wear failure (wear × torque, wear 200–240 min). The model rediscovered the generating rules – reassuring, but only because the data are synthetic.

**34. Why does torque have the strongest correlation in EDA but not the top SHAP rank?** Correlation is univariate and linear; the model uses interactions (wear × torque, torque × speed) and non-linear effects, which SHAP captures.

**35. What are SHAP's limits?** It explains the model, not physical causality; correlated features share credit; values are in log-odds with baseline ≈ 0 (because of class weights), not probability points.

## H. App and deployment
**36. Why save the whole pipeline with joblib?** It contains scaling, encoding and the classifier, so the app applies exactly the training transforms. Saving only the classifier would break the feature scaling. (Only load trusted joblib files.)

**37. How does the app validate input?** `app_utils.validate_inputs`: required fields (missing), numeric/finite type, hard physical limits, process temperature must exceed air temperature, unknown `Type` rejected, and a warning when a value is outside the training range (extrapolation). Errors are shown as messages; prediction/SHAP are wrapped in `try/except`.

**38. How do you know the app uses the same feature schema?** `build_input_frame` builds the columns in the order saved in `model_metadata.json`; the app asserts it equals `pipeline.feature_names_in_` at load and before each prediction; tests check it.

**39. What does the app output?** Decision (NORMAL / HIGH RISK at 0.5), risk score (labelled as score), SHAP waterfall, plain-language top-3 factors, global importance and limitations.

**40. How do you run/deploy it?** `pip install -r requirements.txt`, `streamlit run app.py` (README). Optional online: Streamlit Community Cloud with `app.py` as main file.

## I. "What would you improve?"
Real plant data and external validation; time/machine-ID aware validation; calibration once more positives exist; cost-based threshold; remaining-useful-life/time-series features; drift monitoring; keep scheduled tool replacement for random wear failures.
