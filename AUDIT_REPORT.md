# BreachSignal: project and model audit

Date: 2026-12-11
Scope: the repo (Next.js dashboard, Python prediction API, model artifacts, tests, deploy config) and the training notebook `mega_breach_colab_(1).ipynb`.
Data: `breach_report.csv` (681 open cases) and `breach_artchevie (1).csv` (7,442 archived cases). After the notebook's de-duplication there are 8,116 rows. This equals `train_rows` in `model/feature_meta.json`, so these are the files the deployed model was trained on.

All numbers below come from re-running the notebook's pipeline on these files. The scripts are listed in the appendix.

---

## 1. Summary

| # | Finding | Severity |
|---|---------|----------|
| 1 | Parsing `Individuals Affected` multiplies every count by 10. The deployed model predicts ">10,000 affected", not ">100,000". | **Critical** |
| 2 | The reported metrics (PR-AUC 0.528, ROC 0.720, baseline 34.6%) describe that wrong task. On the correct label: PR-AUC ≈ 0.23, ROC ≈ 0.76, baseline 10.2%. | **Critical** |
| 3 | The "paper" model's TF-IDF reads the answer from the text: 74% of descriptions state the exact count, and the rest of the text was written after OCR's investigation. | **High** (paper) |
| 4 | `has_description` and the six "concern" flags come from OCR's after-the-fact write-up. A user doing triage cannot know them, and they add almost no accuracy (+0.002 PR-AUC). | **High** (validity) |
| 5 | The model choice is not the bottleneck. Logistic regression, LightGBM and CatBoost tie within noise, and the features are close to their ceiling. | Key insight |
| 6 | The biggest real gain came from the entity name, a proxy for organization size: +0.04 PR-AUC, +0.03 ROC. Organization size is the feature worth getting. | Main improvement |
| 7 | Smaller issues: early stopping on the scoring fold, class weights that make calibration worse, random CV that hides drift, SHAP values that don't match the `shap` library, UI options the model ignores, and hard-coded constants. | Medium / Low |

**Answer to "did we use the best model?"** For this data the question barely matters. Once the label is fixed, every model family I tried lands at PR-AUC 0.226–0.238 and ROC 0.75–0.76. An in-sample lookup table over the structured features is an upper bound that overfits by design, and it only reaches PR-AUC 0.262. Accuracy is limited by the information in the inputs, not by the algorithm. More tuning or a different booster will not move it. New information will.

---

## 2. Critical: the label bug

Notebook cell `63dXoY8KNDEz`:

```python
df["affected"] = pd.to_numeric(df["affected"].astype(str).str.replace(r"[^\d]", "", regex=True), errors="coerce")
```

The archive CSV has one blank `Individuals Affected` cell, so pandas reads that column as `float64`. After concatenation the whole column is float. `astype(str)` then gives `"501.0"`, and removing non-digits gives `5010`.

| | value |
|---|---|
| Rows whose count changes | 8,122 of 8,123 |
| Mega rate with the bug | 34.6% (matches `positive_rate` and `BASELINE_RATE = 0.34635`) |
| Mega rate, correct | **10.2%** |

So the dashboard is labelled "100,000+ individuals" but shows a calibrated probability of exceeding **10,000**, compared against a baseline that is also for 10,000.

**Fix.** Read the CSVs with `dtype=str, keep_default_na=False`, then call `pd.to_numeric(df["affected"].str.replace(",", ""), errors="coerce")`. Add an assertion such as `assert 0.03 < df.mega.mean() < 0.2` so a change of scale fails loudly.

---

## 3. Re-benchmark on the correct label

The metrics are the mean of 3 repeats of stratified 5-fold CV. The ± is the standard deviation of PR-AUC across repeats. Base rate = 0.102.

### 3a. Effect of the bug and of fixing the protocol

| Setup | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| Buggy label, notebook protocol (as deployed) | 0.521 | 0.712 | 0.208 |
| Correct label, notebook protocol | 0.229 | 0.756 | 0.175 |
| Correct label, early stopping on an inner split, `scale_pos_weight` | 0.231 | 0.760 | 0.176 |
| Correct label, inner split, **no class weight** | **0.238** | **0.763** | **0.085** |

- The PR-AUC "drop" from 0.52 to 0.23 does not mean the model got worse. The task got harder (10.2% positives instead of 34.6%). The lift over chance is now about 2.3×.
- `scale_pos_weight` doubles the Brier score: it ruins calibration and does not improve ranking. Drop it. The Platt step then becomes optional; fit isotonic or Platt on a held-out set if you still want it.
- The notebook early-stops on the same fold it scores (`eval_set=[(X[va], y[va])]`). Here the optimism is small (about 0.002), but for a paper, use an inner split or nested CV.

### 3b. Model families (same features as the deployed model)

| Model | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| Logistic regression (L2) | 0.228 | 0.759 | 0.084 |
| LightGBM (notebook params, fixed protocol) | 0.238 | 0.763 | 0.085 |
| LightGBM shallow, 4 leaves | 0.232 | 0.752 | 0.085 |
| CatBoost depth 4 | 0.235 | 0.761 | 0.085 |
| LightGBM regression on log10(affected), ranked | 0.231 | 0.759 | — |

**Ceiling check.** The 20 structured features form only 410 distinct input combinations. Predicting each combination's in-sample positive rate (an overfit upper bound) gives PR-AUC 0.262 and ROC 0.794. The CV models already get about 90% of the way there.

**Conclusion.** Logistic regression is as accurate as LightGBM here, and it is simpler, has stable coefficients, and is interpretable without SHAP. Keeping LightGBM is fine but brings no accuracy gain.

### 3c. Feature value (logistic regression, CV)

| Feature set | PR-AUC | ROC-AUC |
|---|---|---|
| Structured only (entity type, BA, breach type, locations) | 0.226 | 0.756 |
| + 6 concern flags (no `has_description`) | 0.229 | 0.757 |
| + all deployed features | 0.228 | 0.759 |
| + state | 0.233 | 0.756 |
| + state + year | 0.236 | 0.756 |
| **+ state + year + entity-name TF-IDF** (fit per fold) | **0.267** | **0.783** |

The entity name is the only input that moved the metric clearly. Words such as "health system", "Inc", "insurance" and "hospital" act as a proxy for **organization size**, and size is what largely sets how many records an incident can expose.

### 3d. Temporal holdout (train ≤ 2023, test 2024–2026; test positive rate 12.8%)

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| LightGBM, deployed features | 0.239 | 0.715 |
| Logistic regression, deployed features | 0.244 | 0.727 |
| Logistic regression, structured only | 0.246 | 0.738 |
| Logistic regression + state + year + name | **0.274** | **0.747** |

ROC falls about 0.04 compared with random CV. The base rate also drifts a lot: 2–5% per year in 2010–2017, 11–20% in 2020–2024. A single all-years baseline (shown in the UI) misrepresents current risk. **For a paper, lead with the temporal holdout, not random CV.** In this holdout the description-derived features *hurt* ROC (0.727 vs 0.738), because 39% of test cases have no description yet.

---

## 4. High: leakage in the description features

### 4a. The paper model (TF-IDF on `Web Description`)

- 74% of descriptions contain a formatted count ("…ePHI of 6,253 individuals"). The default tokenizer splits `13,134,908` into `13`, `134`, `908`. Among the tokens with the largest positive coefficients are `000` and `112`.
- The text is written by OCR after its investigation. Tokens such as "substitute notice" (a consequence of a breach being large) and "tracking" are among the strongest positive tokens.
- Per-fold TF-IDF with numbers kept gives PR-AUC 0.340. With numbers and "individuals/affected/up to/approximately" removed it gives 0.314. Even the stripped version reflects post-investigation knowledge.
- The notebook also fits TF-IDF on all rows before CV (its own comment notes this).

**What the paper can claim.** "Free text adds X" is a measure of what OCR's write-up reveals, not of predictive power at triage. Strip numbers, fit TF-IDF inside each fold, and frame the text model as retrospective analysis. Otherwise drop it.

### 4b. The dashboard model (`has_description` + concern flags)

- `has_description = 0` for every open case and about 96% `= 1` for archived cases. It encodes "case closed / older era", not anything about the incident.
- The concern flags are regex hits on the same OCR text. For example, `insider` fires on any mention of "employee". The flags measure what OCR wrote down, and that text is not available when the dashboard is used.
- Together they add +0.002 PR-AUC in random CV and lower ROC in the temporal holdout.

**Recommendation.** Remove the "Description available" toggle and the description-derived features from the model. If "known risk indicators" are important to the product, collect them as structured fields that an incident responder actually knows (e.g. "ransomware confirmed", "third-party file-transfer tool"), and accept that historical training labels for them will be noisy.

---

## 5. Scope and framing of the model

1. **Selection.** The portal lists only breaches affecting 500 or more people. The model estimates P(>100k | reported to OCR with ≥500), and the UI should say so.
2. **Use case.** By the time an entity files with OCR, it knows the count. The model's realistic use is *early triage, before scoping is complete*. The hero copy "See risk before it becomes a breach" suggests breach *likelihood*, which this model does not estimate.
3. **Threshold wording.** The code uses `> 100,000`; the README and UI say "100,000 or more". No row is exactly 100,000, so nothing is affected today, but make the two consistent.
4. **A more useful output.** Regression on log10(affected) ranks as well as the classifier (PR-AUC 0.231). The dashboard could show an expected size range (e.g. empirical 25th/50th/90th percentiles for similar incidents) instead of one probability for one threshold.

---

## 6. Code audit

### Python API (`api/`)
| Item | Finding |
|---|---|
| Correctness | The raw score matches `lightgbm.Booster.predict(raw_score=True)` exactly. The additivity check is sound. |
| SHAP definition | `_cover()` uses `leaf_weight`/`internal_weight` (hessian sums). The `shap` library uses sample counts. Because the model was trained with `scale_pos_weight`, these differ: contributions differ by up to about 0.08 (about 20% of the largest value). Switching to `leaf_count`/`internal_count` matches `shap.TreeExplainer` to 1e-16. Either definition is defensible, but "exact TreeSHAP" should agree with the notebook's plots. |
| Performance | Shapley values are computed by brute force over 2^k coalitions per tree, about 0.37 s per request locally. Acceptable, but polynomial-time TreeSHAP would make it near-instant. |
| Brittleness | `BASELINE_RATE` (predict.py) and `CALIBRATION_A/B` (_lgbm_shap.py) are hard-coded copies of `feature_meta.json`, and the load step requires them to be exactly equal. Every retrain needs three coordinated edits. Read them from `feature_meta.json` and keep only a checksum or version check. |
| Input domain | The UI offers `Healthcare Clearing House`, `Unknown` (entity type and breach type) and the `file_transfer_tool` concern, but the model never splits on them. Selecting them changes nothing. Hide options with too little training data. |
| Breach type | Single-select in the UI, but 86 training rows have several breach types (e.g. "Hacking/IT Incident, Theft"). |

### Next.js (`app/`)
| Item | Finding |
|---|---|
| `/api/explain` | Inputs are allow-listed against `feature_meta.json`, so prompt injection is not possible. Good. There is **no rate limiting**, so anyone can spend the `GROQ_API_KEY` quota. Add a per-IP limit (e.g. Vercel KV or Upstash). |
| `/api/explain` | The probability and SHAP values come from the client and are not re-checked against `/api/predict`. This only affects the caller's own summary, but it lets the endpoint produce authoritative-looking text for made-up numbers. |
| `/api/explain` | The body-size check uses only the `Content-Length` header; a chunked body skips it. Minor. |
| UI | The "Description available" toggle should go (§4b). The footer always says "Model service connected", even when metadata failed to load. |
| Lint / tests | `npm run lint` is clean. `python3 -m unittest`: 3/3 pass. The tests cover mechanics (encoding, additivity, sorting) but nothing about model validity. Add a training-time test of label scale and base rate, and a test that the API's raw score equals the LightGBM output for a fixed vector. |

### Repo and reproducibility
- The training notebook is **not in the repo**. The CSVs are untracked, and one filename has a typo (`breach_artchevie (1).csv`). Commit the notebook (or a `train.py`), record the data download date, and pin the library versions used for training.
- `requirements.txt` is empty. That is correct for the runtime (pure Python), but training dependencies should be pinned somewhere.

---

## 7. Ways to improve accuracy, ranked by expected value

1. **Fix the label and retrain.** Required. Expect CV PR-AUC ≈ 0.23–0.24 and ROC ≈ 0.76 on the honest task, about 2.3× lift over chance.
2. **Add organization size.** This is the largest real lever. The name-TF-IDF proxy alone gave +0.04 PR-AUC and +0.03 ROC, and +0.03 PR-AUC in the temporal holdout. Options, best first:
   - Ask for it directly in the dashboard: patients/members served, bed count, or revenue band. Training labels can be backfilled by linking entity names to external sources.
   - Link entities to external data: CMS Provider of Services / Hospital Cost Reports (beds), NPPES (organization type), state insurance filings (health plan membership), SEC filings (public companies). Use fuzzy name+state matching.
   - At minimum, ship the name-token model with hand-built flags such as `is_hospital/health system`, `is_dental/small practice` and `is_insurer`. These can be dropdowns ("Organization type") instead of free text.
3. **Remove the description-derived features** from the dashboard model (§4b). No accuracy cost, and a large gain in validity.
4. **Drop `scale_pos_weight`; keep the model simple.** Logistic regression or LightGBM without class weights gives calibrated probabilities directly (Brier 0.085 vs 0.175).
5. **Handle drift.** Train on 2018 and later or use recency weights, report the temporal holdout, and show the current-era base rate (about 12–13%) in the UI instead of the all-years rate.
6. **Add vendor / incident-cluster context.** Large BA incidents (Change Healthcare-type events, MOVEit, Fieldtex, Conduent) produce many linked filings. A "known ongoing vendor incident" flag or a link to the vendor name would capture this. For evaluation, use `GroupKFold` by entity so repeated filers don't leak across folds.
7. **Not worth the time:** hyperparameter search, stacking, or switching boosters. §3b shows these are within noise of each other and close to the information ceiling.

---

## 8. Suggested next steps

1. Fix parsing and add the label-scale assertion to the notebook. Retrain without class weights and without the description-derived features. Re-export `model.json` / `feature_meta.json`.
2. Update `BASELINE_RATE` and the calibration constants, or better, read them from metadata. Remove the toggle and the dead UI options.
3. Change SHAP cover to counts, or document the difference.
4. Add rate limiting to `/api/explain`.
5. Add the training notebook/script to the repo.
6. For the paper: temporal holdout as the main result, per-fold TF-IDF with numbers stripped, and an explicit limitations section (≥500 selection, OCR text written after the fact, drift).
7. Spike on organization size: entity-name flags first, then external linkage.

---

## Appendix: reproduction

The scripts (outside the repo) are:
- `/private/tmp/claude-501/s/233036916817/scratchpad/scripts/repro.py`: reproduces the parsing bug.
- `/private/tmp/claude-501/s/233036916817/scratchpad/scripts/eda.py`: base rates by year and source, leakage signals in descriptions.
- `/private/tmp/claude-501/s/233036916817/scratchpad/scripts/bench.py`: all CV, feature, leakage and temporal-holdout benchmarks.
- `/private/tmp/claude-501/s/233036916817/scratchpad/scripts/extra.py`: ceiling check and regression framing.
- `/private/tmp/claude-501/s/233036916817/scratchpad/scripts/deployed.py`: deployed model vs LightGBM, and repo SHAP vs `shap` library.

Environment: Python 3.14, LightGBM 4.7.0, scikit-learn 1.10.0, CatBoost, shap. The scratchpad may be cleared; copy the scripts into the repo (e.g. `analysis/`) if you want to keep them.
