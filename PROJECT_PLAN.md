# Project plan: Fake job posting detector (final, minimum scope)

## 1. Project overview

A machine learning classifier that outputs a fraud probability for a job posting based on three text fields: title, description, and requirements. Trained on the Kaggle EMSCAD dataset using TF-IDF vectorisation and a Random Forest classifier. The only user-facing output is a single number: fraud probability as a percentage. No dashboards, no evaluation UI, no auxiliary features.

## 2. Core features (MVP, exactly 3)

1. **Text classifier** — trains on `title + description + requirements` only, outputs fraud probability
2. **Single prediction interface** — one text input, one output line, nothing else
3. **Saved model artefacts** — `model.pkl` and `vectoriser.pkl`, loaded at prediction time rather than retrained

## 3. Technical architecture

```
fake_job_postings.csv
        |
        v
[Load + select columns]
  - keep only: title, description, requirements, fraudulent
  - drop everything else immediately
        |
        v
[Fill nulls]
  - empty string for any missing text in title, description, requirements
        |
        v
[Combine text fields]
  - merge title + description + requirements into one full_text field
        |
        v
[TfidfVectorizer]
  - fit on training text
  - max_features capped (e.g. 5000)
        |
        v
[Stratified train/test split] --------> 80/20
        |
        v
[RandomForestClassifier]
  - class_weight="balanced" (fraudulent postings are a minority class,
    an unweighted model will collapse to predicting "real" for everything)
        |
        v
[Metrics, terminal only]
  - precision / recall / F1 on fraud class, printed in train.py
  - used to validate the model, never surfaced in the app
        |
        v
[Save artefacts]
  - joblib.dump(model, 'model.pkl')
  - joblib.dump(vectoriser, 'vectoriser.pkl')
        |
        v
[Predict layer]
  - load model.pkl + vectoriser.pkl
  - one text input -> vectoriser.transform() -> model.predict_proba()
        |
        v
[Output]
  - "Fraud Probability: X%"
  - nothing else
```

Two files: `train.py` (steps 1 through save) and `predict.py` or `app.py` (load and predict only). Nothing else.

## 4. Implementation timeline (6 hours, 1-hour chunks)

| Hour | Task | Exit condition |
|---|---|---|
| 1 | Load CSV, select only `title`, `description`, `requirements`, `fraudulent`. Fill nulls. Combine into `full_text` | `df[['full_text', 'fraudulent']]` prints cleanly, no nulls remain |
| 2 | Stratified train/test split. Fit `TfidfVectorizer` on training text (`max_features=5000`) | `X_train`, `X_test` are transformed sparse matrices |
| 3 | Train `RandomForestClassifier(class_weight="balanced")`. Fit on training data | Model fits without error, `predict_proba` runs on test set |
| 4 | Print precision/recall/F1 to console (validation only, not the app). Save `model.pkl` and `vectoriser.pkl` with joblib | Both `.pkl` files exist on disk, metrics are visible in terminal output |
| 5 | Build the interface: one input box, one output line reading "Fraud Probability: X%". Streamlit or plain CLI, whichever is faster given time remaining | Pasting text produces exactly one line of output, nothing else on screen |
| 6 | Test with 2 to 3 real examples. Write a short README (what it does, how to run). Buffer for anything broken | A stranger can run it and get a sensible output within 2 minutes |

Cut order if running behind, in sequence: Streamlit UI first (fall back to CLI), README polish second. Do not cut the class-weighting step, and do not cut the console metrics print in `train.py`, both are near-zero additional time.

## 5. Success criteria

"Working" means:

- The model trains end-to-end from raw CSV to saved `.pkl` files without manual intervention, using only `title`, `description`, `requirements`
- The pipeline uses `TfidfVectorizer` and `RandomForestClassifier`, nothing else
- `predict.py` (or the Streamlit app) loads the saved artefacts and returns exactly one line: "Fraud Probability: X%"
- A fabricated obvious scam posting and a fabricated obvious genuine posting produce meaningfully different percentages
- Precision, recall, and F1 on the fraud class exist in terminal output only, never in the app UI
- The code runs cleanly on a fresh clone with `requirements.txt` installed

## 6. Explicit out of scope

- Input columns: `company_profile`, `salary_range`, `location`, any other metadata column
- External APIs, salary parsing, or any feature extraction beyond the three text fields
- Any classifier other than `RandomForestClassifier` (no Logistic Regression, SVM, XGBoost, BERT)
- UI elements: dashboards, charts, confusion matrices, evaluation visualisations, explanations, feature importance, multiple predictions, multi-model comparison
- Anything not on the architecture diagram in section 3

## Verification against requirements

1. Only `title`, `description`, `requirements` as input text? ✅ — enforced at load, section 3 step 1, and listed explicitly in section 6
2. `TfidfVectorizer` + `RandomForestClassifier`, no other classifier? ✅ — section 3 architecture and section 4 timeline both specify this exclusively, alternatives explicitly excluded in section 6
3. User-facing output is only "Fraud Probability: X%"? ✅ — section 3 output stage, section 4 hour 5 exit condition, and section 5 success criteria all state this as the sole output, with evaluation metrics confined to terminal output per section 6
