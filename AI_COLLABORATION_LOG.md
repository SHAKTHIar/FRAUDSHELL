# AI Collaboration Log - Fake Job Posting Detector

**Project:** Fake Job Posting Detector
**Sprint Duration:** 6 Hours
**Date:** [Insert Date]
**AI Tools Used:** Claude, ChatGPT (or specify)

---

## Purpose of this log

This document tracks collaboration with AI during the 6-hour build sprint. It demonstrates:

- How AI was used as an amplifier, not a crutch
- How AI mistakes were caught and fixed
- The decision-making process behind the final build
- What is owned versus what AI generated

**This log will be referenced in the 5-minute video walkthrough.**

---

## AI prompts used during sprint

Fill in as the sprint happens, not retrospectively, specific real prompts and real diffs are what make this convincing.

| Time | What I asked AI | What AI gave me | My changes/fixes |
|------|-----------------|-----------------|------------------|
| Hour 1 | | | |
| Hour 2 | | | |
| Hour 3 | | | |
| Hour 4 | | | |
| Hour 5 | | | |

---

## AI mistakes caught (gold for video)

| Time | What AI got wrong | How I found it | How I fixed it |
|------|-------------------|----------------|----------------|
| Hour 1 | | | |
| Hour 2 | | | |
| Hour 3 | | | |
| Hour 4 | | | |
| Hour 5 | | | |

A real entry already exists from before the sprint proper: AI initially suggested Random Forest over Logistic Regression, citing "more robust with text data, less tuning." That claim was factually backwards for sparse TF-IDF features, caught and corrected, then briefly reversed and re-corrected again before the final decision below was locked in. Worth including as an entry, it happened, and it demonstrates catching an AI recommendation errors rather than accepting it on authority.

---

## Design decisions made

| Decision | Why this was chosen | Alternatives rejected |
|----------|------------------|----------------------|
| Logistic Regression over Random Forest | TF-IDF creates sparse high-dimensional features. Logistic Regression handles this better and trains faster. Also easier to explain in the video. | Random Forest struggles with sparse data, needs more tuning, and trains slower. |
| Only title + description + requirements | These contain the strongest fraud signals. Keeping it simple for a 6-hour sprint. | company_profile, salary_range would need extra parsing. Location would need geocoding. All out of scope. |
| class_weight='balanced' | Dataset is imbalanced (4.8% fraud). Without this, the model would predict "real" for everything. | SMOTE would need an extra library and tuning. Undersampling would lose data. |
| Streamlit over Flask/Django | Streamlit builds a working UI in minutes with pure Python. No HTML/CSS needed. | Flask would need HTML templates. Django is overkill for an MVP. |
| Metrics printed to console, not UI | Keeps the UI simple and focused on the core task. Metrics still exist for the video explanation. | Showing metrics in the UI adds complexity and distracts from the fraud detection purpose. |
| TF-IDF max_features=5000 | Balances feature richness with training speed. Prevents memory issues. | Default feature count would be too large (~18k). Lower would lose signal. |
| Save model as .pkl (joblib) | Simple, fast, built into scikit-learn. No additional dependencies. | ONNX, TensorFlow Serving are overkill for an MVP. |

---

## Key prompts used (paste actual prompts during sprint)

### Hour 1: Data loading

[Fill in during the sprint]
