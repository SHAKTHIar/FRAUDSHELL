# Data Dictionary: Fake Job Posting Detector

## 1. Dataset Overview

| Attribute | Value |
|-----------|-------|
| Source | Kaggle: "Real or Fake Job Posting Prediction" |
| File | fake_job_postings.csv |
| Total Rows | ~18,000 |
| Fraudulent Posts | ~4.8% |
| Real Posts | ~95.2% |
| Total Columns | ~18-20 |

Verify the fraud rate against your actual loaded file with `df['fraudulent'].value_counts(normalize=True)` before training, don't rely on the figure above without checking.

## 2. Columns to KEEP (for MVP)

| Column Name | Data Type | Description | Why Keep |
|-------------|-----------|-------------|----------|
| title | Text | Job title | Contains fraud indicators (urgency, unrealistic promises) |
| description | Text | Full job description | Primary source of fraud patterns |
| requirements | Text | Job requirements | Contains fraud signals (vague, generic) |
| fraudulent | Integer | 0 = real, 1 = fake | Target variable |

## 3. Columns to DROP (for MVP)

| Column | Why Dropped |
|--------|-------------|
| company_profile | Out of scope for 6-hour MVP; would need separate NLP processing |
| salary_range | Out of scope; requires parsing and normalisation |
| location | Out of scope; would need geocoding |
| department | Not a strong fraud indicator |
| benefits | Out of scope; would need separate processing |
| employment_type | Not consistently populated |
| required_experience | Not consistently populated |
| required_education | Not consistently populated |
| industry | Not a strong fraud indicator |
| function | Not a strong fraud indicator |
| telecommuting | Binary feature; limited fraud signal |
| has_company_logo | Limited fraud signal |
| has_questions | Limited fraud signal |
| job_id | Identifier only, no predictive value |

## 4. Feature engineering

```python
# Fill nulls before combining, otherwise NaN propagates into the string
df['title'] = df['title'].fillna('')
df['description'] = df['description'].fillna('')
df['requirements'] = df['requirements'].fillna('')

# Combined text for model input
df['combined_text'] = df['title'] + ' ' + df['description'] + ' ' + df['requirements']

# Drop rows where every source field was empty, nothing for TF-IDF to learn from
df = df[df['combined_text'].str.strip() != '']
```

## 5. Data quality notes

- Check null counts in `title`, `description`, `requirements` before filling, `df[['title','description','requirements']].isnull().sum()`
- Fill nulls with empty string, don't drop rows for missing text in any single field, only drop if all three are empty after combining
- Confirm `fraudulent` has no unexpected values, should be exactly 0 or 1, `df['fraudulent'].unique()`
- Check for duplicate or near-duplicate postings via `df.duplicated(subset='combined_text').sum()`, scam campaigns sometimes post near-identical listings, and duplicates split across train/test would leak information and inflate your metrics
- Confirm the fraud rate matches the ~4.8% figure above, if it's meaningfully different, your preprocessing may have dropped rows unevenly across classes

## 6. Preprocessing pipeline

1. Load CSV, select `title`, `description`, `requirements`, `fraudulent` only
2. Fill nulls in the three text columns with empty string
3. Combine into `combined_text`
4. Drop rows where `combined_text` is empty after combining
5. Stratified train/test split (80/20) on `fraudulent`, stratification matters given the 4.8% imbalance, a non-stratified split risks a test set with too few fraud examples to evaluate meaningfully
6. Fit `TfidfVectorizer` on training text only, never on the full dataset before splitting, fitting on all data leaks test-set vocabulary into training

## 7. Sample code for train.py

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv('fake_job_postings.csv', usecols=['title', 'description', 'requirements', 'fraudulent'])

df['title'] = df['title'].fillna('')
df['description'] = df['description'].fillna('')
df['requirements'] = df['requirements'].fillna('')
df['combined_text'] = df['title'] + ' ' + df['description'] + ' ' + df['requirements']
df = df[df['combined_text'].str.strip() != '']

X_train, X_test, y_train, y_test = train_test_split(
    df['combined_text'], df['fraudulent'],
    test_size=0.2, stratify=df['fraudulent'], random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model training step goes here, matching whichever classifier is
# specified in PROJECT_PLAN.md, this file doesn't hardcode that choice
```

The model line is deliberately left as a comment, PROJECT_PLAN.md and EVALUATION_METRICS.md currently disagree on Logistic Regression versus Random Forest, resolve that before pasting a specific classifier line here.

## 8. Video reminder

- State the fraud rate as ~4.8%, not 50/50, before quoting any accuracy or performance number
- Name the three input columns explicitly (title, description, requirements) and say the exclusion of `company_profile`, `salary_range`, and metadata columns was a deliberate scope decision for a 6-hour build, not an oversight
- If asked why `has_company_logo` or `telecommuting` weren't used despite having some signal, the honest answer is time budget, not lack of relevance, say that rather than claiming they were uninformative
