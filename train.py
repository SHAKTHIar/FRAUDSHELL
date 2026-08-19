import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ==============================================================================
# Step 1: Load fake_job_postings.csv using pandas
# ==============================================================================
print("=" * 60)
print("STEP 1: LOADING DATASET")
print("=" * 60)
csv_file = "fake_job_postings.csv"
df = pd.read_csv(csv_file)
print(f"Successfully loaded '{csv_file}'.\n")

# ==============================================================================
# Step 2: Print the shape (rows, columns)
# ==============================================================================
print("=" * 60)
print("STEP 2: DATASET SHAPE")
print("=" * 60)
print(f"Total Rows   : {df.shape[0]}")
print(f"Total Columns: {df.shape[1]}")
print(f"Shape (R, C) : {df.shape}\n")

# ==============================================================================
# Step 3: Print all column names
# ==============================================================================
print("=" * 60)
print("STEP 3: COLUMN NAMES")
print("=" * 60)
for idx, column_name in enumerate(df.columns, start=1):
    print(f"  {idx:2d}. {column_name}")
print()

# ==============================================================================
# Step 4: Show the first 3 rows of data
# ==============================================================================
print("=" * 60)
print("STEP 4: FIRST 3 ROWS OF DATA")
print("=" * 60)
# Setting pandas display options to ensure clean terminal formatting
pd.set_option("display.max_columns", 5)
print(df.head(3))
print()

# ==============================================================================
# Step 5: Check for null values in key columns
# (title, description, requirements, fraudulent)
# ==============================================================================
print("=" * 60)
print("STEP 5: NULL VALUE CHECK")
print("=" * 60)
columns_to_check = ["title", "description", "requirements", "fraudulent"]

for col in columns_to_check:
    if col in df.columns:
        null_count = df[col].isnull().sum()
        null_pct = (null_count / len(df)) * 100
        print(f"  - '{col}': {null_count} nulls ({null_pct:.2f}%)")
    else:
        print(f"  - '{col}': Column not found in dataset")
print()

# ==============================================================================
# Step 6: Show the distribution of the target variable (fraudulent column)
# ==============================================================================
print("=" * 60)
print("STEP 6: TARGET VARIABLE DISTRIBUTION ('fraudulent')")
print("=" * 60)
if "fraudulent" in df.columns:
    counts = df["fraudulent"].value_counts()
    percentages = df["fraudulent"].value_counts(normalize=True) * 100

    distribution_df = pd.DataFrame({
        "Count": counts,
        "Percentage (%)": percentages.round(2)
    })

    # Label mapping for clear understanding of 0 (Real) vs 1 (Fake)
    label_map = {0: "0 (Legitimate)", 1: "1 (Fraudulent)"}
    distribution_df.index = distribution_df.index.map(lambda x: label_map.get(x, str(x)))
    distribution_df.index.name = "Class"

    print(distribution_df)
else:
    print("Column 'fraudulent' not found in dataset.")

print("=" * 60)

# ==============================================================================
# Step 7: Fill null values in text fields with empty string ''
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 7: FILLING NULL VALUES IN TEXT COLUMNS")
print("=" * 60)
df["title"] = df["title"].fillna("")
df["description"] = df["description"].fillna("")
df["requirements"] = df["requirements"].fillna("")
print("Filled null values in 'title', 'description', and 'requirements' with ''.")

# ==============================================================================
# Step 8: Create 'combined_text' column
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 8: CREATING COMBINED TEXT FEATURE")
print("=" * 60)
df["combined_text"] = df["title"] + " " + df["description"] + " " + df["requirements"]
print("Created 'combined_text' column (title + description + requirements).")

# ==============================================================================
# Step 9: Drop rows where 'combined_text' is empty or just whitespace
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 9: DROPPING ROWS WITH EMPTY TEXT")
print("=" * 60)
initial_rows = len(df)
df = df[df["combined_text"].str.strip() != ""].reset_index(drop=True)
dropped_rows = initial_rows - len(df)
print(f"Dropped {dropped_rows} row(s) where combined_text was empty/whitespace.")

# ==============================================================================
# Step 10: Verification and Samples
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 10: VERIFICATION & SAMPLES")
print("=" * 60)
# 1. New dataset shape after dropping empty rows
print(f"New Dataset Shape                       : {df.shape} ({df.shape[0]} rows, {df.shape[1]} columns)")

# 2. Confirm no nulls remain in combined_text
null_count_combined = df["combined_text"].isnull().sum()
print(f"Null values remaining in 'combined_text': {null_count_combined}")

# 3. Sample of 3 combined_text entries (first 200 characters each)
print("\nSample of 3 'combined_text' entries (First 200 chars each):")
print("-" * 60)
for idx, text in enumerate(df["combined_text"].head(3), start=1):
    preview = text[:200]
    print(f"[{idx}] {preview}...")
    print("-" * 60)
print("=" * 60)

# ==============================================================================
# Step 11: Define Features (X) & Target (y), and Split Data (80% Train, 20% Test)
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 11: TRAIN-TEST SPLIT (80% TRAIN / 20% TEST)")
print("=" * 60)
# Define X (features) and y (target)
X = df["combined_text"]
y = df["fraudulent"]

# Stratified split to maintain class balance in both subsets
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training samples (raw text) : {len(X_train_text)}")
print(f"Testing samples (raw text)  : {len(X_test_text)}")

# Verify fraud ratio in train and test sets
train_fraud_count = y_train.sum()
train_fraud_pct = (train_fraud_count / len(y_train)) * 100
test_fraud_count = y_test.sum()
test_fraud_pct = (test_fraud_count / len(y_test)) * 100

print("\nClass distribution verification (Stratified):")
print(f"  - y_train fraud ratio: {train_fraud_pct:.2f}% ({train_fraud_count}/{len(y_train)})")
print(f"  - y_test fraud ratio : {test_fraud_pct:.2f}% ({test_fraud_count}/{len(y_test)})")

# ==============================================================================
# Step 12: TF-IDF Vectorization
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 12: TF-IDF VECTORIZATION")
print("=" * 60)
# Initialize TF-IDF Vectorizer with top 5000 features and english stop words
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    lowercase=True
)

# 1. Fit on X_train_text only to prevent data leakage
# 2. Transform both X_train_text and X_test_text
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Print vectorized matrix shapes
print(f"Shape of X_train (vectorized) : {X_train.shape}")
print(f"Shape of X_test (vectorized)  : {X_test.shape}")
print(f"Vocabulary size (features)    : {len(vectorizer.get_feature_names_out())} words")

# ==============================================================================
# Step 13: Top 20 TF-IDF Features by Average Score
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 13: TOP 20 TF-IDF FEATURES (HIGHEST AVERAGE SCORES)")
print("=" * 60)
feature_names = np.array(vectorizer.get_feature_names_out())
mean_tfidf_scores = np.asarray(X_train.mean(axis=0)).flatten()
top_20_indices = np.argsort(mean_tfidf_scores)[::-1][:20]

print("Rank | Feature (Word)     | Average TF-IDF Score")
print("-" * 50)
for rank, idx in enumerate(top_20_indices, start=1):
    word = feature_names[idx]
    score = mean_tfidf_scores[idx]
    print(f" {rank:2d}  | {word:<18} | {score:.4f}")
print("=" * 60)

# ==============================================================================
# Step 14: Save the Vectorizer using joblib
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 14: SAVING VECTORIZER")
print("=" * 60)
vectorizer_filename = "vectorizer.pkl"
joblib.dump(vectorizer, vectorizer_filename)
print(f"[SUCCESS] Vectorizer successfully saved as '{vectorizer_filename}'.")
print("=" * 60)

# ==============================================================================
# Step 15: Model Training (Logistic Regression with class_weight='balanced')
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 15: TRAINING LOGISTIC REGRESSION MODEL")
print("=" * 60)
print("Model Configuration:")
print("  - Algorithm    : Logistic Regression")
print("  - class_weight : balanced (adjusts for imbalanced 4.8% fraud rate)")
print("  - max_iter     : 1000")
print("  - random_state : 42\n")

print("Training in progress...")
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)
model.fit(X_train, y_train)
print("[SUCCESS] Model training complete.")

# ==============================================================================
# Step 16: Model Evaluation on Test Set
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 16: EVALUATION ON TEST SET (X_test)")
print("=" * 60)
y_pred = model.predict(X_test)

# Overall Accuracy
acc = accuracy_score(y_test, y_pred)
print(f"Overall Accuracy: {acc:.4f} ({acc * 100:.2f}%)\n")

# Classification Report
print("Classification Report:")
print("-" * 60)
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["0 (Legitimate)", "1 (Fraudulent)"],
        digits=4,
    )
)

# Confusion Matrix with Clear Labels
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=["Actual Legitimate (0)", "Actual Fraudulent (1)"],
    columns=["Pred Legitimate (0)", "Pred Fraudulent (1)"],
)
print("Confusion Matrix:")
print("-" * 60)
print(cm_df)
print("-" * 60)
print(f"  - True Negatives  (TN) : {cm[0, 0]} (Correctly predicted legitimate)")
print(f"  - False Positives (FP) : {cm[0, 1]} (Legitimate falsely flagged as fraud)")
print(f"  - False Negatives (FN) : {cm[1, 0]} (Fraud missed by model)")
print(f"  - True Positives  (TP) : {cm[1, 1]} (Correctly detected fraud)\n")

# ==============================================================================
# Step 17: Key Insights & Fraud Class (Class 1) Deep Dive
# ==============================================================================
print("=" * 60)
print("STEP 17: FRAUD CLASS (CLASS 1) PERFORMANCE SUMMARY")
print("=" * 60)
fraud_precision = precision_score(y_test, y_pred, pos_label=1)
fraud_recall = recall_score(y_test, y_pred, pos_label=1)
fraud_f1 = f1_score(y_test, y_pred, pos_label=1)

print(f"  * Fraud Precision : {fraud_precision:.4f} ({fraud_precision * 100:.2f}%)")
print(f"  * Fraud Recall    : {fraud_recall:.4f} ({fraud_recall * 100:.2f}%)")
print(f"  * Fraud F1-Score  : {fraud_f1:.4f}")
print("-" * 60)
print("[NOTE] WHY FRAUD RECALL MATTERS MOST:")
print("   In fake job detection, RECALL is our most critical metric.")
print("   A False Negative means a fake job slipped through and reaches job")
print("   seekers, risking financial scams or identity theft.")
print(f"   Our model successfully caught {cm[1, 1]} out of {cm[1, 0] + cm[1, 1]} fake jobs ({fraud_recall * 100:.2f}% recall).")
print("=" * 60)

# ==============================================================================
# Step 18: Save Trained Model using joblib
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 18: SAVING TRAINED MODEL")
print("=" * 60)
model_filename = "model.pkl"
joblib.dump(model, model_filename)
print(f"[SUCCESS] Trained model successfully saved as '{model_filename}'.")
print("=" * 60)