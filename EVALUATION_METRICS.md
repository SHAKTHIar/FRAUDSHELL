# Evaluation Metrics: Fake Job Posting Detector

**Correction applied:** the brief for this document stated the dataset is ~50% real/50% fake. The actual EMSCAD dataset (Kaggle "Real or Fake Job Posting Prediction") is ~4.8% fraudulent, ~95.2% real, confirmed against your other project files. Every section below reflects the real 4.8% imbalance, not the 50/50 figure in the original brief. Do not use the 50/50 framing in your video.

## 1. Why these metrics matter

- **Precision:** when the model flags a job as fake, how often is it actually fake. High precision means fewer false accusations against real companies
- **Recall:** of all the fake jobs in the data, how many the model catches. High recall means fewer scams reaching job seekers
- **F1-score:** the balance between precision and recall. Matters because both error types have a real cost, a missed scam and a wrongly-flagged genuine posting are both bad, just in different ways
- **Accuracy is misleading here and should not be your headline number.** With fraud at ~4.8% of postings, a model that predicts "real" for every single row scores ~95% accuracy while catching zero fraud. Say this explicitly in your video, it's the strongest signal that you understand the problem rather than just running a script

## 2. Expected performance

- **Dummy baseline (always predict "real"):** ~95% accuracy, 0% recall, 0% precision on the fraud class. This is your floor, not a result to beat by a small margin, any real model needs to clear it by actually catching fraud, not by accuracy alone
- **Realistic target for a 6-hour build:** recall 0.70+, precision 0.60+, F1 0.65-0.80 on the fraud class
- **Published results on this exact dataset**, using TF-IDF plus Logistic Regression or similar with class weighting, commonly report F1 in the 0.85-0.93 range, but these involve more tuning time than a 6-hour sprint allows. If you land near this, it's a good result, don't assume you've beaten the literature, check for data leakage first (duplicate postings split across train/test is the most common cause of suspiciously high scores)
- **Why 4.8% imbalance is achievable at all:** fraudulent postings tend to use urgency language, vague or generic descriptions, and unrealistic offers, TF-IDF picks up on these patterns even without heavy feature engineering, especially once `class_weight='balanced'` stops the model defaulting to the majority class

## 3. Console output format

Expected shape of what `train.py` prints, illustrative structure only, not real numbers until you run it:

```
Loading dataset...
Total postings: 17,880
Fraudulent: 866 (4.84%)
Real: 17,014 (95.16%)

Training Logistic Regression (class_weight='balanced')...

Classification Report (fraud class = 1):
              precision    recall  f1-score   support

           0       0.99      0.95      0.97      3403
           1       0.55      0.84      0.66       173

    accuracy                           0.94      3576
   macro avg       0.77      0.89      0.82      3576
weighted avg       0.96      0.94      0.95      3576

Confusion Matrix:
[[3231  172]
 [  28  145]]
```

The numbers above are illustrative of realistic shape (high precision/recall on the majority "real" class, weaker but usable numbers on the minority "fraud" class), not a prediction of your actual output. Replace with your real console output once trained.

## 4. Threshold selection

- Default threshold: 0.5 (probability ≥ 0.5 classified as fake)
- **Trade-offs:**
  - Lower threshold (0.3-0.4): higher recall, lower precision, catches more fakes, flags more real jobs as a side effect
  - Higher threshold (0.6-0.7): higher precision, lower recall, fewer false alarms, misses more fakes
- For MVP: use 0.5, but be ready to say in the video that a real deployment would likely use a lower threshold, since missing a scam is costlier than a false alarm, that reasoning matters more than the specific number

## 5. Class imbalance handling

- The dataset is **not** naturally balanced, fraud is ~4.8% of postings, a genuine minority class
- `class_weight='balanced'` is not a safety net here, it is required. Without it, the model has no incentive to predict the minority class at all and will likely default to near-zero recall on fraud
- No oversampling or undersampling used for this MVP, `class_weight='balanced'` is the chosen approach given the time budget, oversampling (SMOTE) is a documented stretch option if results are weak and time allows, not part of the base plan

## 6. How to interpret results

- **Good result:** meaningful recall and precision on the fraud class specifically (not overall accuracy), F1 in the 0.65-0.80+ range for this scope
- **Warning signs:**
  - Precision much higher than recall on the fraud class → missing many actual fakes, model is too conservative
  - Recall much higher than precision → flagging too many genuine postings as fraud, model is over-triggering
  - Accuracy above ~95% with poor fraud-class recall → the model has likely collapsed to predicting the majority class, this is a failure state dressed up as a good accuracy number
- **If results are poor:** check `class_weight='balanced'` is actually applied, check for train/test leakage (duplicate postings), check that nulls were filled rather than dropped, then consider `max_features` tuning on the TF-IDF vectoriser before trying anything more elaborate

## 7. For the video presentation

What to say in the five-minute walkthrough:

- "Fraud is about 4.8% of this dataset, so accuracy alone is meaningless, a model that predicts 'real' every time scores 95% while catching nothing"
- "I optimised for recall on the fraud class because missing a scam is worse than a false alarm, while still tracking precision so the model stays useful"
- "Our model achieves F1 of [your real number] on the fraud class specifically, precision [X], recall [Y]"
- "The confusion matrix shows we correctly caught [X] fake postings out of [Y] total, and incorrectly flagged [Z] real postings"

Do not say "our model achieves X% accuracy" as a standalone headline claim, it invites the obvious follow-up question about the imbalance, and answering it well after leading with the wrong number looks worse than leading with the right framing from the start.

## 8. Sample interpretation

Example only, replace with your real numbers: if the fraud-class metrics show precision=0.55, recall=0.84, F1=0.66 (a realistic shape for this dataset with a fast baseline, not a target to force):

- "We catch 84% of all fake job postings"
- "When we flag a job as fake, we're right 55% of the time"
- "This is a recall-favouring result, appropriate for a fraud detector where missing a scam is the costlier error, though it means job seekers will occasionally see a genuine posting flagged for review"

Precision this much lower than recall is a legitimate and explainable outcome given `class_weight='balanced'` on a dataset this imbalanced, it is not automatically a bad result, say why the trade-off is acceptable rather than apologising for the number.
