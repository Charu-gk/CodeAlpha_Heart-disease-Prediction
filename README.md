Heart Disease Prediction from Medical Data

Predicting whether a patient has heart disease from clinical measurements, using four classification algorithms: Logistic Regression, SVM, Random Forest and XGBoost.

1. Problem
Given patient data such as age, sex, chest pain type, blood pressure, cholesterol and heart-rate readings, predict whether the patient has heart disease (1) or not (0). In a screening setting, missing a sick patient is the most costly mistake, so recall is treated as the key metric.

2. Dataset
- Source: Cleveland Heart Disease dataset, UCI Machine Learning Repository
- Size: 303 patients, 13 features, 1 target
- Target: 0 = no disease (164 patients), 1 = disease (139 patients). Classes are nearly balanced.
- Missing values: 6 rows (`ca`: 4, `thal`: 2), about 2% of the data

| Feature | Meaning |
|---|---|
| age | Age in years |
| sex | 1 = male, 0 = female |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG result |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression from exercise |
| slope | Slope of the peak exercise ST segment |
| ca | Number of major vessels colored by fluoroscopy |
| thal | Thalassemia test result |

3. Exploratory Findings
- The dataset is nearly balanced (164 vs 139), so accuracy is a fair metric.
- Patients with heart disease tend to be older (median about 58 vs 52).
- Patients with heart disease reach a lower maximum heart rate (median about 142 vs 161).
- Features most correlated with the target: `thal` (0.53), `ca` (0.46), `exang` (0.43), `oldpeak` (0.42), `cp` (0.41), and `thalach` (-0.42, negative).

4. Method
1. Loaded the data and converted the target to binary (0 = healthy, 1 = disease).
2. Stratified 80/20 train/test split (`random_state=42`): 242 training and 61 test patients.
3. Built a scikit-learn `Pipeline` for each model:
   - Median imputation for missing values
   - Standard scaling
   - Classifier
4. Using a pipeline means imputation and scaling are learned only from training data, which prevents data leakage.
5. Compared four models with 5-fold cross-validated ROC-AUC on the training set, then evaluated on the held-out test set.

5. Results

| Model | CV AUC | Accuracy | Precision | Recall | F1 | Test AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.889 | 0.869 | 0.812 | 0.929 | 0.867 | 0.951 |
| Random Forest | 0.885 | 0.885 | 0.818 | 0.964 | 0.885 | 0.951 |
| SVM | 0.879 | 0.852 | 0.806 | 0.893 | 0.847 | 0.944 |
| XGBoost | 0.864 | 0.852 | 0.788 | 0.929 | 0.852 | 0.919 |

Final model: Random Forest.** It had the highest test accuracy, recall and F1. Logistic Regression had the best cross-validated AUC and is a strong, simpler alternative.

### Confusion matrix (Random Forest, 61 test patients)

| | Predicted Healthy | Predicted Disease |
|---|---|---|
| Actual Healthy | 27 | 6 |
| Actual Disease | 1 | 27 |

The model caught 27 of 28 sick patients (recall 0.964) and raised 6 false alarms among 33 healthy patients.

Feature importance
- Most important: `thalach`, `cp`, `thal`, `ca`
- Moderate: `age`, `oldpeak`, `chol`, `trestbps`
- Least important: `exang`, `slope`, `sex`, `restecg`, `fbs`

These agree with the correlation heatmap, where `thal`, `ca`, `cp` and `thalach` also stood out.

6. Key Takeaways
- All four models performed similarly (CV AUC 0.86 to 0.89), which is expected on a small dataset.
- Random Forest missed only 1 of 28 sick patients. A false alarm leads to extra testing, while a missed patient goes untreated, so this trade-off is acceptable for screening.
- Heart rate, chest pain type, thalassemia result and number of blocked vessels were the strongest predictors.

7. Limitations
- The test set has only 61 patients, so one or two patients change the metrics noticeably.
- Results come from a single train/test split, so they may vary with a different split.
- The final model was chosen by looking at test results; with more data, a separate validation set would be better.
- The model is for learning purposes and is not a medical diagnostic tool.

8. Future Work
- Hyperparameter tuning with `RandomizedSearchCV`
- Repeated cross-validation for more stable estimates
- Testing on additional heart disease datasets
- Dropping low-importance features (`fbs`, `restecg`) and re-evaluating

9. How to Run
pip install pandas numpy scikit-learn xgboost matplotlib seaborn

Open the notebook in Google Colab or Jupyter and run all cells from top to bottom (Runtime > Run all).

Tools: Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn
