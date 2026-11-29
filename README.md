# Telecom Customer Churn Prediction

### Explainable and Fairness-Aware Machine Learning

A machine learning framework for analyzing telecom customer churn through exploratory data analysis, comparative model evaluation, feature importance convergence, and demographic fairness assessment.

The project extends conventional churn classification by examining predictive performance, customer churn indicators, class imbalance, and potential disparities across demographic groups.

**Python | Scikit-learn | XGBoost | LightGBM | CatBoost | SHAP | Fairlearn**

## Dataset

The project uses the IBM Telco Customer Churn dataset.

| Dataset Information | Value |
|---|---:|
| Original customer records | 7,043 |
| Records after cleaning | 7,032 |
| Original columns | 21 |
| Encoded input features | 40 |
| Customer churn rate | 26.6% |
| Training samples | 5,625 |
| Testing samples | 1,407 |

The dataset contains customer demographics, subscription details, contract types, service usage, billing information, and churn status.

Dataset: [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Project Objectives

- Identify important customer churn indicators.
- Compare eight machine learning classifiers.
- Evaluate the effect of class imbalance treatment on model performance.
- Analyze feature importance using multiple independent approaches.
- Assess demographic fairness and fairness–performance trade-offs.

## Methodology

### 1. Exploratory Data Analysis

- Customer churn distribution
- Numerical feature distributions
- Category-wise churn rates
- Correlation analysis
- Contract and subscription pattern analysis

### 2. Data Preprocessing

- Missing-value handling
- Removal of customer identifiers
- Binary and one-hot encoding
- Min-Max normalization
- Stratified 80:20 train-test split
- Training-only SMOTE oversampling for holdout evaluation

### 3. Machine Learning Models

Eight classification algorithms are evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- AdaBoost
- XGBoost
- LightGBM
- CatBoost
- Support Vector Machine

Each classifier is evaluated with both original and SMOTE-resampled training data against the same unresampled test set.

### 4. Model Evaluation

Matthews Correlation Coefficient (MCC) is used as the primary evaluation metric due to the imbalanced target distribution.

Additional evaluation metrics include accuracy, precision, recall, F1-score, F2-score, and ROC-AUC.

## Experimental Results

Selected model results on the holdout test set:

| Model | Training | Accuracy | Recall | MCC | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Original | 0.8038 | 0.5695 | 0.4787 | 0.8349 |
| LightGBM | SMOTE | 0.7754 | 0.6658 | 0.4582 | 0.8229 |
| Random Forest | SMOTE | 0.7491 | 0.7513 | 0.4537 | 0.8298 |
| AdaBoost | SMOTE | 0.7299 | 0.7807 | 0.4407 | 0.8257 |

### Key Observations

- Logistic Regression achieved the highest holdout MCC across the evaluated configurations.
- LightGBM achieved the highest MCC among the SMOTE-resampled models.
- Oversampling improved churn recall for several models but did not consistently improve MCC.
- More complex models did not necessarily outperform simpler baselines.

## Three-Way Feature Importance Analysis

Feature importance is examined through three complementary approaches:

| Method | Approach |
|---|---|
| Statistical Ranking | Chi-square and ANOVA F-tests |
| SHAP | Model-based feature attribution |
| Permutation Importance | Performance-based feature importance |

Feature rankings are combined to examine agreement across methods.

### Consistently Important Features

- Month-to-month contract
- Customer tenure

Both features appeared among the top five across all three feature importance approaches.

Other highly ranked features included electronic check payment, fiber-optic internet service, and absence of online security.

## Fairness Assessment

Demographic fairness is evaluated using Fairlearn across:

- Gender
- Senior citizen status

The analysis considers selection rate, true positive rate, false positive rate, and bootstrap confidence intervals.

A demographic parity mitigation experiment is performed using threshold optimization.

### Fairness Mitigation Results

| Metric | Before | After |
|---|---:|---:|
| Non-senior selection rate | 0.192 | 0.161 |
| Senior selection rate | 0.401 | 0.164 |
| Overall accuracy | 0.786 | 0.773 |

The experiment demonstrates a reduction in selection-rate disparity, accompanied by a modest decrease in overall accuracy and changes in subgroup recall.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, CatBoost |
| Class Imbalance | Imbalanced-learn |
| Explainable AI | SHAP, Permutation Importance |
| Fairness | Fairlearn |
| Statistical Analysis | SciPy |
| Development | Jupyter Notebook |

## Limitations

- Evaluation is limited to a single telecom dataset.
- Hyperparameters have not been systematically optimized.
- The senior citizen subgroup has a relatively small sample size.
- Fairness mitigation focuses on demographic parity.
- Cross-validation requires fold-specific preprocessing and oversampling for reliable statistical comparisons.
- Feature importance indicates predictive associations rather than causal relationships.

## Future Enhancements

- Cross-dataset validation
- Fold-specific resampling and preprocessing
- Hyperparameter optimization
- Additional fairness criteria
- Interactive customer churn analytics dashboard
- Customer retention strategy analysis


