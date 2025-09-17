# Time Series Classification with Feature Extraction and Machine Learning

## Project Overview
This project demonstrates **time series classification** using the **AReM dataset**, focusing on feature engineering, binary/multiclass classification, and evaluation with multiple models.  
It is divided into three main parts:
1. **Feature Extraction** from time series signals (time-domain statistical features).
2. **Binary and Multiclass Classification** using Logistic Regression, Regularized Models, and Naive Bayes.
3. **Analysis and Comparison** of model performance with metrics like accuracy, ROC curves, and confusion matrices.

---

## Tools and Libraries
- **Python Packages:** pandas, numpy, matplotlib, seaborn, statsmodels, scikit-learn, imbalanced-learn
- **Models Used:** Logistic Regression, Logistic Regression with L1 penalty, Multinomial Naive Bayes, Gaussian Naive Bayes
- **Techniques:** Recursive Feature Elimination (RFE), Cross Validation, ROC/AUC, Oversampling with RandomOverSampler

---

## Workflow
### 1. Data Preparation & Feature Extraction
- Loaded AReM dataset and split into train/test sets.
- Extracted **time-domain features**:
  - Min, Max, Mean, Median, Standard Deviation, Quartiles (Q1 & Q3), Entropy
- Selected key features: **mean, max, third quartile** for downstream tasks.

### 2. Binary Classification
- Converted labels into **bending (1)** vs **non-bending (0)** classes.
- Models:
  - Logistic Regression with Recursive Feature Elimination (RFE)
  - Logistic Regression with oversampling (RandomOverSampler) for imbalance handling
- **Metrics:** Confusion Matrix, ROC Curve, AUC

### 3. Multiclass Classification
- Compared multiple algorithms for multiclass classification of activities:
  - Logistic Regression with L1 Regularization (Multinomial)
  - Multinomial Naive Bayes
  - Gaussian Naive Bayes
- Evaluated with **Accuracy**, **Confusion Matrix**, and **ROC Curves (per class)**.

### 4. Results & Insights
- **Binary Classification:** Logistic Regression with oversampling achieved stable results with improved balance.
- **Multiclass Classification:** Logistic Regression outperformed Naive Bayes models in terms of AUC and test accuracy.
- **Key Takeaway:** Feature extraction combined with regularized logistic regression yields strong classification performance on time series activity data.

---

##Highlights
- Built a **time series classification pipeline** on AReM dataset using **feature engineering + machine learning**.
- Applied **RFE, cross-validation, oversampling (SMOTE-like via RandomOverSampler)** to optimize binary classification.
- Compared **Logistic Regression, Multinomial & Gaussian Naive Bayes** for multiclass activity recognition, achieving **highest AUC with Logistic Regression**.
---

## Future Work
- Extend feature extraction to **frequency-domain** and **wavelet-based features**.
- Experiment with **deep learning models (RNNs, CNNs)** for raw signal classification.
- Deploy as a reproducible pipeline with automated feature engineering.

---

## References
- AReM Dataset: [UCI Repository - Activity Recognition System based on Multisensor Data Fusion](https://archive.ics.uci.edu/ml/datasets/Activity+Recognition+system+based+on+Multisensor+data+fusion)
- ISLR 4.8.3 and 4.8.7 Exercises for applied statistical learning
