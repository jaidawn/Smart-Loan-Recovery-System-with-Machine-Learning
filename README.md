# Smart Loan Recovery System with Machine Learning

A machine learning portfolio project that analyses borrower information,
groups borrowers into risk-related segments, predicts high-risk
borrowers, and suggests a recovery strategy based on the predicted risk
probability.

> **Project status:** Portfolio / demonstration project. The model
> metrics below describe the current train-test evaluation in the
> notebook; they should not be interpreted as proof of real-world
> lending or collections performance.

## Project objectives

-   Explore and prepare borrower and loan-repayment data.
-   Segment borrowers using K-Means clustering.
-   Train a Random Forest classifier to identify borrowers in the
    project's high-risk category.
-   Evaluate the classifier using accuracy, precision, recall, F1-score,
    a classification report, and a confusion matrix.
-   Examine feature importance to understand which inputs contribute
    most to the Random Forest model.
-   Generate a risk-based recovery strategy.
-   Save trained models and supporting objects so they can be reused
    without retraining.
-   Export borrower-level predictions to a CSV file.

## Project workflow

1.  **Data loading and inspection** -- load `loan-recovery.csv` and
    inspect its structure and summary statistics.
2.  **Data preparation and exploration** -- review the columns and
    prepare the features used by the analysis.
3.  **Borrower segmentation** -- apply K-Means clustering and profile
    the resulting borrower segments.
4.  **Risk-category creation** -- map the borrower segments to the
    project's high-risk and low-risk target categories.
5.  **Model training** -- split the selected features into training and
    test sets and train a Random Forest classifier.
6.  **Model evaluation** -- review the classification report, confusion
    matrix, and feature-importance results.
7.  **Risk prediction** -- load the saved model and demonstrate a
    prediction for a sample new borrower.
8.  **Recovery recommendation** -- assign a suggested strategy using the
    predicted high-risk probability.
9.  **Model persistence** -- save and reload the trained model, scaler,
    clustering model, and feature list.
10. **Prediction export** -- export the final borrower-level results to
    `loan_recovery_predictions.csv`.

## Models and techniques

  -----------------------------------------------------------------------
  Technique                           Purpose
  ----------------------------------- -----------------------------------
  K-Means clustering                  Groups borrowers with similar
                                      characteristics

  Random Forest classification        Predicts the project's high-risk
                                      label

  StandardScaler                      Scales features where required by
                                      the clustering workflow

  Feature importance                  Ranks input features by their
                                      contribution to the Random Forest
                                      model
  -----------------------------------------------------------------------

## Current model results

The notebook's current Random Forest evaluation reports:

  Metric        Result
  ----------- --------
  Accuracy      92.00%
  Precision     95.00%
  Recall        91.94%
  F1-score      93.44%

The test-set confusion matrix shown in the notebook is:

  Actual / Predicted     Low risk   High risk
  -------------------- ---------- -----------
  Low risk                     35           3
  High risk                     5          57

**Interpretation:** On this test split, the model correctly classified
35 low-risk and 57 high-risk records. It incorrectly classified 3
low-risk records as high risk and missed 5 high-risk records.

**Important modelling note:** In the notebook, `High_Risk_Flag` is
created from `Segment_Name`, and the segment names are assigned from the
K-Means borrower segments. Therefore, these scores measure how well the
Random Forest reproduces this engineered segment-based label. They do
not independently establish that the model predicts future default or
actual recovery outcomes. For a production-grade model, define the
target from a genuine future outcome (for example, default within a
specified period), use only information available at prediction time,
and validate on an appropriate time-based holdout set.


## Project Visualizations

### 1. Elbow Method for Optimal K

![Elbow Method](Images/Elbow%20Method%20for%20Optimal%20K.png)

### 2. Borrower Segmentation

![Borrower Segments](Images/Borrower%20Segments%20Based%20on%20Monthly%20Income%20and%20Loan%20Amount.png)

### 3. Loan Amount Distribution

![Loan Amount Distribution](Images/Loan%20amount%20distribution.png)

### 4. Payment History vs Recovery Status

![Payment History](Images/How%20Payment%20History%20Affects%20Loan%20Recovery%20Status.png)

### 5. Missed Payments Analysis

![Missed Payments](Images/How%20Missed%20Payments%20Affect%20Loan%20Recovery%20Status.png)

### 6. Random Forest Confusion Matrix

![Confusion Matrix](Images/Random%20Forest%20-%20Confusion%20Matrix.png)

### 7. Random Forest Feature Importance

![Feature Importance](Images/Random%20Forest%20-%20Feature%20Importance.png)


## Recovery strategy logic

The notebook uses the predicted probability of the high-risk class to
choose a suggested strategy:

  -----------------------------------------------------------------------
  Predicted high-risk probability     Suggested strategy
  ----------------------------------- -----------------------------------
  Greater than 0.75                   Immediate legal notices and
                                      aggressive recovery attempts

  0.50 to 0.75                        Settlement offers and repayment
                                      plans

  Below 0.50                          Automated reminders and monitoring
  -----------------------------------------------------------------------


## Repository structure

``` text
Smart-Loan-Recovery-System/
│
├── models/
│   ├── random_forest_model.pkl
│   ├── kmeans_model.pkl
│   ├── standard_scaler.pkl
│   └── feature_columns.pkl
│
├── loan-recovery.csv
├── loan_recovery_predictions.csv
├── Python code for Loan Recovering using ML-ipynb.ipynb
├── README.md
├── requirements.txt
└── .gitignore

## Output files

-   **`models/*.pkl`** -- saved model and preprocessing objects used for
    reuse.
-   **`loan_recovery_predictions.csv`** -- exported borrower-level
    predictions and recovery recommendations.


## Technologies used

-   Python
-   Jupyter Notebook
-   Pandas and NumPy
-   Scikit-learn
-   Matplotlib and Seaborn
-   Joblib
