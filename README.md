# Student Performance Prediction & Analytics Using Machine Learning

**Data Science Internship Task 6 — Final Capstone Project**

An end-to-end, reproducible analysis of student achievement using the **UCI Student Performance dataset (Math course)**. The project includes data-quality checks, exploratory visualizations, regression and pass/fail classification, saved scikit-learn pipelines, a generated Word report, and a runnable Jupyter notebook.

> **Dataset provenance:** `data/student_performance.csv` is the original `student-mat.csv` distributed by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance). It is real observational data, not synthetic. The original source includes 395 students and 33 variables. The dataset was collected from two Portuguese secondary schools. Citation: P. Cortez and A. Silva (2008), *Using Data Mining to Predict Secondary School Student Performance*, EUROSIS.

## Project layout

```text
Student_Performance_Capstone/
├── data/
│   ├── student_performance.csv       # Original UCI Math-course data
│   └── cleaned_student_data.csv      # Validated data + derived grade category
├── notebooks/
│   └── Student_Performance_Capstone.ipynb
├── charts/                           # 10 EDA figures + model/importance charts
├── models/                           # Serialized regression/classification pipelines
├── reports/
│   ├── Student_Performance_Capstone_Report.docx
│   ├── data_quality_summary.json
│   ├── eda_summary.json
│   ├── feature_importance.csv
│   ├── model_metrics.json
│   └── test_set_predictions.csv
├── src/
│   ├── data_cleaning.py
│   ├── exploratory_analysis.py
│   ├── model_training.py
│   └── main.py
├── requirements.txt
└── .gitignore
```

## Dataset fields

The source has 33 columns. Important fields used or discussed here:

| Field | Meaning |
|---|---|
| `school`, `sex`, `age`, `address` | School code, recorded gender, age, urban/rural address |
| `Medu`, `Fedu`, `Mjob`, `Fjob` | Mother's/father's education and job |
| `studytime` | Weekly study-time category (1: under 2 hours; 2: 2–5; 3: 5–10; 4: over 10) |
| `failures` | Number of past class failures (source's capped coding) |
| `schoolsup`, `famsup`, `paid` | School, family, and paid educational support |
| `absences` | Number of school absences |
| `G1`, `G2`, `G3` | First-period, second-period, and final grade (0–20) |

Other columns record family composition, travel time, activities, aspirations, internet access, relationships, and health. See the accompanying source paper and UCI dataset page for complete definitions.

## Setup and run

Use Python 3.10 or later. In the VS Code terminal, from this project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\main.py
```

To run the analysis interactively, open `notebooks/Student_Performance_Capstone.ipynb` in VS Code and run all cells. The notebook calls the same pipeline as the command above.

The source CSV is included, so no additional network access is needed to reproduce the project. Running the pipeline refreshes the cleaned CSV, generated charts, JSON/CSV result files, trained models, and DOCX report.

## Methodology

### Cleaning and preprocessing

The semicolon-delimited source is loaded with pandas. The pipeline reports the original and cleaned shapes, missing values, duplicates, and numeric/categorical fields. Exact duplicate records are removed; missing numeric/categorical values are median/mode imputed if any occur; rows missing final grade are excluded. Grades are validated against the documented 0–20 scale.

Potential numeric outliers are counted using the 1.5×IQR rule but **not removed**: high absence counts and low grades may be meaningful cases rather than errors. A `GradeCategory` is added for visualization: Fail (0–9), Pass (10–13), Good (14–16), and Excellent (17–20). This derived column is not used as a model input.

Each model uses a scikit-learn pipeline. Categorical variables are one-hot encoded; numeric variables are imputed, with scaling for linear estimators. Transformations are fitted only on the training data.

### Tasks and evaluation

* **Regression:** predict `G3` with Linear Regression, Decision Tree Regressor, and Random Forest Regressor. Report MAE, MSE, RMSE, and R².
* **Classification:** predict pass (`G3 >= 10`) or fail (`G3 < 10`) using Logistic Regression, Decision Tree, and Random Forest classifiers. Report accuracy, precision, recall, F1, and confusion matrices.
* Use one reproducible 80/20 train/test split, stratified by pass/fail, with random seed 42. The best regression model is selected by lowest test RMSE; the classifier is selected by highest test F1.
* Feature importance is permutation importance on the held-out test data and is reported as a model-dependent association, not causation.

`G1` and `G2` are included as predictors. Consequently, this is a final-grade prediction **after earlier period grades are available**, not a start-of-year prediction. To model an earlier intervention window, train an alternative pipeline that excludes `G1` and `G2`.

## Generated charts

The EDA creates ten PNGs: final-grade histogram, grade-category counts, study time versus G3, absences versus G3, G1/G2 compared with G3, numeric correlation heatmap, grade-period boxplot, performance by gender, performance by school, and mean grade by study-time category. The modeling stage adds a permutation feature-importance chart and a regression/classification model comparison chart.

## Reading the results responsibly

The strongest direct pattern is expected to involve the earlier period grades; review the actual generated correlations and metrics rather than assuming any result. The sample is historical and limited to two schools. Correlation and permutation importance do not identify causes. The models are educational screening prototypes, not decision systems: do not use them to label, punish, rank, or deny opportunities to students. Before practical use, evaluate on newer independent cohorts, check calibration and subgroup error rates, involve educators and students, and preserve human review.

Model scores are from a single holdout split and may vary on other student cohorts. The report records the computed scores and should be read alongside these limitations.
