"""Train, evaluate, and persist grade-prediction pipelines."""

from pathlib import Path
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data_cleaning import PROJECT_ROOT


MODEL_DIR = PROJECT_ROOT / "models"
CHART_DIR = PROJECT_ROOT / "charts"
REPORT_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42


def _preprocessor(features: pd.DataFrame, scale_numeric: bool = False) -> ColumnTransformer:
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = features.select_dtypes(exclude=np.number).columns.tolist()
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers = [("numeric", Pipeline(numeric_steps), numeric)]
    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))
    return ColumnTransformer(transformers, remainder="drop")


def _save_model_comparison(regression_results: dict, classification_results: dict) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    reg = pd.DataFrame(regression_results).T.sort_values("RMSE")
    sns.barplot(x=reg.index, y=reg["RMSE"], ax=axes[0], color="#4C86A8")
    axes[0].set(title="Regression Model Comparison", xlabel="Model", ylabel="Test RMSE (lower is better)")
    axes[0].tick_params(axis="x", rotation=15)
    cls = pd.DataFrame(classification_results).T.sort_values("F1", ascending=False)
    sns.barplot(x=cls.index, y=cls["F1"], ax=axes[1], color="#62A17B")
    axes[1].set(title="Pass/Fail Classifier Comparison", xlabel="Model", ylabel="Test F1 (higher is better)", ylim=(0, 1))
    axes[1].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "12_model_performance_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(data: pd.DataFrame) -> dict:
    """Evaluate regressors and pass/fail classifiers on the same held-out split."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if "G3" not in data:
        raise ValueError("Training data does not contain the G3 final-grade target.")

    excluded = {"G3", "GradeCategory"}
    features = data.drop(columns=[c for c in excluded if c in data.columns]).copy()
    target = data["G3"].astype(float)
    passed = (target >= 10).astype(int)
    x_train, x_test, y_train, y_test, pass_train, pass_test = train_test_split(
        features,
        target,
        passed,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=passed,
    )
    regressors = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=4, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=0.8, random_state=RANDOM_STATE, n_jobs=1
        ),
    }
    regression_results, fitted_regressors = {}, {}
    for name, estimator in regressors.items():
        pipeline = Pipeline(
            [
                ("preprocessor", _preprocessor(x_train, scale_numeric=(name == "Linear Regression"))),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_test)
        mse = mean_squared_error(y_test, prediction)
        regression_results[name] = {
            "MAE": float(mean_absolute_error(y_test, prediction)),
            "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y_test, prediction)),
        }
        fitted_regressors[name] = pipeline
        dump(pipeline, MODEL_DIR / f"{name.lower().replace(' ', '_')}_regressor.joblib")

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=1
        ),
    }
    classification_results, fitted_classifiers = {}, {}
    for name, estimator in classifiers.items():
        pipeline = Pipeline(
            [
                ("preprocessor", _preprocessor(x_train, scale_numeric=(name == "Logistic Regression"))),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, pass_train)
        prediction = pipeline.predict(x_test)
        classification_results[name] = {
            "Accuracy": float(accuracy_score(pass_test, prediction)),
            "Precision": float(precision_score(pass_test, prediction, zero_division=0)),
            "Recall": float(recall_score(pass_test, prediction, zero_division=0)),
            "F1": float(f1_score(pass_test, prediction, zero_division=0)),
            "ConfusionMatrix": confusion_matrix(pass_test, prediction, labels=[0, 1]).tolist(),
            "ClassificationReport": classification_report(
                pass_test, prediction, labels=[0, 1], target_names=["Fail (<10)", "Pass (>=10)"], output_dict=True, zero_division=0
            ),
        }
        fitted_classifiers[name] = pipeline
        dump(pipeline, MODEL_DIR / f"{name.lower().replace(' ', '_')}_classifier.joblib")

    best_regressor_name = min(regression_results, key=lambda name: regression_results[name]["RMSE"])
    best_classifier_name = max(classification_results, key=lambda name: classification_results[name]["F1"])
    dump(fitted_regressors[best_regressor_name], MODEL_DIR / "best_grade_regressor.joblib")
    dump(fitted_classifiers[best_classifier_name], MODEL_DIR / "best_pass_fail_classifier.joblib")

    # Permutation importance on the untouched test split stays at the original feature level.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        importance = permutation_importance(
            fitted_regressors[best_regressor_name],
            x_test,
            y_test,
            scoring="neg_mean_absolute_error",
            n_repeats=12,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    importance_frame = pd.DataFrame(
        {"feature": x_test.columns, "importance": importance.importances_mean, "std": importance.importances_std}
    ).sort_values("importance", ascending=False)
    importance_frame.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    top = importance_frame.head(15).sort_values("importance")
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#477998", alpha=0.9, capsize=2)
    ax.set(title=f"Top Feature Importance — {best_regressor_name}", xlabel="Permutation importance (decrease in negative MAE)", ylabel="Input feature")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "11_feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    _save_model_comparison(regression_results, classification_results)
    metrics = {
        "target": "G3 (final grade, 0-20)",
        "classification_target": "Pass if G3 >= 10, otherwise fail",
        "test_size": 0.20,
        "random_state": RANDOM_STATE,
        "feature_columns": features.columns.tolist(),
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "regression": regression_results,
        "classification": classification_results,
        "best_regressor": best_regressor_name,
        "best_classifier": best_classifier_name,
        "feature_importance": importance_frame.to_dict(orient="records"),
    }
    (REPORT_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    best_regression_prediction = fitted_regressors[best_regressor_name].predict(x_test)
    best_class_prediction = fitted_classifiers[best_classifier_name].predict(x_test)
    predictions = x_test.copy()
    predictions["actual_G3"] = y_test.to_numpy()
    predictions["predicted_G3"] = best_regression_prediction
    predictions["actual_pass"] = pass_test.to_numpy()
    predictions["predicted_pass"] = best_class_prediction
    predictions.to_csv(REPORT_DIR / "test_set_predictions.csv", index=False)
    return metrics


if __name__ == "__main__":
    dataset = pd.read_csv(PROJECT_ROOT / "data" / "cleaned_student_data.csv")
    print(json.dumps(train_and_evaluate(dataset), indent=2))
