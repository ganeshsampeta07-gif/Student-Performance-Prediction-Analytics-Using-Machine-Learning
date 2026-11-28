"""Run the complete student-performance capstone pipeline."""

import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

from data_cleaning import PROJECT_ROOT, load_and_clean_data
from exploratory_analysis import generate_eda
from model_training import train_and_evaluate


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def build_report(audit: dict, eda: dict, metrics: dict) -> Path:
    """Create the final Word report using only results computed by this run."""
    report_path = PROJECT_ROOT / "reports" / "Student_Performance_Capstone_Report.docx"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(10)

    doc.add_heading("Student Performance Prediction & Analytics", 0)
    doc.add_paragraph("Data Science Internship Task 6 — Final Capstone Project")
    doc.add_paragraph(
        "This report analyzes the UCI Student Performance dataset (Math course), "
        "examines student and school factors, and evaluates grade prediction models."
    )

    doc.add_heading("Executive summary", level=1)
    best_reg = metrics["regression"][metrics["best_regressor"]]
    best_cls = metrics["classification"][metrics["best_classifier"]]
    doc.add_paragraph(
        f"The analysis used {eda['rows']} students. The mean final grade was "
        f"{eda['mean_final_grade']:.2f}/20 and {eda['pass_rate_percent']:.1f}% "
        "scored at least 10/20. The best held-out regression model was "
        f"{metrics['best_regressor']} (MAE {_fmt(best_reg['MAE'])}, "
        f"RMSE {_fmt(best_reg['RMSE'])}, R² {_fmt(best_reg['R2'])}). "
        f"The best pass/fail classifier by F1 was {metrics['best_classifier']} "
        f"(accuracy {_fmt(best_cls['Accuracy'])}, F1 {_fmt(best_cls['F1'])})."
    )
    doc.add_paragraph(
        "These are results from one seeded 80/20 holdout split, not a guarantee of "
        "future performance. Grades are observational; associations and model "
        "importance do not establish that a factor causes achievement."
    )

    doc.add_heading("Dataset and important fields", level=1)
    doc.add_paragraph(
        "Source: UCI Machine Learning Repository, Student Performance dataset "
        "(Cortez & Silva, 2008), Math course file student-mat.csv. "
        "The original data are collected from two Portuguese secondary schools."
    )
    doc.add_paragraph(
        "G1 and G2 are first- and second-period grades; G3 is the final grade "
        "(0–20). studytime is a four-level ordinal weekly study-time category; "
        "absences is the number of school absences; failures counts prior class "
        "failures; Medu/Fedu describe parental education. The file also records "
        "school, gender (sex), age, family, support, lifestyle, and access factors."
    )
    doc.add_paragraph(
        f"The raw table had {audit['original_shape'][0]} rows and "
        f"{audit['original_shape'][1]} columns. After cleaning and adding a "
        f"derived grade category it contains {audit['cleaned_shape'][0]} rows "
        f"and {audit['cleaned_shape'][1]} columns."
    )

    doc.add_heading("Cleaning and preprocessing", level=1)
    doc.add_paragraph(
        f"Exact duplicate rows removed: {audit['duplicates_removed']}. Missing "
        "numeric values, if any, were median-imputed and categorical values "
        "mode-imputed. Rows without G3 were excluded. Grade values were validated "
        "against the documented 0–20 range. Numeric outliers were counted using "
        "the 1.5×IQR rule, but valid records were retained because unusually high "
        "absences and low grades may be educationally meaningful."
    )
    doc.add_paragraph(
        "Categorical features are one-hot encoded inside each scikit-learn "
        "Pipeline. Numeric inputs are median-imputed; they are standardized for "
        "linear models. Preprocessing is fit on the training split only."
    )

    doc.add_heading("Exploratory findings", level=1)
    doc.add_paragraph(f"Grade-category counts: {eda['grade_category_counts']}.")
    doc.add_paragraph(
        "Earlier-period grades show the strongest direct associations with the "
        "final grade: " + ", ".join(
            f"{name}: r={value:.2f}"
            for name, value in eda["previous_grade_correlations_with_g3"].items()
        ) + ". Correlation is descriptive and should not be interpreted as causality."
    )
    doc.add_paragraph(
        f"Spearman correlation between absences and G3: "
        f"{eda['absence_grade_spearman']:.2f}. Mean G3 by study-time category: "
        f"{eda['study_time_mean_grade']}."
    )
    doc.add_paragraph(f"Mean grade by recorded gender: {eda['final_grade_by_gender_mean']}.")
    doc.add_paragraph(f"Mean grade by school code: {eda['final_grade_by_school_mean']}.")
    doc.add_paragraph(
        "Group differences are unadjusted summaries. The dataset uses a binary "
        "sex field and small, non-random groups; these charts are for exploration, "
        "not for making high-stakes decisions about individual students."
    )
    doc.add_picture(str(PROJECT_ROOT / "charts" / "06_numeric_correlation_heatmap.png"), width=Inches(6.5))

    doc.add_heading("Regression: predict final grade", level=1)
    doc.add_paragraph(
        "The target is G3, a continuous score between 0 and 20. Models: Linear "
        "Regression, Decision Tree Regressor, and Random Forest Regressor. "
        "Features include G1/G2 and all remaining student attributes except G3 "
        "and the grade category. Thus, this setup predicts the final grade after "
        "earlier period grades are available; it is not a start-of-year forecast."
    )
    table = doc.add_table(rows=1, cols=5)
    table.style = "Light Shading Accent 1"
    for cell, label in zip(table.rows[0].cells, ["Model", "MAE", "MSE", "RMSE", "R²"]):
        cell.text = label
    for model, result in sorted(metrics["regression"].items(), key=lambda item: item[1]["RMSE"]):
        cells = table.add_row().cells
        for cell, text in zip(cells, [model, _fmt(result["MAE"]), _fmt(result["MSE"]), _fmt(result["RMSE"]), _fmt(result["R2"])]):
            cell.text = text

    doc.add_heading("Classification: pass/fail", level=1)
    doc.add_paragraph(
        "For a complementary classification task, pass is defined as G3 ≥ 10/20 "
        "and fail as G3 < 10/20. Logistic Regression, Decision Tree, and Random "
        "Forest classifiers were evaluated using accuracy, precision, recall, and F1."
    )
    table = doc.add_table(rows=1, cols=5)
    table.style = "Light Shading Accent 1"
    for cell, label in zip(table.rows[0].cells, ["Model", "Accuracy", "Precision", "Recall", "F1"]):
        cell.text = label
    for model, result in sorted(metrics["classification"].items(), key=lambda item: item[1]["F1"], reverse=True):
        cells = table.add_row().cells
        for cell, text in zip(cells, [model, _fmt(result["Accuracy"]), _fmt(result["Precision"]), _fmt(result["Recall"]), _fmt(result["F1"])]):
            cell.text = text
    doc.add_picture(str(PROJECT_ROOT / "charts" / "12_model_performance_comparison.png"), width=Inches(6.5))

    doc.add_heading("Feature importance and interpretation", level=1)
    doc.add_paragraph(
        f"Permutation importance was computed on the held-out test data for the "
        f"best regressor ({metrics['best_regressor']}) using the change in MAE. "
        "The largest-ranked input fields were: " +
        ", ".join(item["feature"] for item in metrics["feature_importance"][:5]) +
        ". Importance is model- and sample-dependent, not a causal effect."
    )
    doc.add_picture(str(PROJECT_ROOT / "charts" / "11_feature_importance.png"), width=Inches(6.5))

    doc.add_heading("Practical recommendations", level=1)
    doc.add_paragraph(
        "1. Use early-period grades as a timely signal for offering supportive "
        "check-ins, tutoring, and individualized learning plans.\n"
        "2. Review attendance patterns with students and families and identify "
        "barriers before absences accumulate; do not assume absences alone cause "
        "lower grades.\n"
        "3. Monitor outcomes across school and demographic groups for fairness, "
        "and keep human educators responsible for decisions.\n"
        "4. Treat model outputs as screening aids only. Validate on new cohorts "
        "before deployment and recalibrate when curriculum or student populations change."
    )

    doc.add_heading("Limitations and reproducibility", level=1)
    doc.add_paragraph(
        "The dataset is historical, limited to two schools and one course cohort, "
        "and cannot establish causal relationships. G1/G2 are predictive but "
        "would constitute leakage for a prediction made before those assessments. "
        "A single holdout estimate has uncertainty; external validation and repeated "
        "cross-validation are recommended before operational use. The project "
        "uses random_state=42 and stores metrics, test predictions, pipelines, "
        "and charts alongside this report."
    )
    doc.add_paragraph(
        "Reference: P. Cortez and A. Silva (2008), Using Data Mining to Predict "
        "Secondary School Student Performance, EUROSIS. Dataset: "
        "https://archive.ics.uci.edu/dataset/320/student+performance"
    )
    doc.save(report_path)
    return report_path


def run_pipeline() -> dict:
    cleaned, audit = load_and_clean_data()
    eda = generate_eda(cleaned)
    metrics = train_and_evaluate(cleaned)
    report_path = build_report(audit, eda, metrics)
    result = {
        "rows": len(cleaned),
        "charts": len(list((PROJECT_ROOT / "charts").glob("*.png"))),
        "best_regressor": metrics["best_regressor"],
        "best_classifier": metrics["best_classifier"],
        "report": str(report_path),
    }
    (PROJECT_ROOT / "reports" / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(run_pipeline(), indent=2))
    except Exception as exc:
        print(f"Capstone pipeline failed: {exc}", file=sys.stderr)
        raise
