"""Generate exploratory charts and descriptive insights."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_cleaning import PROJECT_ROOT


CHART_DIR = PROJECT_ROOT / "charts"
REPORT_DIR = PROJECT_ROOT / "reports"
GRADE_ORDER = ["Fail (0-9)", "Pass (10-13)", "Good (14-16)", "Excellent (17-20)"]

sns.set_theme(style="whitegrid", context="notebook", palette="deep")


def _save(fig: plt.Figure, filename: str) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_eda(data: pd.DataFrame) -> dict:
    """Write ten EDA figures and a compact, data-derived summary."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=data, x="G3", bins=21, kde=True, ax=ax, color="#3572A5")
    ax.set(title="Distribution of Final Grades (G3)", xlabel="Final grade (0-20)", ylabel="Number of students")
    _save(fig, "01_final_grade_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.countplot(data=data, x="GradeCategory", order=GRADE_ORDER, ax=ax, color="#4C9F70")
    ax.set(title="Students by Final-Grade Category", xlabel="Grade category", ylabel="Number of students")
    ax.tick_params(axis="x", rotation=15)
    _save(fig, "02_grade_category_counts.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=data, x="studytime", y="G3", ax=ax, color="#8DB6D9")
    sns.stripplot(data=data, x="studytime", y="G3", ax=ax, color="#263238", alpha=0.28, size=3)
    ax.set(title="Weekly Study Time and Final Grade", xlabel="Weekly study time (ordinal category)", ylabel="Final grade (0-20)")
    _save(fig, "03_study_time_vs_final_grade.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=data, x="absences", y="G3", hue="GradeCategory", hue_order=GRADE_ORDER, alpha=0.75, ax=ax)
    ax.set(title="Absences and Final Grade", xlabel="Number of school absences", ylabel="Final grade (0-20)")
    ax.legend(title="Grade category", fontsize=8)
    _save(fig, "04_absences_vs_final_grade.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(data["G1"], data["G3"], alpha=0.55, label="G1 vs G3", color="#3B82A0")
    ax.scatter(data["G2"], data["G3"], alpha=0.55, label="G2 vs G3", color="#E07A5F")
    ax.plot([0, 20], [0, 20], "--", color="black", linewidth=1, label="Equal grades")
    ax.set(title="Period Grades Compared with Final Grade", xlabel="Earlier period grade (0-20)", ylabel="Final grade G3 (0-20)")
    ax.legend()
    _save(fig, "05_previous_grades_vs_final_grade.png")

    numeric = data.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(numeric.corr(), cmap="vlag", center=0, annot=True, fmt=".2f", square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set(title="Correlation Between Numeric Features")
    _save(fig, "06_numeric_correlation_heatmap.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=data[["G1", "G2", "G3"]], ax=ax, palette=["#7AA6C2", "#E6A15C", "#58A27C"])
    ax.set(title="Grade Distributions Across Periods", xlabel="Grade period", ylabel="Grade (0-20)")
    _save(fig, "07_grade_period_boxplot.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=data, x="sex", y="G3", hue="sex", hue_order=["F", "M"],
        ax=ax, palette={"F": "#C77DA7", "M": "#5B9BD5"}, legend=False,
    )
    ax.set(title="Final Grade by Gender", xlabel="Recorded gender", ylabel="Final grade (0-20)")
    _save(fig, "08_performance_by_gender.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=data, x="school", y="G3", hue="school", hue_order=["GP", "MS"],
        ax=ax, palette={"GP": "#E5A54B", "MS": "#6798C0"}, legend=False,
    )
    ax.set(title="Final Grade by School", xlabel="School code", ylabel="Final grade (0-20)")
    _save(fig, "09_performance_by_school.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=data, x="studytime", y="G3", errorbar=("ci", 95), ax=ax, color="#5F8F83")
    ax.set(title="Mean Final Grade by Weekly Study-Time Category", xlabel="Weekly study time (ordinal category)", ylabel="Mean final grade (95% CI)")
    _save(fig, "10_mean_grade_by_study_time.png")

    grade_corr = data[["G1", "G2", "G3"]].corr()["G3"].drop("G3").sort_values(ascending=False)
    summary = {
        "rows": int(len(data)),
        "mean_final_grade": float(data["G3"].mean()),
        "median_final_grade": float(data["G3"].median()),
        "pass_rate_percent": float((data["G3"] >= 10).mean() * 100),
        "grade_category_counts": {str(k): int(v) for k, v in data["GradeCategory"].value_counts().reindex(GRADE_ORDER, fill_value=0).items()},
        "final_grade_by_gender_mean": {str(k): float(v) for k, v in data.groupby("sex", observed=True)["G3"].mean().items()},
        "final_grade_by_school_mean": {str(k): float(v) for k, v in data.groupby("school", observed=True)["G3"].mean().items()},
        "previous_grade_correlations_with_g3": {str(k): float(v) for k, v in grade_corr.items()},
        "study_time_mean_grade": {str(k): float(v) for k, v in data.groupby("studytime", observed=True)["G3"].mean().items()},
        "absence_grade_spearman": float(data[["absences", "G3"]].corr(method="spearman").iloc[0, 1]),
    }
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    data = pd.read_csv(PROJECT_ROOT / "data" / "cleaned_student_data.csv")
    summary = generate_eda(data)
    print(json.dumps(summary, indent=2))
