from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import ttest_ind


# ============================================================
# PROJECT: HYPOTHESIS TESTING
# ============================================================

print("=" * 70)
print("        STUDENT PERFORMANCE HYPOTHESIS TESTING")
print("=" * 70)


# ============================================================
# 1. FIND DATASET
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "C:\\Users\\aishw\\Downloads\\Hypothesis_Testing TN Task4\\student_data.csv"


# ============================================================
# 2. LOAD DATA
# ============================================================

try:
    df = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    print("\nERROR: student_data.csv was not found.")
    print("Please place student_data.csv in the same folder as this Python file.")
    raise SystemExit


# ============================================================
# 3. BASIC DATA CHECK
# ============================================================

print("\n1. DATASET INFORMATION")
print("-" * 70)

print(f"Dataset location: {DATA_FILE}")
print(f"Number of students: {len(df)}")
print(f"Number of columns: {len(df.columns)}")

print("\nFirst 5 records:")
print(df.head())


# ============================================================
# 4. DATA CLEANING
# ============================================================

print("\n2. DATA CLEANING")
print("-" * 70)

# Remove duplicate rows
duplicate_count = df.duplicated().sum()

print(f"Duplicate rows found: {duplicate_count}")

if duplicate_count > 0:
    df = df.drop_duplicates()

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())


# Remove rows with missing required values
df = df.dropna(
    subset=[
        "Student_ID",
        "Test_Preparation",
        "Exam_Score"
    ]
)


# Make sure Exam_Score is numeric
df["Exam_Score"] = pd.to_numeric(
    df["Exam_Score"],
    errors="coerce"
)

df = df.dropna(subset=["Exam_Score"])


print("\nClean dataset size:", len(df))


# ============================================================
# 5. CREATE TWO GROUPS
# ============================================================

completed = df[
    df["Test_Preparation"] == "Completed"
]["Exam_Score"]


not_completed = df[
    df["Test_Preparation"] == "Not Completed"
]["Exam_Score"]


# Check group sizes
print("\n3. GROUP INFORMATION")
print("-" * 70)

print(
    f"Completed group: {len(completed)} students"
)

print(
    f"Not Completed group: {len(not_completed)} students"
)


# ============================================================
# 6. DESCRIPTIVE STATISTICS
# ============================================================

completed_mean = completed.mean()
not_completed_mean = not_completed.mean()

completed_std = completed.std()
not_completed_std = not_completed.std()

completed_median = completed.median()
not_completed_median = not_completed.median()


print("\n4. DESCRIPTIVE STATISTICS")
print("-" * 70)

print(
    f"Completed - Mean Score: {completed_mean:.2f}"
)

print(
    f"Completed - Median Score: {completed_median:.2f}"
)

print(
    f"Completed - Standard Deviation: {completed_std:.2f}"
)

print()

print(
    f"Not Completed - Mean Score: {not_completed_mean:.2f}"
)

print(
    f"Not Completed - Median Score: {not_completed_median:.2f}"
)

print(
    f"Not Completed - Standard Deviation: {not_completed_std:.2f}"
)


# ============================================================
# 7. HYPOTHESES
# ============================================================

print("\n5. HYPOTHESIS")
print("-" * 70)

print("Null Hypothesis (H0):")
print(
    "There is no significant difference in the mean exam scores "
    "between students who completed the test preparation course "
    "and students who did not."
)

print("\nAlternative Hypothesis (H1):")
print(
    "There is a significant difference in the mean exam scores "
    "between the two groups."
)


# ============================================================
# 8. SIGNIFICANCE LEVEL
# ============================================================

alpha = 0.05

print("\n6. SIGNIFICANCE LEVEL")
print("-" * 70)

print(f"Significance level (alpha): {alpha}")


# ============================================================
# 9. INDEPENDENT TWO-SAMPLE T-TEST
# ============================================================

print("\n7. INDEPENDENT TWO-SAMPLE T-TEST")
print("-" * 70)

t_statistic, p_value = ttest_ind(
    completed,
    not_completed,
    equal_var=False
)


print(f"T-statistic: {t_statistic:.4f}")
print(f"P-value: {p_value:.10f}")


# ============================================================
# 10. DECISION
# ============================================================

print("\n8. STATISTICAL DECISION")
print("-" * 70)

if p_value < alpha:

    decision = "Reject the Null Hypothesis"

    print(
        "Decision: REJECT the Null Hypothesis (H0)"
    )

    print(
        f"Because p-value ({p_value:.10f}) < alpha ({alpha})"
    )

else:

    decision = "Fail to Reject the Null Hypothesis"

    print(
        "Decision: FAIL TO REJECT the Null Hypothesis (H0)"
    )

    print(
        f"Because p-value ({p_value:.10f}) >= alpha ({alpha})"
    )


# ============================================================
# 11. CONCLUSION
# ============================================================

print("\n9. CONCLUSION")
print("-" * 70)

mean_difference = completed_mean - not_completed_mean

print(
    f"Difference in mean scores: {mean_difference:.2f} points"
)

if p_value < alpha:

    print(
        "Conclusion: There is statistically significant evidence "
        "that the average exam scores differ between the two groups."
    )

    print(
        "The students who completed the test preparation course "
        "achieved a higher average score in this dataset."
    )

else:

    print(
        "Conclusion: There is not enough statistical evidence "
        "to conclude that the average exam scores differ."
    )


# ============================================================
# 12. VISUALIZATION
# ============================================================

print("\n10. CREATING VISUALIZATION")
print("-" * 70)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(10, 7))


# Create box plot
ax = sns.boxplot(
    data=df,
    x="Test_Preparation",
    y="Exam_Score"
)


# Add individual observations
sns.stripplot(
    data=df,
    x="Test_Preparation",
    y="Exam_Score",
    color="black",
    alpha=0.6,
    jitter=True
)


# ============================================================
# 13. ADD MEAN ANNOTATIONS
# ============================================================

groups = [
    ("Completed", completed_mean),
    ("Not Completed", not_completed_mean)
]


for index, (group_name, mean_value) in enumerate(groups):

    plt.scatter(
        index,
        mean_value,
        marker="D",
        s=100,
        zorder=5
    )

    plt.annotate(
        f"Mean = {mean_value:.2f}",
        xy=(index, mean_value),
        xytext=(0, 15),
        textcoords="offset points",
        ha="center",
        fontsize=10,
        fontweight="bold"
    )


# ============================================================
# 14. P-VALUE ANNOTATION
# ============================================================

if p_value < 0.001:

    p_text = "p < 0.001"

else:

    p_text = f"p = {p_value:.4f}"


plt.text(
    0.5,
    0.95,
    f"T-test: {p_text}\n{decision}",
    transform=ax.transAxes,
    ha="center",
    va="top",
    fontsize=11,
    fontweight="bold",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black"
    )
)


# ============================================================
# 15. CHART TITLE AND LABELS
# ============================================================

plt.title(
    "Exam Scores by Test Preparation Status",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel(
    "Test Preparation Status",
    fontsize=12
)

plt.ylabel(
    "Exam Score",
    fontsize=12
)


plt.tight_layout()


# ============================================================
# 16. SAVE CHART
# ============================================================

OUTPUT_FILE = BASE_DIR / "hypothesis_test_result.png"

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)


print(
    f"Visualization saved to:\n{OUTPUT_FILE}"
)


# ============================================================
# 17. SHOW CHART
# ============================================================

plt.show()


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("                    FINAL SUMMARY")
print("=" * 70)

print(f"Completed group mean     : {completed_mean:.2f}")
print(f"Not Completed group mean : {not_completed_mean:.2f}")
print(f"T-statistic              : {t_statistic:.4f}")
print(f"P-value                  : {p_value:.10f}")
print(f"Significance level       : {alpha}")
print(f"Decision                 : {decision}")

print("=" * 70)
print("Hypothesis testing completed successfully!")
print("=" * 70)