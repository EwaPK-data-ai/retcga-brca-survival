from pathlib import Path
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
import pandas as pd

# Load clinical data
project_dir = Path(__file__).resolve().parent.parent

file_path = (
    project_dir
    / "data"
    / "raw"
    / "brca_tcga_gdc_clinical_data.tsv"
)

df = pd.read_csv(file_path, sep="\t")

# Encode survival event
df["event"] = df["OS_STATUS"].map({
    "0:LIVING": 0,
    "1:DECEASED": 1
})
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Overall Survival - Kaplan-Meier
def plot_overall_survival(df):

    kmf = KaplanMeierFitter()

    kmf.fit(
        durations=df["OS_MONTHS"],
        event_observed=df["event"],
        label="TCGA-BRCA"
    )

    plt.figure(figsize=(10, 6))

    kmf.plot_survival_function(
        ci_show=True,
        show_censors=True
    )

    plt.title("Overall Survival - TCGA-BRCA")
    plt.xlabel("Time (months)")
    plt.ylabel("Survival probability")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)

    plt.tight_layout()

    output_file = FIGURES_DIR / "kaplan_meier_overall_survival.png"
    plt.savefig(output_file, dpi=300)
    plt.show()

    print("Median overall survival:", kmf.median_survival_time_)


from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
import matplotlib.pyplot as plt


def plot_survival_by_stage(df):

    # Keep only known stages I, II and III
    stage_df = df[df["stage_group"].isin(["I", "II", "III"])].copy()

    kmf = KaplanMeierFitter()

    plt.figure(figsize=(10, 6))

    for stage in ["I", "II", "III"]:

        group = stage_df[stage_df["stage_group"] == stage]

        kmf.fit(
            durations=group["OS_MONTHS"],
            event_observed=group["event"],
            label=f"Stage {stage} (n={len(group)})"
        )

        kmf.plot_survival_function(
            ci_show=True,
            show_censors=True
        )

    plt.title("Overall Survival by Cancer Stage")
    plt.xlabel("Time (months)")
    plt.ylabel("Survival probability")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()

    output_file = FIGURES_DIR / "kaplan_meier_by_stage.png"
    plt.savefig(output_file, dpi=300)
    plt.show()

    # Global log-rank test
    results = multivariate_logrank_test(
        stage_df["OS_MONTHS"],
        stage_df["stage_group"],
        stage_df["event"]
    )

    print("\nLog-rank test by stage:")
    print("Test statistic:", results.test_statistic)
    print("P-value:", results.p_value)

# --- PATIENT-LEVEL SURVIVAL DATASET ---

survival_df = (
    df.sort_values("patientId")
    .drop_duplicates(subset="patientId", keep="first")
    [["patientId", "OS_MONTHS", "event", "PATH_STAGE", "AGE"]]
    .copy()
)

print("\n--- PATIENT-LEVEL SURVIVAL DATASET ---")
print("Number of patients:", survival_df["patientId"].nunique())
print("Number of rows:", len(survival_df))
print("\nEvent distribution:")
print(survival_df["event"].value_counts())
print("\nSurvival time summary:")
print(survival_df["OS_MONTHS"].describe())

# --- KAPLAN-MEIER SURVIVAL ANALYSIS ---

kmf = KaplanMeierFitter()

kmf.fit(
    durations=survival_df["OS_MONTHS"],
    event_observed=survival_df["event"],
    label="Overall survival"
)

# Display median survival time
print("\n--- KAPLAN-MEIER RESULTS ---")
print("Median overall survival:", kmf.median_survival_time_)

# Display survival probabilities
print("\nSurvival probabilities:")
print(kmf.survival_function_.head(10))

# --- PLOT KAPLAN-MEIER CURVE ---

fig, ax = plt.subplots(figsize=(10, 7))

kmf.plot_survival_function(
    ax=ax,
    ci_show=True,
    show_censors=True
)

add_at_risk_counts(kmf, ax=ax)

ax.set_title("Overall Survival - TCGA-BRCA")
ax.set_xlabel("Time (months)")
ax.set_ylabel("Survival probability")

ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)

plt.tight_layout()

# Save figure
project_dir = Path(__file__).resolve().parent.parent
output_dir = project_dir / "outputs" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

figure_path = output_dir / "kaplan_meier_overall.png"

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nKaplan-Meier plot saved to:", figure_path)

plt.show()

if __name__ == "__main__":
    print("Survival analysis module ready.")