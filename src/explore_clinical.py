
from pathlib import Path
import pandas as pd

# Path to the data
project_dir = Path(__file__).resolve().parent.parent

file_path = project_dir / "data" / "raw" / "brca_tcga_gdc_clinical_data.tsv"

print("Project directory:", project_dir)
print("Data file path:", file_path)
print("Does the file exist:", file_path.exists())
print("Resolved path:", file_path.resolve())

# Load the data
df = pd.read_csv(file_path, sep="\t")

# Basic information
print("Dataset dimensions:", df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nMissing values:")
print(df[["OS_MONTHS", "OS_STATUS"]].isna().sum())

print("\nDistribution of OS_STATUS:")
print(df["OS_STATUS"].value_counts(dropna=False))

print("\n--- OS_MONTHS: SUMMARY STATISTICS ---")
print(df["OS_MONTHS"].describe())

print("\n--- OS_MONTHS: FREQUENCY DISTRIBUTION ---")
print(df["OS_MONTHS"].value_counts().sort_index())

print("\n--- OS_STATUS: EVENT ENCODING ---")

df["event"] = df["OS_STATUS"].map({
    "0:LIVING": 0,
    "1:DECEASED": 1
})

print(df[["OS_STATUS", "event"]].head(10))

print("\n--- EVENT VALIDATION ---")
print(df["event"].value_counts(dropna=False))

print("\n--- OS_MONTHS = 0 ---")

zero_time = df[df["OS_MONTHS"] == 0]

print("Number of observations:", len(zero_time))

print("\nPatient status:")
print(zero_time["OS_STATUS"].value_counts())

print("\nDetails:")
print(
    zero_time[
        ["patientId", "OS_MONTHS", "OS_STATUS",
         "VITAL_STATUS", "YEAR_OF_DIAGNOSIS"]
    ].to_string(index=False)
)

print("\n--- FOLLOW-UP TIME BY VITAL STATUS ---")

print(
    df.groupby("OS_STATUS")["OS_MONTHS"]
    .describe()
)
