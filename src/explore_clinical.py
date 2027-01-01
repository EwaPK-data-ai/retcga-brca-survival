from pathlib import Path
import pandas as pd

# Ścieżka do danych
project_dir = Path(__file__).resolve().parent.parent

file_path = project_dir / "data" / "raw" / "brca_tcga_gdc_clinical_data.tsv"

print("Folder projektu:", project_dir)
print("Szukany plik:", file_path)
print("Czy plik istnieje:", file_path.exists())
print("Ścieżka:", file_path.resolve())
print("Czy plik istnieje:", file_path.exists())
# Wczytanie danych
df = pd.read_csv(file_path, sep="\t")

# Podstawowe informacje
print("Wymiary danych:", df.shape)

print("\nPierwsze 5 rekordów:")
print(df.head())

print("\nBraki danych:")
print(df[["OS_MONTHS", "OS_STATUS"]].isna().sum())

print("\nRozkład OS_STATUS:")
print(df["OS_STATUS"].value_counts(dropna=False))

print("\n--- OS_MONTHS: STATYSTYKI ---")
print(df["OS_MONTHS"].describe())

print("\n--- OS_MONTHS: HISTOGRAM WARTOŚCI ---")
print(df["OS_MONTHS"].value_counts().sort_index())

print("\n--- OS_STATUS: KODOWANIE ---")

df["event"] = df["OS_STATUS"].map({
    "0:LIVING": 0,
    "1:DECEASED": 1
})

print(df[["OS_STATUS", "event"]].head(10))

print("\n--- KONTROLA EVENT ---")
print(df["event"].value_counts(dropna=False))

print("\n--- OS_MONTHS = 0 ---")

zero_time = df[df["OS_MONTHS"] == 0]

print("Liczba obserwacji:", len(zero_time))

print("\nStatus pacjentek:")
print(zero_time["OS_STATUS"].value_counts())

print("\nSzczegóły:")
print(
    zero_time[
        ["patientId", "OS_MONTHS", "OS_STATUS",
         "VITAL_STATUS", "YEAR_OF_DIAGNOSIS"]
    ].to_string(index=False)
)

print("\n--- CZAS OBSERWACJI WG STATUSU ---")

print(
    df.groupby("OS_STATUS")["OS_MONTHS"]
    .describe()
)
