from anyio import Path
import pandas as pd
from pathlib import Path

GLOBAL_SCORE_THRESHOLD = 0.4
# ==========================================
# 1. Wczytanie list genów i wyników
# ==========================================
print("Krok 1: Wczytywanie list genów...")
global_score_threshold = GLOBAL_SCORE_THRESHOLD
ROOT = (
    Path(__file__).resolve().parents[1]
)  # project/  (since script is in project/src/)
DATA = ROOT / "data"

# Zbieramy wszystkie dataframe'y z genami do jednej listy, żeby potem wyciągnąć słownik wyników
wszystkie_df_genow = []

# Schizofrenia
df_schiza = pd.read_csv(DATA / "schizo.tsv", sep="\t")
df_schiza = df_schiza[df_schiza["globalScore"] > global_score_threshold]
geny_schiza = set(df_schiza["symbol"].dropna().unique())
wszystkie_df_genow.append(df_schiza[["symbol", "globalScore"]])
print(f"Załadowano {len(geny_schiza)} unikalnych genów schizofrenii.")

# Dwubiegunówka
df_bipolar = pd.read_csv(DATA / "bipolar.tsv", sep="\t")
df_bipolar = df_bipolar[df_bipolar["globalScore"] > global_score_threshold]
geny_bipolar = set(df_bipolar["symbol"].dropna().unique())
wszystkie_df_genow.append(df_bipolar[["symbol", "globalScore"]])
print(f"Załadowano {len(geny_bipolar)} unikalnych genów dwubiegunówki.")

# Depresja
df_depression = pd.read_csv(DATA / "depression.tsv", sep="\t")
df_depression = df_depression[df_depression["globalScore"] > global_score_threshold]
geny_depression = set(df_depression["symbol"].dropna().unique())
wszystkie_df_genow.append(df_depression[["symbol", "globalScore"]])
print(f"Załadowano {len(geny_depression)} unikalnych genów depresji.")

# Lęk (Anxiety)
df_anxiety = pd.read_csv(DATA / "anxiety.tsv", sep="\t")
df_anxiety = df_anxiety[df_anxiety["globalScore"] > global_score_threshold]
geny_anxiety = set(df_anxiety["symbol"].dropna().unique())
wszystkie_df_genow.append(df_anxiety[["symbol", "globalScore"]])
print(f"Załadowano {len(geny_anxiety)} unikalnych genów lęku.")

# TWORZENIE SŁOWNIKA WYNIKÓW (Mapowanie)
# Łączymy wszystkie geny, grupujemy po symbolu i wyciągamy maksymalny globalScore
df_wszystkie_geny = pd.concat(wszystkie_df_genow)
slownik_wynikow = df_wszystkie_geny.groupby("symbol")["globalScore"].max().to_dict()

# ==========================================
# 2. Wczytanie odchudzonej bazy BioGRID
# ==========================================
print("\nKrok 2: Wczytywanie bazy interakcji BioGRID...")
df_biogrid = pd.read_csv(DATA / "BioGRID_czysty_dataset_pozytywny.csv")
print(f"Załadowano {len(df_biogrid)} ogólnych interakcji człowieka.")

# ==========================================
# 3. Szukanie interakcji (z usunięciem X-X)
# ==========================================
print("\nKrok 3 i 4: Szukanie interakcji...")

# Schiza - Schiza
mask_schiza_schiza = (
    df_biogrid["Gen_A"].isin(geny_schiza)
    & df_biogrid["Gen_B"].isin(geny_schiza)
    & (df_biogrid["Gen_A"] != df_biogrid["Gen_B"])
)
df_schiza_schiza = df_biogrid[mask_schiza_schiza].copy()
df_schiza_schiza["Typ_Interakcji"] = "Schiza-Schiza"

# Schiza - Dwubiegunówka
mask_schiza_bipolar = (
    (df_biogrid["Gen_A"].isin(geny_schiza) & df_biogrid["Gen_B"].isin(geny_bipolar))
    | (df_biogrid["Gen_A"].isin(geny_bipolar) & df_biogrid["Gen_B"].isin(geny_schiza))
) & (df_biogrid["Gen_A"] != df_biogrid["Gen_B"])
df_schiza_bipolar = df_biogrid[mask_schiza_bipolar].copy()
df_schiza_bipolar["Typ_Interakcji"] = "Schiza-Dwubiegunowka"

# Schiza - Depresja
mask_schiza_depression = (
    (df_biogrid["Gen_A"].isin(geny_schiza) & df_biogrid["Gen_B"].isin(geny_depression))
    | (
        df_biogrid["Gen_A"].isin(geny_depression)
        & df_biogrid["Gen_B"].isin(geny_schiza)
    )
) & (df_biogrid["Gen_A"] != df_biogrid["Gen_B"])
df_schiza_depression = df_biogrid[mask_schiza_depression].copy()
df_schiza_depression["Typ_Interakcji"] = "Schiza-Depression"

# Schiza - Lęk
mask_schiza_anxiety = (
    (df_biogrid["Gen_A"].isin(geny_schiza) & df_biogrid["Gen_B"].isin(geny_anxiety))
    | (df_biogrid["Gen_A"].isin(geny_anxiety) & df_biogrid["Gen_B"].isin(geny_schiza))
) & (df_biogrid["Gen_A"] != df_biogrid["Gen_B"])
df_schiza_anxiety = df_biogrid[mask_schiza_anxiety].copy()
df_schiza_anxiety["Typ_Interakcji"] = "Schiza-Anxiety"

# ==========================================
# 5. Zapisanie wyników (Z POŁĄCZONYMI SCORES)
# ==========================================
print("\nKrok 5: Zapisywanie datasetów...")

# Złączenie w jeden wielki dataset i usunięcie duplikatów par
df_combined = pd.concat(
    [df_schiza_schiza, df_schiza_bipolar, df_schiza_depression, df_schiza_anxiety]
).drop_duplicates(subset=["Gen_A", "Gen_B"])

# Wyciągamy wartości ze słownika i od razu zaokrąglamy do 3 miejsc po przecinku
score_a = df_combined["Gen_A"].map(slownik_wynikow).round(3).astype(str)
score_b = df_combined["Gen_B"].map(slownik_wynikow).round(3).astype(str)

# Magia dzieje się tutaj: łączymy dwa teksty myślnikiem
df_combined["Scores_A_B"] = score_a + "-" + score_b

# (Opcjonalnie) Jeśli nie potrzebujesz już pojedynczych kolumn, możesz je pominąć,
# w tabeli będzie po prostu Gen_A, Gen_B, Label, Typ_Interakcji, Scores_A_B

# Zapisywanie do pliku z wynikami
nazwa_pliku = DATA / f"PPI_Psychiatria_Combined_with_scores.csv"
df_combined.to_csv(nazwa_pliku, index=False)

print(f"Zapisano połączony master-plik ze scorami: {nazwa_pliku}")

# Szybki podgląd w konsoli na konkretne kolumny, żeby potwierdzić, że wygląda jak trzeba
print(df_combined[["Gen_A", "Gen_B", "Typ_Interakcji", "Scores_A_B"]].head())
