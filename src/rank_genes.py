import pandas as pd
import numpy as np

from cross_check_candidates import DATA

# ==========================================
# 0. Wczytanie wyników (Score) dla genów
# ==========================================
# Ładujemy plik źródłowy i tworzymy słownik Gen -> Score
df_scores = pd.read_csv(DATA / "schizo.tsv", sep="\t")
slownik_wynikow = df_scores.set_index("symbol")["globalScore"].to_dict()

# ==========================================
# 1. Wczytanie danych interakcji
# ==========================================
# Pamiętaj, żeby nazwa pliku zgadzała się z tą z poprzedniego skryptu!
# (np. "PPI_Psychiatria_Combined_with_scores_0.4.csv")
df = pd.read_csv(DATA / f"PPI_Psychiatria_Combined_with_scores.csv")

print(f"Liczba interakcji przed czyszczeniem: {len(df)}")

# ==========================================
# 2 i 3. Czyszczenie danych (X-X oraz lustrzane odbicia)
# ==========================================
df = df[df["Gen_A"] != df["Gen_B"]].copy()

df[["Gen_1", "Gen_2"]] = np.sort(df[["Gen_A", "Gen_B"]].values, axis=1)
df_czyste = df.drop_duplicates(subset=["Gen_1", "Gen_2", "Typ_Interakcji"]).copy()
df_czyste = df_czyste.drop(columns=["Gen_A", "Gen_B"]).rename(
    columns={"Gen_1": "Gen_A", "Gen_2": "Gen_B"}
)

print(f"Liczba unikalnych, rzeczywistych interakcji po czyszczeniu: {len(df_czyste)}")

# ==========================================
# 4. Wyodrębnienie grupy "Schiza-Schiza"
# ==========================================
df_schiza = df_czyste[df_czyste["Typ_Interakcji"] == "Schiza-Schiza"]

# ==========================================
# 5. Budowanie rankingu i zliczanie
# ==========================================
wszystkie_geny = pd.concat([df_schiza["Gen_A"], df_schiza["Gen_B"]])

ranking = wszystkie_geny.value_counts().reset_index()
ranking.columns = ["Gen", "Liczba_Unikalnych_Partnerow"]

# MAGIA: Doklejamy score do rankingu używając słownika z kroku 0
# (zaokrąglam do 3 miejsc po przecinku dla czytelności)
ranking["Association_Score"] = ranking["Gen"].map(slownik_wynikow).round(3)

print("\nTOP 10 najbardziej interaktujących genów (Hubs) dla Schiza-Schiza:")
print(ranking.head(10))

# ==========================================
# 6. Zapis rankingu do pliku
# ==========================================
ranking.to_csv(DATA / f"Ranking_Genow_Schiza_ze_Scorem.csv", index=False)
