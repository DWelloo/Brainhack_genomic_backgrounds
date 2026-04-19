import pandas as pd
import glob

# 1. Automatyczne znalezienie pliku BioGRID dla człowieka
FILE_PATH = "BIOGRID-ORGANISM-Homo_sapiens-*.tab3.txt"
szukany_plik = glob.glob(FILE_PATH)

if not szukany_plik:
    print(
        "Nie znaleziono pliku BioGRID. Upewnij się, że poprzedni skrypt go wypakował."
    )
else:
    plik_biogrid = szukany_plik[0]
    print(f"Przetwarzam plik: {plik_biogrid}...")

    # 2. Definiujemy, które kolumny chcemy wyciągnąć
    kolumny_do_wyciagniecia = [
        "Official Symbol Interactor A",
        "Official Symbol Interactor B",
    ]

    # Wczytujemy TYLKO te dwie kolumny, ignorując resztę
    df = pd.read_csv(
        plik_biogrid, sep="\t", usecols=kolumny_do_wyciagniecia, low_memory=False
    )

    # 3. Zmieniamy nazwy kolumn na proste i wygodne
    df.rename(
        columns={
            "Official Symbol Interactor A": "Gen_A",
            "Official Symbol Interactor B": "Gen_B",
        },
        inplace=True,
    )

    # 4. Sprzątanie danych
    # Usuwamy wiersze, w których brakuje symbolu (czasem trafia się np. myślnik)
    df = df[df["Gen_A"] != "-"]
    df = df[df["Gen_B"] != "-"]
    df = df.dropna()

    # Usuwamy duplikaty (jeśli A łączy się z B w 5 publikacjach, chcemy to mieć tylko raz)
    df = df.drop_duplicates()

    # Dodajemy kolumnę "Label" ze statusem interakcji = 1 (bo to wszystko to "jedynki")
    df["Label"] = 1

    print(
        f"Sukces! Odchudzono bazę. Mamy teraz {len(df)} unikalnych, fizycznych interakcji (jedynek)."
    )

    # 5. Zapisanie do lekkiego i szybkiego w odczycie pliku CSV
    nazwa_wyjsciowa = "BioGRID_czysty_dataset_pozytywny.csv"
    df.to_csv(nazwa_wyjsciowa, index=False)
    print(f"Zapisano gotowy plik pod modele ML jako: {nazwa_wyjsciowa}")
