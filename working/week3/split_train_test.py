"""
Separa common_features.csv en train.csv i test.csv, PER SUBJECTE (mai per finestra).

DECISIONS (acordades amb el grup):
  - UCI: es fa servir la partició original (la columna 'uci_original_split'): 21 subjectes
    a train i 9 a test.
  - MotionSense: 6 subjectes sencers (dels 24) van a test, triats a l'atzar amb una llavor fixa.
    Els altres 18 van a train.
  - Els pesos (w_class, w_dataset, w_both) es RECALCULEN només amb les files de train.
    A test no hi ha pesos.
  - No hi ha experiment de domini creuat (de moment).

Per què per subjecte: les finestres tenen un 50% de solapament i cada persona té el seu
estil de moure's. Si la mateixa persona és a train i a test, la nota surt inflada.

QUÈ FA, EN 4 PASSOS:
  1. Llegeix common_features.csv (la base de dades creada per build_common_dataset.py).
  2. Reparteix els subjectes entre train i test segons les decisions anteriors.
  3. Recalcula els pesos de balanceig només amb train.
  4. Desa train.csv i test.csv i mostra un resum perquè es pugui comprovar la partició.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def split_by_subject(data, ms_test_subjects, seed):
    """
    Retorna (train, test). Cada subjecte va sencer a un dels dos conjunts.
      data             : la base de dades comuna (una fila per finestra)
      ms_test_subjects : quants subjectes de MotionSense van a test
      seed             : llavor de l'atzar (la mateixa llavor dóna sempre la mateixa tria)
    """
    is_uci = data["dataset"] == "uci"
    is_ms = data["dataset"] == "ms"

    # --- UCI: es respecta la partició original ---
    uci_in_test = is_uci & (data["uci_original_split"] == "test")

    # --- MotionSense: es trien subjectes a l'atzar amb llavor fixa ---
    ms_subjects = sorted(data.loc[is_ms, "subject_global"].unique())      # p. ex. ms_1 ... ms_24
    rng = np.random.default_rng(seed)                                       # mateixa llavor = mateixa tria
    test_subjects = rng.choice(ms_subjects, size=ms_test_subjects, replace=False)
    ms_in_test = is_ms & data["subject_global"].isin(test_subjects)

    # --- Es divideix: les files marcades com a test van a test i la resta a train ---
    in_test = uci_in_test | ms_in_test
    train, test = data[~in_test].copy(), data[in_test].copy()

    # --- Comprovació de seguretat: cap subjecte pot ser a train i a test alhora ---
    overlap = set(train["subject_global"]) & set(test["subject_global"])
    if overlap:
        raise ValueError(f"Subjectes repetits a train i test: {sorted(overlap)}")
    return train, test


def recompute_weights(train, test):
    """
    Pesos inversos a la freqüència, calculats NOMÉS amb train. A test s'eliminen.
    Es fa així perquè els pesos que ve de la base de dades comuna es van calcular amb totes
    les dades (train + test), i això filtraria informació del test.
      w_class   : compensa que hi hagi classes més rares que d'altres
      w_dataset : compensa que un dataset tingui menys finestres que l'altre
      w_both    : producte dels dos anteriors
    """
    weight_cols = ["w_class", "w_dataset", "w_both"]
    train = train.drop(columns=weight_cols)          # s'eliminen els pesos antics (calculats amb totes les dades)
    test = test.drop(columns=weight_cols)

    n = len(train)
    class_count = train["label"].value_counts()
    dataset_count = train["dataset"].value_counts()
    train["w_class"] = train["label"].map(lambda l: n / class_count[l])           # classe rara -> pes alt
    train["w_dataset"] = train["dataset"].map(lambda d: n / dataset_count[d])     # dataset petit -> pes alt
    train["w_both"] = train["w_class"] * train["w_dataset"]
    return train, test


def print_summary(train, test):
    """Mostra un resum perquè el grup pugui comprovar la partició."""
    for name, part in (("TRAIN", train), ("TEST", test)):
        # Finestres de cada activitat a cada dataset
        print(f"\n== {name}: {len(part)} finestres ==")
        print(pd.crosstab(part["dataset"], part["activity"]).to_string())
        # Llista de subjectes de cada dataset, ordenats pel seu número
        for d in ("uci", "ms"):
            subjects = sorted(part.loc[part["dataset"] == d, "subject_global"].unique(),
                              key=lambda s: int(s.split("_")[1]))
            print(f"  Subjectes {d} ({len(subjects)}): {', '.join(subjects)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data_work/common_dataset/common_features.csv")
    parser.add_argument("--output-dir", default="data_work/common_dataset/split")
    parser.add_argument("--ms-test-subjects", type=int, default=6, help="Subjectes de MotionSense a test")
    parser.add_argument("--seed", type=int, default=42, help="Llavor de la tria de subjectes de MotionSense")
    args = parser.parse_args()

    # Passos 1 i 2: llegir la base de dades i dividir-la per subjectes
    data = pd.read_csv(args.input)
    train, test = split_by_subject(data, args.ms_test_subjects, args.seed)
    # Pas 3: recalcular els pesos només amb train
    train, test = recompute_weights(train, test)

    # Pas 4: desar els dos fitxers i mostrar el resum
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)

    print_summary(train, test)
    print(f"\nDesat a {out}/ : train.csv ({len(train)} files), test.csv ({len(test)} files)")


if __name__ == "__main__":
    main()