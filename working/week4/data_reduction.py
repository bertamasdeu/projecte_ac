"""
Redueix el train.csv (undersampling per classe) i comprova si millora respecte al train complet.

DECISIONS (acordades amb el grup):
  - Només es redueix el TRAIN. El test no es toca: és el mateix per a tots els experiments.
  - Totes les classes s'igualen a la classe més petita (downstairs).
  - Només es balanceja per CLASSE (no per classe x dataset). La proporció UCI/MS dins de cada
    classe es manté perquè cada subjecte hi aporta finestres proporcionals al que tenia.
  - Es té en compte el SOLAPAMENT: les finestres tenen un 50% de solapament, o sigui que dues
    finestres consecutives (window_index i window_index+1) comparteixen la meitat de les mostres.
    En comptes de triar a l'atzar, dins de cada fitxer/subjecte es trien finestres REPARTIDES
    uniformement, així se'n queden poques de consecutives i es perd poca informació real.
  - Els pesos es RECALCULEN amb el train reduït i es desen, però a la comparativa NO s'apliquen:
    amb classes iguals w_class és constant, i així es veu l'efecte de la reducció sola.

Supòsit: a UCI les finestres d'un mateix subjecte i activitat estan en ordre temporal al fitxer
original (window_index consecutiu = finestres veïnes amb un 50% de solapament).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Mateixes classes que a build_common_dataset.py
LABEL_NAMES = {0: "walking", 1: "upstairs", 2: "downstairs", 3: "sitting", 4: "standing"}

# Columnes que NO són característiques (metadades i pesos)
META_COLS = ["dataset", "subject_global", "activity", "label", "uci_original_split",
             "source_file", "window_index", "w_class", "w_dataset", "w_both", "group"]


# ------------------------------------------------------ GRUPS DE FINESTRES CONSECUTIVES
def add_group(data):
    """
    Afegeix la columna 'group': conjunt de finestres que poden ser veïnes (solapar-se).
      - MotionSense: un grup per CSV (subjecte + trial), ja ve a source_file.
      - UCI: no hi ha source_file, així que un grup per subjecte + activitat.
    """
    data = data.copy()
    data["group"] = (data["subject_global"] + "|" + data["activity"] + "|"
                     + data["source_file"].fillna(""))
    return data


def overlap_fraction(data):
    """Fracció de finestres que tenen una veïna (index+1) dins del mateix grup (= solapament)."""
    n_with_neighbour = 0
    for _, g in data.groupby("group"):
        idx = np.sort(g["window_index"].to_numpy())
        # una finestra solapa amb la següent si l'índex només puja 1
        has_next = np.diff(idx) == 1
        # comptem les dues finestres de cada parell veí (sense repetir)
        mask = np.zeros(len(idx), dtype=bool)
        mask[:-1] |= has_next
        mask[1:] |= has_next
        n_with_neighbour += int(mask.sum())
    return n_with_neighbour / len(data)


# ------------------------------------------------------ UNDERSAMPLING
def allocate_quotas(sizes, n_target):
    """
    Reparteix n_target finestres entre els grups de manera PROPORCIONAL a la seva mida
    (mètode del residu més gran perquè la suma sigui exactament n_target).
    Així cada subjecte/fitxer conserva el seu pes dins de la classe.
    """
    exact = n_target * sizes / sizes.sum()
    quotas = np.floor(exact).astype(int)
    remainder = n_target - quotas.sum()
    order = np.argsort(-(exact - quotas))              # primer els que tenen més decimal
    quotas[order[:remainder]] += 1
    return np.minimum(quotas, sizes)                   # mai més finestres de les que hi ha


def pick_spread(group, quota, rng):
    """
    Tria 'quota' finestres d'un grup REPARTIDES uniformement en el temps.
    Si quota <= mida/2, dues triades mai són consecutives, o sigui que no hi ha solapament.
    L'offset aleatori fa que cada llavor doni una selecció diferent.
    """
    group = group.sort_values("window_index")
    m = len(group)
    if quota >= m:
        return group
    offset = rng.random()                              # entre 0 i 1
    positions = np.floor((np.arange(quota) + offset) * m / quota).astype(int)
    return group.iloc[positions]


def reduce_train(train, seed):
    """Iguala totes les classes a la més petita, repartint les finestres per grup."""
    rng = np.random.default_rng(seed)
    n_min = train["label"].value_counts().min()        # mida de la classe més petita
    parts = []
    for label, sub in train.groupby("label"):
        sizes = sub.groupby("group").size()
        quotas = allocate_quotas(sizes.to_numpy(), n_min)
        for (name, size), quota in zip(sizes.items(), quotas):
            if quota == 0:
                continue
            parts.append(pick_spread(sub[sub["group"] == name], quota, rng))
    reduced = pd.concat(parts).sort_index()
    assert reduced["label"].value_counts().nunique() == 1, "Les classes no han quedat iguals"
    return reduced


def recompute_weights(train):
    """Pesos inversos a la freqüència, calculats NOMÉS amb el train reduït (com a split_train_test)."""
    train = train.drop(columns=["w_class", "w_dataset", "w_both"], errors="ignore").copy()
    n = len(train)
    class_count = train["label"].value_counts()
    dataset_count = train["dataset"].value_counts()
    train["w_class"] = train["label"].map(lambda l: n / class_count[l])
    train["w_dataset"] = train["dataset"].map(lambda d: n / dataset_count[d])
    train["w_both"] = train["w_class"] * train["w_dataset"]
    return train


# ------------------------------------------------------ COMPARATIVA
def make_models(balanced=False):
    """Mateixos models que a B2/B4. L'escalat va dins del pipeline (s'ajusta només amb el train)."""
    cw = "balanced" if balanced else None
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=cw)),
        "RF": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight=cw),
    }


def evaluate(model, train, test, feature_cols):
    """Entrena amb 'train', prediu 'test' i retorna accuracy, F1 macro i recall per classe."""
    model.fit(train[feature_cols], train["label"])
    pred = model.predict(test[feature_cols])
    labels = sorted(LABEL_NAMES)
    row = {"accuracy": accuracy_score(test["label"], pred),
           "f1_macro": f1_score(test["label"], pred, average="macro")}
    recalls = recall_score(test["label"], pred, labels=labels, average=None)
    for l, r in zip(labels, recalls):
        row[f"recall_{LABEL_NAMES[l]}"] = r
    return row


def run_comparison(train, test, feature_cols, n_seeds, seed):
    """Compara: (A) train complet, (B) train complet + class_weight, (C) train reduït (n_seeds llavors)."""
    rows = []
    for name in ("LR", "RF"):
        rows.append({"model": name, "config": "A_complet", "seed": "-",
                     **evaluate(make_models()[name], train, test, feature_cols)})
        rows.append({"model": name, "config": "B_class_weight", "seed": "-",
                     **evaluate(make_models(balanced=True)[name], train, test, feature_cols)})
        for s in range(seed, seed + n_seeds):
            reduced = reduce_train(train, s)
            rows.append({"model": name, "config": "C_reduit", "seed": s,
                         **evaluate(make_models()[name], reduced, test, feature_cols)})
    results = pd.DataFrame(rows)
    # C es resumeix amb mitjana i desviació entre llavors; A i B són deterministes
    metric_cols = [c for c in results.columns if c not in ("model", "config", "seed")]
    summary = results.groupby(["model", "config"])[metric_cols].agg(["mean", "std"])
    return results, summary


# ------------------------------------------------------ PROGRAMA PRINCIPAL
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default="data_work/common_dataset/split/train.csv")
    parser.add_argument("--test", default="data_work/common_dataset/split/test.csv")
    parser.add_argument("--output-dir", default="data_work/common_dataset/split")
    parser.add_argument("--seed", type=int, default=42, help="Primera llavor (i la del train_reduced.csv desat)")
    parser.add_argument("--n-seeds", type=int, default=5, help="Nombre de llavors per a la comparativa")
    args = parser.parse_args()

    train = add_group(pd.read_csv(args.train))
    test = pd.read_csv(args.test)                       # el test NO es modifica
    feature_cols = [c for c in train.columns if c not in META_COLS]

    # --- Informe de la reducció (amb la llavor principal) ---
    reduced = reduce_train(train, args.seed)
    print("== Finestres per classe (train) ==")
    print(pd.DataFrame({
        "abans": train["activity"].value_counts(),
        "despres": reduced["activity"].value_counts(),
    }).to_string())
    print(f"\nTrain: {len(train)} -> {len(reduced)} finestres ({len(reduced) / len(train):.1%} conservades)")
    print(f"Solapament (finestres amb veïna): {overlap_fraction(train):.1%} -> {overlap_fraction(reduced):.1%}")
    print("\n== Finestres per dataset i classe (després) ==")
    print(pd.crosstab(reduced["dataset"], reduced["activity"]).to_string())
    print(f"\nSubjectes al train reduït: {reduced['subject_global'].nunique()} "
          f"(abans: {train['subject_global'].nunique()})")

    # --- Desar el train reduït (amb pesos recalculats, sense la columna auxiliar 'group') ---
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    recompute_weights(reduced).drop(columns=["group"]).to_csv(out / "train_reduced.csv", index=False)

    # --- Comparativa sobre el MATEIX test ---
    results, summary = run_comparison(train, test, feature_cols, args.n_seeds, args.seed)
    results.to_csv(out / "reduction_comparison_runs.csv", index=False)
    summary.to_csv(out / "reduction_comparison_summary.csv")
    pd.set_option("display.width", 200)
    print("\n== Comparativa (mitjana i std entre llavors per a C_reduit) ==")
    print(summary.round(4).to_string())
    print(f"\nDesat a {out}/ : train_reduced.csv, reduction_comparison_runs.csv, reduction_comparison_summary.csv")


if __name__ == "__main__":
    main()