"""B2 - UCI HAR: còpia de seguretat + càrrega dels senyals crus.

PIPELINE:
  data/UCI HAR Dataset --(copia_dades)--> data_work/UCI_HAR --(carrega)--> results/uci_windows_128.npz
     (original, intocable)                  (còpia on treballem)             (resultat per a B3)

Per què els senyals crus (Inertial Signals) i no les 561 features? Perquè B3 vol
calcular les SEVES pròpies features, i per fer-ho igual a UCI i MotionSense
necessitem el senyal temporal de cada finestra, no features ja calculades.

FORMAT DE SORTIDA (idèntic a data_motionsense.py):
    X        (N, 128, 9)  N finestres, 128 lectures, 9 canals
    y        (N,)         activitat (text)
    subject  (N,)         persona (1..30)  -> per a GroupKFold
    split    (N,)         "train"/"test" del split original d'UCI (informatiu)

ELS 9 CANALS: total_acc x,y,z | body_acc x,y,z | body_gyro x,y,z
(mateix ordre que a MotionSense).

Les finestres d'UCI JA vénen tallades (128 lectures, 50% solapament), per això
aquí no hi ha cap pas de "finestrat": cada fila dels fitxers ÉS una finestra.
"""
from pathlib import Path
import sys

import numpy as np

from copia_dades import copy_dataset

WORK_DIR = Path("data_work")

# Codi numèric d'activity_labels.txt -> nom. El 6 (laying) es descartarà.
ACTIVITY = {1: "walking", 2: "upstairs", 3: "downstairs",
            4: "sitting", 5: "standing", 6: "laying"}

SIGNALS = ["total_acc", "body_acc", "body_gyro"]   # 3 senyals...
AXES = ["x", "y", "z"]                              # ...x 3 eixos = 9 fitxers per split


def find_uci_root(path):
    """Troba la carpeta que conté train/ i test/ (a vegades està niada: 'UCI HAR Dataset/UCI HAR Dataset')."""
    path = Path(path)
    if (path / "train").exists() and (path / "test").exists():
        return path
    for t in path.rglob("train"):
        if (t.parent / "test").exists() and "__MACOSX" not in t.parts:
            return t.parent
    raise FileNotFoundError(f"No trobo train/ i test/ dins {path}")


def _load_split(root, split):
    """Carrega un split ('train' o 'test').

    Cada fitxer, p.ex. total_acc_x_train.txt, és una matriu (finestres x 128):
    una fila = una finestra, una columna = una lectura dins la finestra.
    Carreguem els 9 fitxers i els apilem a l'últim eix: (N,128) x 9 -> (N,128,9).
    """
    d = Path(root) / split
    sig_dir = d / "Inertial Signals"
    canals = []
    for s in SIGNALS:
        for a in AXES:
            canals.append(np.loadtxt(sig_dir / f"{s}_{a}_{split}.txt"))
    X = np.stack(canals, axis=-1)
    y = np.loadtxt(d / f"y_{split}.txt", dtype=int)             # activitat (1..6) de cada finestra
    subject = np.loadtxt(d / f"subject_{split}.txt", dtype=int)  # persona de cada finestra
    return X, y, subject


def load_uci(data_dir, drop_laying=True):
    """Carrega train + test junts (30 persones, 10299 finestres).

    Els ajuntem perquè el split original d'UCI ja separa per persona, però nosaltres
    farem el nostre propi GroupKFold/LOSO per subject, així que ens convé tenir-ho tot.
    Descartem laying (classe 6): no existeix a MotionSense, no es pot comparar.
    """
    root = find_uci_root(data_dir)
    Xs, ys, subs, splits = [], [], [], []
    for split in ("train", "test"):
        X, y, subject = _load_split(root, split)
        Xs.append(X); ys.append(y); subs.append(subject)
        splits += [split] * len(y)

    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys)
    subject = np.concatenate(subs)
    split = np.array(splits)

    if drop_laying:
        keep = y != 6                      # màscara booleana: True on NO és laying
        X, y, subject, split = X[keep], y[keep], subject[keep], split[keep]

    return {"X": X,
            "y": np.array([ACTIVITY[i] for i in y]),   # números -> noms
            "subject": subject,
            "split": split}


def prepare_uci(original="data/UCI HAR Dataset", force_copy=False):
    """Funció 'tot en un': 1) copia l'original a data_work/, 2) carrega de la còpia."""
    copia = copy_dataset(original, WORK_DIR / "UCI_HAR", force=force_copy)
    return load_uci(copia)


if __name__ == "__main__":
    import pandas as pd
    original = sys.argv[1] if len(sys.argv) > 1 else "data/UCI HAR Dataset"
    d = prepare_uci(original)

    print("X:", d["X"].shape, "(finestres, lectures, canals)")
    print("persones:", len(np.unique(d["subject"])))
    print(pd.Series(d["y"]).value_counts())
    print("total:", len(d["y"]), "(esperat ~8355 = 10299 - 1944 de laying)")

    Path("results").mkdir(exist_ok=True)
    np.savez_compressed("results/uci_windows_128.npz", **d)
    print("guardat a results/uci_windows_128.npz")
