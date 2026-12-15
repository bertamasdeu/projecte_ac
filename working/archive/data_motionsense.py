"""B1 - MotionSense: còpia de seguretat + tall en finestres.

PIPELINE (el que passa quan executes aquest fitxer):
  data/MotionSense  --(copia_dades)-->  data_work/MotionSense  --(finestres)-->  results/ms_windows_128.npz
      (original, intocable)                (còpia on treballem)                    (resultat per a B3)

FORMAT DE SORTIDA (idèntic al de data_uci.py, així B3 serveix per als dos):
    X        (N, window, 9)  N finestres, 'window' lectures cadascuna, 9 canals
    y        (N,)            activitat de cada finestra (text)
    subject  (N,)            persona de cada finestra (1..24)  -> per a GroupKFold
    trial    (N,)            prova (nombre de la carpeta, p.ex. wlk_7 -> 7)

ELS 9 CANALS (mateix ordre que UCI):
    0-2 total_acc  x,y,z  = gravity + userAcceleration   (acceleració AMB gravetat)
    3-5 body_acc   x,y,z  = userAcceleration             (acceleració SENSE gravetat)
    6-8 gyro       x,y,z  = rotationRate                 (velocitat angular)
  Per què aquest mapatge: UCI té total_acc (amb gravetat), body_acc (sense) i
  body_gyro. A MotionSense la gravetat i l'acceleració de l'usuari ja venen
  separades, així que sumant-les reconstruïm el "total". És una decisió basada en
  la definició física dels senyals, NO en mirar quin dona millor resultat al test.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from copia_dades import copy_dataset

# Prefix de la carpeta -> activitat. 'jog' NO hi és: jogging només existeix a
# MotionSense, i només ens interessen les 5 classes compartides amb UCI.
PREFIX_TO_ACTIVITY = {
    "dws": "downstairs",
    "ups": "upstairs",
    "wlk": "walking",
    "sit": "sitting",
    "std": "standing",
}

# Noms de les columnes dels CSV de MotionSense
GRAV = ["gravity.x", "gravity.y", "gravity.z"]
UACC = ["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]
ROT = ["rotationRate.x", "rotationRate.y", "rotationRate.z"]

CHANNELS = ["total_acc_x", "total_acc_y", "total_acc_z",
            "body_acc_x", "body_acc_y", "body_acc_z",
            "gyro_x", "gyro_y", "gyro_z"]

WORK_DIR = Path("data_work")


def make_windows(arr, size, step):
    """Talla UN senyal llarg en finestres que se solapen.

    arr  : matriu (n lectures, C canals)
    size : lectures per finestra (128)
    step : quantes lectures avancem per començar la finestra següent (64)

    Exemple amb 256 lectures, size=128, step=64:
        inicis = 0, 64, 128  ->  finestres [0:128], [64:192], [128:256]  = 3 finestres
    El solapament és del 50% perquè step = size/2. Per què solapar? Perquè
    així no "tallem" una acció (un pas) just pel mig i perdem informació, i
    obtenim més exemples. UCI ja ho fa igual (per això aquí fem el mateix).

    range(0, n-size+1, step) genera els inicis vàlids: l'última finestra ha de
    cabre sencera, per això el 'n-size+1'. Si el senyal és més curt que una
    finestra, no es pot fer cap finestra i retornem un array buit.
    """
    n = len(arr)
    if n < size:
        return np.empty((0, size, arr.shape[1]))
    inicis = range(0, n - size + 1, step)
    # np.stack apila les finestres: (k finestres, size lectures, C canals)
    return np.stack([arr[i:i + size] for i in inicis])


def _find_trial_folders(root):
    """Troba les carpetes tipus wlk_7, sit_5, dws_1... a qualsevol nivell dins 'root'.
    (rglob és recursiu, així no importa si les dades estan dins A_DeviceMotion_data/A_DeviceMotion_data).
    Ignora __MACOSX i les carpetes jog_*, que no són al diccionari."""
    carpetes = []
    for p in sorted(Path(root).rglob("*_*")):
        if not p.is_dir() or "__MACOSX" in p.parts:
            continue
        prefix, _, num = p.name.partition("_")   # "wlk_7" -> "wlk", "7"
        if prefix in PREFIX_TO_ACTIVITY and num.isdigit():
            carpetes.append(p)
    return carpetes


def load_motionsense(data_dir, window=128, step=None):
    """Llegeix tots els CSV de 'data_dir' (la CÒPIA) i els converteix en finestres.

    Per cada CSV (= una persona fent una prova d'una activitat):
      1. Deduïm activitat i prova del nom de la CARPETA (wlk_7 -> walking, prova 7)
         i la persona del nom del FITXER (sub_12.csv -> persona 12).
      2. Construïm els 9 canals: total_acc = gravity + userAcceleration, etc.
      3. Tallem en finestres NOMÉS dins d'aquest CSV. Mai creuem d'un fitxer a un
         altre, així una finestra mai barreja dues persones o dues activitats.
      4. Etiquetem cada finestra amb activitat, persona i prova.
    Al final ho concatenem tot.
    """
    step = step or window // 2          # per defecte, 50% de solapament
    Xs, ys, subs, trials = [], [], [], []

    carpetes = _find_trial_folders(data_dir)
    if not carpetes:
        raise FileNotFoundError(f"No trobo carpetes dws_*/ups_*/... dins {data_dir}")

    for carpeta in carpetes:
        prefix, _, num = carpeta.name.partition("_")
        activitat, prova = PREFIX_TO_ACTIVITY[prefix], int(num)

        for csv in sorted(carpeta.glob("sub_*.csv")):
            persona = int(csv.stem.split("_")[1])        # "sub_12" -> 12
            df = pd.read_csv(csv)

            grav = df[GRAV].to_numpy()
            uacc = df[UACC].to_numpy()
            rot = df[ROT].to_numpy()
            # hstack enganxa columnes: (n,3)+(n,3)+(n,3) -> (n,9)
            senyal = np.hstack([grav + uacc, uacc, rot])

            w = make_windows(senyal, window, step)
            if len(w) == 0:
                continue                                  # CSV massa curt
            Xs.append(w)
            ys += [activitat] * len(w)                    # una etiqueta per finestra
            subs += [persona] * len(w)
            trials += [prova] * len(w)

    return {
        "X": np.concatenate(Xs).astype(np.float32),       # float32: la meitat de memòria
        "y": np.array(ys),
        "subject": np.array(subs),
        "trial": np.array(trials),
    }


def prepare_motionsense(original="data/MotionSense", window=128, step=None, force_copy=False):
    """Funció 'tot en un': 1) copia l'original a data_work/, 2) carrega finestres de la còpia.
    És la que han de cridar els altres scripts (B3, B4...)."""
    copia = copy_dataset(original, WORK_DIR / "MotionSense", force=force_copy)
    return load_motionsense(copia, window=window, step=step)


if __name__ == "__main__":
    original = sys.argv[1] if len(sys.argv) > 1 else "data/MotionSense"
    d = prepare_motionsense(original, window=128, step=64)

    print("X:", d["X"].shape, "(finestres, lectures, canals)")
    print("persones:", len(np.unique(d["subject"])))
    print(pd.Series(d["y"]).value_counts())
    # Comprovació creuada amb comprovacions.py: allà eren 21539 finestres amb jogging (2025).
    print("total:", len(d["y"]), "(esperat 19514 = 21539 - 2025 de jogging)")

    Path("results").mkdir(exist_ok=True)
    np.savez_compressed("results/ms_windows_128.npz", **d)   # resultat guardat per a B3
    print("guardat a results/ms_windows_128.npz")
