"""B3 - Extractor de features pròpies.

QUÈ FA: converteix cada finestra (128 lectures x 9 canals = 1152 números) en una
sola fila de pocs números que la descriuen (les "features"). Això és el que
rebran els models de la Persona A.

PIPELINE:
  results/uci_windows_128.npz  --\
                                  >-- extract_features --> results/*_features*.csv
  results/ms_windows_128.npz   --/

LA MATEIXA FUNCIÓ S'APLICA ALS DOS DATASETS (per això B1 i B2 els van deixar
en el mateix format). Així, si les features canvien de significat entre
datasets, és pel canvi de domini i no perquè s'hagin calculat diferent.

DOS CONJUNTS DE FEATURES (és la comparació d'eixos que demana el pla):
  1) "eix": es calculen sobre cada un dels 9 canals (x, y, z per separat).
            9 canals x 10 features = 90 columnes.
            Conserva la direcció, però l'eix vertical és x a UCI i y a
            MotionSense -> pot patir en canviar de domini.
  2) "mag": es calculen sobre 3 magnituds, sqrt(x^2+y^2+z^2), una per senyal
            (total_acc, body_acc, gyro). 3 senyals x 10 features = 30 columnes.
            La magnitud NO depèn de cap eix ni de com està girat el mòbil
            (és invariant a l'orientació), però perd la direcció.

LES 10 FEATURES PER CANAL (o magnitud):
  Temporals (5):  mean, std, min, max, energy
  Freqüència (5): energia en 4 bandes (0-1, 1-3, 3-6, 6-25 Hz) + freqüència dominant
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

FS = 50  # Hz: lectures per segon als dos datasets

# Ordre dels 9 canals (el mateix que B1 i B2)
CANALS = ["total_acc_x", "total_acc_y", "total_acc_z",
          "body_acc_x", "body_acc_y", "body_acc_z",
          "gyro_x", "gyro_y", "gyro_z"]

# Quins canals formen cada senyal (per calcular la magnitud)
SENYALS = {"total_acc": [0, 1, 2], "body_acc": [3, 4, 5], "gyro": [6, 7, 8]}

# Bandes de freqüència en Hz. L'última arriba fins a 25 Hz (= FS/2, el límit
# que es pot veure amb 50 lectures per segon: freqüència de Nyquist).
BANDES = [("0-1Hz", 0, 1), ("1-3Hz", 1, 3), ("3-6Hz", 3, 6), ("6-25Hz", 6, np.inf)]


def magnituds(X):
    """(N, T, 9) -> (N, T, 3): per cada lectura i cada senyal, sqrt(x^2+y^2+z^2).
    Resultat: 'total_acc_mag', 'body_acc_mag', 'gyro_mag'."""
    mags = [np.sqrt((X[:, :, idx] ** 2).sum(axis=2)) for idx in SENYALS.values()]
    return np.stack(mags, axis=-1)


def features_temporals(X, noms):
    """5 features sobre el temps. X té forma (N finestres, T lectures, C canals).
    Totes es calculen sobre l'eix 1 (les lectures), així que surt 1 número per
    finestra i canal -> blocs de forma (N, C).

      mean   : valor mitjà. A total_acc diu cap on apunta la gravetat
               (és el que separa asseure's d'estar dret).
      std    : desviació. Quant es mou el senyal (quiet ≈ 0, córrer = alta).
      min/max: els extrems. Detecten pics (p.ex. l'impacte d'un pas).
      energy : mean(x^2). Intensitat global del senyal.
    """
    blocs = {
        "mean": X.mean(axis=1),
        "std": X.std(axis=1),
        "min": X.min(axis=1),
        "max": X.max(axis=1),
        "energy": (X ** 2).mean(axis=1),
    }
    cols = {f"{n}_{stat}": blocs[stat][:, i]
            for stat in blocs for i, n in enumerate(noms)}
    return cols


def features_fft(X, noms):
    """5 features en freqüència, via FFT (Fast Fourier Transform).

    La FFT descompon el senyal en "quant hi ha de cada freqüència". Caminar és
    un moviment periòdic (~2 passos/s -> pic cap a 1-2 Hz), mentre que estar
    quiet no té cap freqüència destacada.

    Passos:
      1. Treiem la mitjana de cada finestra. Si no ho féssim, la gravetat (un
         valor constant gran) ho dominaria tot a 0 Hz i la freqüència dominant
         seria sempre 0.
      2. rfft: FFT per a senyals reals. Per T=128 dona 65 valors, de 0 a 25 Hz
         en passos de 0,39 Hz (FS/T).
      3. Potència = |FFT|^2 / T. Com més gran, més presència d'aquella freqüència.
      4. Energia per banda: sumem la potència de les freqüències de cada banda.
      5. Freqüència dominant: la freqüència on la potència és màxima.
    """
    N, T, C = X.shape
    Xc = X - X.mean(axis=1, keepdims=True)                 # pas 1
    potencia = np.abs(np.fft.rfft(Xc, axis=1)) ** 2 / T    # passos 2 i 3: (N, T//2+1, C)
    freq = np.fft.rfftfreq(T, d=1 / FS)                    # Hz de cada valor de la FFT

    cols = {}
    for nom_banda, lo, hi in BANDES:
        mask = (freq >= lo) & (freq < hi)                  # quins valors cauen a la banda
        banda = potencia[:, mask, :].sum(axis=1)           # pas 4: (N, C)
        for i, n in enumerate(noms):
            cols[f"{n}_E{nom_banda}"] = banda[:, i]

    dominant = freq[potencia.argmax(axis=1)]               # pas 5: (N, C)
    for i, n in enumerate(noms):
        cols[f"{n}_freqdom"] = dominant[:, i]
    return cols


def extract_features(X, mode="eix"):
    """X: array (N, T, 9). mode: "eix" (9 canals) o "mag" (3 magnituds).
    Retorna un DataFrame (N files x n_features). Per a UNA sola finestra,
    crida-la amb X[None] (afegeix l'eix de les finestres)."""
    if mode == "eix":
        senyal, noms = X, CANALS
    elif mode == "mag":
        senyal, noms = magnituds(X), [f"{s}_mag" for s in SENYALS]
    else:
        raise ValueError("mode ha de ser 'eix' o 'mag'")

    cols = {**features_temporals(senyal, noms), **features_fft(senyal, noms)}
    return pd.DataFrame(cols)


def build_csv(npz_path, out_path, mode):
    """Llegeix un .npz de B1/B2, calcula features i guarda el CSV.

    CONTRACTE amb la Persona A: columnes = features + 'activity' + 'subject'
    (activity i subject sempre les ÚLTIMES dues)."""
    d = np.load(npz_path)
    df = extract_features(d["X"], mode)
    df["activity"] = d["y"]
    df["subject"] = d["subject"]

    if df.isna().any().any():
        raise ValueError(f"Hi ha NaN a {out_path}")
    df.to_csv(out_path, index=False)
    print(f"[{mode}] {out_path}: {df.shape[0]} finestres x {df.shape[1] - 2} features")
    return df


if __name__ == "__main__":
    carpeta = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    # (entrada, sortida, mode)
    tasques = [
        ("uci_windows_128.npz", "uci_features.csv", "eix"),
        ("ms_windows_128.npz", "ms_features.csv", "eix"),
        ("uci_windows_128.npz", "uci_features_mag.csv", "mag"),
        ("ms_windows_128.npz", "ms_features_mag.csv", "mag"),
    ]
    for entrada, sortida, mode in tasques:
        build_csv(carpeta / entrada, carpeta / sortida, mode)
