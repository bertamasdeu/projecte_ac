"""B4 - Mides de finestra a MotionSense (64, 128 i 256 lectures).

QUÈ FA: repeteix B1 (tall en finestres) i B3 (features) a MotionSense per a tres
mides de finestra, i guarda un CSV de features per cada mida i per cada conjunt
(per eix i magnituds). Així a B5 es pot comparar si la durada de la finestra
importa.

PER QUÈ NOMÉS A MOTIONSENSE: els senyals crus d'UCI només vénen ja tallats en
finestres de 128, així que a UCI no es pot variar la mida.

DURADA DE CADA MIDA (a 50 Hz):
    64  lectures = 1,28 s   (una mica més d'un pas)
    128 lectures = 2,56 s   (la mida d'UCI)
    256 lectures = 5,12 s   (diversos passos)
En tots els casos el pas és la meitat de la finestra (50% de solapament),
igual que a UCI. El CSV més curt de MotionSense té 377 lectures, així que cap
fitxer queda sense finestres ni amb 256.

QUÈ ES ESPERA QUE PASSI:
  - Finestres més petites -> MÉS finestres (més exemples) però amb menys
    informació cadascuna (un sol pas, pitjor resolució en freqüència).
  - Finestres més grans -> MENYS finestres però més riques (més passos, FFT
    més fina). La resolució en freqüència és FS/mida: 0,78 Hz a 64, 0,39 Hz a
    128 i 0,20 Hz a 256.

SORTIDA (a results/):
    ms_features_w64.csv   ms_features_w64_mag.csv
    ms_features_w128.csv  ms_features_w128_mag.csv
    ms_features_w256.csv  ms_features_w256_mag.csv
Cada CSV: features + 'activity' + 'subject' (les dues últimes columnes).

NOTA: l'energia per bandes (potència de la FFT) creix amb la mida de finestra.
No és problema si cada model s'entrena i es prova amb UNA sola mida (com a B5),
però no s'han de barrejar finestres de mides diferents.
"""
from pathlib import Path
import sys

from data_motionsense import prepare_motionsense
from features import extract_features

MIDES = [64, 128, 256]
FS = 50


def run(original="data/A_DeviceMotion_data", out_dir="results"):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    resum = []

    for w in MIDES:
        # 1) B1: tallar MotionSense (sempre de la còpia de data_work/) amb aquesta mida
        d = prepare_motionsense(original, window=w, step=w // 2)

        # 2) B3: calcular features per eix ("") i magnituds ("_mag")
        for mode, sufix in (("eix", ""), ("mag", "_mag")):
            df = extract_features(d["X"], mode)
            df["activity"] = d["y"]        # contracte: les 2 últimes columnes
            df["subject"] = d["subject"]
            ruta = out / f"ms_features_w{w}{sufix}.csv"
            df.to_csv(ruta, index=False)
            n_feat = df.shape[1] - 2
            print(f"[w={w:3d} {mode}] {ruta.name}: {len(df)} finestres x {n_feat} features")

        resum.append((w, w / FS, len(d["y"])))

    print("\nResum:")
    print("  mida | durada | finestres")
    for w, dur, n in resum:
        print(f"  {w:4d} | {dur:5.2f}s | {n}")


if __name__ == "__main__":
    original = sys.argv[1] if len(sys.argv) > 1 else "data/A_DeviceMotion_data"
    run(original)
