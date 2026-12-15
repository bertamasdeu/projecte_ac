"""
Exploració de les dades crues de UCI HAR.

QUÈ FA:
  1. Llegeix els senyals inercials de UCI HAR (acceleració total, acceleració sense
     gravetat i giroscopi), que ja vénen tallats en finestres de 128 mostres.
  2. Calcula, per a cada partició (train/test), senyal i eix, un resum estadístic:
     nombre de finestres, valors absents, mitjana, desviació estàndard, mínim i màxim.
  3. Compta quantes finestres hi ha per activitat i per subjecte.
  4. Desa tres fitxers CSV amb aquests resums i un gràfic amb l'acceleració total mitjana
     de cada activitat.

És només una exploració: no modifica les dades ni genera la base de dades per als models
(això ho fa build_common_dataset.py).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sense finestra: el gràfic només es desa a fitxer, no es mostra per pantalla
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Arrel del projecte: tres carpetes per sobre d'aquest fitxer.
# Serveix per interpretar les rutes relatives (p. ex. "data/...") des de l'arrel del projecte,
# i no des de la carpeta on s'executi l'script.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Els tres senyals inercials de UCI HAR i els tres eixos de cadascun (9 fitxers per partició)
SIGNALS = ("total_acc", "body_acc", "body_gyro")
AXES = ("x", "y", "z")


def project_path(path):
    """Si la ruta és relativa, la interpreta a partir de l'arrel del projecte."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def find_uci_root(path):
    """
    Troba la carpeta que conté train/ i test/.
    Pot ser la ruta indicada o una subcarpeta (per exemple, si el .zip s'ha descomprimit
    dins d'una altra carpeta). Es descarten les carpetes brossa "__MACOSX" que crea macOS.
    """
    if (path / "train").is_dir() and (path / "test").is_dir():
        return path
    for train_dir in path.rglob("train"):
        if (train_dir.parent / "test").is_dir() and "__MACOSX" not in train_dir.parts:
            return train_dir.parent
    raise FileNotFoundError(f"Could not find UCI HAR train/ and test/ under {path}")


def analyze(data_dir, output_dir):
    root = find_uci_root(data_dir)

    # --- Noms de les activitats ---
    # activity_labels.txt relaciona cada identificador (1..6) amb el seu nom (WALKING, SITTING...)
    labels = pd.read_csv(
        root / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id", "activity"],
    )
    label_names = dict(zip(labels["activity_id"], labels["activity"]))

    # Llistes on s'aniran acumulant les files dels tres resums
    signal_rows = []
    activity_rows = []
    subject_rows = []
    # Es guarden les dades de train per fer el gràfic al final
    train_total_acc = None
    train_y = None

    # --- Lectura de cada partició (train i test) ---
    for split in ("train", "test"):
        split_dir = root / split
        # y_*.txt: activitat de cada finestra; subject_*.txt: subjecte de cada finestra
        y = np.loadtxt(split_dir / f"y_{split}.txt", dtype=int)
        subjects = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=int)
        signals = {}

        # Comprovació: ha d'haver-hi una activitat i un subjecte per finestra
        if len(y) != len(subjects):
            raise ValueError(f"{split}: label and subject counts do not match")

        # --- Resum estadístic de cada senyal i eix ---
        for signal in SIGNALS:
            axes = []
            for axis in AXES:
                path = split_dir / "Inertial Signals" / f"{signal}_{axis}_{split}.txt"
                values = np.loadtxt(path)   # matriu (finestres, 128 mostres)
                # Comprovació: ha de tenir una fila per finestra
                if values.ndim != 2 or values.shape[0] != len(y):
                    raise ValueError(f"Unexpected shape in {path}: {values.shape}")
                axes.append(values)
                finite = np.isfinite(values)   # True si el valor és un número vàlid (no NaN ni infinit)
                signal_rows.append({
                    "split": split,
                    "signal": signal,
                    "axis": axis,
                    "windows": values.shape[0],
                    "samples_per_window": values.shape[1],
                    "missing_values": int((~finite).sum()),   # quants valors no són vàlids
                    "mean": float(np.nanmean(values)),
                    "std": float(np.nanstd(values)),
                    "min": float(np.nanmin(values)),
                    "max": float(np.nanmax(values)),
                })
            # Es junten els tres eixos en un sol array (finestres, 128, 3)
            signals[signal] = np.stack(axes, axis=-1)

        # --- Finestres per subjecte ---
        for subject in np.unique(subjects):
            subject_rows.append({
                "split": split,
                "subject": int(subject),
                "windows": int((subjects == subject).sum()),
            })
        # --- Finestres per activitat ---
        for activity_id, count in zip(*np.unique(y, return_counts=True)):
            activity_rows.append({
                "split": split,
                "activity_id": int(activity_id),
                "activity": label_names.get(activity_id, f"unknown_{activity_id}"),
                "windows": int(count),
            })

        # Es guarda l'acceleració total de train per al gràfic
        if split == "train":
            train_total_acc = signals["total_acc"]
            train_y = y

    # Seguretat: si no s'ha carregat train, no es pot fer el gràfic
    if train_total_acc is None or train_y is None:
        raise RuntimeError("UCI HAR training signals were not loaded")

    # --- Desat dels tres resums en CSV ---
    output_dir.mkdir(parents=True, exist_ok=True)
    signal_summary = pd.DataFrame(signal_rows)
    activity_summary = pd.DataFrame(activity_rows)
    subject_summary = pd.DataFrame(subject_rows)
    signal_summary.to_csv(output_dir / "uci_raw_signal_summary.csv", index=False)
    activity_summary.to_csv(output_dir / "uci_raw_activity_counts.csv", index=False)
    subject_summary.to_csv(output_dir / "uci_raw_subject_counts.csv", index=False)

    # --- Gràfic: acceleració total mitjana de cada activitat (només train) ---
    # Un subgràfic per eix (x, y, z). Dins de cada un, una corba per activitat: la mitjana
    # de totes les finestres d'aquella activitat, mostra a mostra.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    for axis_index, (ax, axis_name) in enumerate(zip(axes, AXES)):
        for activity_id, activity_name in sorted(label_names.items()):
            activity_windows = train_total_acc[train_y == activity_id, :, axis_index]
            if len(activity_windows):
                ax.plot(
                    np.arange(activity_windows.shape[1]) / 50,   # mostres -> segons (50 Hz)
                    activity_windows.mean(axis=0),
                    label=activity_name,
                )
        ax.set_title(f"total_acc {axis_name}")
        ax.set_xlabel("Time within window (s)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Acceleration (g)")
    axes[-1].legend(fontsize=7, loc="best")
    fig.suptitle("UCI HAR: mean total acceleration by activity (training split)")
    fig.tight_layout()
    fig.savefig(output_dir / "uci_raw_mean_signals.png", dpi=150)
    plt.close(fig)

    # --- Resum per pantalla ---
    print(f"UCI HAR root: {root}")
    print("Raw signal overview (50 Hz; windows are supplied pre-segmented):")
    print(signal_summary[["split", "signal", "axis", "windows",
                          "samples_per_window", "missing_values"]].to_string(index=False))
    print(f"Activities: {sorted(labels['activity'].tolist())}")
    print(f"Subjects: {subject_summary['subject'].nunique()}")
    print(f"Analysis files saved to {output_dir}")
    return signal_summary, activity_summary, subject_summary


def main():
    # Es poden canviar les carpetes d'entrada i de sortida des de la línia d'ordres
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/UCI HAR Dataset")
    parser.add_argument("--output-dir", default="results/week3/raw_analysis")
    args = parser.parse_args()
    analyze(project_path(args.data_dir), project_path(args.output_dir))


if __name__ == "__main__":
    main()
