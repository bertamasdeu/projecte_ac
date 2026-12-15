"""
Exploració de les dades crues de MotionSense.

QUÈ FA:
  1. Busca les carpetes d'activitat de MotionSense (dws_1, jog_9, wlk_7...) i llegeix
     tots els CSV que contenen (un CSV per subjecte i prova).
  2. Per a cada CSV, apunta quantes lectures té i quants valors no són vàlids (resum per fitxer).
  3. Per a cada activitat i sensor, calcula la mitjana, la desviació estàndard, el mínim i el
     màxim de totes les lectures (resum per sensor). Els càlculs s'acumulen fitxer a fitxer
     perquè no cal tenir totes les dades a la memòria alhora.
  4. Desa els dos resums en CSV i dos gràfics: la durada dels enregistraments per activitat i el
     vector gravetat mitjà per activitat.

És només una exploració: no modifica les dades ni genera la base de dades per als models
(això ho fa build_common_dataset.py).
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sense finestra: els gràfics només es desen a fitxer, no es mostren per pantalla
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Arrel del projecte: tres carpetes per sobre d'aquest fitxer.
# Serveix per interpretar les rutes relatives (p. ex. "data/...") des de l'arrel del projecte,
# i no des de la carpeta on s'executi l'script.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Prefix de les carpetes de MotionSense -> nom de l'activitat
FOLDER_ACTIVITY = {
    "dws": "downstairs",
    "jog": "jogging",
    "sit": "sitting",
    "std": "standing",
    "ups": "upstairs",
    "wlk": "walking",
}

# Les 12 columnes de sensors de cada CSV de MotionSense
SENSOR_COLUMNS = [
    "attitude.roll", "attitude.pitch", "attitude.yaw",                 # orientació del mòbil
    "gravity.x", "gravity.y", "gravity.z",                             # vector gravetat
    "rotationRate.x", "rotationRate.y", "rotationRate.z",              # giroscopi
    "userAcceleration.x", "userAcceleration.y", "userAcceleration.z",  # acceleració sense gravetat
]

# Les carpetes d'activitat tenen noms com "wlk_7": prefix de l'activitat + número de prova
TRIAL_FOLDER = re.compile(r"^(dws|jog|sit|std|ups|wlk)_(\d+)$")


def project_path(path):
    """Si la ruta és relativa, la interpreta a partir de l'arrel del projecte."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def analyze(data_dir, output_dir):
    if not data_dir.is_dir():
        raise FileNotFoundError(f"MotionSense data directory not found: {data_dir}")

    # --- Pas 1: localitzar les carpetes d'activitat ---
    # Es busquen a qualsevol nivell de data_dir i es descarten les carpetes brossa "__MACOSX"
    trial_folders = [
        path for path in data_dir.rglob("*")
        if path.is_dir()
        and "__MACOSX" not in path.parts
        and TRIAL_FOLDER.fullmatch(path.name)
    ]
    if not trial_folders:
        raise FileNotFoundError(f"No MotionSense activity trial folders found under {data_dir}")

    file_rows = []        # una fila per CSV (resum per fitxer)
    aggregates = {}       # acumuladors estadístics per activitat (per al resum per sensor)
    found_columns = set() # columnes que s'han trobat realment als CSV

    # --- Pas 2: llegir cada CSV ---
    for trial_dir in sorted(trial_folders):
        match = TRIAL_FOLDER.fullmatch(trial_dir.name)
        prefix, trial_number = match.groups()   # p. ex. "wlk" i "7"
        activity = FOLDER_ACTIVITY[prefix]
        for csv_path in sorted(trial_dir.glob("sub_*.csv")):
            # El nom del fitxer és "sub_12.csv": el número és el subjecte
            subject_match = re.fullmatch(r"sub_(\d+)", csv_path.stem)
            if subject_match is None:
                continue
            subject = int(subject_match.group(1))
            frame = pd.read_csv(csv_path)

            # Comprovació: el CSV ha de tenir les 12 columnes de sensors
            missing_columns = set(SENSOR_COLUMNS) - set(frame.columns)
            if missing_columns:
                raise ValueError(
                    f"{csv_path} is missing sensor columns: {sorted(missing_columns)}"
                )

            values = frame[SENSOR_COLUMNS].to_numpy(dtype=float)
            finite = np.isfinite(values)   # True si el valor és un número vàlid (no NaN ni infinit)
            file_rows.append({
                "activity": activity,
                "trial": int(trial_number),
                "subject": subject,
                "file": str(csv_path.relative_to(data_dir)),
                "readings": len(frame),
                "missing_sensor_values": int((~finite).sum()),
            })

            # --- Acumuladors per activitat ---
            # En lloc de guardar totes les lectures, s'acumulen quatre quantitats per sensor
            # (suma, suma de quadrats, recompte, mínim i màxim). Amb això es pot calcular
            # després la mitjana i la desviació estàndard de totes les lectures de l'activitat.
            if activity not in aggregates:
                aggregates[activity] = {
                    "sum": np.zeros(len(SENSOR_COLUMNS)),
                    "sum_sq": np.zeros(len(SENSOR_COLUMNS)),
                    "count": np.zeros(len(SENSOR_COLUMNS), dtype=np.int64),
                    "min": np.full(len(SENSOR_COLUMNS), np.inf),
                    "max": np.full(len(SENSOR_COLUMNS), -np.inf),
                }
            stats = aggregates[activity]
            safe_values = np.where(finite, values, 0)   # els valors no vàlids no sumen res
            stats["sum"] += safe_values.sum(axis=0)
            stats["sum_sq"] += (safe_values ** 2).sum(axis=0)
            stats["count"] += finite.sum(axis=0)        # només es compten els valors vàlids
            stats["min"] = np.minimum(stats["min"], np.where(finite, values, np.inf).min(axis=0))
            stats["max"] = np.maximum(stats["max"], np.where(finite, values, -np.inf).max(axis=0))
            found_columns.update(frame.columns)

    file_summary = pd.DataFrame(file_rows)
    if file_summary.empty:
        raise FileNotFoundError(f"No sub_*.csv files found under {data_dir}")

    # --- Pas 3: convertir els acumuladors en estadístics per activitat i sensor ---
    sensor_rows = []
    for activity, stats in sorted(aggregates.items()):
        for index, sensor in enumerate(SENSOR_COLUMNS):
            count = int(stats["count"][index])
            mean = stats["sum"][index] / count if count else np.nan
            # Variància = mitjana dels quadrats - quadrat de la mitjana
            variance = stats["sum_sq"][index] / count - mean ** 2 if count else np.nan
            sensor_rows.append({
                "activity": activity,
                "sensor": sensor,
                "readings": count,
                # Valors absents = lectures totals de l'activitat - lectures vàlides d'aquest sensor
                "missing_values": int(
                    file_summary.loc[file_summary["activity"] == activity, "readings"].sum()
                    - count
                ),
                "mean": mean,
                # max(variància, 0) evita una arrel de número negatiu per errors d'arrodoniment
                "std": np.sqrt(max(variance, 0)) if count else np.nan,
                "min": stats["min"][index] if count else np.nan,
                "max": stats["max"][index] if count else np.nan,
            })
    sensor_summary = pd.DataFrame(sensor_rows)

    # --- Pas 4: desar els resums en CSV ---
    output_dir.mkdir(parents=True, exist_ok=True)
    file_summary.to_csv(output_dir / "motionsense_raw_file_summary.csv", index=False)
    sensor_summary.to_csv(output_dir / "motionsense_raw_sensor_summary.csv", index=False)

    # --- Gràfic 1: durada dels enregistraments (lectures per CSV) segons l'activitat ---
    # Cada caixa resumeix la durada dels CSV d'una activitat (sense mostrar els valors extrems)
    fig, ax = plt.subplots(figsize=(9, 5))
    activity_order = sorted(file_summary["activity"].unique())
    lengths = [
        file_summary.loc[file_summary["activity"] == activity, "readings"].to_numpy()
        for activity in activity_order
    ]
    ax.boxplot(lengths, tick_labels=activity_order, showfliers=False)
    ax.set_ylabel("Readings per participant/trial CSV")
    ax.set_title("MotionSense: raw recording lengths by activity")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "motionsense_raw_recording_lengths.png", dpi=150)
    plt.close(fig)

    # --- Gràfic 2: vector gravetat mitjà (components x, y, z) per activitat ---
    # La gravetat indica com de inclinat està el mòbil, per això canvia segons l'activitat
    gravity = sensor_summary[sensor_summary["sensor"].str.startswith("gravity.")]
    gravity_pivot = gravity.pivot(index="activity", columns="sensor", values="mean")
    ax = gravity_pivot.reindex(activity_order).plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Mean gravity component")
    ax.set_title("MotionSense: mean gravity vector components by activity")
    ax.grid(axis="y", alpha=0.25)
    ax.figure.tight_layout()
    ax.figure.savefig(output_dir / "motionsense_raw_gravity_by_activity.png", dpi=150)
    plt.close(ax.figure)

    # --- Resum per pantalla ---
    # El nombre de participants es treu del fitxer d'informació dels subjectes si existeix;
    # si no, es compten els subjectes diferents trobats als CSV.
    info_path = data_dir.parent / "MotionSense_data_subjects_info.csv"
    participant_count = (
        len(pd.read_csv(info_path)) if info_path.is_file()
        else file_summary["subject"].nunique()
    )
    print(f"MotionSense root: {data_dir}")
    print(f"Trial folders: {len(trial_folders)}; CSV recordings: {len(file_summary)}")
    print(f"Participants: {participant_count}; sensor columns: {len(SENSOR_COLUMNS)}")
    print("Readings by activity:")
    print(file_summary.groupby("activity")["readings"].sum().to_string())
    print(f"Observed columns: {sorted(found_columns)}")
    print(f"Analysis files saved to {output_dir}")
    return file_summary, sensor_summary


def main():
    # Es poden canviar les carpetes d'entrada i de sortida des de la línia d'ordres
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/A_DeviceMotion_data")
    parser.add_argument("--output-dir", default="results/week3/raw_analysis")
    args = parser.parse_args()
    analyze(project_path(args.data_dir), project_path(args.output_dir))


if __name__ == "__main__":
    main()
