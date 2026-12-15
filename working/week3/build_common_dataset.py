"""
Construcció de la base de dades comuna UCI HAR + MotionSense.

QUÈ FA, EN 6 PASSOS:
  1. Llegeix UCI HAR (que ja ve tallat en finestres) i es queda amb 5 activitats.
  2. Llegeix MotionSense (CSV crus), el talla en finestres i es queda amb les mateixes 5 activitats.
  3. Converteix cada finestra en 6 "canals invariants" a l'orientació del mòbil
     (així no importa si el mòbil és a la cintura o a la butxaca).
  4. Calcula unes característiques estadístiques per finestra (per als models clàssics).
  5. Calcula pesos de balanceig (sense aplicar-los).
  6. Fa unes comprovacions, imprimeix un informe i desa dos fitxers:
     common_features.csv (la base de dades) i build_report.txt (l'informe).

NOTES IMPORTANTS:
  - Les dades es desen SENSE normalitzar.
  - Les finestres crues (X) només es fan servir en memòria per calcular les característiques
    i l'informe: no es desen a cap fitxer.
  - La funció normalize_per_dataset() és independent: no es crida des d'aquest script,
    està pensada per usar-la més endavant, durant l'entrenament.
  - L'script és autònom: només necessita numpy, pandas i scipy.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

# ---------------------------------------------------------------- CONSTANTS
FS = 50                      # freqüència de mostreig (Hz); és la mateixa als dos datasets
WINDOW, STEP = 128, 64       # finestra de 128 mostres (2,56 s) i pas de 64 (50% de solapament)

# Els 6 canals invariants que se n'obtenen de cada finestra:
#   a_v = acceleració vertical, a_h = acceleració horitzontal, a_mag = magnitud total
#   w_v = gir al voltant de la vertical, w_h = gir horitzontal, w_mag = magnitud total del gir
CHANNELS = ["a_v", "a_h", "a_mag", "w_v", "w_h", "w_mag"]

# Les 5 classes comunes als dos datasets (etiqueta comuna -> nom)
LABEL_NAMES = {0: "walking", 1: "upstairs", 2: "downstairs", 3: "sitting", 4: "standing"}
# Com es codifica cada classe a cada dataset (les classes que no hi són queden excloses):
UCI_TO_LABEL = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}                    # UCI: la 6 (LAYING) queda fora
MS_TO_LABEL = {"wlk": 0, "ups": 1, "dws": 2, "sit": 3, "std": 4}  # MotionSense: "jog" queda fora

# Les carpetes de MotionSense es diuen, per exemple, "wlk_7": prefix d'activitat + número de prova
TRIAL_FOLDER = re.compile(r"^(dws|jog|sit|std|ups|wlk)_(\d+)$")

# Columnes dels CSV de MotionSense que es fan servir
UACC = ["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]  # acceleració SENSE gravetat
ROT = ["rotationRate.x", "rotationRate.y", "rotationRate.z"]               # giroscopi
GRAV = ["gravity.x", "gravity.y", "gravity.z"]                             # vector gravetat

# Bandes de freqüència (Hz) per a l'energia espectral: (nom, mínim, màxim)
BANDS = [("0_1Hz", 0, 1), ("1_3Hz", 1, 3), ("3_6Hz", 3, 6), ("6_25Hz", 6, 25)]


# ------------------------------------------------------ PAS 3: CANALS INVARIANTS
def invariant_channels(acc, gyro, gravity):
    """
    Entrada: tres arrays (..., 3) amb l'acceleració, el giroscopi i la gravetat (x, y, z).
    Sortida: array (..., 6) amb [a_v, a_h, a_mag, w_v, w_h, w_mag], i la norma de la gravetat.

    Idea: la gravetat sempre apunta "cap avall". Si es projecta l'acceleració sobre aquesta
    direcció, s'obté el moviment vertical; el que sobra és el moviment horitzontal. Això no
    depèn de com estigui girat el mòbil. El mateix es fa amb el giroscopi.
    """
    # Comprovació: no es permeten valors no vàlids; mai s'inventen valors, és millor aturar-se
    for name, values in (("acceleració", acc), ("giroscopi", gyro), ("gravetat", gravity)):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} conté NaN/inf")
    g_norm = np.linalg.norm(gravity, axis=-1)                 # longitud del vector gravetat (≈ 1 g)
    if np.any(g_norm == 0):
        raise ValueError("Un vector de gravetat nul no defineix cap direcció")
    g_hat = gravity / g_norm[..., None]                       # vector unitari que apunta "cap avall"

    # Acceleració
    a_v = np.sum(acc * g_hat, axis=-1)                        # producte escalar = component vertical
    a_h = np.linalg.norm(acc - a_v[..., None] * g_hat, axis=-1)  # el que queda = magnitud horitzontal
    a_mag = np.linalg.norm(acc, axis=-1)                      # magnitud total

    # Giroscopi (mateix càlcul)
    w_v = np.sum(gyro * g_hat, axis=-1)
    w_h = np.linalg.norm(gyro - w_v[..., None] * g_hat, axis=-1)
    w_mag = np.linalg.norm(gyro, axis=-1)

    channels = np.stack([a_v, a_h, a_mag, w_v, w_h, w_mag], axis=-1)
    return channels.astype(np.float32), g_norm


# ------------------------------------------------------ PAS 1: LLEGIR UCI HAR
def find_uci_root(path):
    """
    Troba la carpeta que conté train/ i test/ (pot haver-hi carpetes intermèdies).
    Es descarten les carpetes brossa "__MACOSX" que crea macOS.
    """
    if (path / "train").is_dir() and (path / "test").is_dir():
        return path
    for train_dir in path.rglob("train"):
        if (train_dir.parent / "test").is_dir() and "__MACOSX" not in train_dir.parts:
            return train_dir.parent
    raise FileNotFoundError(f"No s'han trobat train/ i test/ dins de {path}")


def load_uci(data_dir):
    """
    UCI ja ve en finestres (N, 128, 9). Ordre dels 9 canals: total_acc, body_acc, body_gyro
    (cadascun amb els eixos x, y, z).

    Retorna: els canals invariants (N, 128, 6), la taula de metadades (una fila per finestra)
    i la norma de la gravetat de cada mostra (per a les comprovacions de l'informe).
    """
    root = find_uci_root(Path(data_dir))

    X_parts, meta_parts, gravity_parts = [], [], []
    # Es llegeixen les dues particions originals i s'ajunten; la partició d'origen es guarda
    # a la columna "uci_original_split" per poder-la fer servir després a split_train_test.py
    for split in ("train", "test"):
        folder = root / split
        # Es llegeixen els 9 fitxers (3 senyals x 3 eixos); cadascun és (N finestres, 128 mostres)
        columns = []
        for name in ("total_acc", "body_acc", "body_gyro"):
            for axis in "xyz":
                path = folder / "Inertial Signals" / f"{name}_{axis}_{split}.txt"
                columns.append(pd.read_csv(path, sep=r"\s+", header=None).to_numpy())
        signals = np.stack(columns, axis=-1)                             # (N, 128, 9)
        activity_id = np.loadtxt(folder / f"y_{split}.txt", dtype=int)       # activitat de cada finestra
        subject = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)     # subjecte de cada finestra

        # Es filtren les finestres: només es mantenen les 5 classes comunes
        keep = np.isin(activity_id, list(UCI_TO_LABEL))
        signals, activity_id, subject = signals[keep], activity_id[keep], subject[keep]
        original_index = np.flatnonzero(keep)             # posició de la finestra al fitxer original

        total_acc, body_acc, body_gyro = signals[..., 0:3], signals[..., 3:6], signals[..., 6:9]
        # UCI no dóna la gravetat directament: s'obté restant a l'acceleració total la que no en té
        gravity = total_acc - body_acc
        X, g_norm = invariant_channels(body_acc, body_gyro, gravity)

        # Metadades: una fila per finestra
        labels = np.array([UCI_TO_LABEL[a] for a in activity_id])
        meta_parts.append(pd.DataFrame({
            "dataset": "uci",
            "subject_global": [f"uci_{s}" for s in subject],   # identificador únic de subjecte entre datasets
            "activity": [LABEL_NAMES[l] for l in labels],
            "label": labels,
            "uci_original_split": split,
            "source_file": np.nan,                             # només té sentit a MotionSense
            "window_index": original_index,
        }))
        X_parts.append(X)
        gravity_parts.append(g_norm.ravel())
    return np.concatenate(X_parts), pd.concat(meta_parts, ignore_index=True), np.concatenate(gravity_parts)


# ------------------------------------------------------ PAS 2: LLEGIR MOTIONSENSE
def make_windows(signal, size=WINDOW, step=STEP):
    """
    Talla un senyal (T, C) en finestres (N, size, C). El tros final incomplet es descarta.
    Exemple amb size=128 i step=64: finestres que comencen a les mostres 0, 64, 128...
    """
    starts = range(0, len(signal) - size + 1, step)
    if len(starts) == 0:
        return np.empty((0, size, signal.shape[1]))
    return np.stack([signal[s:s + size] for s in starts])


def load_motionsense(data_dir):
    """
    Cada CSV (un subjecte, una prova) es talla per separat, així cap finestra creua dos fitxers.

    Retorna: els canals invariants (N, 128, 6), la taula de metadades (una fila per finestra),
    la norma de la gravetat, el nombre de CSV llegits i el total de finestres de TOTES les
    activitats (aquests dos últims són per a les comprovacions de l'informe).
    """
    # Es busquen tots els CSV "sub_*.csv" que són dins d'una carpeta d'activitat (tipus "wlk_7")
    files = sorted(
        p for p in Path(data_dir).rglob("sub_*.csv")
        if "__MACOSX" not in p.parts and TRIAL_FOLDER.fullmatch(p.parent.name)
    )
    if not files:
        raise FileNotFoundError(f"No s'han trobat CSV sub_*.csv a {data_dir}")

    X_parts, meta_parts, gravity_parts = [], [], []
    total_windows = 0                                    # finestres de TOTES les activitats (per comprovar)
    for path in files:
        prefix = path.parent.name.split("_")[0]          # la carpeta es diu p. ex. "wlk_7" -> "wlk"
        subject = int(path.stem.split("_")[1])           # el fitxer es diu "sub_12.csv" -> 12
        frame = pd.read_csv(path)
        windows = make_windows(frame[UACC + ROT + GRAV].to_numpy(dtype=float))   # (N, 128, 9)
        total_windows += len(windows)

        # Les activitats que no són a les 5 classes comunes ("jog") queden fora,
        # igual que els fitxers massa curts per fer-hi cap finestra
        if prefix not in MS_TO_LABEL or len(windows) == 0:
            continue
        X, g_norm = invariant_channels(windows[..., 0:3], windows[..., 3:6], windows[..., 6:9])
        label = MS_TO_LABEL[prefix]
        n = len(windows)
        # Metadades: una fila per finestra
        meta_parts.append(pd.DataFrame({
            "dataset": "ms",
            "subject_global": f"ms_{subject}",            # identificador únic de subjecte entre datasets
            "activity": LABEL_NAMES[label],
            "label": label,
            "uci_original_split": np.nan,                 # només té sentit a UCI
            "source_file": f"{path.parent.name}/{path.name}",
            "window_index": np.arange(n),                 # posició de la finestra dins del seu CSV
        }))
        X_parts.append(X)
        gravity_parts.append(g_norm.ravel())
    return (np.concatenate(X_parts), pd.concat(meta_parts, ignore_index=True),
            np.concatenate(gravity_parts), len(files), total_windows)


# ------------------------------------------------------ PAS 4: CARACTERÍSTIQUES
def extract_features(X):
    """
    X: (N, 128, 6). Sortida: taula (N, 98) amb 16 característiques per canal + 2 correlacions.
    Es calcula IGUAL per als dos datasets.

    Per a cada canal es calculen:
      - 11 característiques temporals (mitjana, desviació, mínim, màxim, rang, MAD, IQR,
        asimetria, curtosi, energia i canvis de signe),
      - la freqüència dominant,
      - l'energia espectral en 4 bandes de freqüència.
    """
    X = X.astype(np.float64)                          # càlculs en doble precisió (X ve en float32)
    freqs = np.fft.rfftfreq(WINDOW, d=1 / FS)         # freqüència (Hz) de cada punt de la FFT
    cols = {}
    for c, ch in enumerate(CHANNELS):
        x = X[:, :, c].astype(np.float64)             # (N, 128): un canal, totes les finestres
        centered = x - x.mean(axis=1, keepdims=True)  # el mateix senyal sense la mitjana
        median = np.median(x, axis=1)
        q25, q75 = np.quantile(x, [0.25, 0.75], axis=1)

        # --- Característiques temporals ---
        cols[f"{ch}_mean"] = x.mean(axis=1)
        cols[f"{ch}_std"] = x.std(axis=1)
        cols[f"{ch}_min"] = x.min(axis=1)
        cols[f"{ch}_max"] = x.max(axis=1)
        cols[f"{ch}_range"] = x.max(axis=1) - x.min(axis=1)
        cols[f"{ch}_mad"] = np.median(np.abs(x - median[:, None]), axis=1)   # desviació absoluta mediana
        cols[f"{ch}_iqr"] = q75 - q25                                          # rang interquartílic
        cols[f"{ch}_skewness"] = skew(x, axis=1, bias=False)                   # asimetria (estimador corregit)
        cols[f"{ch}_kurtosis"] = kurtosis(x, axis=1, fisher=True, bias=False)  # curtosi excés (estimador corregit)
        cols[f"{ch}_energy"] = np.mean(x ** 2, axis=1)                         # energia = mitjana del quadrat
        cols[f"{ch}_zero_crossings"] = np.sum(centered[:, 1:] * centered[:, :-1] < 0, axis=1)  # canvis de signe

        # --- Característiques de freqüència (FFT) ---
        power = np.abs(np.fft.rfft(centered, axis=1)) ** 2 / WINDOW            # potència per freqüència
        dominant = freqs[1:][power[:, 1:].argmax(axis=1)]                     # freqüència amb més potència (sense la 0)
        cols[f"{ch}_dominant_frequency"] = np.where(power[:, 1:].max(axis=1) > 0, dominant, 0.0)
        # Energia total dins de cada banda de freqüència
        for band_name, low, high in BANDS:
            mask = (freqs >= low) & (freqs < high)
            cols[f"{ch}_spectral_energy_{band_name}"] = power[:, mask].sum(axis=1)

    # --- Correlació entre vertical i horitzontal (acceleració: canals 0 i 1; giroscopi: 3 i 4) ---
    for name, i, j in (("a_v_a_h_correlation", 0, 1), ("w_v_w_h_correlation", 3, 4)):
        a = X[:, :, i] - X[:, :, i].mean(axis=1, keepdims=True)
        b = X[:, :, j] - X[:, :, j].mean(axis=1, keepdims=True)
        denom = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            cols[name] = (a * b).sum(axis=1) / denom       # si denom=0 surt NaN (no s'inventa res)

    # Ordre fix de les columnes: primer les temporals (canal a canal), després les espectrals, després les correlacions
    temporal = ("mean", "std", "min", "max", "range", "mad", "iqr", "skewness", "kurtosis",
                "energy", "zero_crossings", "dominant_frequency")
    order = [f"{ch}_{f}" for ch in CHANNELS for f in temporal]
    order += [f"{ch}_spectral_energy_{b}" for ch in CHANNELS for b, _, _ in BANDS]
    order += ["a_v_a_h_correlation", "w_v_w_h_correlation"]
    return pd.DataFrame(cols)[order]


# ------------------------------------------------------ PAS 5: PESOS
def add_weights(meta):
    """
    Pesos inversos a la freqüència. Es CALCULEN però no s'apliquen enlloc.
    (A split_train_test.py es tornen a calcular només amb les dades d'entrenament.)
      w_class   : compensa que hi hagi classes més rares que d'altres
      w_dataset : compensa que un dataset tingui menys finestres que l'altre
      w_both    : producte dels dos anteriors
    """
    meta = meta.copy()
    n = len(meta)
    class_count = meta["label"].value_counts()
    dataset_count = meta["dataset"].value_counts()
    meta["w_class"] = meta["label"].map(lambda l: n / class_count[l])           # classe rara -> pes alt
    meta["w_dataset"] = meta["dataset"].map(lambda d: n / dataset_count[d])     # dataset petit -> pes alt
    meta["w_both"] = meta["w_class"] * meta["w_dataset"]
    return meta


# ------------------------------------------------------ NORMALITZACIÓ (funció a part)
def normalize_per_dataset(X, dataset_col):
    """
    Z-score (resta la mitjana i divideix per la desviació) per canal/columna i PER DATASET.
    X: (N, característiques) o (N, 128, canals). dataset_col: un valor ('uci'/'ms') per fila.
    IMPORTANT: s'ha de cridar només amb les files d'entrenament (o dins de cada fold) per no
    filtrar informació del test.
    """
    X = np.asarray(X, dtype=np.float64)
    dataset_col = np.asarray(dataset_col)
    out = np.empty_like(X)
    for d in np.unique(dataset_col):
        rows = dataset_col == d
        flat = X[rows].reshape(-1, X.shape[-1])       # s'aplanen temps i finestres: una columna per canal
        mean, std = flat.mean(axis=0), flat.std(axis=0)
        std = np.where(std == 0, 1.0, std)            # si una columna és constant, s'evita dividir per 0
        out[rows] = (X[rows] - mean) / std
    return out


# ------------------------------------------------------ PAS 6: INFORME
def make_report(X, features, meta, gravity, ms_files, ms_total_windows):
    """Genera el text de l'informe amb les comprovacions de qualitat de la base de dades."""
    lines = []
    out = lines.append

    # 1. Quantes finestres hi ha de cada classe a cada dataset, i si hi ha molt desbalanç
    out("== Finestres per dataset i classe ==")
    table = pd.crosstab(meta["dataset"], meta["activity"])
    out(table.to_string())
    for d, row in table.iterrows():
        ratio = row.max() / row.min()
        out(f"  Desbalanç {d}: max/min = {ratio:.2f}" + ("  <-- AVÍS (gran)" if ratio >= 2 else ""))

    # 2. Quants subjectes hi ha i quantes finestres aporta cada un
    out("\n== Subjectes i finestres per subjecte ==")
    per_subject = meta.groupby(["dataset", "subject_global"]).size()
    out(per_subject.groupby("dataset").agg(["count", "min", "median", "max"]).to_string())

    # 3. Valors no vàlids (no n'hi hauria d'haver cap)
    out("\n== NaN / inf ==")
    out(f"  X: {int((~np.isfinite(X)).sum())}   característiques: {int(features.isna().sum().sum())}")

    # 4. La gravetat mesurada ha de valer aproximadament 1 g
    out("\n== Norma de la gravetat (ha de ser ≈ 1 g) ==")
    for d in ("uci", "ms"):
        g = gravity[d]
        out(f"  {d}: {g.mean():.4f} ± {g.std():.4f}  " + ("OK" if abs(g.mean() - 1) < 0.05 else "REVISAR"))

    # 5. Amb el mòbil quiet, l'acceleració vertical mitjana ha de ser gairebé zero
    out("\n== Mitjana d'a_v a les classes estàtiques (ha de ser ≈ 0) ==")
    for d in ("uci", "ms"):
        for act in ("sitting", "standing"):
            m = (meta["dataset"] == d) & (meta["activity"] == act)
            v = X[m.to_numpy(), :, 0].mean()
            out(f"  {d}/{act}: {v:.4f}  " + ("OK" if abs(v) < 0.1 else "REVISAR"))

    # 6. Comprovació que s'han llegit totes les dades de MotionSense esperades
    out("\n== MotionSense ==")
    out(f"  CSV llegits: {ms_files} (esperats 360)  " + ("OK" if ms_files == 360 else "REVISAR"))
    out(f"  Finestres (totes les activitats): {ms_total_windows} (esperades 21539)  "
        + ("OK" if ms_total_windows == 21539 else "REVISAR"))

    # 7. Domain shift: es compara, per a cada activitat i canal, la distribució d'UCI amb la de MotionSense.
    #    Es marca amb *** quan les diferències són grans.
    out("\n== Domain shift: mitjana i std per dataset x activitat x canal ==")
    out("   (marcat amb *** si la mitjana difereix >= 1 std agrupada, o les std difereixen >= 2 vegades)")
    rows = []
    for act in LABEL_NAMES.values():
        for c, ch in enumerate(CHANNELS):
            stats = {}
            for d in ("uci", "ms"):
                m = ((meta["dataset"] == d) & (meta["activity"] == act)).to_numpy()
                v = X[m][:, :, c].ravel()
                stats[d] = (v.mean(), v.std())
            (mu, su), (mm, sm) = stats["uci"], stats["ms"]
            pooled = np.sqrt((su ** 2 + sm ** 2) / 2)                    # desviació agrupada dels dos datasets
            effect = abs(mu - mm) / pooled if pooled > 0 else 0.0        # diferència de mitjanes en unitats de desviació
            ratio = max(su, sm) / max(min(su, sm), 1e-12)                # quantes vegades és més gran una std que l'altra
            rows.append({"activity": act, "channel": ch, "uci_mean": mu, "uci_std": su,
                         "ms_mean": mm, "ms_std": sm, "shift": "***" if (effect >= 1 or ratio >= 2) else ""})
    out(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return "\n".join(lines)


# ------------------------------------------------------ PROGRAMA PRINCIPAL
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uci-data", default="data/UCI HAR Dataset")
    parser.add_argument("--motionsense-data", default="data/A_DeviceMotion_data")
    parser.add_argument("--output-dir", default="data_work/common_dataset")
    args = parser.parse_args()

    # Passos 1 i 2. Carregar els dos datasets (ja amb canals invariants)
    X_uci, meta_uci, g_uci = load_uci(args.uci_data)
    X_ms, meta_ms, g_ms, ms_files, ms_total = load_motionsense(args.motionsense_data)

    # Ajuntar-los en una sola base
    X = np.concatenate([X_uci, X_ms])                       # (N, 128, 6)
    meta = pd.concat([meta_uci, meta_ms], ignore_index=True)
    meta = add_weights(meta)                                # Pas 5: pesos (després d'haver filtrat les classes)
    features = extract_features(X)                          # Pas 4: característiques

    # Pas 6. Informe i desat dels fitxers
    report = make_report(X, features, meta, {"uci": g_uci, "ms": g_ms}, ms_files, ms_total)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "build_report.txt").write_text(report + "\n", encoding="utf-8")
    # La base de dades final: característiques + metadades, una fila per finestra
    pd.concat([features, meta], axis=1).to_csv(out / "common_features.csv", index=False)
    print(report)
    print(f"\nDesat a {out}/ : common_features.csv, build_report.txt")


if __name__ == "__main__":
    main()