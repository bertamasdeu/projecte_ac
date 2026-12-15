import glob, os, re
import numpy as np
import pandas as pd

UCI = "data/UCI HAR Dataset"            # <- ajusta
MS  = "data/A_DeviceMotion_data"        # <- ajusta

UCI_LABELS = {1:"walking", 2:"upstairs", 3:"downstairs",
              4:"sitting", 5:"standing", 6:"laying"}
MS_PREFIX  = {"wlk":"walking", "ups":"upstairs", "dws":"downstairs",
              "sit":"sitting", "std":"standing", "jog":"jogging"}

# ---------- carregar UCI (train) ----------
def load_sig(name):
    return np.loadtxt(f"{UCI}/train/Inertial Signals/{name}_train.txt")  # (7352, 128)

tx, ty, tz = (load_sig(f"total_acc_{a}") for a in "xyz")
y = np.loadtxt(f"{UCI}/train/y_train.txt", dtype=int)

# ---------- carregar MotionSense ----------
rows = []
for path in glob.glob(f"{MS}/*/sub_*.csv"):
    folder = os.path.basename(os.path.dirname(path))        # ex. 'sit_5'
    act, trial = folder.split("_")
    subj = int(re.findall(r"\d+", os.path.basename(path))[0])
    df = pd.read_csv(path)
    df["activity"] = MS_PREFIX[act]; df["trial"] = int(trial); df["subject"] = subj
    rows.append(df)
ms = pd.concat(rows, ignore_index=True)

# =====  COMPROVACIÓ 1: mòdul de la gravetat en seure  =====
uci_mag = np.sqrt(tx**2 + ty**2 + tz**2)[y == 4]
ms_sit  = ms[ms.activity == "sitting"]
ms_mag  = np.sqrt(ms_sit["gravity.x"]**2 + ms_sit["gravity.y"]**2 + ms_sit["gravity.z"]**2)
print("UCI total_acc  |a| sitting: mean %.3f  std %.3f" % (uci_mag.mean(), uci_mag.std()))
print("MS  gravity    |g| sitting: mean %.3f  std %.3f" % (ms_mag.mean(), ms_mag.std()))

# =====  COMPROVACIÓ 2: eix dominant per activitat  =====
uci_rows = []
for k, name in UCI_LABELS.items():
    m = y == k
    uci_rows.append([name, tx[m].mean(), ty[m].mean(), tz[m].mean()])
print("\nUCI: mitjana de total_acc per activitat")
print(pd.DataFrame(uci_rows, columns=["activity","x","y","z"]).round(3))

print("\nMotionSense: mitjana de gravity per activitat")
print(ms.groupby("activity")[["gravity.x","gravity.y","gravity.z"]].mean().round(3))

# =====  COMPROVACIÓ 3: longituds i nombre de finestres  =====
L = ms.groupby(["activity","trial","subject"]).size().rename("n").reset_index()
L["windows"] = np.where(L.n >= 128, (L.n - 128)//64 + 1, 0)
print("\nNombre de CSV:", len(L))
print("Lectures per CSV: min %d  mediana %d  max %d" % (L.n.min(), L.n.median(), L.n.max()))
print("Total lectures:", L.n.sum(), " | total finestres (128, pas 64):", L.windows.sum())
print(L.groupby("activity")["windows"].sum())