"""B5 - Models només amb MotionSense (el "sostre" del dataset dins el seu domini).

PREGUNTA QUE RESPON: si entrenem i provem DINS de MotionSense, però amb
persones que el model no ha vist mai, quina precisió podem aconseguir?
Això és el millor que es pot esperar; després, quan canviem de domini
(UCI -> MotionSense, a B6), el resultat serà pitjor i aquest número
servirà per saber QUANT pitjor.

QUÈ COMPARA (3 x 2 x 3 = 18 combinacions):
  - Mida de finestra: 64, 128, 256       (els CSV de B4)
  - Conjunt de features: "eix" (90) o "mag" (30)   (els CSV de B3/B4)
  - Model: Random Forest, SVM (kernel RBF) i un "Dummy" de referència

EL DUMMY: un "model" que sempre diu la classe més freqüent. No aprèn res.
Serveix per saber quin és el 'zero': si un model real no el supera clarament,
no ha après res útil.

COM S'AVALUA (el punt delicat, i el que demana el profe):
  GroupKFold amb groups = persona (24 persones). Es divideixen les 24 persones
  en 5 grups; a cada volta, 4 grups entrenen i el grup restant (persones
  completament noves) prova. MAI hi ha una persona al train i al test alhora.
  Per què: les finestres se solapen (50%) i una mateixa persona en genera
  moltes de molt semblants. Si repartíssim les finestres a l'atzar, el test
  contindria gairebé les mateixes seqüències que el train i la precisió
  seria falsament alta: mediria memòria, no generalització.

MÈTRIQUES:
  - accuracy: % de finestres ben classificades.
  - F1 macro: mitjana del F1 de cada classe, tractant-les totes per igual. És
    millor que l'accuracy quan les classes estan desequilibrades (a MotionSense
    seure, estar dret i caminar tenen el doble de finestres que les altres).
  Es guarda la mitjana de les 5 voltes i la desviació (com varia segons quines
  persones toquen al test).

PIPELINE: StandardScaler + model. L'escalat s'ajusta DINS de cada volta només
amb el train, així el test no es "cola" a l'escalat (data leakage).

SORTIDA: results/ms_internal.csv
"""
from pathlib import Path
import sys
import time

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MIDES = [64, 128, 256]
CONJUNTS = {"eix": "", "mag": "_mag"}   # nom -> sufix del CSV
N_FOLDS = 5


def models():
    """Els models a comparar. random_state fix perquè sigui reproduïble."""
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=0),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, gamma="scale"),
    }


def carrega(results, w, sufix):
    """Llegeix un CSV de features i separa X (features), y (activitat) i groups (persona)."""
    df = pd.read_csv(results / f"ms_features_w{w}{sufix}.csv")
    X = df.drop(columns=["activity", "subject"])
    return X, df["activity"], df["subject"]


def run(results="results"):
    results = Path(results)
    cv = GroupKFold(n_splits=N_FOLDS)
    files = []

    for w in MIDES:
        for conjunt, sufix in CONJUNTS.items():
            X, y, groups = carrega(results, w, sufix)
            for nom, model in models().items():
                t0 = time.time()
                pipe = Pipeline([("scaler", StandardScaler()), ("clf", model)])
                # groups=persona -> cap persona surt al train i al test alhora
                r = cross_validate(pipe, X, y, groups=groups, cv=cv,
                                   scoring=["accuracy", "f1_macro"], n_jobs=-1)
                files.append({
                    "window": w, "features": conjunt, "n_features": X.shape[1],
                    "model": nom,
                    "accuracy": r["test_accuracy"].mean(),
                    "accuracy_std": r["test_accuracy"].std(),
                    "f1_macro": r["test_f1_macro"].mean(),
                    "f1_macro_std": r["test_f1_macro"].std(),
                })
                print(f"w={w:3d} {conjunt}  {nom:12s} acc={files[-1]['accuracy']:.3f} "
                      f"f1={files[-1]['f1_macro']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
                # es guarda a cada pas: si s'atura, no es perd el que ja s'ha fet
                pd.DataFrame(files).to_csv(results / "ms_internal.csv", index=False)

    df = pd.DataFrame(files)
    print("\nF1 macro (files = finestra + features, columnes = model):")
    print(df.pivot_table(index=["window", "features"], columns="model",
                         values="f1_macro").round(3))
    print("\nGuardat a", results / "ms_internal.csv")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "results")
