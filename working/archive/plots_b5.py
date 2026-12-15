"""Gràfics de B5: resultats globals + matrius de confusió.

GENERA (a results/):
  b5_resultats_globals.png   barres de F1 macro: mida de finestra x features x model
  b5_confusio_w128.png       matriu de confusió de Random Forest, eixos vs magnituds
  b5_report_w128_eix.csv     precisió / recall / F1 per activitat (eixos)
  b5_report_w128_mag.csv     el mateix per a magnituds

GRÀFIC 1 (resultats globals)
  Llegeix results/ms_internal.csv (el que va generar models_motionsense.py).
  Cada grup de barres és una mida de finestra. Dins de cada grup hi ha 4 barres
  (eix/magnituds x RF/SVM). El tall vertical de cada barra és la desviació entre
  les 5 voltes del GroupKFold: si dues barres tenen talls que se solapen,
  la diferència no és clarament real. La línia de punts és el Dummy (el zero).

GRÀFIC 2 (matriu de confusió)
  Per què cal tornar a entrenar: ms_internal.csv només guarda mitjanes, no les
  prediccions. Aquí es fa cross_val_predict amb GroupKFold per persona: cada
  finestra és predita per un model que NO ha vist aquella persona. Així la matriu
  recull totes les finestres de MotionSense, amb persones noves.
  Com es llegeix: cada FILA és l'activitat real, cada COLUMNA el que ha dit el
  model. La cel·la (fila i, columna j) és el % de finestres reals de la classe i
  que s'han classificat com a j. La diagonal són els encerts (el recall de la
  classe); tot el que hi ha fora de la diagonal són confusions.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")  # guarda PNG sense necessitar finestra gràfica
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ["walking", "upstairs", "downstairs", "sitting", "standing"]


def grafic_globals(results):
    df = pd.read_csv(results / "ms_internal.csv")
    mides = sorted(df["window"].unique())
    combos = [("eix", "RandomForest", "#1f4e79", "Eixos · Random Forest"),
              ("eix", "SVM_RBF", "#7fb2e5", "Eixos · SVM"),
              ("mag", "RandomForest", "#c55a11", "Magnituds · Random Forest"),
              ("mag", "SVM_RBF", "#f4b183", "Magnituds · SVM")]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ample = 0.2
    x = np.arange(len(mides))
    for k, (feat, model, color, etiqueta) in enumerate(combos):
        vals, errs = [], []
        for w in mides:
            fila = df[(df.window == w) & (df.features == feat) & (df.model == model)].iloc[0]
            vals.append(fila.f1_macro)
            errs.append(fila.f1_macro_std)
        pos = x + (k - 1.5) * ample
        ax.bar(pos, vals, ample, yerr=errs, capsize=3, color=color, label=etiqueta)
        for p, v, e in zip(pos, vals, errs):
            ax.text(p, v + e + 0.012, f"{v:.2f}", ha="center", fontsize=8)  # per sobre de la barra d'error

    dummy = df[df.model == "Dummy"]["f1_macro"].mean()
    ax.axhline(dummy, color="gray", linestyle="--", linewidth=1)
    ax.text(-0.45, dummy + 0.012, f"Dummy ({dummy:.2f})", color="gray", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{w} lectures\n({w / 50:.2f} s)" for w in mides])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 macro (mitjana de 5 voltes)")
    ax.set_title("B5 · Rendiment dins de MotionSense amb persones noves (GroupKFold, 24 persones)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    ruta = results / "b5_resultats_globals.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print("Guardat", ruta)


def matrius_confusio(results, w=128):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    cv = GroupKFold(n_splits=5)

    for ax, (conjunt, sufix, titol) in zip(
            axes, [("eix", "", "Per eix (90 features)"), ("mag", "_mag", "Magnituds (30 features)")]):
        df = pd.read_csv(results / f"ms_features_w{w}{sufix}.csv")
        X = df.drop(columns=["activity", "subject"])
        y, groups = df["activity"], df["subject"]

        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1))])
        # cada finestra és predita per un model que no ha vist aquella persona
        y_pred = cross_val_predict(pipe, X, y, groups=groups, cv=cv)

        cm = confusion_matrix(y, y_pred, labels=CLASSES)
        cmn = cm / cm.sum(axis=1, keepdims=True)           # % per fila (recall)

        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{cmn[i, j] * 100:.0f}%", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=10)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=30, ha="right")
        ax.set_yticklabels([f"{c} (n={cm[i].sum()})" for i, c in enumerate(CLASSES)])
        ax.set_xlabel("Predit pel model")
        ax.set_ylabel("Activitat real")
        ax.set_title(titol)

        informe = pd.DataFrame(classification_report(y, y_pred, labels=CLASSES, output_dict=True)).T
        informe.round(3).to_csv(results / f"b5_report_w{w}_{conjunt}.csv")
        print(f"\n--- {titol}, finestra {w} ---")
        print(informe.loc[CLASSES + ["macro avg"], ["precision", "recall", "f1-score", "support"]].round(3))

    fig.suptitle(f"Matriu de confusió · Random Forest · finestra {w} · persones noves (GroupKFold)")
    fig.colorbar(im, ax=axes, fraction=0.025, label="% de la classe real")
    ruta = results / f"b5_confusio_w{w}.png"
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nGuardat", ruta)


if __name__ == "__main__":
    results = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    grafic_globals(results)
    matrius_confusio(results, w=128)
