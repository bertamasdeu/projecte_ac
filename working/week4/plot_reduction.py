"""
Figures de la reducció del train (data_reduction.py) i de com afecta a l'entrenament.

QUÈ GENERA (5 figures PNG + un resum de temps per pantalla):
  1. reduction_class_counts.png      Finestres per classe abans/després, separades per dataset.
  2. reduction_selection_example.png Un fitxer concret: quines finestres es queden (control del solapament).
  3. reduction_metrics.png           Accuracy i F1 macro: A complet, B class_weight, C reduït (std entre llavors).
  4. reduction_recalls.png           Recall per classe per a cada configuració (mireu upstairs i downstairs).
  5. reduction_confusion.png         Matriu de confusió (Random Forest) amb train complet, reduït i la diferència.

Aquest script reutilitza les funcions de data_reduction.py: han d'estar a la mateixa carpeta.
El test no es modifica: totes les configuracions s'avaluen sobre el mateix test.csv.
"""
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                  # sense finestra: només desa fitxers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from data_reduction import (LABEL_NAMES, META_COLS, add_group, make_models, overlap_fraction,
                          reduce_train, run_comparison)

CLASSES = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]
COLORS = {"A_complet": "#4c72b0", "B_class_weight": "#dd8452", "C_reduit": "#55a868"}
LABELS = {"A_complet": "A: train complet", "B_class_weight": "B: class_weight",
          "C_reduit": "C: train reduït"}


# ------------------------------------------------------ FIGURA 1: RECOMPTES
def plot_class_counts(train, reduced, out):
    """Barres apilades per classe (UCI + MotionSense), abans i després, amb el mateix eix Y."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (title, data) in zip(axes, (("Abans (train complet)", train), ("Després (train reduït)", reduced))):
        table = pd.crosstab(data["activity"], data["dataset"]).reindex(CLASSES)
        table.plot(kind="bar", stacked=True, ax=ax, color={"uci": "#4c72b0", "ms": "#dd8452"})
        for i, total in enumerate(table.sum(axis=1)):
            ax.text(i, total, str(total), ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Nombre de finestres")
    fig.suptitle("Finestres per classe i dataset (només train)")
    fig.tight_layout()
    fig.savefig(out / "reduction_class_counts.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------ FIGURA 2: EXEMPLE DE SELECCIÓ
def plot_selection(train, reduced, out):
    """
    Agafa el grup (fitxer o subjecte+activitat) amb més finestres i dibuixa quines se'n queden.
    Es veu que les finestres triades estan repartides i gairebé no són consecutives (= sense solapament).
    """
    group = train.groupby("group").size().idxmax()
    before = np.sort(train.loc[train["group"] == group, "window_index"].to_numpy())
    after = np.sort(reduced.loc[reduced["group"] == group, "window_index"].to_numpy())

    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.vlines(before, 0.55, 1.0, color="#4c72b0", lw=1)
    ax.vlines(after, 0.0, 0.45, color="#55a868", lw=1.5)
    ax.set_yticks([0.225, 0.775])
    ax.set_yticklabels([f"després ({len(after)})", f"abans ({len(before)})"])
    ax.set_xlabel("window_index (ordre temporal dins del grup)")
    ax.set_title(f"Selecció de finestres al grup {group}")
    fig.tight_layout()
    fig.savefig(out / "reduction_selection_example.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------ FIGURES 3 I 4: MÈTRIQUES
def summarize(results, column):
    """Mitjana i desviació per model i configuració (A i B tenen una sola execució: std = 0)."""
    g = results.groupby(["model", "config"])[column].agg(["mean", "std"]).fillna(0)
    return g


def plot_metrics(results, out):
    """Accuracy i F1 macro per model i configuració."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    models = list(results["model"].unique())
    width = 0.25
    for ax, metric in zip(axes, ("accuracy", "f1_macro")):
        s = summarize(results, metric)
        for k, config in enumerate(COLORS):
            means = [s.loc[(m, config), "mean"] for m in models]
            stds = [s.loc[(m, config), "std"] for m in models]
            bars = ax.bar(np.arange(len(models)) + (k - 1) * width, means, width,
                          yerr=stds, capsize=3, color=COLORS[config], label=LABELS[config])
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.25)
    lo = results[["accuracy", "f1_macro"]].min().min()
    axes[0].set_ylim(max(0, lo - 0.05), 1.0)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Efecte de la reducció sobre el mateix test")
    fig.tight_layout()
    fig.savefig(out / "reduction_metrics.png", dpi=150)
    plt.close(fig)


def plot_recalls(results, out):
    """Recall per classe: és on s'ha de veure si upstairs i downstairs milloren."""
    models = list(results["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.25
    for ax, model in zip(axes, models):
        for k, config in enumerate(COLORS):
            means, stds = [], []
            for c in CLASSES:
                s = summarize(results, f"recall_{c}")
                means.append(s.loc[(model, config), "mean"])
                stds.append(s.loc[(model, config), "std"])
            ax.bar(np.arange(len(CLASSES)) + (k - 1) * width, means, width,
                   yerr=stds, capsize=2, color=COLORS[config], label=LABELS[config])
        ax.set_xticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=30)
        ax.set_title(f"Recall per classe ({model})")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Recall")
    axes[0].set_ylim(max(0, results[[f"recall_{c}" for c in CLASSES]].min().min() - 0.05), 1.0)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "reduction_recalls.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------ FIGURA 5: MATRIUS DE CONFUSIÓ
def plot_confusion(train, reduced, test, feature_cols, out):
    """Random Forest amb train complet vs reduït (mateix test) i la diferència entre matrius."""
    mats = []
    for data in (train, reduced):
        model = make_models()["RF"]
        model.fit(data[feature_cols], data["label"])
        pred = model.predict(test[feature_cols])
        cm = confusion_matrix(test["label"], pred, labels=sorted(LABEL_NAMES))
        mats.append(cm / cm.sum(axis=1, keepdims=True))   # normalitzada per fila (= recall)
    diff = mats[1] - mats[0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = (("Train complet (A)", mats[0], "Blues", 0, 1),
              ("Train reduït (C)", mats[1], "Blues", 0, 1),
              ("Diferència C - A", diff, "RdBu", -0.1, 0.1))
    for ax, (title, mat, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(5)); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(5)); ax.set_yticklabels(CLASSES)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{mat[i, j]:+.2f}" if "Dif" in title else f"{mat[i, j]:.2f}",
                        ha="center", va="center", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Predit")
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes[0].set_ylabel("Real")
    fig.suptitle("Random Forest: matriu de confusió normalitzada per fila")
    fig.tight_layout()
    fig.savefig(out / "reduction_confusion.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------ TEMPS D'ENTRENAMENT
def training_time(train, reduced, feature_cols):
    """Temps d'ajust amb train complet vs reduït (una sola mesura, és orientatiu)."""
    print("\n== Temps d'entrenament (s) ==")
    for name in ("LR", "RF"):
        times = []
        for data in (train, reduced):
            model = make_models()[name]
            t0 = time.perf_counter()
            model.fit(data[feature_cols], data["label"])
            times.append(time.perf_counter() - t0)
        print(f"  {name}: complet {times[0]:.1f}s ({len(train)} finestres) | "
              f"reduït {times[1]:.1f}s ({len(reduced)} finestres)")


# ------------------------------------------------------ PROGRAMA PRINCIPAL
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default="data_work/common_dataset/split/train.csv")
    parser.add_argument("--test", default="data_work/common_dataset/split/test.csv")
    parser.add_argument("--output-dir", default="results/week4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=5)
    args = parser.parse_args()

    train = add_group(pd.read_csv(args.train))
    test = pd.read_csv(args.test)                        # el test no es modifica
    feature_cols = [c for c in train.columns if c not in META_COLS]
    reduced = reduce_train(train, args.seed)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Train: {len(train)} -> {len(reduced)} finestres")
    print(f"Solapament: {overlap_fraction(train):.1%} -> {overlap_fraction(reduced):.1%}")

    plot_class_counts(train, reduced, out)
    plot_selection(train, reduced, out)

    results, _ = run_comparison(train, test, feature_cols, args.n_seeds, args.seed)
    plot_metrics(results, out)
    plot_recalls(results, out)
    plot_confusion(train, reduced, test, feature_cols, out)
    training_time(train, reduced, feature_cols)

    print(f"\nFigures desades a {out}/")


if __name__ == "__main__":
    main()