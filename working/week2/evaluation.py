"""Funcions de validació per al projecte (Persona A).

Totes avaluen el mateix model amb el mateix scoring (accuracy i F1 macro)
i retornen un DataFrame amb una fila per fold.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (GroupKFold, KFold, LeaveOneGroupOut,
                                     cross_validate)

SCORING = {"accuracy": "accuracy", "f1_macro": "f1_macro"}


def _run_cv(model, X, y, groups, splits, scheme, n_jobs=-1):
    """Executa la validació creuada sobre una llista de (train_idx, test_idx)."""
    res = cross_validate(clone(model), X, y, cv=splits,
                         scoring=SCORING, n_jobs=n_jobs)
    rows = []
    for i, (tr, te) in enumerate(splits):
        # persones que apareixen alhora a train i a test (hauria de ser 0 si agrupem)
        shared = len(set(groups[tr]) & set(groups[te]))
        rows.append({
            "scheme": scheme,
            "fold": i,
            "test_subjects": ",".join(map(str, np.unique(groups[te]))),
            "n_test_subjects": len(np.unique(groups[te])),
            "n_test_windows": len(te),
            "subjects_in_both": shared,
            "accuracy": res["test_accuracy"][i],
            "f1_macro": res["test_f1_macro"][i],
        })
    return pd.DataFrame(rows)


def evaluate_random(model, X, y, groups, n_splits=5, seed=42, n_jobs=-1):
    """K-fold ALEATORI. Només com a contraexemple: barreja finestres de la
    mateixa persona entre train i test (fuga de dades)."""
    splits = list(KFold(n_splits=n_splits, shuffle=True,
                        random_state=seed).split(X, y))
    return _run_cv(model, X, y, groups, splits, f"random_kfold_{n_splits}", n_jobs)


def evaluate_groupkfold(model, X, y, groups, n_splits=5, n_jobs=-1):
    """GroupKFold: totes les finestres d'una persona van al mateix fold."""
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    df = _run_cv(model, X, y, groups, splits, f"groupkfold_{n_splits}", n_jobs)
    assert (df["subjects_in_both"] == 0).all(), "Fuga: persona a train i test!"
    return df


def evaluate_logo(model, X, y, groups, n_jobs=-1):
    """Leave-One-Group-Out (leave-one-person-out): un fold per persona."""
    splits = list(LeaveOneGroupOut().split(X, y, groups))
    df = _run_cv(model, X, y, groups, splits,
                 f"logo_{len(np.unique(groups))}", n_jobs)
    assert (df["subjects_in_both"] == 0).all(), "Fuga: persona a train i test!"
    return df


def summarize(df):
    """Mitjana i desviació d'accuracy i F1 macro per esquema."""
    return (df.groupby("scheme", sort=False)[["accuracy", "f1_macro"]]
              .agg(["mean", "std"]).round(4))