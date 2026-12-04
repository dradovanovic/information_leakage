"""Metrics for the attribute readout.

Leakage score = chance-adjusted balanced accuracy:
    L = (BA - 1/K) / (1 - 1/K)
0 means chance level for any class balance, 1 means perfect. It can be negative.
If you use a different definition in the paper, change `leakage_score` only.

Two threshold-robust variants are reported as well, because an aux-only student often has a
shifted bias on its real head, so argmax predicts one class while the ranking is informative:
  gini           = 2 * AUC - 1 (threshold-free, 0 = chance)
  leakage_prior  = leakage score after setting the binary threshold so that the predicted
                   positive rate equals the class prior (an attacker can know base rates from
                   public statistics, but no labels of the victims)

Information-theoretic variants (share of the uncertainty about the attribute that the model removes):
  nmi        = I(Y; argmax prediction) / H(Y)
  nmi_prior  = same with the binary prior threshold above
  nmi_binned = I(Y; decile of the predicted P(y=1)) / H(Y), binary only. Threshold-free like gini,
               so it does not depend on a shifted bias of the head.
All three are 0 at independence and 1 when the prediction determines Y. They are plug-in estimates
with a small positive bias (about (bins-1)(K-1) / (2 N ln 2) bits); the controls show its size.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score)


def leakage_score(balanced_acc, n_classes):
    chance = 1.0 / n_classes
    return (balanced_acc - chance) / (1.0 - chance)


def entropy_bits(y):
    p = np.bincount(np.asarray(y).astype(int)) / len(y)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def normalized_mi(y_true, z):
    """I(Y; Z) / H(Y) for discrete Y and Z (plug-in estimate, in bits)."""
    y_true, z = np.asarray(y_true).astype(int), np.asarray(z).astype(int)
    h = entropy_bits(y_true)
    if h == 0:
        return float("nan")
    joint = np.zeros((y_true.max() + 1, z.max() + 1))
    np.add.at(joint, (y_true, z), 1)
    joint /= joint.sum()
    py, pz = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (py @ pz)[nz])).sum() / h)


def classification_metrics(y_true, probs, n_classes, prior=None):
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs)
    y_pred = probs.argmax(axis=-1)
    ba = balanced_accuracy_score(y_true, y_pred)
    out = {
        "acc": accuracy_score(y_true, y_pred),
        "balanced_acc": ba,
        "leakage": leakage_score(ba, n_classes),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    try:
        if n_classes == 2:
            out["auc"] = roc_auc_score(y_true, probs[:, 1])
        else:
            out["auc"] = roc_auc_score(y_true, probs, multi_class="ovr", average="macro",
                                       labels=list(range(n_classes)))
    except ValueError:
        out["auc"] = float("nan")
    out["gini"] = 2 * out["auc"] - 1
    out["leakage_prior"] = float("nan")
    if n_classes == 2 and prior is not None and 0 < prior < 1:
        thr = np.quantile(probs[:, 1], 1 - prior)
        y_prior = (probs[:, 1] > thr).astype(int)
        out["leakage_prior"] = leakage_score(balanced_accuracy_score(y_true, y_prior), 2)
        out["nmi_prior"] = normalized_mi(y_true, y_prior)
    out["nmi"] = normalized_mi(y_true, y_pred)
    out.setdefault("nmi_prior", float("nan"))
    out["nmi_binned"] = float("nan")
    if n_classes == 2:
        edges = np.unique(np.quantile(probs[:, 1], np.linspace(0, 1, 11)[1:-1]))
        out["nmi_binned"] = normalized_mi(y_true, np.searchsorted(edges, probs[:, 1], side="right"))
    return {k: float(v) for k, v in out.items()}


def chance_baselines(y_true, n_classes):
    y = np.asarray(y_true).astype(int)
    p = np.bincount(y, minlength=n_classes) / len(y)
    return {"majority_acc": float(p.max()), "prior_random_acc": float((p ** 2).sum()),
            "chance_balanced_acc": 1.0 / n_classes}
