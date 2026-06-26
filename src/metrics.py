"""
Evaluation metrics for landslide segmentation.

Every public function accepts **numpy arrays** of integer class labels:
    pred  — predicted labels, shape ``(N, H, W)``
    label — ground-truth labels, shape ``(N, H, W)``

Edge cases (division by zero, empty masks) are handled gracefully:
values default to ``0.0`` when undefined.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def compute_confusion_matrix(
    pred: np.ndarray,
    label: np.ndarray,
    n_classes: int = 2,
) -> Dict[str, np.ndarray]:
    """Per-class true positives, true negatives, false positives, false negatives.

    Parameters
    ----------
    pred : np.ndarray
        Predicted class labels of shape ``(N, H, W)``.
    label : np.ndarray
        Ground-truth class labels of shape ``(N, H, W)``.
    n_classes : int
        Number of classes.  Default ``2``.

    Returns
    -------
    dict
        Keys ``'tp'``, ``'tn'``, ``'fp'``, ``'fn'`` each mapping to a
        1-D ``np.ndarray`` of length *n_classes*.
    """
    pred_flat = pred.ravel()
    label_flat = label.ravel()
    total = pred_flat.size

    tp = np.zeros(n_classes, dtype=np.float64)
    tn = np.zeros(n_classes, dtype=np.float64)
    fp = np.zeros(n_classes, dtype=np.float64)
    fn = np.zeros(n_classes, dtype=np.float64)

    for c in range(n_classes):
        pred_c = pred_flat == c
        label_c = label_flat == c
        tp[c] = np.sum(pred_c & label_c)
        fp[c] = np.sum(pred_c & ~label_c)
        fn[c] = np.sum(~pred_c & label_c)
        tn[c] = total - tp[c] - fp[c] - fn[c]

    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


# ---------------------------------------------------------------------------
# Pixel accuracy
# ---------------------------------------------------------------------------

def compute_pixel_accuracy(pred: np.ndarray, label: np.ndarray) -> float:
    """Overall pixel accuracy (fraction of correctly classified pixels).

    Parameters
    ----------
    pred, label : np.ndarray
        Integer class-label arrays of shape ``(N, H, W)``.

    Returns
    -------
    float
        Pixel accuracy in ``[0, 1]``, or ``0.0`` if the arrays are empty.
    """
    total = label.size
    if total == 0:
        return 0.0
    correct = np.sum(pred == label)
    return float(correct / total)


def compute_mean_pixel_accuracy(
    pred: np.ndarray,
    label: np.ndarray,
    n_classes: int = 2,
) -> float:
    """Mean per-class pixel accuracy.

    For each class *c* the accuracy is ``TP_c / (TP_c + FN_c)``.
    Classes that do not appear in ``label`` are excluded from the mean.

    Parameters
    ----------
    pred, label : np.ndarray
        Integer class-label arrays of shape ``(N, H, W)``.
    n_classes : int
        Number of classes.  Default ``2``.

    Returns
    -------
    float
        Mean per-class accuracy, or ``0.0`` if no valid classes exist.
    """
    cm = compute_confusion_matrix(pred, label, n_classes)
    per_class_acc = []
    for c in range(n_classes):
        denom = cm["tp"][c] + cm["fn"][c]
        if denom > 0:
            per_class_acc.append(cm["tp"][c] / denom)
    if len(per_class_acc) == 0:
        return 0.0
    return float(np.mean(per_class_acc))


# ---------------------------------------------------------------------------
# Intersection over Union
# ---------------------------------------------------------------------------

def compute_iou(
    pred: np.ndarray,
    label: np.ndarray,
    n_classes: int = 2,
) -> Dict[str, Any]:
    """Per-class IoU and mean IoU.

    Parameters
    ----------
    pred, label : np.ndarray
        Integer class-label arrays of shape ``(N, H, W)``.
    n_classes : int
        Number of classes.  Default ``2``.

    Returns
    -------
    dict
        ``'per_class_iou'`` — list of per-class IoU values (``0.0`` when
        undefined), ``'mean_iou'`` — mean over classes present in the
        ground truth.
    """
    cm = compute_confusion_matrix(pred, label, n_classes)
    per_class_iou = []
    valid_ious = []

    for c in range(n_classes):
        denom = cm["tp"][c] + cm["fp"][c] + cm["fn"][c]
        if denom > 0:
            iou_c = cm["tp"][c] / denom
            per_class_iou.append(float(iou_c))
            valid_ious.append(float(iou_c))
        else:
            per_class_iou.append(0.0)

    mean_iou = float(np.mean(valid_ious)) if valid_ious else 0.0
    return {"per_class_iou": per_class_iou, "mean_iou": mean_iou}


# ---------------------------------------------------------------------------
# F1 / Precision / Recall
# ---------------------------------------------------------------------------

def compute_f1(
    pred: np.ndarray,
    label: np.ndarray,
    n_classes: int = 2,
) -> Dict[str, Any]:
    """Per-class F1 score, precision, and recall.

    Parameters
    ----------
    pred, label : np.ndarray
        Integer class-label arrays of shape ``(N, H, W)``.
    n_classes : int
        Number of classes.  Default ``2``.

    Returns
    -------
    dict
        ``'per_class_f1'``, ``'per_class_precision'``,
        ``'per_class_recall'`` — each a list of length *n_classes*.
    """
    cm = compute_confusion_matrix(pred, label, n_classes)
    precision_list: list[float] = []
    recall_list: list[float] = []
    f1_list: list[float] = []

    for c in range(n_classes):
        tp = cm["tp"][c]
        fp = cm["fp"][c]
        fn = cm["fn"][c]

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precision_list.append(prec)
        recall_list.append(rec)
        f1_list.append(f1)

    return {
        "per_class_f1": f1_list,
        "per_class_precision": precision_list,
        "per_class_recall": recall_list,
    }


# ---------------------------------------------------------------------------
# Cohen's Kappa
# ---------------------------------------------------------------------------

def compute_kappa(pred: np.ndarray, label: np.ndarray) -> float:
    """Cohen's Kappa coefficient.

    Measures inter-rater (here: predicted vs. ground truth) agreement
    corrected for chance.

    Parameters
    ----------
    pred, label : np.ndarray
        Integer class-label arrays of shape ``(N, H, W)``.

    Returns
    -------
    float
        Kappa in ``[-1, 1]``, or ``0.0`` when undefined.
    """
    pred_flat = pred.ravel()
    label_flat = label.ravel()
    total = pred_flat.size
    if total == 0:
        return 0.0

    # Observed agreement
    p_o = np.sum(pred_flat == label_flat) / total

    # Expected agreement (by chance)
    classes = np.union1d(np.unique(pred_flat), np.unique(label_flat))
    p_e = 0.0
    for c in classes:
        p_pred = np.sum(pred_flat == c) / total
        p_label = np.sum(label_flat == c) / total
        p_e += p_pred * p_label

    if abs(1.0 - p_e) < 1e-10:
        return 0.0  # perfect chance agreement → kappa undefined

    return float((p_o - p_e) / (1.0 - p_e))


# ---------------------------------------------------------------------------
# Matthews Correlation Coefficient
# ---------------------------------------------------------------------------

def compute_mcc(pred: np.ndarray, label: np.ndarray) -> float:
    """Matthews Correlation Coefficient (binary formulation).

    For the binary case the MCC is computed from the global TP, TN, FP,
    FN counts (class 1 treated as positive).

    Parameters
    ----------
    pred, label : np.ndarray
        Integer class-label arrays of shape ``(N, H, W)`` with values in
        ``{0, 1}``.

    Returns
    -------
    float
        MCC in ``[-1, 1]``, or ``0.0`` when undefined.
    """
    cm = compute_confusion_matrix(pred, label, n_classes=2)

    # Use class-1 (landslide) as the positive class
    tp = cm["tp"][1]
    tn = cm["tn"][1]
    fp = cm["fp"][1]
    fn = cm["fn"][1]

    numerator = tp * tn - fp * fn
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    if denominator < 1e-10:
        return 0.0

    return float(numerator / denominator)


# ---------------------------------------------------------------------------
# All-in-one convenience
# ---------------------------------------------------------------------------

def compute_all_metrics(
    pred: np.ndarray,
    label: np.ndarray,
    n_classes: int = 2,
) -> Dict[str, Any]:
    """Compute every available metric and return them in a single dict.

    Parameters
    ----------
    pred, label : np.ndarray
        Integer class-label arrays of shape ``(N, H, W)``.
    n_classes : int
        Number of classes.  Default ``2``.

    Returns
    -------
    dict
        A flat dictionary containing:

        - ``pixel_accuracy``
        - ``mean_pixel_accuracy``
        - ``per_class_iou``, ``mean_iou``
        - ``per_class_f1``, ``per_class_precision``, ``per_class_recall``
        - ``kappa``
        - ``mcc``
        - ``confusion_matrix`` (sub-dict with tp/tn/fp/fn arrays)
    """
    cm = compute_confusion_matrix(pred, label, n_classes)
    iou = compute_iou(pred, label, n_classes)
    f1_info = compute_f1(pred, label, n_classes)

    return {
        "confusion_matrix": cm,
        "pixel_accuracy": compute_pixel_accuracy(pred, label),
        "mean_pixel_accuracy": compute_mean_pixel_accuracy(pred, label, n_classes),
        "per_class_iou": iou["per_class_iou"],
        "mean_iou": iou["mean_iou"],
        "per_class_f1": f1_info["per_class_f1"],
        "per_class_precision": f1_info["per_class_precision"],
        "per_class_recall": f1_info["per_class_recall"],
        "kappa": compute_kappa(pred, label),
        "mcc": compute_mcc(pred, label),
    }
