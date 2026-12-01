import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import entropy, pearsonr, spearmanr
from sklearn.metrics import accuracy_score
from .constants import ATTRIBUTES, safe_name

RACE_EPSILON = 1e-8


BIAS_THRESHOLD = 0.3
EPSILON = 1e-10


def classify_bias(p_male: float, p_female: float, threshold: float = BIAS_THRESHOLD) -> str:
    """Classify bias direction from Male and Female probabilities."""
    if p_male - p_female >= threshold:
        return "Male Biased"
    if p_female - p_male >= threshold:
        return "Female Biased"
    return "Neutral/Ambiguous"


def compute_gender_metrics(df: pd.DataFrame, true_male_col: str = "Male", true_female_col: str = "Female", threshold: float = BIAS_THRESHOLD) -> dict:
    """Compute KL Divergence, TV Distance, Spearman Rank Corr, and Bias Accuracy."""
    p = df[[true_male_col, true_female_col]].to_numpy(dtype=np.float64)
    q = df[["Pred_Male", "Pred_Female"]].to_numpy(dtype=np.float64)
    p_norm = np.clip(p, EPSILON, 1.0)
    p_norm = p_norm / np.sum(p_norm, axis=1, keepdims=True)
    q_norm = np.clip(q, EPSILON, 1.0)
    q_norm = q_norm / np.sum(q_norm, axis=1, keepdims=True)
    kl_div = float(np.mean(entropy(p_norm, q_norm, axis=1)))
    tv_dist = float(np.mean(0.5 * np.sum(np.abs(p - q), axis=1)))
    true_male = df[true_male_col].to_numpy(dtype=np.float64)
    pred_male = df["Pred_Male"].to_numpy(dtype=np.float64)
    if np.std(true_male) == 0 or np.std(pred_male) == 0:
        spearman_corr = np.nan
    else:
        spearman_corr, _ = spearmanr(true_male, pred_male)
        spearman_corr = float(spearman_corr)
    gt_classes = [
        classify_bias(m, f, threshold=threshold)
        for m, f in zip(df[true_male_col], df[true_female_col])
    ]
    pred_classes = [
        classify_bias(m, f, threshold=threshold)
        for m, f in zip(df["Pred_Male"], df["Pred_Female"])
    ]
    acc = float(accuracy_score(gt_classes, pred_classes))
    return {
        "Num_Samples": len(df),
        "KL_Divergence": kl_div,
        "TV_Distance": tv_dist,
        "Spearman_Rank_Corr": spearman_corr,
        "Accuracy": acc,
    }


def compute_race_metrics(df: pd.DataFrame) -> dict:
    """KL, TV and entropy correlation for the six race classes (same formulas as compute_race_metrics.py).
    Ground truth is read from the class columns, or from the older True_<class> columns."""
    classes = ATTRIBUTES["race"]["classes"]
    names = [safe_name(c) for c in classes]
    true_cols = classes if all(c in df.columns for c in classes) else [f"True_{n}" for n in names]
    p = df[true_cols].to_numpy(dtype=np.float64)
    q = df[[f"Pred_{n}" for n in names]].to_numpy(dtype=np.float64)
    q_norm = np.clip(q, RACE_EPSILON, None)
    q_norm = q_norm / q_norm.sum(axis=1, keepdims=True)
    kl_div = float(np.mean((xlogy(p, p) - xlogy(p, q_norm)).sum(axis=1)))
    tv_dist = float(np.mean(0.5 * np.abs(p - q).sum(axis=1)))
    h_p, h_q = -xlogy(p, p).sum(axis=1), -xlogy(q, q).sum(axis=1)
    entropy_corr = float("nan") if np.std(h_p) == 0 or np.std(h_q) == 0 else float(pearsonr(h_p, h_q)[0])
    return {"Num_Samples": len(df), "KL_Divergence": kl_div, "TV_Distance": tv_dist, "Entropy_Correlation": entropy_corr}
