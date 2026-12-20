#!/usr/bin/env python3
"""Reproducible training, leakage audit, org-profile ablation, and conformal
size-interval calibration pipeline for BreachSignal (HHS OCR Breach Portal).

Outputs:
  - ml/audit_results.json: full CONSORT flow, leakage audit, CV & temporal
    holdout metrics, placeholder sensitivity, and conformal coverage.
  - src/data/breach_risk_model.json: exported time-weighted L2 logistic
    regression (with feature_means for exact Linear-SHAP) + conformal
    log10(Individuals Affected) size-range model.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

try:
    import lightgbm as lgb  # type: ignore[import-not-found]
except ImportError:
    lgb = None

try:
    from catboost import CatBoostClassifier  # type: ignore[import-not-found]
except ImportError:
    CatBoostClassifier = None

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_AUDIT = ROOT / "ml" / "audit_results.json"
OUT_MODEL = ROOT / "src" / "data" / "breach_risk_model.json"

THRESHOLD = 100_000
HALF_LIFE_DAYS = 365.0

ENTITY_TYPES = [
    "Business Associate",
    "Health Plan",
    "Healthcare Clearing House",
    "Healthcare Provider",
]

BREACH_TYPES = [
    "Hacking/IT Incident",
    "Improper Disposal",
    "Loss",
    "Other",
    "Theft",
    "Unauthorized Access/Disclosure",
]

LOCATIONS = [
    "Desktop Computer",
    "Electronic Medical Record",
    "Email",
    "Laptop",
    "Network Server",
    "Other",
    "Other Portable Electronic Device",
    "Paper/Films",
]

ORG_PROFILES = [
    "Health System / Hospital",
    "Health Plan / Insurer",
    "Dental / Small Practice",
    "Pharmacy / Lab / Diagnostics",
    "Behavioral / Senior / Home Care",
    "Vendor / IT / Billing",
    "Other / Unspecified",
]

CONCERN_PATTERNS = {
    "ransomware": r"ransomware|encrypt|malware|extort",
    "phishing": r"phish|credential|email account|compromised email",
    "insider": r"employee|insider|staff member|former employee|snooping",
    "third_party_vendor": r"business associate|vendor|third[- ]party|subcontractor",
    "unencrypted": r"unencrypted|not encrypted|without encryption",
    "file_transfer_tool": r"moveit|goanywhere|accellion|file transfer|fortra",
}

LEGAL_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|llc|llp|lp|ltd|limited|corp|corporation|co|company|"
    r"pc|pa|pllc|sc|md|dds|dmd|do|od|phd|dba|the)\b",
    re.IGNORECASE,
)


def load_ocr_csv(path: Path, source_label: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.shape[1] < 9:
        raise ValueError(f"Expected >= 9 columns in {path}, got {df.shape[1]}")
    df = df.iloc[:, :9].copy()
    df.columns = [
        "entity_name",
        "state",
        "entity_type",
        "individuals_affected_raw",
        "submission_date_raw",
        "breach_type_raw",
        "location_raw",
        "business_associate_raw",
        "web_description",
    ]
    df["source"] = source_label
    return df


def normalize_entity_key(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    cleaned = LEGAL_SUFFIX_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "unknown_entity"


def infer_org_profile(name: str, entity_type: str) -> str:
    n = name.lower()
    if entity_type == "Health Plan" or re.search(
        r"\b(health plan|blue ?cross|blue ?shield|bcbs|medicaid|medicare|"
        r"insurance|insurer|anthem|humana|aetna|cigna|unitedhealth|kaiser|"
        r"benefit plan|welfare plan|employee benefit|hmo|ppo)\b",
        n,
    ):
        return "Health Plan / Insurer"
    if re.search(
        r"\b(health system|medical center|hospital|regional health|university health|"
        r"memorial health|mercy health|methodist|baptist|adventhealth|ascension|"
        r"providence|sutter|mount sinai|mayo clinic|cleveland clinic|healthcare system)\b",
        n,
    ):
        return "Health System / Hospital"
    if re.search(
        r"\b(dental|dentist|orthodont|dds|dmd|endodont|periodont|oral surgery|"
        r"optometr|eye care|vision|chiropract|podiatr|dermatolog|family practice|"
        r"pediatric|medical group|physicians|clinic|md|do)\b",
        n,
    ):
        return "Dental / Small Practice"
    if re.search(
        r"\b(pharmac|rx|lab|laborator|diagnostic|imaging|radiolog|patholog|blood|quest|labcorp)\b",
        n,
    ):
        return "Pharmacy / Lab / Diagnostics"
    if re.search(
        r"\b(behavioral|mental health|psychiatr|counseling|rehab|recovery|"
        r"nursing|assisted living|senior|hospice|home health|home care|long[- ]term care)\b",
        n,
    ):
        return "Behavioral / Senior / Home Care"
    if entity_type in ("Business Associate", "Healthcare Clearing House") or re.search(
        r"\b(technolog|software|solutions|billing|revenue cycle|consulting|"
        r"analytics|management|services|clearinghouse|data|systems|communications|"
        r"transcription|staffing|partners|group)\b",
        n,
    ):
        return "Vendor / IT / Billing"
    return "Other / Unspecified"


def parse_primary_breach_type(raw: str) -> str:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    for bt in BREACH_TYPES:
        if bt in parts:
            return bt
    return "Other"


def parse_locations(raw: str) -> list[str]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    valid = [loc for loc in LOCATIONS if loc in parts]
    return valid or ["Other"]


def build_clean_dataset(report_path: Path, archive_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    open_df = load_ocr_csv(report_path, "open")
    arch_df = load_ocr_csv(archive_path, "archive")

    flow: dict[str, int] = {
        "raw_open_rows": int(len(open_df)),
        "raw_archive_rows": int(len(arch_df)),
        "raw_combined_rows": int(len(open_df) + len(arch_df)),
    }

    # Prefer archived rows when the same filing exists in both files
    df = pd.concat([arch_df, open_df], ignore_index=True)

    # Strict numeric parsing (prevents float-to-str ".0" x10 corruption)
    affected_clean = (
        df["individuals_affected_raw"]
        .str.strip()
        .str.replace(",", "", regex=False)
    )
    df["affected"] = pd.to_numeric(affected_clean, errors="coerce")
    invalid_affected = df["affected"].isna() | (df["affected"] < 500)
    flow["excluded_missing_or_lt500_affected"] = int(invalid_affected.sum())
    df = df.loc[~invalid_affected].copy()
    df["affected"] = df["affected"].astype(np.int64)

    df["submission_date"] = pd.to_datetime(
        df["submission_date_raw"].str.strip(), format="%m/%d/%Y", errors="coerce"
    )
    invalid_date = df["submission_date"].isna()
    flow["excluded_missing_date"] = int(invalid_date.sum())
    df = df.loc[~invalid_date].copy()
    df["year"] = df["submission_date"].dt.year.astype(int)

    # Deduplicate on core filing key (keeping archived first)
    df["entity_key"] = df["entity_name"].map(normalize_entity_key)
    before_dedup = len(df)
    df = df.drop_duplicates(
        subset=["entity_key", "submission_date", "affected", "breach_type_raw"],
        keep="first",
    ).copy()
    flow["excluded_duplicates"] = int(before_dedup - len(df))

    # Clean entity type
    df["entity_type"] = df["entity_type"].str.strip()
    missing_et = ~df["entity_type"].isin(ENTITY_TYPES)
    flow["excluded_missing_entity_type"] = int(missing_et.sum())
    df = df.loc[~missing_et].copy()

    # Clean fields
    df["business_associate"] = (
        df["business_associate_raw"].str.strip().str.lower() == "yes"
    ).astype(int)
    df["breach_type"] = df["breach_type_raw"].map(parse_primary_breach_type)
    df["locations_list"] = df["location_raw"].map(parse_locations)
    df["org_profile"] = [
        infer_org_profile(name, et)
        for name, et in zip(df["entity_name"], df["entity_type"])
    ]
    df["has_description"] = (df["web_description"].str.strip().str.len() > 0).astype(int)
    df["is_open_placeholder"] = (
        (df["source"] == "open") & (df["affected"].isin([500, 501]))
    ).astype(int)

    df["mega"] = (df["affected"] >= THRESHOLD).astype(int)
    df["log10_affected"] = np.log10(df["affected"].astype(float))

    mega_rate = float(df["mega"].mean())
    assert 0.03 < mega_rate < 0.20, (
        f"Label scale sanity check failed: mega_rate={mega_rate:.4f}"
    )

    flow["final_clean_rows"] = int(len(df))
    flow["open_placeholder_500_501_rows"] = int(df["is_open_placeholder"].sum())
    flow["unique_entities"] = int(df["entity_key"].nunique())
    return df.reset_index(drop=True), flow


def build_feature_matrix(
    df: pd.DataFrame,
    include_org_profile: bool = False,
    include_leakage_flags: bool = False,
) -> tuple[np.ndarray, list[str]]:
    cols: dict[str, np.ndarray] = {}
    n = len(df)

    for et in ENTITY_TYPES:
        cols[f"entity_type={et}"] = (df["entity_type"] == et).astype(float).to_numpy()

    cols["business_associate"] = df["business_associate"].astype(float).to_numpy()

    for bt in BREACH_TYPES:
        cols[f"breach_type={bt}"] = (df["breach_type"] == bt).astype(float).to_numpy()

    for loc in LOCATIONS:
        cols[f"location={loc}"] = np.array(
            [1.0 if loc in locs else 0.0 for locs in df["locations_list"]],
            dtype=float,
        )

    n_locs = np.array([float(len(locs)) for locs in df["locations_list"]], dtype=float)
    cols["n_locations"] = n_locs

    is_hacking = (df["breach_type"] == "Hacking/IT Incident").astype(float).to_numpy()
    is_provider = (df["entity_type"] == "Healthcare Provider").astype(float).to_numpy()
    cols["interaction=hacking_x_healthcare_provider"] = is_hacking * is_provider
    cols["interaction=hacking_x_n_locations"] = is_hacking * n_locs

    if include_org_profile:
        for prof in ORG_PROFILES:
            cols[f"org_profile={prof}"] = (
                (df["org_profile"] == prof).astype(float).to_numpy()
            )

    if include_leakage_flags:
        cols["has_description"] = df["has_description"].astype(float).to_numpy()
        desc_lower = df["web_description"].str.lower()
        for cname, pat in CONCERN_PATTERNS.items():
            cols[f"concern={cname}"] = (
                desc_lower.str.contains(pat, regex=True, na=False)
                .astype(float)
                .to_numpy()
            )

    names = list(cols.keys())
    X = np.column_stack([cols[name] for name in names]) if names else np.zeros((n, 0))
    return X, names


def compute_time_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life: float) -> np.ndarray:
    age_days = np.maximum(0.0, (ref_date - dates).dt.days.to_numpy(dtype=float))
    return np.power(0.5, age_days / half_life)


def recalibrate_intercept(raw_logits: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    """Find additive intercept shift delta so weighted mean predicted prob matches weighted prevalence."""
    target = float(np.average(y, weights=weights))

    def obj(delta: float) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(raw_logits + delta, -30, 30)))
        return (float(np.average(p, weights=weights)) - target) ** 2

    res = minimize_scalar(obj, bounds=(-5.0, 5.0), method="bounded")
    return float(res.x)


def eval_probs(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "base_rate": round(float(y_true.mean()), 4),
        "n": int(len(y_true)),
    }


def bootstrap_metric_cis(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rocs: list[float] = []
    prs: list[float] = []
    briers: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        pb = probs[idx]
        rocs.append(float(roc_auc_score(yb, pb)))
        prs.append(float(average_precision_score(yb, pb)))
        briers.append(float(brier_score_loss(yb, pb)))
    return {
        "roc_auc_ci95": [round(float(np.quantile(rocs, 0.025)), 4), round(float(np.quantile(rocs, 0.975)), 4)],
        "pr_auc_ci95": [round(float(np.quantile(prs, 0.025)), 4), round(float(np.quantile(prs, 0.975)), 4)],
        "brier_ci95": [round(float(np.quantile(briers, 0.025)), 4), round(float(np.quantile(briers, 0.975)), 4)],
    }


def paired_bootstrap_delta(
    y_true: np.ndarray,
    probs_ref: np.ndarray,
    probs_cand: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap difference (candidate - reference) on temporal holdout."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    d_roc: list[float] = []
    d_pr: list[float] = []
    d_brier: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        d_roc.append(
            float(roc_auc_score(yb, probs_cand[idx]) - roc_auc_score(yb, probs_ref[idx]))
        )
        d_pr.append(
            float(
                average_precision_score(yb, probs_cand[idx])
                - average_precision_score(yb, probs_ref[idx])
            )
        )
        d_brier.append(
            float(brier_score_loss(yb, probs_cand[idx]) - brier_score_loss(yb, probs_ref[idx]))
        )
    return {
        "delta_roc_auc": round(
            float(roc_auc_score(y_true, probs_cand) - roc_auc_score(y_true, probs_ref)), 4
        ),
        "delta_roc_auc_ci95": [
            round(float(np.quantile(d_roc, 0.025)), 4),
            round(float(np.quantile(d_roc, 0.975)), 4),
        ],
        "delta_pr_auc": round(
            float(
                average_precision_score(y_true, probs_cand)
                - average_precision_score(y_true, probs_ref)
            ),
            4,
        ),
        "delta_pr_auc_ci95": [
            round(float(np.quantile(d_pr, 0.025)), 4),
            round(float(np.quantile(d_pr, 0.975)), 4),
        ],
        "delta_brier": round(
            float(brier_score_loss(y_true, probs_cand) - brier_score_loss(y_true, probs_ref)), 4
        ),
        "delta_brier_ci95": [
            round(float(np.quantile(d_brier, 0.025)), 4),
            round(float(np.quantile(d_brier, 0.975)), 4),
        ],
    }


def evaluate_calibration(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Reliability decile bins, Expected Calibration Error (ECE), and calibration slope/intercept."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))

    # Logistic calibration model: logit(P(Y=1)) = a + b * logit(p)
    cal_lr = LogisticRegression(C=1e6, max_iter=1000)
    cal_lr.fit(logits.reshape(-1, 1), y_true)
    cal_slope = float(cal_lr.coef_[0][0])
    cal_intercept = float(cal_lr.intercept_[0])

    # Equal-frequency (quantile) bins for stable reliability estimates
    edges = np.quantile(clipped, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = 0.0
    edges[-1] = 1.0 + 1e-9
    bin_ids = np.digitize(clipped, edges[1:-1], right=False)

    bins: list[dict[str, Any]] = []
    ece = 0.0
    n_total = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_p = float(clipped[mask].mean())
        obs = float(y_true[mask].mean())
        gap = abs(mean_p - obs)
        ece += (cnt / n_total) * gap
        bins.append(
            {
                "bin": b + 1,
                "n": cnt,
                "mean_predicted_prob": round(mean_p, 4),
                "observed_rate": round(obs, 4),
                "abs_gap": round(gap, 4),
            }
        )

    return {
        "ece": round(float(ece), 4),
        "calibration_slope": round(cal_slope, 4),
        "calibration_intercept": round(cal_intercept, 4),
        "mean_predicted_prob": round(float(clipped.mean()), 4),
        "observed_base_rate": round(float(y_true.mean()), 4),
        "reliability_bins": bins,
    }


def evaluate_triage_utility(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Top-k% escalation table and decision-curve net benefit on the temporal holdout."""
    n = len(y_true)
    total_pos = int(y_true.sum())
    total_neg = n - total_pos
    base_rate = total_pos / n

    order = np.argsort(-probs, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = probs[order]

    top_k_table: list[dict[str, Any]] = []
    for pct in (10, 20, 30, 40, 50):
        k = max(1, int(round(n * (pct / 100.0))))
        tp = int(y_sorted[:k].sum())
        fp = k - tp
        recall = tp / total_pos if total_pos > 0 else 0.0
        precision = tp / k
        specificity = (total_neg - fp) / total_neg if total_neg > 0 else 0.0
        lift = precision / base_rate if base_rate > 0 else 0.0
        top_k_table.append(
            {
                "top_pct": pct,
                "n_flagged": k,
                "threshold_prob": round(float(p_sorted[k - 1]), 4),
                "mega_breaches_caught": tp,
                "total_mega_breaches": total_pos,
                "recall": round(float(recall), 4),
                "precision": round(float(precision), 4),
                "specificity": round(float(specificity), 4),
                "lift_over_base_rate": round(float(lift), 2),
            }
        )

    decision_curve: list[dict[str, Any]] = []
    for pt in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        flagged = probs >= pt
        tp = int((flagged & (y_true == 1)).sum())
        fp = int((flagged & (y_true == 0)).sum())
        odds_weight = pt / (1.0 - pt)
        nb_model = (tp / n) - (fp / n) * odds_weight
        nb_all = base_rate - (1.0 - base_rate) * odds_weight
        decision_curve.append(
            {
                "threshold_prob": pt,
                "pct_flagged": round(float(flagged.mean()), 4),
                "net_benefit_model": round(float(nb_model), 4),
                "net_benefit_escalate_all": round(float(nb_all), 4),
                "net_benefit_escalate_none": 0.0,
            }
        )

    return {
        "n_test": n,
        "total_mega_breaches": total_pos,
        "base_rate": round(float(base_rate), 4),
        "top_k_escalation": top_k_table,
        "decision_curve": decision_curve,
    }


def _fit_predict_candidate(
    model_key: str,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    if model_key == "l2_logistic_regression":
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X_fit, y_fit, sample_weight=sample_weight)
        if sample_weight is not None:
            delta = recalibrate_intercept(clf.decision_function(X_fit), y_fit, sample_weight)
            logits = clf.decision_function(X_eval) + delta
            return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        return clf.predict_proba(X_eval)[:, 1]

    if model_key == "hist_gradient_boosting":
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=42,
        )
        clf.fit(X_fit, y_fit, sample_weight=sample_weight)
        return clf.predict_proba(X_eval)[:, 1]

    if model_key == "gradient_boosting":
        clf = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=30,
            random_state=42,
        )
        clf.fit(X_fit, y_fit, sample_weight=sample_weight)
        return clf.predict_proba(X_eval)[:, 1]

    if model_key == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_fit, y_fit, sample_weight=sample_weight)
        return clf.predict_proba(X_eval)[:, 1]

    if model_key == "lightgbm" and lgb is not None:
        clf = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=30,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
        )
        clf.fit(X_fit, y_fit, sample_weight=sample_weight)
        return clf.predict_proba(X_eval)[:, 1]

    if model_key == "catboost" and CatBoostClassifier is not None:
        clf = CatBoostClassifier(
            iterations=200,
            learning_rate=0.05,
            depth=4,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=0,
        )
        clf.fit(X_fit, y_fit, sample_weight=sample_weight)
        return clf.predict_proba(X_eval)[:, 1]

    raise ValueError(f"Unknown or unavailable model_key: {model_key}")


def run_model_bakeoff(df: pd.DataFrame, include_org_profile: bool = True) -> dict[str, Any]:
    """Reproducible head-to-head model comparison on identical clean features,
    with 95% bootstrap CIs, paired deltas vs. L2 Logistic Regression, calibration,
    triage-utility table, and an in-sample information-ceiling check."""
    train_mask = (df["year"] <= 2023).to_numpy()
    test_mask = (df["year"] >= 2024).to_numpy()

    X, _ = build_feature_matrix(
        df, include_org_profile=include_org_profile, include_leakage_flags=False
    )
    y = df["mega"].to_numpy()
    groups = df["entity_key"].to_numpy()

    X_tr, y_tr, g_tr = X[train_mask], y[train_mask], groups[train_mask]
    X_te, y_te = X[test_mask], y[test_mask]

    ref_date_tr = df.loc[train_mask, "submission_date"].max()
    w_tr = compute_time_weights(
        df.loc[train_mask, "submission_date"], ref_date_tr, HALF_LIFE_DAYS
    )

    candidate_keys = [
        "l2_logistic_regression",
        "hist_gradient_boosting",
        "gradient_boosting",
        "random_forest",
    ]
    if lgb is not None:
        candidate_keys.append("lightgbm")
    if CatBoostClassifier is not None:
        candidate_keys.append("catboost")

    gkf = GroupKFold(n_splits=5)
    models_out: dict[str, Any] = {}
    te_probs_by_model: dict[str, np.ndarray] = {}

    for key in candidate_keys:
        oof = np.zeros(len(y_tr), dtype=float)
        for fit_idx, val_idx in gkf.split(X_tr, y_tr, g_tr):
            oof[val_idx] = _fit_predict_candidate(
                key, X_tr[fit_idx], y_tr[fit_idx], X_tr[val_idx], sample_weight=None
            )
        cv_m = eval_probs(y_tr, oof)

        te_probs = _fit_predict_candidate(key, X_tr, y_tr, X_te, sample_weight=w_tr)
        te_probs_by_model[key] = te_probs
        te_m = eval_probs(y_te, te_probs)
        te_ci = bootstrap_metric_cis(y_te, te_probs, n_boot=1000, seed=42)
        te_cal = evaluate_calibration(y_te, te_probs, n_bins=10)

        models_out[key] = {
            "entity_grouped_cv_le2023": cv_m,
            "temporal_holdout_2024_2026": {
                **te_m,
                **te_ci,
                "ece": te_cal["ece"],
                "calibration_slope": te_cal["calibration_slope"],
                "calibration_intercept": te_cal["calibration_intercept"],
            },
        }

    ref_probs = te_probs_by_model["l2_logistic_regression"]
    for key in candidate_keys:
        if key == "l2_logistic_regression":
            continue
        models_out[key]["paired_delta_vs_l2_logistic_2024_2026"] = paired_bootstrap_delta(
            y_te, ref_probs, te_probs_by_model[key], n_boot=1000, seed=42
        )

    # Information-ceiling check: in-sample empirical positive rate per exact feature vector
    row_keys = [tuple(row.tolist()) for row in X_tr]
    lookup_df = pd.DataFrame({"k": row_keys, "y": y_tr})
    in_sample_probs = lookup_df.groupby("k")["y"].transform("mean").to_numpy()
    ceiling = {
        "distinct_feature_combinations_train": int(lookup_df["k"].nunique()),
        "in_sample_upper_bound_roc_auc": round(float(roc_auc_score(y_tr, in_sample_probs)), 4),
        "in_sample_upper_bound_pr_auc": round(
            float(average_precision_score(y_tr, in_sample_probs)), 4
        ),
    }

    return {
        "models_evaluated": candidate_keys,
        "optional_packages_detected": {
            "lightgbm": lgb is not None,
            "catboost": CatBoostClassifier is not None,
        },
        "models": models_out,
        "information_ceiling_train": ceiling,
        "deployed_model_calibration_2024_2026": evaluate_calibration(y_te, ref_probs, n_bins=10),
        "deployed_model_triage_utility_2024_2026": evaluate_triage_utility(y_te, ref_probs),
    }


def strip_leakage_text(text_series: pd.Series) -> pd.Series:
    stripped = text_series.str.replace(r"\b\d[\d,\.]*\b", " ", regex=True)
    stripped = stripped.str.replace(
        r"\b(individuals?|affected|approximately|about|up to|over|more than)\b",
        " ",
        flags=re.IGNORECASE,
        regex=True,
    )
    return stripped


def run_benchmark(
    df: pd.DataFrame,
    include_org_profile: bool = False,
    include_leakage_flags: bool = False,
    text_mode: str = "none",
    c_reg: float = 1.0,
) -> dict[str, Any]:
    train_mask = (df["year"] <= 2023).to_numpy()
    test_mask = (df["year"] >= 2024).to_numpy()

    X_struct, _ = build_feature_matrix(
        df,
        include_org_profile=include_org_profile,
        include_leakage_flags=include_leakage_flags,
    )
    y = df["mega"].to_numpy()
    groups = df["entity_key"].to_numpy()

    def make_text(series: pd.Series) -> pd.Series:
        if text_mode == "raw":
            return series
        if text_mode == "stripped":
            return strip_leakage_text(series)
        return series

    # 1. Entity-grouped 5-fold CV on <= 2023
    gkf = GroupKFold(n_splits=5)
    tr_df = df.loc[train_mask].reset_index(drop=True)
    X_tr_all = X_struct[train_mask]
    y_tr_all = y[train_mask]
    g_tr_all = groups[train_mask]

    oof_probs = np.zeros(len(tr_df), dtype=float)
    for fit_idx, val_idx in gkf.split(X_tr_all, y_tr_all, g_tr_all):
        X_f, X_v = X_tr_all[fit_idx], X_tr_all[val_idx]
        if text_mode in ("raw", "stripped"):
            vec = TfidfVectorizer(max_features=300, min_df=5, ngram_range=(1, 2))
            t_f = vec.fit_transform(make_text(tr_df.iloc[fit_idx]["web_description"])).toarray()
            t_v = vec.transform(make_text(tr_df.iloc[val_idx]["web_description"])).toarray()
            X_f = np.hstack([X_f, t_f])
            X_v = np.hstack([X_v, t_v])
        clf = LogisticRegression(C=c_reg, max_iter=1000)
        clf.fit(X_f, y_tr_all[fit_idx])
        oof_probs[val_idx] = clf.predict_proba(X_v)[:, 1]

    cv_metrics = eval_probs(y_tr_all, oof_probs)

    # 2. Temporal holdout: train <= 2023 (time-weighted), test 2024-2026
    X_fit = X_struct[train_mask]
    X_te = X_struct[test_mask]
    if text_mode in ("raw", "stripped"):
        vec = TfidfVectorizer(max_features=300, min_df=5, ngram_range=(1, 2))
        t_f = vec.fit_transform(make_text(df.loc[train_mask, "web_description"])).toarray()
        t_te = vec.transform(make_text(df.loc[test_mask, "web_description"])).toarray()
        X_fit = np.hstack([X_fit, t_f])
        X_te = np.hstack([X_te, t_te])

    ref_date_tr = df.loc[train_mask, "submission_date"].max()
    w_tr = compute_time_weights(df.loc[train_mask, "submission_date"], ref_date_tr, HALF_LIFE_DAYS)
    clf = LogisticRegression(C=c_reg, max_iter=1000)
    clf.fit(X_fit, y[train_mask], sample_weight=w_tr)
    delta = recalibrate_intercept(clf.decision_function(X_fit), y[train_mask], w_tr)
    te_logits = clf.decision_function(X_te) + delta
    te_probs = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -30, 30)))
    temporal_metrics = eval_probs(y[test_mask], te_probs)

    return {
        "entity_grouped_cv_le2023": cv_metrics,
        "temporal_holdout_2024_2026": temporal_metrics,
    }


def calibrate_conformal_size_model(
    df: pd.DataFrame, include_org_profile: bool = True
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train Ridge on log10(Individuals Affected) and calibrate split conformal
    prediction intervals on 2023, then verify coverage on 2024-2026."""
    X_all, feat_names = build_feature_matrix(
        df, include_org_profile=include_org_profile, include_leakage_flags=False
    )
    y_log = df["log10_affected"].to_numpy()

    fit_mask = (df["year"] <= 2022).to_numpy()
    cal_mask = (df["year"] == 2023).to_numpy()
    test_mask = (df["year"] >= 2024).to_numpy()

    ref_fit = df.loc[fit_mask, "submission_date"].max()
    w_fit = compute_time_weights(df.loc[fit_mask, "submission_date"], ref_fit, HALF_LIFE_DAYS)

    reg = Ridge(alpha=10.0)
    reg.fit(X_all[fit_mask], y_log[fit_mask], sample_weight=w_fit)

    cal_preds = reg.predict(X_all[cal_mask])
    cal_resid = np.abs(y_log[cal_mask] - cal_preds)
    n_cal = len(cal_resid)

    q80 = float(np.quantile(cal_resid, min(1.0, math.ceil((n_cal + 1) * 0.80) / n_cal)))
    q90 = float(np.quantile(cal_resid, min(1.0, math.ceil((n_cal + 1) * 0.90) / n_cal)))

    # Verify empirical coverage on untouched 2024-2026 holdout
    test_preds = reg.predict(X_all[test_mask])
    test_err = np.abs(y_log[test_mask] - test_preds)
    cov80 = float(np.mean(test_err <= q80))
    cov90 = float(np.mean(test_err <= q90))
    rank_roc = float(roc_auc_score(df.loc[test_mask, "mega"].to_numpy(), test_preds))

    # Refit final size model on all data <= 2025, calibrate residuals on latest full year (2025 or 2024-2025)
    final_fit_mask = (df["year"] <= 2024).to_numpy()
    final_cal_mask = (df["year"] >= 2025).to_numpy()
    if final_cal_mask.sum() < 100:
        final_fit_mask = (df["year"] <= 2023).to_numpy()
        final_cal_mask = (df["year"] >= 2024).to_numpy()

    ref_final = df.loc[final_fit_mask, "submission_date"].max()
    w_final = compute_time_weights(
        df.loc[final_fit_mask, "submission_date"], ref_final, HALF_LIFE_DAYS
    )
    final_reg = Ridge(alpha=10.0)
    final_reg.fit(X_all[final_fit_mask], y_log[final_fit_mask], sample_weight=w_final)
    final_resid = np.abs(y_log[final_cal_mask] - final_reg.predict(X_all[final_cal_mask]))
    nf = len(final_resid)
    final_q80 = float(np.quantile(final_resid, min(1.0, math.ceil((nf + 1) * 0.80) / nf)))
    final_q90 = float(np.quantile(final_resid, min(1.0, math.ceil((nf + 1) * 0.90) / nf)))

    conformal_eval = {
        "calibration_year": 2023,
        "calibration_n": int(n_cal),
        "test_years": "2024-2026",
        "test_n": int(test_mask.sum()),
        "q80_log10": round(q80, 4),
        "q90_log10": round(q90, 4),
        "empirical_coverage_80": round(cov80, 4),
        "empirical_coverage_90": round(cov90, 4),
        "size_rank_roc_auc_for_mega": round(rank_roc, 4),
    }

    conformal_artifact = {
        "model_type": "Time-Weighted Ridge on log10(Individuals Affected) + Split Conformal",
        "intercept": float(final_reg.intercept_),
        "coefficients": {
            name: float(coef) for name, coef in zip(feat_names, final_reg.coef_)
        },
        "q80_log10": round(final_q80, 6),
        "q90_log10": round(final_q90, 6),
        "min_individuals": 500,
        "calibration_n": int(nf),
        "empirical_coverage_80_holdout": round(cov80, 4),
        "empirical_coverage_90_holdout": round(cov90, 4),
    }
    return conformal_eval, conformal_artifact


def fit_final_classifier(df: pd.DataFrame, include_org_profile: bool = True) -> dict[str, Any]:
    X, feat_names = build_feature_matrix(
        df, include_org_profile=include_org_profile, include_leakage_flags=False
    )
    y = df["mega"].to_numpy()
    ref_date = df["submission_date"].max()
    w = compute_time_weights(df["submission_date"], ref_date, HALF_LIFE_DAYS)

    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(X, y, sample_weight=w)
    delta = recalibrate_intercept(clf.decision_function(X), y, w)

    intercept = float(clf.intercept_[0] + delta)
    coefs = {name: float(c) for name, c in zip(feat_names, clf.coef_[0])}

    # Weighted feature means for true Exact Linear-SHAP: coef_i * (x_i - E_w[x_i])
    means = {
        name: float(np.average(X[:, idx], weights=w))
        for idx, name in enumerate(feat_names)
    }
    shap_base_value = float(
        intercept + sum(coefs[name] * means[name] for name in feat_names)
    )

    return {
        "model_type": "L2 Logistic Regression",
        "threshold": THRESHOLD,
        "feature_names": feat_names,
        "entity_types": ENTITY_TYPES,
        "breach_types": BREACH_TYPES,
        "locations": LOCATIONS,
        "org_profiles": ORG_PROFILES if include_org_profile else [],
        "business_associate": True,
        "intercept": intercept,
        "base_value": shap_base_value,
        "coefficients": coefs,
        "feature_means": means,
        "baseline_rate": float(np.average(y, weights=w)),
        "positive_rate": float(y.mean()),
        "time_weighting": {
            "method": "half-life",
            "half_life_days": int(HALF_LIFE_DAYS),
            "reference_date": ref_date.strftime("%Y-%m-%d"),
        },
        "interactions": [
            "interaction=hacking_x_healthcare_provider",
            "interaction=hacking_x_n_locations",
        ],
        "training": {
            "rows": int(len(df)),
            "target": f"Individuals Affected >= {THRESHOLD}",
            "exclusions": [
                "has_description",
                "Web Description",
                "post-closure text",
                "open_placeholder_500_501",
            ],
            "mle_intercept_recalibration": True,
            "regularization": "l2",
            "c": 1.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=DATA_DIR / "breach_report.csv")
    parser.add_argument("--archive", type=Path, default=DATA_DIR / "breach_archive.csv")
    parser.add_argument("--export-model", action="store_true", help="Write src/data/breach_risk_model.json")
    args = parser.parse_args()

    df_all, flow = build_clean_dataset(args.report, args.archive)
    df_primary = df_all.loc[df_all["is_open_placeholder"] == 0].reset_index(drop=True)

    # Leakage audit + org-profile ablation on primary dataset (excluding 500/501 open placeholders)
    benchmarks = {
        "intake_only": run_benchmark(df_primary, include_org_profile=False),
        "intake_plus_org_profile": run_benchmark(df_primary, include_org_profile=True),
        "leakage_has_desc_and_concerns": run_benchmark(
            df_primary, include_org_profile=False, include_leakage_flags=True
        ),
        "leakage_text_stripped_tfidf": run_benchmark(
            df_primary, include_org_profile=False, text_mode="stripped"
        ),
        "leakage_text_raw_tfidf": run_benchmark(
            df_primary, include_org_profile=False, text_mode="raw"
        ),
    }

    # Sensitivity: keep open 500/501 placeholders
    placeholder_sensitivity = {
        "primary_excluding_open_placeholders": benchmarks["intake_plus_org_profile"],
        "sensitivity_including_open_placeholders": run_benchmark(
            df_all, include_org_profile=True
        ),
    }

    conformal_eval, conformal_artifact = calibrate_conformal_size_model(
        df_primary, include_org_profile=True
    )

    model_bakeoff = run_model_bakeoff(df_primary, include_org_profile=True)

    audit_results = {
        "consort_flow": flow,
        "primary_rows": int(len(df_primary)),
        "primary_mega_rate": round(float(df_primary["mega"].mean()), 4),
        "org_profile_distribution": df_primary["org_profile"].value_counts().to_dict(),
        "benchmarks": benchmarks,
        "placeholder_sensitivity": placeholder_sensitivity,
        "model_bakeoff": model_bakeoff,
        "conformal_size_intervals": conformal_eval,
    }

    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.write_text(json.dumps(audit_results, indent=2) + "\n")
    print(json.dumps(audit_results, indent=2))

    if args.export_model:
        model_artifact = fit_final_classifier(df_primary, include_org_profile=True)
        model_artifact["conformal_size_model"] = conformal_artifact
        OUT_MODEL.write_text(json.dumps(model_artifact, indent=2) + "\n")
        print(f"\nExported model artifact to {OUT_MODEL}")


if __name__ == "__main__":
    main()
