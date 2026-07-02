"""
model.py
--------
Trains and evaluates ML models to predict post-earnings stock direction
using transcript-derived features only.

Models:
  - Logistic Regression (baseline)
  - Random Forest (primary model)

Outputs:
  - Classification report
  - Feature importance plot
  - Cross-validation scores

Usage:
    python src/model.py
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score
)
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings("ignore")

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

FEATURE_COLS = [
    "hedge_ratio",
    "optimism_ratio",
    "pessimism_ratio",
    "forward_ratio",
    "net_tone_ratio",
    "sentiment_full_compound",
    "sentiment_prepared_compound",
    "sentiment_qa_compound",
    "sentiment_divergence",
    "qa_question_count",
    "avg_sentence_length",
    "unique_word_ratio",
    "conviction_score",
    "analyst_concern",
]

TARGET_COL = "return_direction_30d"


def load_features(path: str = "data/processed/features.csv") -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        log.warning(f"{path} not found — running feature_engineer first")
        import sys
        sys.path.insert(0, "src")
        from feature_engineer import build_feature_matrix
        return build_feature_matrix()
    return pd.read_csv(path)


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select features and target, dropping rows with nulls."""
    available_features = [c for c in FEATURE_COLS if c in df.columns]
    df_model = df[available_features + [TARGET_COL]].dropna()
    X = df_model[available_features]
    y = df_model[TARGET_COL]
    log.info(f"Model dataset: {len(X)} samples, {len(available_features)} features")
    log.info(f"Target balance: {y.mean():.1%} positive returns")
    return X, y


def train_logistic(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Logistic Regression baseline with StandardScaler."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    return pipe


def train_random_forest(X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
    """Random Forest — primary model."""
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=10,
        max_features="sqrt",
        random_state=42,
        class_weight="balanced",
    )
    return rf


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, model_name: str) -> dict:
    """
    5-fold stratified cross-validation.
    Returns dict of evaluation metrics.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    acc_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    auc_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    f1_scores = cross_val_score(model, X, y, cv=cv, scoring="f1")

    results = {
        "model": model_name,
        "cv_accuracy_mean": acc_scores.mean(),
        "cv_accuracy_std": acc_scores.std(),
        "cv_auc_mean": auc_scores.mean(),
        "cv_auc_std": auc_scores.std(),
        "cv_f1_mean": f1_scores.mean(),
        "cv_f1_std": f1_scores.std(),
    }

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  CV Accuracy : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
    print(f"  CV ROC-AUC  : {auc_scores.mean():.4f} ± {auc_scores.std():.4f}")
    print(f"  CV F1       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")
    print(f"  Baseline    : {y.mean():.4f} (always-positive classifier)")

    return results


def get_feature_importance(rf: RandomForestClassifier, feature_names: list[str]) -> pd.DataFrame:
    """Extract and rank feature importances from trained Random Forest."""
    importances = rf.feature_importances_
    df_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False)
    return df_imp


def run_full_evaluation() -> dict:
    """
    Complete model training and evaluation pipeline.
    Returns dict with trained models and metrics.
    """
    df = load_features()
    X, y = prepare_xy(df)

    feature_names = X.columns.tolist()

    # --- Logistic Regression ---
    lr = train_logistic(X, y)
    lr_results = evaluate_model(lr, X, y, "Logistic Regression (baseline)")
    lr.fit(X, y)

    # --- Random Forest ---
    rf = train_random_forest(X, y)
    rf_results = evaluate_model(rf, X, y, "Random Forest")
    rf.fit(X, y)

    # Feature importance
    imp_df = get_feature_importance(rf, feature_names)
    print("\n  Top Feature Importances (Random Forest):")
    for _, row in imp_df.head(8).iterrows():
        bar = "█" * int(row["importance"] * 200)
        print(f"  {row['feature']:<35} {row['importance']:.4f}  {bar}")

    # Sector-level performance analysis
    if "sector" in df.columns:
        available_features = [c for c in FEATURE_COLS if c in df.columns]
        df_model = df[available_features + [TARGET_COL, "sector"]].dropna()
        X_sector = df_model[available_features]
        print("\n  Sector-level average sentiment vs return correlation:")
        for sector in sorted(df_model["sector"].unique()):
            mask = df_model["sector"] == sector
            if mask.sum() < 10:
                continue
            corr = df_model.loc[mask, "sentiment_full_compound"].corr(
                df_model.loc[mask, "return_30d"] if "return_30d" in df_model.columns
                else df_model.loc[mask, TARGET_COL]
            )
            print(f"  {sector:<30} r = {corr:.3f}")

    return {
        "logistic_regression": {"model": lr, "results": lr_results},
        "random_forest": {"model": rf, "results": rf_results},
        "feature_importance": imp_df,
    }


if __name__ == "__main__":
    run_full_evaluation()
