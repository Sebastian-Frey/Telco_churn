"""Production-grade churn modeling pipeline.

This script:
  - Loads and cleans Telco churn data.
  - Engineers features (scaling + encoding).
  - Trains an XGBoost classifier.
  - Evaluates performance (classification report + confusion matrix).
  - Saves high-quality plots for portfolio and exports the trained model.

Usage:
  python analysis.py

Outputs:
  - outputs/model.pkl
  - outputs/feature_importance.png
  - outputs/churn_distribution.png
  - outputs/correlation_heatmap.png
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
    validation_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


# Plot styling constants
PALETTE = ["#1e293b", "#2563eb", "#94a3b8"]  # Slate & Blue palette
FIG_DPI = 300
FONT_FAMILY = "sans-serif"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def load_and_clean_data(data_path: Path) -> pd.DataFrame:
    """Load raw data and perform initial cleaning."""

    logging.info("Loading data from %s", data_path)
    df = pd.read_csv(data_path)

    # Ensure consistent column names
    df.columns = df.columns.str.strip()

    # Convert TotalCharges to numeric and impute missing values.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        median_total = df["TotalCharges"].median()
        df["TotalCharges"] = df["TotalCharges"].fillna(median_total)
        logging.info("Filled %d missing TotalCharges with median %.2f", df["TotalCharges"].isna().sum(), median_total)

    # Drop customerID as it is an identifier and not predictive
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    return df


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, ColumnTransformer]:
    """Prepare features and target for modeling.

    Returns:
        X: features dataframe
        y: target series
        preprocessor: fitted ColumnTransformer that can be used on new data
    """

    if "Churn" not in df.columns:
        raise ValueError("Expected 'Churn' column in data")

    df = df.copy()

    # Target encoding: Yes=1, No=0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # We drop rows where Churn is missing after mapping (if any)
    df = df[df["Churn"].notna()].reset_index(drop=True)

    y = df["Churn"].astype(int)

    X = df.drop(columns=["Churn"])

    # Identify numerical and categorical columns.
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    logging.info("Numeric features (%d): %s", len(numeric_cols), numeric_cols)
    logging.info("Categorical features (%d): %s", len(categorical_cols), categorical_cols)

    # Preprocessing pipeline
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    return X, y, preprocessor


def make_feature_names(preprocessor: ColumnTransformer, X: pd.DataFrame) -> list[str]:
    """Return feature names after ColumnTransformer processing."""

    # sklearn 1.0+ provides get_feature_names_out.
    return preprocessor.get_feature_names_out(X.columns).tolist()


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split X/y into training, validation, and test sets."""

    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Keep validation size relative to the remaining data.
    val_fraction = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_fraction,
        stratify=y_temp,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    """Create a modeling pipeline with an XGBoost classifier."""

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.1,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    eval_metric="logloss",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def tune_hyperparameters(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    output_dir: Path,
) -> Pipeline:
    """Tune hyperparameters using GridSearchCV and save tuning visualizations."""

    param_grid = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [3, 5, 7],
        "classifier__learning_rate": [0.01, 0.1],
        "classifier__subsample": [0.6, 0.8, 1.0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
        return_train_score=True,
    )

    logging.info("Running hyperparameter tuning (GridSearchCV)")
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    best_params_path = output_dir / "grid_search_best_params.txt"
    best_params_path.write_text(str(grid.best_params_))

    plot_grid_search_results(grid, output_dir)
    plot_validation_curve(best, X_train, y_train, output_dir)

    return best


def plot_grid_search_results(grid: GridSearchCV, output_dir: Path) -> None:
    """Visualize the best GridSearchCV parameter combinations."""

    df = pd.DataFrame(grid.cv_results_)
    df = df.sort_values("mean_test_score", ascending=False).head(15)
    df["params_str"] = (
        df["params"]
        .apply(lambda d: ", ".join(f"{k.split('__')[-1]}={v}" for k, v in d.items()))
    )

    sns.set_theme(style="whitegrid", palette=PALETTE, rc={"font.family": FONT_FAMILY})
    fig, ax = plt.subplots(figsize=(10, 6), dpi=FIG_DPI)
    sns.barplot(
        data=df,
        x="mean_test_score",
        y="params_str",
        color=PALETTE[1],
        ax=ax,
    )
    ax.set_title("Top Grid Search Results (ROC AUC)")
    ax.set_xlabel("Mean CV ROC AUC")
    ax.set_ylabel("Parameter combination")
    fig.tight_layout()
    fig.savefig(output_dir / "grid_search_results.png", dpi=FIG_DPI)
    plt.close(fig)


def plot_validation_curve(
    estimator: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    output_dir: Path,
) -> None:
    """Generate a validation curve for a key hyperparameter."""

    param_name = "classifier__n_estimators"
    param_range = [50, 100, 150, 200, 300, 400]

    train_scores, test_scores = validation_curve(
        estimator,
        X,
        y,
        param_name=param_name,
        param_range=param_range,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="roc_auc",
        n_jobs=-1,
    )

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    sns.set_theme(style="whitegrid", palette=PALETTE, rc={"font.family": FONT_FAMILY})
    fig, ax = plt.subplots(figsize=(8, 6), dpi=FIG_DPI)
    ax.plot(param_range, train_mean, label="Train", color=PALETTE[0])
    ax.fill_between(
        param_range,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.1,
        color=PALETTE[2],
    )
    ax.plot(param_range, test_mean, label="Validation", color=PALETTE[1])
    ax.fill_between(
        param_range,
        test_mean - test_std,
        test_mean + test_std,
        alpha=0.1,
        color=PALETTE[2],
    )
    ax.set_title("Validation Curve: n_estimators")
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("ROC AUC")
    ax.legend()
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig(output_dir / "validation_curve.png", dpi=FIG_DPI)
    plt.close(fig)


def plot_cv_score_distribution(
    estimator: Pipeline, X: pd.DataFrame, y: pd.Series, output_dir: Path
) -> None:
    """Plot distribution of cross-validation scores."""

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        estimator, X, y, cv=cv, scoring="roc_auc", n_jobs=-1
    )

    sns.set_theme(style="whitegrid", palette=PALETTE, rc={"font.family": FONT_FAMILY})
    fig, ax = plt.subplots(figsize=(6, 4), dpi=FIG_DPI)
    sns.boxplot(x=scores, color=PALETTE[0], ax=ax)
    sns.stripplot(x=scores, color=PALETTE[1], size=8, ax=ax)
    ax.set_title("Cross-Validation ROC AUC Distribution")
    ax.set_xlabel("ROC AUC")
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(output_dir / "cv_score_distribution.png", dpi=FIG_DPI)
    plt.close(fig)


def evaluate_split(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    split_name: str,
    output_dir: Path,
) -> None:
    """Evaluate model performance on a given split and save artifacts."""

    y_pred = pipeline.predict(X)

    report = classification_report(y, y_pred, target_names=["No", "Yes"])
    logging.info("%s classification report:\n%s", split_name.title(), report)

    report_path = output_dir / f"{split_name}_classification_report.txt"
    report_path.write_text(report)

    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    sns.set_theme(style="whitegrid", palette=PALETTE, rc={"font.family": FONT_FAMILY})
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No", "Yes"])
    fig, ax = plt.subplots(figsize=(5, 4), dpi=FIG_DPI)
    disp.plot(ax=ax, cmap="Blues")
    ax.set_title(f"{split_name.title()} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / f"{split_name}_confusion_matrix.png", dpi=FIG_DPI)
    plt.close(fig)


def plot_feature_importance(
    pipeline: Pipeline, X_train: pd.DataFrame, output_dir: Path, top_n: int = 10
) -> None:
    """Plot and save the top N most important features."""

    model: XGBClassifier = pipeline.named_steps["classifier"]
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]

    feature_names = make_feature_names(preprocessor, X_train)
    importances = model.feature_importances_

    df_fi = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    sns.set_theme(style="whitegrid", palette=PALETTE, rc={"font.family": FONT_FAMILY})
    fig, ax = plt.subplots(figsize=(10, 6), dpi=FIG_DPI)
    sns.barplot(
        data=df_fi,
        y="feature",
        x="importance",
        color=PALETTE[0],
        ax=ax,
    )
    ax.set_title(f"Top {top_n} Drivers of Churn")
    ax.set_xlabel("Feature importance")
    ax.set_ylabel("")
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=FIG_DPI)
    plt.close(fig)


def plot_churn_distribution(df: pd.DataFrame, output_dir: Path) -> None:
    """Save a donut chart showing churn vs retention."""

    counts = df["Churn"].value_counts().rename(index={0: "Retained", 1: "Churned"})
    labels = counts.index.tolist()
    sizes = counts.values

    sns.set_theme(style="white", palette=PALETTE, rc={"font.family": FONT_FAMILY})
    fig, ax = plt.subplots(figsize=(6, 6), dpi=FIG_DPI)

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=[PALETTE[0], PALETTE[1]],
        wedgeprops={"width": 0.35, "edgecolor": "w"},
        textprops={"color": "#1b1b1b"},
    )

    ax.set(aspect="equal")
    ax.set_title("Churn vs Retention")

    # Add centre circle for donut style.
    centre_circle = plt.Circle((0, 0), 0.55, fc="white")
    fig.gca().add_artist(centre_circle)

    plt.tight_layout()
    fig.savefig(output_dir / "churn_distribution.png", dpi=FIG_DPI)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> None:
    """Save heatmap highlighting relationships between tenure, charges, and churn."""

    subset = df[["tenure", "MonthlyCharges", "TotalCharges", "Churn"]].copy()

    # Ensure the churn column is numeric for correlation (data may still be 'Yes'/'No').
    if subset["Churn"].dtype == object:
        subset["Churn"] = subset["Churn"].map({"Yes": 1, "No": 0})

    subset["Churn"] = pd.to_numeric(subset["Churn"], errors="coerce").astype(int)
    corr = subset.corr()

    sns.set_theme(style="white", palette=PALETTE, rc={"font.family": FONT_FAMILY})
    fig, ax = plt.subplots(figsize=(6, 5), dpi=FIG_DPI)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=FIG_DPI)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "data.csv"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_data(data_path)
    X, y, preprocessor = engineer_features(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    base_pipeline = build_pipeline(preprocessor)
    best_pipeline = tune_hyperparameters(base_pipeline, X_train, y_train, output_dir)

    evaluate_split(best_pipeline, X_val, y_val, "validation", output_dir)
    evaluate_split(best_pipeline, X_test, y_test, "test", output_dir)

    # Cross-validation scores on combined train+validation set.
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)
    plot_cv_score_distribution(best_pipeline, X_train_val, y_train_val, output_dir)

    plot_feature_importance(best_pipeline, X_train, output_dir)
    plot_churn_distribution(df, output_dir)
    plot_correlation_heatmap(df, output_dir)

    model_path = output_dir / "model.pkl"
    joblib.dump(best_pipeline, model_path)
    logging.info("Saved trained model to %s", model_path)


if __name__ == "__main__":
    main()
