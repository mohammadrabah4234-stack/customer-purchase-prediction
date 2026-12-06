"""Train, compare and save the customer purchase model.

Usage:
    python train.py
Outputs:
    model.pkl, scaler.pkl          -> used by app.py
    reports/metrics.json           -> evaluation numbers
    reports/*.png                  -> evaluation plots
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
FEATURES = ["Age", "EstimatedSalary"]
TARGET = "Purchased"
SEED = 42


def load_data(path=ROOT / "data.csv"):
    df = pd.read_csv(path).dropna().drop_duplicates()
    return df[FEATURES], df[TARGET]


def main():
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # 1) Compare candidate models with 5-fold CV on the training set only
    candidates = {
        "Logistic Regression": LogisticRegression(),
        "KNN (k=5)": KNeighborsClassifier(),
        "Random Forest": RandomForestClassifier(random_state=SEED),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = {}
    for name, clf in candidates.items():
        scores = cross_val_score(make_pipeline(StandardScaler(), clf), X_train, y_train, cv=cv)
        cv_scores[name] = {"mean": round(scores.mean(), 4), "std": round(scores.std(), 4)}
        print(f"{name:20s} CV accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")

    # 2) Final model: the candidate with the best cross-validated accuracy
    best_name = max(cv_scores, key=lambda n: cv_scores[n]["mean"])
    print(f"Selected model: {best_name}")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = candidates[best_name].fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    metrics = {
        "selected_model": best_name,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_accuracy": round(model.score(X_train_s, y_train), 4),
        "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "cv_accuracy": cv_scores,
    }
    if hasattr(model, "coef_"):
        metrics["coefficients"] = dict(zip(FEATURES, map(float, model.coef_[0].round(4))))
    print(classification_report(y_test, y_pred, target_names=["No purchase", "Purchase"]))
    print(json.dumps(metrics, indent=2))

    # 3) Save artifacts
    joblib.dump(model, ROOT / "model.pkl")
    joblib.dump(scaler, ROOT / "scaler.pkl")
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 4) Plots
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["No", "Yes"], cmap="Blues"
    )
    plt.title("Confusion matrix (test set)")
    plt.savefig(reports / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title("ROC curve (test set)")
    plt.savefig(reports / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Decision boundary over the real feature space
    ages = pd.Series(range(17, 61))
    sals = pd.Series(range(15000, 125001, 1000))
    grid = pd.DataFrame([(a, s) for a in ages for s in sals], columns=FEATURES)
    zz = model.predict_proba(scaler.transform(grid))[:, 1].reshape(len(ages), len(sals))
    fig, ax = plt.subplots(figsize=(7, 5))
    cs = ax.contourf(ages, sals, zz.T, levels=20, cmap="RdBu_r", alpha=0.6)
    fig.colorbar(cs, label="P(purchase)")
    ax.scatter(X["Age"], X["EstimatedSalary"], c=y, cmap="coolwarm", edgecolor="k", s=25)
    ax.set_xlabel("Age")
    ax.set_ylabel("Estimated salary")
    ax.set_title("Decision boundary")
    fig.savefig(reports / "decision_boundary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
