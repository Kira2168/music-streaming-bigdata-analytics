import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from xgboost import XGBClassifier, XGBRegressor

from features import load_and_prepare_data, build_preprocessor

OUT_DIR = os.path.join("ml", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("=== [1/4] Loading Engineered Features & Stratified 80/20 Split ===")
X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = load_and_prepare_data()
preprocessor = build_preprocessor()

# 2. Classification Models (Primary Task: Hit Track popularity >= 65)
print("=== [2/4] Training & Tuning Classification Models ===")
scale_pos = float((y_cls_train == 0).sum() / max((y_cls_train == 1).sum(), 1))

log_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
])

rf_cls_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )),
])

xgb_cls_base = Pipeline([
    ("prep", preprocessor),
    ("model", XGBClassifier(
        eval_metric="logloss",
        scale_pos_weight=scale_pos,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
xgb_cls_search = RandomizedSearchCV(
    xgb_cls_base,
    param_distributions={
        "model__n_estimators": list((150, 220)),
        "model__max_depth": list((5, 7)),
        "model__learning_rate": list((0.05, 0.1)),
    },
    n_iter=4,
    scoring="f1",
    cv=cv,
    n_jobs=1,
    random_state=42,
)


cls_models = {
    "Logistic Regression": log_pipe,
    "Random Forest Classifier": rf_cls_pipe,
    "XGBoost Classifier (Tuned)": xgb_cls_search,
}

cls_results = []
for name, model in cls_models.items():
    model.fit(X_train, y_cls_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    row = {
        "Model": name,
        "Accuracy": round(float(accuracy_score(y_cls_test, preds)), 4),
        "Precision": round(float(precision_score(y_cls_test, preds, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_cls_test, preds, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_cls_test, preds, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_cls_test, probs)), 4),
    }
    cls_results.append(row)
    print("  ->", row)

cls_df = pd.DataFrame(cls_results)
cls_df.to_csv(os.path.join(OUT_DIR, "classification_metrics.csv"), index=False)

# 3. Regression Models (Secondary Task: Continuous Popularity 0-100)
print("=== [3/4] Training Regression Models ===")
reg_models = {
    "Ridge Regression": Pipeline([
        ("prep", preprocessor),
        ("model", Ridge(alpha=1.0)),
    ]),
    "Random Forest Regressor": Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=120, max_depth=16, n_jobs=-1, random_state=42
        )),
    ]),
    "XGBoost Regressor": Pipeline([
        ("prep", preprocessor),
        ("model", XGBRegressor(
            n_estimators=220,
            max_depth=7,
            learning_rate=0.08,
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
        )),
    ]),
}

reg_results = []
for name, model in reg_models.items():
    model.fit(X_train, y_reg_train)
    preds = np.clip(model.predict(X_test), 0, 100)
    rmse = float(np.sqrt(mean_squared_error(y_reg_test, preds)))
    row = {
        "Model": name,
        "RMSE": round(rmse, 4),
        "MAE": round(float(mean_absolute_error(y_reg_test, preds)), 4),
        "R2": round(float(r2_score(y_reg_test, preds)), 4),
    }
    reg_results.append(row)
    print("  ->", row)

reg_df = pd.DataFrame(reg_results)
reg_df.to_csv(os.path.join(OUT_DIR, "regression_metrics.csv"), index=False)

# 4. Save Charts & Best Hyperparameters
print("=== [4/4] Saving Evaluation Charts & Top 15 Feature Importances ===")
fig, ax = plt.subplots(figsize=(8, 4.5))
x_idx = np.arange(len(cls_df))
width = 0.35
ax.bar(x_idx - width / 2, cls_df["F1_Score"], width, label="F1-Score")
ax.bar(x_idx + width / 2, cls_df["ROC_AUC"], width, label="ROC-AUC")
ax.set_xticks(x_idx)
ax.set_xticklabels(cls_df["Model"], rotation=10)
ax.set_ylim(0, 1.05)
ax.set_title("Hit Track Classification: F1-Score vs. ROC-AUC")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "01_classification_comparison.png"), dpi=160)
plt.close()

best_xgb_pipe = xgb_cls_search.best_estimator_
feature_names = best_xgb_pipe.named_steps["prep"].get_feature_names_out()
importances = best_xgb_pipe.named_steps["model"].feature_importances_
imp_series = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(15)
imp_series.to_csv(os.path.join(OUT_DIR, "top_15_features.csv"), header=["importance"])

fig, ax = plt.subplots(figsize=(8, 5))
imp_series.iloc[::-1].plot(kind="barh", ax=ax, color="#1DB954")
ax.set_title("Top 15 Feature Importances (Tuned XGBoost Classifier)")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "02_feature_importance_top15.png"), dpi=160)
plt.close()

with open(os.path.join(OUT_DIR, "best_xgb_params.json"), "w") as f:
    json.dump(xgb_cls_search.best_params_, f, indent=2)

print("=== SUCCESS! All ML metrics & charts saved to ml/outputs/ ===")
