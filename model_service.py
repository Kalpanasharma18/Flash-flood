"""Training + prediction service. Mirrors the cleaning, split and models of CP_flood_capstone.ipynb."""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "Nepal_Disaster_RAW_Uncleaned_Dataset_v3.xlsx"
MODEL_PATH = BASE / "models" / "flood_risk_model.joblib"
SEED = 42

TIME = "Event Timestamp (UTC)"
TARGET = "System Risk Alert Level"
NUM = ["Water Level (m)", "Discharge Rate (m³/s)", "Seismic Accel (g)", "Surge Rate (m/30min)"]
CAT = ["District", "Station / Location Tag"]
FEATURES = NUM + CAT
CLASSES = ["NORMAL", "ELEVATED ALERT", "WARNING", "CRITICAL FLASH FLOOD"]


def load_clean() -> pd.DataFrame:
    """Same cleaning rules as notebook section 3."""
    df = pd.read_excel(DATA_PATH)
    for c in ["Station / Location Tag", "District", "Infrastructure Status", TARGET]:
        df[c] = df[c].str.strip()
    df["Station / Location Tag"] = df["Station / Location Tag"].str.title()
    df["District"] = df["District"].str.title()
    df[TARGET] = df[TARGET].str.upper()
    df[TIME] = (df[TIME].astype(str).str.replace("/", "-", regex=False).str.replace(".", ":", regex=False))
    df[TIME] = pd.to_datetime(df[TIME], errors="coerce", utc=True)
    nums = NUM + ["NLP Urgency Score", "Affected Pop (Est)"]
    df[nums] = df[nums].apply(pd.to_numeric, errors="coerce")
    df["Discharge Rate (m³/s)"] = df["Discharge Rate (m³/s)"].replace(999999, np.nan)
    df.loc[df["Discharge Rate (m³/s)"] < 0, "Discharge Rate (m³/s)"] = np.nan
    df["Water Level (m)"] = df["Water Level (m)"].replace(-999, np.nan)
    df.loc[~df["NLP Urgency Score"].between(0, 1), "NLP Urgency Score"] = np.nan
    return df.drop_duplicates().dropna(subset=[TIME, TARGET]).sort_values(TIME).reset_index(drop=True)


def make_prep(scale=False):
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    cat_steps = [SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)]
    return ColumnTransformer([("num", make_pipeline(*num_steps), NUM), ("cat", make_pipeline(*cat_steps), CAT)])


def train() -> dict:
    df = load_clean()
    times = df[TIME].drop_duplicates().sort_values().reset_index(drop=True)
    cutoff = times[int(len(times) * 0.8)]
    tr = df[TIME] < cutoff
    Xtr, ytr, Xte, yte = df.loc[tr, FEATURES], df.loc[tr, TARGET], df.loc[~tr, FEATURES], df.loc[~tr, TARGET]
    cv = list(TimeSeriesSplit(n_splits=5).split(Xtr))

    candidates = {
        "Logistic Regression": (LogisticRegression(max_iter=3000, class_weight="balanced"), True),
        "Random Forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                                 random_state=SEED, n_jobs=-1), False),
        "HistGradientBoosting": (HistGradientBoostingClassifier(learning_rate=0.1, max_iter=200, random_state=SEED), False),
    }
    comparison, fitted = [], {}
    for name, (est, scale) in candidates.items():
        pipe = Pipeline([("prep", make_prep(scale)), ("model", est)])
        score = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1_macro").mean()
        fitted[name] = pipe.fit(Xtr, ytr)
        p = fitted[name].predict(Xte)
        comparison.append({"model": name, "cv_f1": round(float(score), 4),
                           "test_acc": round(float(accuracy_score(yte, p)), 4),
                           "test_f1": round(float(f1_score(yte, p, average="macro", zero_division=0)), 4)})
    best = max(comparison, key=lambda r: r["cv_f1"])["model"]
    pipe = fitted[best]
    pred = pipe.predict(Xte)

    labels = [c for c in CLASSES if c in set(df[TARGET])]
    crit = (yte == "CRITICAL FLASH FLOOD").to_numpy()
    crit_recall = float(recall_score(yte, pred, labels=["CRITICAL FLASH FLOOD"], average=None, zero_division=0)[0]) if crit.any() else None
    perm = permutation_importance(pipe, Xte, yte, scoring="f1_macro", n_repeats=8, random_state=SEED)
    importance = sorted(({"feature": f, "value": round(float(v), 4)} for f, v in zip(FEATURES, perm.importances_mean)),
                        key=lambda r: -r["value"])

    audit = df[NUM + [TARGET]].dropna()
    audit_f1 = float(cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=SEED),
                                     audit[NUM], audit[TARGET], cv=5, scoring="f1_macro").mean())

    # UI helpers: slider ranges, station->district map, per-class typical readings (presets)
    ranges = {f: {"min": float(df[f].quantile(0.005)), "max": float(df[f].quantile(0.995)),
                  "median": float(df[f].median())} for f in NUM}
    stations = (df.groupby("Station / Location Tag")["District"].agg(lambda s: s.mode().iat[0]).to_dict())
    presets = {c: {f: float(df.loc[df[TARGET] == c, f].median()) for f in NUM} for c in labels}

    meta = {
        "selected_model": best, "features": FEATURES, "classes": labels,
        "rows": int(len(df)), "train_rows": int(tr.sum()), "test_rows": int((~tr).sum()),
        "distinct_dates": int(df[TIME].dt.date.nunique()),
        "accuracy": round(float(accuracy_score(yte, pred)), 4),
        "macro_f1": round(float(f1_score(yte, pred, average="macro", zero_division=0)), 4),
        "critical_recall": None if crit_recall is None else round(crit_recall, 4),
        "confusion": confusion_matrix(yte, pred, labels=labels).tolist(),
        "comparison": comparison, "importance": importance,
        "label_audit_f1": round(audit_f1, 3),
        "class_counts": {k: int(v) for k, v in df[TARGET].value_counts().items()},
        "ranges": ranges, "stations": stations, "presets": presets,
    }
    joblib.dump({"pipeline": pipe, "metadata": meta}, MODEL_PATH)
    return {"pipeline": pipe, "metadata": meta}


def load_or_train() -> dict:
    """Load the saved model; retrain automatically if missing or built with another scikit-learn version."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    print("Training model from data (first run, ~30s)...")
    return train()


def predict(bundle: dict, values: dict) -> dict:
    meta, pipe = bundle["metadata"], bundle["pipeline"]
    row = pd.DataFrame([{f: values.get(f) for f in FEATURES}])
    proba = pipe.predict_proba(row)[0]
    probs = {c: float(p) for c, p in zip(pipe.classes_, proba)}
    label = max(probs, key=probs.get)
    return {"label": label, "confidence": probs[label],
            "probabilities": {c: probs.get(c, 0.0) for c in meta["classes"]}}


if __name__ == "__main__":
    b = train()
    m = b["metadata"]
    print(json.dumps({k: m[k] for k in ["selected_model", "accuracy", "macro_f1", "critical_recall",
                                        "comparison", "label_audit_f1", "train_rows", "test_rows", "distinct_dates"]}, indent=1))
    print(m["importance"]); print(m["stations"]); print(m["confusion"])
