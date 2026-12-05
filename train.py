"""Train both models exactly as in Smart_Agricultural_Advisor.ipynb and save them to ./models.

Run:  python train.py
Data: data/Crop recommendation dataset.csv  and  data/Crop Yiled with Soil and Weather.csv
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from crop_map import crop_map

BASE = Path(__file__).resolve().parent
CROP_CSV = BASE / "data" / "Crop recommendation dataset.csv"
YIELD_CSV = BASE / "data" / "Crop Yiled with Soil and Weather.csv"
OUT = BASE / "models"
NUMERIC = ["SOIL_PH", "TEMP", "RELATIVE_HUMIDITY", "N", "P", "K"]


def clean_crop_data():
    df = pd.read_csv(CROP_CSV)
    df["SEASON"] = df["SEASON"].map({"kharif": "autumn", "rabi": "spring", "Zaid": "summer"})
    soil = (df["SOIL"].astype(str).str.replace("\xa0", " ", regex=False)
            .str.replace(r"\s+", " ", regex=True).str.strip().str.lower())
    df["soil_clean"] = soil.replace({
        "light soi": "light soil",
        "salty clay loamy soil": "silty clay loamy soil",
        "well-grained deep loamy moist soil": "well-drained deep loamy moist soil",
    })
    crops = (df["CROPS"].astype(str).str.replace("\xa0", " ", regex=False)
             .str.replace(r"\s+", " ", regex=True).str.strip().str.lower())
    df["crop"] = crops.map(crop_map).fillna(crops.str.title())
    drop = ["TYPE_OF_CROP", "SOIL_PH_HIGH", "CROPDURATION_MAX", "MAX_TEMP", "WATERREQUIRED_MAX",
            "RELATIVE_HUMIDITY_MAX", "N_MAX", "P_MAX", "K_MAX", "WATERREQUIRED", "CROPDURATION",
            "HARVESTED", "SOWN", "SOIL", "CROPS"]
    return df.drop(columns=drop)


def train_crop():
    df = clean_crop_data()
    features, target = df.drop("crop", axis=1), df["crop"]
    Xtr, Xte, ytr, yte = train_test_split(features, target, test_size=0.2, random_state=42, shuffle=True)
    Xtr, Xte = Xtr.copy(), Xte.copy()
    encoders = {}
    for col in features.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        Xtr[col] = le.fit_transform(Xtr[col])
        Xte[col] = le.transform(Xte[col])
        encoders[col] = le
    scaler = StandardScaler()
    Xtr_s, Xte_s = scaler.fit_transform(Xtr), scaler.transform(Xte)
    rf = RandomForestClassifier(n_estimators=200, criterion="gini", max_depth=20,
                                random_state=42, n_jobs=-1).fit(Xtr_s, ytr)
    acc = accuracy_score(yte, rf.predict(Xte_s))
    print(f"Crop recommendation accuracy: {acc * 100:.2f}%  ({len(df)} rows, {df['crop'].nunique()} crops)")
    joblib.dump({"model": rf, "encoders": encoders, "scaler": scaler, "columns": list(features.columns)},
                OUT / "crop_model.joblib", compress=3)

    profile = {}
    for crop, g in df.groupby("crop"):
        profile[crop] = {c: [float(g[c].quantile(.1)), float(g[c].quantile(.9))] for c in NUMERIC}
        profile[crop]["season"] = g["SEASON"].value_counts().index[0]
        profile[crop]["water_source"] = g["WATER_SOURCE"].value_counts().index[0]
    return acc, features, profile, encoders


def train_yield():
    df = pd.read_csv(YIELD_CSV).rename(columns={"yeild": "yield"}).drop_duplicates()
    X, y = df.drop(columns=["yield"]), df["yield"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    Xtr_s, Xte_s = scaler.fit_transform(Xtr), scaler.transform(Xte)
    model = xgb.XGBRegressor(learning_rate=0.3, n_estimators=50, max_depth=None, random_state=42)
    model.fit(Xtr_s, ytr)
    pred = model.predict(Xte_s)
    r2, mae = r2_score(yte, pred), mean_absolute_error(yte, pred)
    print(f"Yield model R2: {r2 * 100:.2f}%  MAE: {mae:.3f}  ({len(df)} rows)")
    joblib.dump({"model": model, "scaler": scaler, "columns": list(X.columns)},
                OUT / "yield_model.joblib", compress=3)
    return r2, mae, df


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    acc, features, profile, encoders = train_crop()
    r2, mae, ydf = train_yield()
    options = {
        "season": list(encoders["SEASON"].classes_),
        "water_source": list(encoders["WATER_SOURCE"].classes_),
        "soil": list(encoders["soil_clean"].classes_),
        "ranges": {c: [float(features[c].min()), float(features[c].max())] for c in NUMERIC},
        "yield_input_ranges": {c: [float(ydf[c].min()), float(ydf[c].max())]
                               for c in ["Fertilizer", "temp", "N", "P", "K"]},
        "yield_range": [float(ydf["yield"].min()), float(ydf["yield"].max())],
        "yield_percentiles": {str(q): float(ydf["yield"].quantile(q / 100)) for q in (33, 67)},
        "fertilizer_default": round(float(ydf["Fertilizer"].mean()), 1),
        "crop_profile": profile,
        "metrics": {"crop_accuracy": round(acc * 100, 2), "yield_r2": round(r2 * 100, 2),
                    "yield_mae": round(mae, 3)},
    }
    (OUT / "options.json").write_text(json.dumps(options, indent=1))
    print("Saved models/crop_model.joblib, models/yield_model.joblib, models/options.json")
