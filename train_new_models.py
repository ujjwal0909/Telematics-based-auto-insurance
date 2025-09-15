import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import os

# === Paths ===
DATA_DIR = "Data"
MODEL_DIR = "Models"
os.makedirs(MODEL_DIR, exist_ok=True)

# === 1. Load aligned CSVs ===
profiles = pd.read_csv(os.path.join(DATA_DIR, "sample_driver_profiles_updated_aligned.csv"))
telematics = pd.read_csv(os.path.join(DATA_DIR, "sample_telematics_updated_aligned.csv"))
incidents = pd.read_csv(os.path.join(DATA_DIR, "sample_austin_incidents_updated_aligned.csv"))
risk_scores = pd.read_csv(os.path.join(DATA_DIR, "driver_risk_scores_updated_aligned.csv"))
pricing = pd.read_csv(os.path.join(DATA_DIR, "pricing_results_updated_aligned.csv"))

# === 2. Merge into single dataset (aligned on driver_id) ===
df = risk_scores.merge(profiles, left_on="DRIVER_ID", right_on="driver_id")
df = df.merge(telematics, on="driver_id")
df = df.merge(pricing, on="driver_id")

# === Normalize columns to UPPERCASE (to match feature_names.pkl) ===
df.columns = [c.upper() for c in df.columns]

# === 3. Load feature names (from old pickle if available, else infer) ===
feature_names_path = os.path.join(MODEL_DIR, "feature_names.pkl")
if os.path.exists(feature_names_path):
    with open(feature_names_path, "rb") as f:
        feature_names = pickle.load(f)
else:
    # If no feature_names.pkl exists, take all numeric columns as default
    feature_names = df.select_dtypes(include=["number"]).columns.tolist()
    print("⚠️ No feature_names.pkl found. Using numeric columns from dataset.")

# === 4. Ensure all required features exist ===
for col in feature_names:
    if col not in df.columns:
        print(f"⚠️ Adding missing feature: {col}")
        df[col] = 0

# === Prepare features and target ===
X = df[feature_names].copy()
y = df["RISK_CATEGORY"]

# === Save feature names to Models folder ===
with open(feature_names_path, "wb") as f:
    pickle.dump(feature_names, f)
print("✅ feature_names.pkl rebuilt and saved in Models/")

# === 5. Encode non-numeric features ===
for col in X.columns:
    if X[col].dtype == "object":
        print(f"⚠️ Encoding categorical feature: {col}")
        le = LabelEncoder()
        X.loc[:, col] = le.fit_transform(X[col].astype(str))

# === 6. Handle NaNs in X ===
X = X.fillna(0)

# === 7. Encode target ===
label_encoder_y = LabelEncoder()
y_encoded = label_encoder_y.fit_transform(y)

with open(os.path.join(MODEL_DIR, "label_encoder_y.pkl"), "wb") as f:
    pickle.dump(label_encoder_y, f)

# === 8. Fit new scaler ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

with open(os.path.join(MODEL_DIR, "scaler_standard_new.pkl"), "wb") as f:
    pickle.dump(scaler, f)

# === 9. Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Classes for reports
all_classes = list(range(len(label_encoder_y.classes_)))

# === 10. Train Random Forest ===
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
print("Random Forest Report:\n", classification_report(
    y_test, rf.predict(X_test),
    labels=all_classes,
    target_names=label_encoder_y.classes_,
    zero_division=0
))

with open(os.path.join(MODEL_DIR, "risk_model_random_forest_new.pkl"), "wb") as f:
    pickle.dump(rf, f)

# === 11. Train XGBoost ===
xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    use_label_encoder=False,
    eval_metric="mlogloss"
)
xgb.fit(X_train, y_train)
print("XGBoost Report:\n", classification_report(
    y_test, xgb.predict(X_test),
    labels=all_classes,
    target_names=label_encoder_y.classes_,
    zero_division=0
))

with open(os.path.join(MODEL_DIR, "risk_model_xgboost_new.pkl"), "wb") as f:
    pickle.dump(xgb, f)

# === 12. Train Neural Network (MLP) ===
nn = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
nn.fit(X_train, y_train)
print("Neural Network Report:\n", classification_report(
    y_test, nn.predict(X_test),
    labels=all_classes,
    target_names=label_encoder_y.classes_,
    zero_division=0
))

with open(os.path.join(MODEL_DIR, "risk_model_neural_network_new.pkl"), "wb") as f:
    pickle.dump(nn, f)

print("✅ Training complete. New scaler, models, label encoder, and feature_names saved in Models/ folder")
