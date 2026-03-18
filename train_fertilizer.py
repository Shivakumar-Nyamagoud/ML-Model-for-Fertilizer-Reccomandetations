import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

# Load data
df = pd.read_csv("data/data_core.csv")

# -------------------------
# Encode categorical column (Soil Type)
# -------------------------
soil_encoder = LabelEncoder()
df["soil_encoded"] = soil_encoder.fit_transform(df["Soil Type"])

# -------------------------
# Features & Target
# -------------------------
X = df[[
    "Temparature",
    "Humidity",
    "Moisture",
    "Nitrogen",
    "Potassium",
    "phosphorus",
    "soil_encoded"
]]

y = df["Fertilizer Name"]

# -------------------------
# Train-test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Improved RandomForest
# -------------------------
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------
# Save model + encoder
# -------------------------
joblib.dump(model, "fertilizer_full_model.pkl")
joblib.dump(soil_encoder, "soil_encoder.pkl")

print("✅ Full-feature model trained & saved")