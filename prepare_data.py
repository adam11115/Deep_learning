from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
FOLDER = Path(__file__).parent

# 1. Chargement
df = pd.read_csv(FOLDER / "bank-full.csv", sep=";")
print("Données brutes :", df.shape)

# 2. Nettoyage
df = df.drop(columns="duration")  # connue seulement après l'appel (fuite de données)
df["contacted_before"] = (df["pdays"] != -1).astype(int)
df["pdays"] = df["pdays"].replace(-1, 0)

X = df.drop(columns="y")
y = (df["y"] == "yes").astype(int).to_numpy()

# 3. Séparation stratifiée 70 / 15 / 15
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)

# 4. Encodage et normalisation, ajustés sur le train uniquement
numeric = X.select_dtypes(include="number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                          sparse_output=False), categorical),
])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# 5. Sauvegarde
np.savez(FOLDER / "bank_prepared.npz",
         feature_names=preprocessor.get_feature_names_out().astype(str),
         X_train=X_train, y_train=y_train,
         X_val=X_val, y_val=y_val,
         X_test=X_test, y_test=y_test)

for name, features, target in [("Train", X_train, y_train),
                               ("Validation", X_val, y_val),
                               ("Test", X_test, y_test)]:
    print(f"{name:<11}: {features.shape}, {target.mean():.1%} de 'yes'")