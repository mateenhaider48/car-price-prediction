import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor


df = pd.read_csv(r"C:\Users\User\OneDrive\Desktop\All-Projects\Python\ML\car-price-prediction\ford.csv")

df.drop_duplicates(inplace=True)

df["transmission"] = df["transmission"].map({
    "Automatic": 1,
    "Manual": 0
})

df["tax"] = df["tax"].replace(0,np.nan).fillna(df["tax"].mean())

df["engineSize"] = (
    df["engineSize"]
    .replace(0,np.nan)
    .fillna(df["engineSize"].mean())
)


X = df.drop("price",axis=1)
y = df["price"]


X = pd.get_dummies(
    X,
    columns=["model","transmission","fuelType"],
    drop_first=True
)


numerical_col=[
    "year",
    "mileage",
    "tax",
    "mpg",
    "engineSize"
]


scaler=StandardScaler()

X[numerical_col]=scaler.fit_transform(
    X[numerical_col]
)


model=RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


model.fit(X,y)
joblib.dump(model, "ford_model.pkl", compress=3)
joblib.dump(X.columns, "columns.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model saved")