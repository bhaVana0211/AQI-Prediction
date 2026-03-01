import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

df = pd.read_csv("city_day.csv")
df = df.dropna()

features = [
    "PM2.5","PM10","NO","NO2",
    "NOx","CO","SO2","O3"
]

X = df[features]
y = df["AQI"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor()
model.fit(X_train, y_train)

pickle.dump(model, open("model.pkl", "wb"))

print("Model saved as model.pkl")