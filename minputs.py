import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("Battery_dataset.csv")

X = df[['cycle','chI','chV','chT','disI','disV','disT','BCt']]
y = df[['SOH','RUL']]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

soh_pred = y_pred[:, 0]
rul_pred = y_pred[:, 1]

soh_actual = y_test['SOH'].values
rul_actual = y_test['RUL'].values

print("SOH R2 Score:", r2_score(soh_actual, soh_pred))
print("SOH RMSE:", np.sqrt(mean_squared_error(soh_actual, soh_pred)))

print("RUL R2 Score:", r2_score(rul_actual, rul_pred))
print("RUL RMSE:", np.sqrt(mean_squared_error(rul_actual, rul_pred)))

plt.figure()

plt.scatter(soh_actual, soh_pred, color='blue', label='Predictions')
plt.plot([min(soh_actual), max(soh_actual)],
         [min(soh_actual), max(soh_actual)],
         color='red', linewidth=2, label='Ideal')

plt.xlabel("Actual SOH")
plt.ylabel("Predicted SOH")
plt.title("SOH Prediction (Random Forest)")
plt.legend()
plt.grid()

plt.figure()

plt.scatter(rul_actual, rul_pred, color='green', label='Predictions')
plt.plot([min(rul_actual), max(rul_actual)],
         [min(rul_actual), max(rul_actual)],
         color='orange', linewidth=2, label='Ideal')

plt.xlabel("Actual RUL")
plt.ylabel("Predicted RUL")
plt.title("RUL Prediction (Random Forest)")
plt.legend()
plt.grid()

soh_full_pred = model.predict(X)[:, 0]

plt.figure()

plt.scatter(df['cycle'], df['SOH'], color='purple', label='Actual SOH')
plt.scatter(df['cycle'], soh_full_pred, color='red', label='Predicted SOH')

plt.xlabel("Cycle")
plt.ylabel("SOH")
plt.title("Battery Degradation Curve (Actual vs Predicted)")
plt.legend()
plt.grid()

plt.show()