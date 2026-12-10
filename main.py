import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("Battery_dataset.csv")

print(df.head()) 

plt.figure()

plt.plot(df['cycle'], df['SOH'])
plt.xlabel("Cycle")
plt.ylabel("SOH")
plt.title("Battery Degradation Curve")

plt.show()


X = df[['cycle']]
y = df['SOH']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

sorted_index = np.argsort(X_test['cycle'])

X_test = X_test.iloc[sorted_index]
y_test = y_test.iloc[sorted_index]
y_pred = y_pred[sorted_index]

plt.figure()

plt.scatter(X_test, y_test, label="Actual")
plt.plot(X_test, y_pred, color='red', label="Predicted")

plt.xlabel("Cycle")
plt.ylabel("SOH")
plt.title("ML Prediction vs Actual")

plt.legend()

plt.show()