
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
X = np.array([[100], [150], [200], [250], [300]])
y = np.array([500, 750, 1000, 1250, 1500])
model = LinearRegression()
model.fit(X, y)
prediction = model.predict([[350]])
print("Electricity Units: 350")
print("Predicted Bill Amount: ₹", prediction[0])
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.scatter(350, prediction[0], color='green',
            label='Predicted Bill')
plt.xlabel("Electricity Units")
plt.ylabel("Bill Amount (₹)")
plt.title("Electricity Bill Prediction using Linear Regression")
plt.legend()
plt.grid()
plt.show()
