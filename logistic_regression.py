
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([1, 0, 1, 0, 0, 0])
model = LogisticRegression()
model.fit(X, y)
prediction = model.predict([[4]])
print("Years of Experience: 4")
if prediction[0] == 1:
    print("Employee will Resign")
else:
    print("Employee will Not Resign")
probability = model.predict_proba([[4]])
print("Probability:", probability[0])
plt.scatter(X, y, color='blue', label='Actual Data')
X_line = np.linspace(1, 6, 100).reshape(-1, 1)
y_line = model.predict_proba(X_line)[:, 1]
plt.plot(X_line, y_line, color='red',
         label='Logistic Regression Curve')
plt.xlabel("Years of Experience")
plt.ylabel("Probability of Resigning")
plt.title("Employee Resignation Prediction")
plt.legend()
plt.grid()
plt.show()

