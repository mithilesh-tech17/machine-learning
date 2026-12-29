
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# Step 1: Create dataset
# Input: Glucose, BMI, Age, Blood Pressure

X = np.array([
    [85, 22.5, 25, 70],
    [90, 24.0, 30, 75],
    [110, 26.5, 35, 80],
    [120, 28.0, 40, 85],
    [140, 32.0, 45, 90],
    [150, 34.5, 50, 95],
    [160, 36.0, 55, 100],
    [180, 38.5, 60, 105],
    [95, 23.0, 28, 72],
    [130, 30.0, 42, 88]
])

# Output: 0 = Non-Diabetic, 1 = Diabetic
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])

# Step 2: Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Step 3: Train the model
model.fit(X, y)

# Step 4: Get patient details
glucose = float(input("Enter Glucose Level: "))
bmi = float(input("Enter BMI: "))
age = float(input("Enter Age: "))
bp = float(input("Enter Blood Pressure: "))

# Step 5: Predict diabetes
patient = np.array([[glucose, bmi, age, bp]])

prediction = model.predict(patient)

# Step 6: Display result
if prediction[0] == 1:
    print("Prediction: Diabetic")
else:
    print("Prediction: Non-Diabetic")

# Step 7: Display probability
probability = model.predict_proba(patient)

print("Non-Diabetic Probability:", probability[0][0])
print("Diabetic Probability:", probability[0][1])

# Step 8: Visualize the dataset
plt.scatter(X[:, 0], y, color='blue',
            label='Actual Data')

plt.xlabel("Glucose Level")
plt.ylabel("Diabetes (0 = No, 1 = Yes)")
plt.title("Diabetes Prediction using Logistic Regression")
plt.yticks([0, 1], ["Non-Diabetic", "Diabetic"])
plt.legend()
plt.grid()
plt.show()
