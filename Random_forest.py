import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Dataset from the board
data = pd.DataFrame({
    "Weight":    [150, 180, 120, 130, 170, 110],
    "Diameter":  [7, 8, 6, 6.5, 7.5, 5.5],
    "Sweetness": [6, 5, 8, 9, 6, 8],
    "Fruit":     ["Apple", "Apple", "Orange", "Orange", "Apple", "Orange"],
})

X = data[["Weight", "Diameter", "Sweetness"]]
y = data["Fruit"]

# 1. Train the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 2. Predict the fruit type
new_fruit = pd.DataFrame([[140, 6.5, 8]], columns=X.columns)
prediction = model.predict(new_fruit)[0]

# 3. Model accuracy (measured on the training data)
accuracy = accuracy_score(y, model.predict(X))

# 4. Display the prediction
print("Weight: 140 g, Diameter: 6.5 cm, Sweetness: 8")
print("Predicted fruit:", prediction)
print(f"Model accuracy: {accuracy * 100:.2f}%")