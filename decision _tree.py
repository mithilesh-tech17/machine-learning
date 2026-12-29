import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
data = pd.DataFrame({
    "Weather":     ["Sunny", "Sunny", "Cloudy", "Rainy", "Cloudy", "Cloudy"],
    "Temperature": ["Hot",   "Hot",   "Cool",   "Hot",   "Cool",   "Hot"],
    "PlayCricket": ["No",    "No",    "Yes",    "No",    "Yes",    "No"],
})

features = ["Weather", "Temperature"]
target = "PlayCricket"
weather_enc = LabelEncoder()
temp_enc = LabelEncoder()
play_enc = LabelEncoder()
X = pd.DataFrame({
    "Weather": weather_enc.fit_transform(data["Weather"]),
    "Temperature": temp_enc.fit_transform(data["Temperature"]),
})
y = play_enc.fit_transform(data[target])
model = DecisionTreeClassifier(criterion="gini", random_state=0)
model.fit(X, y)
print("Input features:", features)
print("Target variable:", target)
print("\nDecision Tree:")
print(export_text(model, feature_names=features))
new_day = pd.DataFrame({
    "Weather": weather_enc.transform(["Sunny"]),
    "Temperature": temp_enc.transform(["Cool"]),
})
prediction = play_enc.inverse_transform(model.predict(new_day))[0]
print("Play cricket on a Sunny day with Cool temperature?", prediction)

plt.figure(figsize=(6, 4))
plot_tree(model, feature_names=features,
          class_names=list(play_enc.classes_), filled=True)
plt.show()
