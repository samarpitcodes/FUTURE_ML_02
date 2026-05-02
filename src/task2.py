import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

# load data

data = pd.read_csv("data/customer_support_tickets.csv")

# rename columns (if needed)
data.rename(columns={
    "Ticket Description": "text",
    "Ticket Type": "category",
    "Ticket Priority": "priority"
}, inplace=True)

# keep only required columns
data = data[['text', 'category', 'priority']].dropna()

print(data.head())


# text cleaning
data['text'] = data['text'].str.lower()

# feature extraction

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(data['text'])

# target
y = data['category']

# train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# model training
model = LogisticRegression()
model.fit(X_train, y_train)

# predictions

predictions = model.predict(X_test)

# evaluation
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# sample prediction
sample_text = ["My payment failed but money was deducted"]

sample_vec = vectorizer.transform(sample_text)
prediction = model.predict(sample_vec)

print("\nSample Prediction:", prediction[0])