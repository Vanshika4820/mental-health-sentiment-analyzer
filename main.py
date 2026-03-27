import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("data/dataset.csv")

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['text'])
y = data['label']

model = LogisticRegression()
model.fit(X, y)

# User input
text = input("Enter your text: ")

# Predict
vector = vectorizer.transform([text])
result = model.predict(vector)[0]

print("Sentiment:", result)
