import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("job_descriptions.csv")

# Clean data
df = df.drop_duplicates(subset=["skills"])
top_jobs = df["Job Title"].value_counts().head(5).index
df = df[df["Job Title"].isin(top_jobs)]
df = df.dropna(subset=["skills", "Job Title"])

# Input and output
X = df["skills"]
y = df["Job Title"]

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert text to numbers
vectorizer = TfidfVectorizer(max_features=1000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train the model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Test it
predictions = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, predictions) * 100
print(f"Accuracy: {accuracy:.2f}%")

# Predict from user input
my_skills = input("\nEnter your skills: ")
my_skills_vec = vectorizer.transform([my_skills])
prediction = model.predict(my_skills_vec)
print(f"Predicted Job Title: {prediction[0]}")

# Show prediction confidence for each job title
probabilities = model.predict_proba(my_skills_vec)[0]
job_labels = model.classes_

colors = ["green" if job == prediction[0] else "steelblue" for job in job_labels]
plt.figure(figsize=(10, 6))
plt.bar(job_labels, probabilities * 100, color=colors)
plt.xticks(rotation=20, ha="right", fontsize=9)
plt.ylabel("Confidence %")
plt.title(f"Prediction Confidence for: '{my_skills[:40]}...'")
plt.tight_layout()
plt.show()