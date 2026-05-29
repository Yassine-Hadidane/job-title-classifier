# Job Title Classifier

A machine learning project that predicts your job title based on your skills.

## About
This was my second ML project. I trained a Naive Bayes classifier on a dataset 
of 1.6 million real job postings. The model learns patterns between skills and 
job titles, then predicts which job fits a given skill set.

## Tech Stack
- Python
- Pandas
- Scikit-learn
- Matplotlib

## How to run

1. Download the dataset from Kaggle:
   https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset

2. Install dependencies:
   pip install pandas scikit-learn matplotlib seaborn

3. Run the project:
   python classifier.py

4. Enter your skills when prompted.

## Output
The model predicts the most likely job title and shows a confidence chart 
for all 5 job titles. Green bar = predicted job.

## Model Performance
Accuracy: 66.67% on test set (20% of the dataset)

## What I learned
- How to load and clean real world datasets with Pandas
- What TF-IDF is and how it converts text to numbers
- How to train a Naive Bayes classifier with Scikit-learn
- The difference between training data and test data
- How to evaluate a model with accuracy score
- Why models fail and how to explain their weaknesses