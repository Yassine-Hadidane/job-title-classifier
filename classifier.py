"""Train a Naive Bayes classifier that predicts job title from skills + metadata.

Data caveat (see README for the full investigation): this dataset's text
fields (skills, Job Description, Responsibilities) are template-generated --
only ~376 unique strings across 1.6M rows, about 3 per job title -- so
`skills` alone is a near-perfect deterministic lookup, not a generalizable
signal. Qualifications/Work Type/location, checked independently, carry no
real signal either (a metadata-only model scores *below* the majority
baseline). `check_text_leakage` below quantifies and prints this so the
reported accuracy is never presented without the context needed to judge it.
"""
import argparse

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "job_descriptions.csv"
MODEL_PATH = "model.joblib"
N_CLASSES = 5

TEXT_COL = "skills"
CATEGORICAL_COLS = ["Qualifications", "Work Type", "location"]
FEATURE_COLS = [TEXT_COL] + CATEGORICAL_COLS
TARGET_COL = "Job Title"


def load_data(path=DATA_PATH, n_classes=N_CLASSES):
    df = pd.read_csv(path, usecols=FEATURE_COLS + [TARGET_COL])
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    # Dedup on the full feature combination (not just skills) before the
    # split, so an identical input row can't appear in both train and test
    # and leak the label. Deduping on skills alone would collapse this
    # dataset to ~3 rows per class since skills text is template-generated.
    df = df.drop_duplicates(subset=FEATURE_COLS)

    top_jobs = df[TARGET_COL].value_counts().head(n_classes).index
    df = df[df[TARGET_COL].isin(top_jobs)]

    print(f"Rows after cleaning: {len(df)}")
    print(df[TARGET_COL].value_counts())
    check_text_leakage(df)
    return df


def check_text_leakage(df):
    """Warn if TEXT_COL is close to a deterministic lookup table for the label."""
    purity = df.groupby(TEXT_COL)[TARGET_COL].nunique()
    deterministic_frac = (purity == 1).mean()
    print(
        f"\nLeakage check: {df[TEXT_COL].nunique()} unique '{TEXT_COL}' values across "
        f"{len(df)} rows; {deterministic_frac:.1%} of them map to exactly one job title."
    )
    if deterministic_frac > 0.9:
        print(
            f"WARNING: '{TEXT_COL}' is close to a deterministic lookup table for the label. "
            "High accuracy below likely reflects memorizing this mapping, not a generalizable "
            "skills->title relationship. See README for details."
        )


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=1000, stop_words="english"), TEXT_COL),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    return Pipeline([("features", preprocessor), ("model", MultinomialNB())])


def train(df):
    X, y = df[FEATURE_COLS], df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    baseline = DummyClassifier(strategy="most_frequent", random_state=42)
    baseline.fit(X_train, y_train)
    baseline_acc = accuracy_score(y_test, baseline.predict(X_test))

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=min(5, y_train.value_counts().min()))

    print(f"\nTest set size: {len(y_test)}")
    print(f"Majority-class baseline accuracy: {baseline_acc:.2%}")
    print(f"Naive Bayes accuracy:            {accuracy:.2%}")
    print(f"Cross-val accuracy: {cv_scores.mean():.2%} (+/- {cv_scores.std():.2%})")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix (rows=true, cols=predicted):")
    labels = pipeline.named_steps["model"].classes_
    print(pd.DataFrame(confusion_matrix(y_test, predictions, labels=labels), index=labels, columns=labels))

    return pipeline


def predict_cli(pipeline):
    import matplotlib.pyplot as plt

    print("\nEnter your details (leave blank to skip a field):")
    skills = input("Skills: ").strip()
    if not skills:
        print("Skills are required for a prediction.")
        return
    qualifications = input("Highest qualification (e.g. BCA, MBA, PhD): ").strip() or "Unknown"
    work_type = input("Work type (e.g. Full-Time, Intern, Contract): ").strip() or "Unknown"
    location = input("Location: ").strip() or "Unknown"

    row = pd.DataFrame([{
        TEXT_COL: skills,
        "Qualifications": qualifications,
        "Work Type": work_type,
        "location": location,
    }])

    prediction = pipeline.predict(row)[0]
    probabilities = pipeline.predict_proba(row)[0]
    job_labels = pipeline.named_steps["model"].classes_

    print(f"\nPredicted Job Title: {prediction}")

    colors = ["green" if job == prediction else "steelblue" for job in job_labels]
    plt.figure(figsize=(10, 6))
    plt.bar(job_labels, probabilities * 100, color=colors)
    plt.xticks(rotation=20, ha="right", fontsize=9)
    plt.ylabel("Confidence %")
    plt.title(f"Prediction Confidence for: '{skills[:40]}'")
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA_PATH, help="Path to the job postings CSV.")
    parser.add_argument(
        "--no-predict", action="store_true", help="Train/evaluate only, skip the interactive prompt."
    )
    args = parser.parse_args()

    df = load_data(args.data)
    pipeline = train(df)

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nSaved pipeline to {MODEL_PATH}")

    if not args.no_predict:
        predict_cli(pipeline)


if __name__ == "__main__":
    main()
