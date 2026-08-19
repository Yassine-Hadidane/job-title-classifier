# Job Title Classifier

A Naive Bayes text classifier for job titles, trained on a Kaggle dataset
of "1.6 million job postings" — with a data-quality investigation that
turned out to be the more interesting part of the project.

## Key finding: the dataset has label leakage

The [source dataset](https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset)
is synthetically generated, not scraped from real postings. Its text
columns (`skills`, `Job Description`, `Responsibilities`) are drawn from a
tiny fixed pool — only **376 unique strings across 1.6M rows**, about 3 per
job title. That means `skills` is a near-perfect deterministic lookup table
for the label, not a generalizable signal: a model doesn't need to learn
anything about which skills suggest which job, it just memorizes which of
the ~3 fixed sentences belongs to which class.

I checked whether the other metadata columns (`Qualifications`, `Work
Type`, `location`) carry real signal instead. They don't — a model trained
on those alone scores **15.9%**, *below* the 21.6% majority-class baseline,
meaning they're uncorrelated noise in this dataset.

Net effect: no feature combination in this dataset supports a genuine
"predict job title from skills" classifier. `classifier.py` trains one
anyway (combining `skills` with the metadata columns to avoid the most
degenerate version of the problem — using `skills` alone collapses to just
15 unique rows after deduping), but it also runs `check_text_leakage()`
automatically and prints a warning when the reported accuracy is
attributable to memorizing a lookup table rather than real generalization.
On the real dataset it prints:

```
Leakage check: 15 unique 'skills' values across 89878 rows; 100.0% of them map to exactly one job title.
WARNING: 'skills' is close to a deterministic lookup table for the label. ...
```

...right before reporting 100% accuracy, so the number is never shown
without the context needed to interpret it correctly.

![Example prediction](Chart_example.png)

This is a real run of the interactive predictor on the actual dataset: one
bar at 100%, the rest at 0%. That flat, all-or-nothing confidence pattern
is itself a symptom of the lookup-table problem above — a model that had
genuinely learned a fuzzy skills→title relationship would show some spread
across classes, not certainty.

## Tech Stack
- Python, Pandas, Scikit-learn, Matplotlib

## How to run

1. Download the dataset from Kaggle (link above) and place
   `job_descriptions.csv` in this folder.
2. Install dependencies: `pip install -r requirements.txt`
3. Train/evaluate: `python classifier.py --no-predict`
4. Or run interactively (adds a prediction + confidence chart for
   skills/qualifications/work type/location you enter):
   `python classifier.py`

Run `python -m pytest tests/` for the test suite (uses a small synthetic
fixture, not the real CSV, including tests that the leakage warning fires
correctly).

## Output
Training prints the cleaned dataset size, class distribution, the leakage
check above, a majority-class baseline, accuracy, cross-validation score, a
classification report, and a confusion matrix — not just a single accuracy
number, since accuracy alone is both misleading with imbalanced classes and,
as above, sometimes misleading on its own terms. The model pipeline
(TF-IDF + one-hot encoding + Naive Bayes) is saved to `model.joblib` so it
doesn't need retraining every run.

## What I learned
- How to load and clean real-world datasets with Pandas
- What TF-IDF is and how it converts text to numbers, and how to combine it
  with categorical features in a single `ColumnTransformer` pipeline
- Why accuracy alone is not evidence a model works — always compare against
  a majority-class baseline and look at per-class precision/recall
- How to detect label leakage: if a feature maps almost 1:1 to the label,
  suspiciously high accuracy means memorization, not learning
- That "1.6 million real job postings" from a dataset description should be
  verified, not trusted — this one turned out to be synthetic/templated
