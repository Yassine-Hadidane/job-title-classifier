import random

import pandas as pd
import pytest

from classifier import FEATURE_COLS, TARGET_COL, TEXT_COL, check_text_leakage, load_data, train

TITLES = ["Data Scientist", "Data Analyst", "Backend Engineer", "DevOps Engineer", "QA Engineer"]
SKILL_POOL = {
    "Data Scientist": ["Python, Pandas, Machine Learning", "Python, TensorFlow, Statistics", "R, SQL, Machine Learning"],
    "Data Analyst": ["SQL, Excel, Tableau", "SQL, PowerBI, Excel", "Python, SQL, Reporting"],
    "Backend Engineer": ["Java, Spring, SQL", "Python, Django, PostgreSQL", "Go, Docker, Kubernetes"],
    "DevOps Engineer": ["Docker, Kubernetes, AWS", "Terraform, AWS, CI/CD", "Jenkins, Docker, Linux"],
    "QA Engineer": ["Selenium, Python, Testing", "JIRA, Manual Testing, SQL", "Cypress, JavaScript, Testing"],
}
QUALIFICATIONS = ["BCA", "MCA", "MBA", "PhD", "M.Tech"]
WORK_TYPES = ["Full-Time", "Intern", "Contract", "Part-Time", "Temporary"]
LOCATIONS = ["Berlin", "Dusseldorf", "Munich", "Hamburg", "Cologne"]


@pytest.fixture
def synthetic_csv(tmp_path):
    random.seed(0)
    rows = []
    for title in TITLES:
        options = SKILL_POOL[title]
        for i in range(60):
            base = options[i % len(options)]
            rows.append({
                "Job Title": title,
                "skills": f"{base} {i}" if i % 5 == 0 else base,
                "Qualifications": random.choice(QUALIFICATIONS),
                "Work Type": random.choice(WORK_TYPES),
                "location": random.choice(LOCATIONS),
            })
    # A few noisy/missing rows real data would have.
    rows.append({"Job Title": "Data Scientist", "skills": None, "Qualifications": "BCA", "Work Type": "Full-Time", "location": "Berlin"})
    rows.append({"Job Title": None, "skills": "Python, SQL", "Qualifications": "BCA", "Work Type": "Full-Time", "location": "Berlin"})

    df = pd.DataFrame(rows)
    path = tmp_path / "job_descriptions.csv"
    df.to_csv(path, index=False)
    return path


def test_load_data_drops_na_and_keeps_top_classes(synthetic_csv):
    df = load_data(synthetic_csv)
    assert df[FEATURE_COLS].isna().sum().sum() == 0
    assert df["Job Title"].isna().sum() == 0
    assert set(df["Job Title"].unique()) <= set(TITLES)
    assert len(df) > 0


def test_train_produces_working_pipeline(synthetic_csv):
    df = load_data(synthetic_csv)
    pipeline = train(df)

    row = pd.DataFrame([{
        "skills": "Python, Pandas, Machine Learning",
        "Qualifications": "BCA",
        "Work Type": "Full-Time",
        "location": "Berlin",
    }])
    prediction = pipeline.predict(row)[0]
    assert prediction in TITLES

    probs = pipeline.predict_proba(row)[0]
    assert probs.sum() == pytest.approx(1.0)
    assert len(probs) == len(pipeline.named_steps["model"].classes_)


def test_load_data_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "does_not_exist.csv")


def test_check_text_leakage_flags_deterministic_lookup(capsys):
    # Every skills value maps to exactly one title -> should trip the warning.
    df = pd.DataFrame({
        TEXT_COL: ["a", "a", "b", "b", "c"],
        TARGET_COL: ["X", "X", "Y", "Y", "Z"],
    })
    check_text_leakage(df)
    assert "WARNING" in capsys.readouterr().out


def test_check_text_leakage_silent_when_text_is_varied(capsys):
    # Same skills value maps to multiple titles -> not a lookup table, no warning.
    df = pd.DataFrame({
        TEXT_COL: ["a", "a", "a", "a", "a"],
        TARGET_COL: ["X", "Y", "Z", "X", "Y"],
    })
    check_text_leakage(df)
    assert "WARNING" not in capsys.readouterr().out
