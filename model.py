import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]


def train_model(csv_file="fake_job_postings.csv"):

    data = pd.read_csv(csv_file)

    required_columns = TEXT_COLUMNS + ["fraudulent"]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing dataset column: {column}"
            )

    data = data.dropna(subset=["fraudulent"]).copy()

    for column in TEXT_COLUMNS:
        data[column] = data[column].fillna("").astype(str)

    data["fraudulent"] = pd.to_numeric(
        data["fraudulent"], errors="coerce"
    )

    data = data.dropna(subset=["fraudulent"])

    X = data[TEXT_COLUMNS].agg(" ".join, axis=1)
    y = data["fraudulent"].astype(int)

    if len(set(y)) < 2:
        raise ValueError(
            "Dataset must contain fake and genuine examples."
        )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=10000
        )),
        ("classifier", MultinomialNB())
    ])

    model.fit(X, y)

    return model


def predict_job(
    model,
    title,
    company,
    description,
    requirements="",
    benefits=""
):

    job_text = " ".join([
        title,
        company,
        description,
        requirements,
        benefits
    ])

    prediction = int(model.predict([job_text])[0])

    probabilities = model.predict_proba([job_text])[0]
    classes = list(model.classes_)

    confidence = float(
        probabilities[classes.index(prediction)] * 100
    )

    if prediction == 1:
        result = "Potentially Fake Job"
    else:
        result = "Predicted Genuine Job"

    return result, confidence