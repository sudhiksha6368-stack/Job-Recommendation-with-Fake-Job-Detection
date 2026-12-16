import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ========== PAGE SETTINGS ==========

st.set_page_config(
    page_title="Job Recommendation and Fake Job Detection",
    page_icon="💼",
    layout="wide"
)


# ========== LOGIN SYSTEM ==========

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "role" not in st.session_state:
    st.session_state.role = ""

if not st.session_state.logged_in:

    st.title("💼 Job Recommendation System")
    st.subheader("User and Admin Login")

    role = st.selectbox(
        "Select Login Type",
        ["User", "Admin"]
    )

    username = st.text_input("Username")

    password = st.text_input(
        "Password",
        type="password"
    )

    if st.button("Login"):

        if role == "User" and username == "user" and password == "user123":

            st.session_state.logged_in = True
            st.session_state.role = "User"
            st.rerun()

        elif role == "Admin" and username == "admin" and password == "admin123":

            st.session_state.logged_in = True
            st.session_state.role = "Admin"
            st.rerun()

        else:
            st.error("Invalid username or password")

    st.stop()


# ========== LOAD DATASET ==========

@st.cache_resource
def train_model():

    data = pd.read_csv("fake_job_postings.csv")

    required_columns = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "fraudulent"
    ]

    for col in required_columns:
        if col not in data.columns:
            raise ValueError("Missing dataset column: " + col)

    data = data.dropna(subset=["fraudulent"]).copy()

    text_columns = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits"
    ]

    for col in text_columns:
        data[col] = data[col].fillna("").astype(str)

    data["job_text"] = data[text_columns].agg(" ".join, axis=1)

    X = data["job_text"]
    y = data["fraudulent"]

    if y.nunique() < 2:
        raise ValueError("Dataset must contain both genuine and fake job examples.")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("classifier", MultinomialNB())
    ])

    model.fit(X, y)

    return data, model


# ========== LOAD MODEL SAFELY ==========

try:
    data, model = train_model()

except Exception as e:
    st.error("Model loading error: " + str(e))
    st.stop()


# ========== SIDEBAR ==========

st.sidebar.title("Dashboard")

st.sidebar.write(
    "Logged in as: " + st.session_state.role
)

if st.sidebar.button("Logout"):

    st.session_state.logged_in = False
    st.session_state.role = ""
    st.rerun()


# ========== ADMIN DASHBOARD ==========

if st.session_state.role == "Admin":

    st.title("🛡️ Admin Dashboard")

    st.write("Welcome Admin!")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Jobs", len(data))

    col2.metric(
        "Fake Jobs",
        int((data["fraudulent"] == 1).sum())
    )

    col3.metric(
        "Genuine Jobs",
        int((data["fraudulent"] == 0).sum())
    )

    st.subheader("Job Dataset")

    st.dataframe(data.head(100), use_container_width=True)

    st.subheader("Dataset Information")

    st.write("Total records:", len(data))

    st.write("Model: TF-IDF + Multinomial Naive Bayes")

    st.success("ML model trained successfully.")


# ========== USER DASHBOARD ==========

else:

    st.title("👤 User Dashboard")

    st.write("Welcome to the Job Recommendation System!")

    menu = st.selectbox(
        "Choose an option",
        [
            "Job Recommendation",
            "Fake Job Detection"
        ]
    )

    # ========== JOB RECOMMENDATION ==========

    if menu == "Job Recommendation":

        st.subheader("Find Your Suitable Jobs")

        skills = st.text_area(
            "Enter your skills and interests",
            placeholder="Example: Python, Machine Learning, Data Science"
        )

        if st.button("Get Job Recommendations"):

            if skills.strip():

                job_scores = data["job_text"].str.lower().apply(
                    lambda text: sum(
                        1 for word in skills.lower().split()
                        if word in text
                    )
                )

                results = data.assign(
                    match_score=job_scores
                )

                results = results.sort_values(
                    by="match_score",
                    ascending=False
                )

                results = results[results["match_score"] > 0]

                if len(results) > 0:

                    st.success("Recommended Jobs")

                    for _, job in results.head(5).iterrows():

                        st.write("### " + str(job["title"]))

                        st.write(
                            str(job["description"])[:400]
                        )

                        st.write(
                            "Company:",
                            str(job["company_profile"])[:150]
                        )

                        st.divider()

                else:
                    st.warning("No matching jobs found.")

            else:
                st.warning("Please enter your skills.")

    # ========== FAKE JOB DETECTION ==========

    elif menu == "Fake Job Detection":

        st.subheader("Check Whether a Job Is Fake or Genuine")

        title = st.text_input("Job Title")

        company = st.text_area("Company Information")

        description = st.text_area("Job Description")

        requirements = st.text_area("Job Requirements")

        benefits = st.text_area("Job Benefits")

        if st.button("Check Job"):

            job_text = (
                title + " " +
                company + " " +
                description + " " +
                requirements + " " +
                benefits
            )

            if job_text.strip():

                prediction = model.predict([job_text])[0]

                if str(prediction).strip().lower() in [
                    "1", "1.0", "true", "yes"
                ]:

                    st.error("⚠️ Warning: This job may be FAKE.")

                else:

                    st.success("✅ This job is predicted to be GENUINE.")

                st.caption(
                    "This is an ML prediction, not a guarantee. "
                    "Always verify the employer independently."
                )

            else:
                st.warning("Please enter job information.")


# ========== END ==========