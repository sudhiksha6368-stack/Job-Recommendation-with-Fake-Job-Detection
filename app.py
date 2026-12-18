import streamlit as st
import pandas as pd
import sqlite3
import hashlib
import secrets
import os
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Job Recommendation System",
    page_icon="💼",
    layout="wide"
)

# DATABASE
DB = Path(__file__).parent / "users.db"

def get_connection():
    conn = sqlite3.connect(DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users(
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL,
            salt TEXT NOT NULL
        )
    """)
    return conn

def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        200000
    ).hex()

def register(username, password):
    if len(username) < 3 or len(password) < 8:
        return False

    salt = secrets.token_hex(16)
    hashed = hash_password(password, salt)

    try:
        conn = get_connection()
        conn.execute(
            "INSERT INTO users VALUES (?, ?, ?)",
            (username, hashed, salt)
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False

def login(username, password):
    conn = get_connection()
    result = conn.execute(
        "SELECT password, salt FROM users WHERE username=?",
        (username,)
    ).fetchone()
    conn.close()

    if result:
        return secrets.compare_digest(
            hash_password(password, result[1]),
            result[0]
        )
    return False

# ADMIN PASSWORD
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")

# LOAD DATASET
DATA_FILE = Path(__file__).parent / "fake_job_postings.csv"

if DATA_FILE.exists():
    df = pd.read_csv(DATA_FILE).fillna("")
else:
    df = pd.DataFrame([
        {
            "title": "Python Developer",
            "company_profile": "Software company",
            "description": "Develop Python applications",
            "requirements": "Python SQL",
            "benefits": "Training",
            "fraudulent": 0
        },
        {
            "title": "Data Analyst",
            "company_profile": "Analytics company",
            "description": "Analyze business data",
            "requirements": "Python Excel SQL",
            "benefits": "Mentorship",
            "fraudulent": 0
        },
        {
            "title": "Work From Home Job",
            "company_profile": "Unknown employer",
            "description": "Guaranteed high income. Pay registration fee first.",
            "requirements": "No experience required",
            "benefits": "Instant money",
            "fraudulent": 1
        }
    ])

required = [
    "title", "company_profile", "description",
    "requirements", "benefits", "fraudulent"
]

for col in required:
    if col not in df.columns:
        df[col] = 0 if col == "fraudulent" else ""

df["fraudulent"] = pd.to_numeric(
    df["fraudulent"], errors="coerce"
).fillna(0).astype(int)

def job_text(row):
    return " ".join(str(row[c]) for c in required[:-1])

def train_model():
    training = df[df["fraudulent"].isin([0, 1])].copy()

    if len(training) < 2 or training["fraudulent"].nunique() < 2:
        return None

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )),
        ("classifier", MultinomialNB())
    ])

    model.fit(
        training.apply(job_text, axis=1),
        training["fraudulent"]
    )
    return model

# SESSION
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "role" not in st.session_state:
    st.session_state.role = None

if "username" not in st.session_state:
    st.session_state.username = None

# DESIGN
st.title("💼 Job Recommendation System")
st.subheader("Job Recommendation and Fake Job Detection")
st.write("---")

# SIDEBAR LOGIN
st.sidebar.title("Account")

if not st.session_state.logged_in:

    choice = st.sidebar.selectbox(
        "Select Login Type",
        ["User Login", "User Register", "Admin Login"]
    )

    if choice == "User Register":

        st.header("Create User Account")

        username = st.text_input("Enter Username")
        password = st.text_input("Enter Password", type="password")
        confirm = st.text_input("Confirm Password", type="password")

        if st.button("Register"):
            if password != confirm:
                st.error("Passwords do not match.")
            elif register(username, password):
                st.success("Registration successful. Please log in.")
            else:
                st.error("Username must be unique, at least 3 characters, and password at least 8 characters.")

    elif choice == "User Login":

        st.header("User Login")

        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login"):
            if login(username, password):
                st.session_state.logged_in = True
                st.session_state.role = "user"
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Invalid username or password.")

    elif choice == "Admin Login":

        st.header("Admin Login")

        username = st.text_input("Admin Username")
        password = st.text_input("Admin Password", type="password")

        if st.button("Admin Login"):
            if (
                username.strip().lower() == "admin"
                and ADMIN_PASSWORD
                and secrets.compare_digest(password, ADMIN_PASSWORD)
            ):
                st.session_state.logged_in = True
                st.session_state.role = "admin"
                st.session_state.username = "admin"
                st.rerun()
            elif not ADMIN_PASSWORD:
                st.error("Admin password is not configured.")
            else:
                st.error("Invalid admin credentials.")

    st.info("Please register or log in to continue.")

else:

    st.sidebar.success(
        f"Welcome {st.session_state.username}"
    )

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.role = None
        st.session_state.username = None
        st.rerun()

    if st.session_state.role == "admin":
        menu = st.sidebar.radio(
            "Admin Menu",
            ["Admin Dashboard", "Fake Job Detection"]
        )
    else:
        menu = st.sidebar.radio(
            "User Menu",
            [
                "Job Recommendation",
                "Available Jobs",
                "Fake Job Detection"
            ]
        )

    # JOB RECOMMENDATION
    if menu == "Job Recommendation":

        st.header("🔍 Job Recommendation")

        skills = st.text_input(
            "Enter your skills",
            placeholder="Python, SQL, Java, HTML"
        )

        if st.button("Find Jobs"):

            if skills.strip():

                genuine = df[df["fraudulent"] == 0].copy()

                terms = [
                    x.strip().lower()
                    for x in skills.split(",")
                    if x.strip()
                ]

                genuine["matches"] = genuine.apply(
                    lambda row: sum(
                        term in job_text(row).lower()
                        for term in terms
                    ),
                    axis=1
                )

                results = genuine[
                    genuine["matches"] > 0
                ].sort_values(
                    "matches", ascending=False
                )

                if results.empty:
                    st.warning("No matching jobs found.")
                else:
                    st.success("Recommended Jobs")

                    for _, row in results.head(10).iterrows():
                        with st.container(border=True):
                            st.subheader(row["title"])
                            st.write(row["company_profile"])
                            st.write(row["description"])
                            st.write(
                                "Requirements: " +
                                str(row["requirements"])
                            )

            else:
                st.warning("Please enter your skills.")

    # AVAILABLE JOBS
    elif menu == "Available Jobs":

        st.header("Available Genuine-Labelled Jobs")

        genuine = df[df["fraudulent"] == 0]

        if genuine.empty:
            st.info("No jobs available.")

        for _, row in genuine.iterrows():
            with st.container(border=True):
                st.subheader(row["title"])
                st.write(row["description"])
                st.write("Requirements:", row["requirements"])

    # FAKE JOB DETECTION
    elif menu == "Fake Job Detection":

        st.header("🛡️ Fake Job Detection")

        job = st.text_area(
            "Enter Job Description",
            height=200,
            placeholder="Paste the complete job advertisement here..."
        )

        if st.button("Check Fake Job"):

            if len(job.strip()) < 20:
                st.warning("Please enter a longer job description.")

            else:
                model = train_model()

                if model is None:
                    st.error(
                        "Training dataset needs both genuine and fake examples."
                    )
                else:
                    prediction = int(model.predict([job])[0])

                    probabilities = model.predict_proba([job])[0]
                    classes = list(
                        model.named_steps["classifier"].classes_
                    )
                    confidence = probabilities[
                        classes.index(prediction)
                    ] * 100

                    if prediction == 1:
                        st.error("⚠️ Potentially FAKE Job")
                    else:
                        st.success("✅ Likely GENUINE Job")

                    st.write(
                        f"Model confidence: {confidence:.2f}%"
                    )

                    st.warning(
                        "This is an educational screening result, "
                        "not proof. Verify the employer independently."
                    )

    # ADMIN DASHBOARD
    elif menu == "Admin Dashboard":

        st.header("👨‍💼 Admin Dashboard")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Jobs", len(df))
        col2.metric(
            "Genuine Labelled",
            int((df["fraudulent"] == 0).sum())
        )
        col3.metric(
            "Fake Labelled",
            int((df["fraudulent"] == 1).sum())
        )

        st.subheader("Job Dataset")
        st.dataframe(df, use_container_width=True)

st.write("---")
st.caption("Job Recommendation System | Fake Job Detection")