import streamlit as st
import pandas as pd
import sqlite3
import hashlib
import secrets
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# ==================================
# PAGE SETTINGS
# ==================================

st.set_page_config(
    page_title="Job Recommendation System",
    page_icon="💼",
    layout="wide"
)

# ==================================
# DATABASE
# ==================================

DB_NAME = "job_portal.db"

def connect_db():
    return sqlite3.connect(DB_NAME)

def hash_password(password):
    salt = secrets.token_hex(16)
    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        100000
    ).hex()
    return salt + "$" + hashed

def verify_password(password, stored):
    try:
        salt, old_hash = stored.split("$")
        new_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode(),
            salt.encode(),
            100000
        ).hex()
        return secrets.compare_digest(new_hash, old_hash)
    except ValueError:
        return False

def create_database():
    conn = connect_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            role TEXT
        )
    """)

    cur.execute(
        "SELECT id FROM users WHERE username=?",
        ("admin",)
    )

    if cur.fetchone() is None:
        cur.execute("""
            INSERT INTO users(username,password,role)
            VALUES(?,?,?)
        """, (
            "admin",
            hash_password(st.secrets["ADMIN_PASSWORD"]),
            "Admin"
        ))

    conn.commit()
    conn.close()

def register_user(username, password):
    username = username.strip().lower()

    if len(username) < 3:
        return False, "Username must contain at least 3 characters."

    if len(password) < 6:
        return False, "Password must contain at least 6 characters."

    if username == "admin":
        return False, "This username is reserved."

    conn = connect_db()
    cur = conn.cursor()

    try:
        cur.execute("""
            INSERT INTO users(username,password,role)
            VALUES(?,?,?)
        """, (
            username,
            hash_password(password),
            "User"
        ))
        conn.commit()
        return True, "Registration successful!"

    except sqlite3.IntegrityError:
        return False, "Username already exists."

    finally:
        conn.close()

def check_login(username, password):
    conn = connect_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT password,role
        FROM users
        WHERE username=?
    """, (username.strip().lower(),))

    result = cur.fetchone()
    conn.close()

    if result and verify_password(password, result[0]):
        return result[1]

    return None

create_database()

# ==================================
# MACHINE LEARNING MODEL
# ==================================

@st.cache_resource
def train_model():
    filename = "fake_job_postings.csv"

    if not os.path.exists(filename):
        raise FileNotFoundError(
            "fake_job_postings.csv not found."
        )

    data = pd.read_csv(filename)

    text_columns = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits"
    ]

    for col in text_columns:
        if col not in data.columns:
            raise ValueError("Missing column: " + col)

        data[col] = data[col].fillna("").astype(str)

    if "fraudulent" not in data.columns:
        raise ValueError("Missing fraudulent column.")

    data["job_text"] = data[text_columns].agg(
        " ".join, axis=1
    )

    y = pd.to_numeric(
        data["fraudulent"], errors="coerce"
    )

    valid = y.isin([0, 1])

    data = data.loc[valid].copy()
    y = y[valid].astype(int)

    if y.nunique() < 2:
        raise ValueError("Dataset needs fake and genuine jobs.")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=10000
        )),
        ("classifier", MultinomialNB())
    ])

    model.fit(data["job_text"], y)

    return data, model

try:
    data, model = train_model()
    model_error = None

except Exception as e:
    data = None
    model = None
    model_error = str(e)

# ==================================
# SESSION STATE
# ==================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "role" not in st.session_state:
    st.session_state.role = ""

if "username" not in st.session_state:
    st.session_state.username = ""

# ==================================
# LOGIN PAGE
# ==================================

st.title("💼 Job Recommendation and Fake Job Detection")

if not st.session_state.logged_in:

    menu = st.radio(
        "Choose an option",
        ["Login", "Register"],
        horizontal=True
    )

    if menu == "Login":

        st.subheader("Login")

        selected_role = st.selectbox(
            "Select Login Role",
            ["User", "Admin"]
        )

        username = st.text_input("Username")

        password = st.text_input(
            "Password",
            type="password"
        )

        if st.button("Login", use_container_width=True):

            role = check_login(username, password)

            if role is None:
                st.error("Invalid username or password.")

            elif role != selected_role:
                st.error("Your account does not have this role.")

            else:
                st.session_state.logged_in = True
                st.session_state.role = role
                st.session_state.username = username.strip().lower()
                st.rerun()

    else:

        st.subheader("New User Registration")

        username = st.text_input("Create Username")

        password = st.text_input(
            "Create Password",
            type="password"
        )

        confirm = st.text_input(
            "Confirm Password",
            type="password"
        )

        if st.button("Register", use_container_width=True):

            if password != confirm:
                st.error("Passwords do not match.")

            else:
                success, message = register_user(
                    username, password
                )

                if success:
                    st.success(message)
                    st.info("Please go to Login.")

                else:
                    st.error(message)

    st.stop()

# ==================================
# SIDEBAR
# ==================================

st.sidebar.title("Dashboard")

st.sidebar.write(
    "Username: " + st.session_state.username
)

st.sidebar.write(
    "Role: " + st.session_state.role
)

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.role = ""
    st.session_state.username = ""
    st.rerun()

# ==================================
# ADMIN DASHBOARD
# ==================================

if st.session_state.role == "Admin":

    st.title("🛡️ Admin Dashboard")
    st.success("Welcome Admin!")

    if data is not None:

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

        st.dataframe(
            data,
            use_container_width=True
        )

        st.success("Machine learning model loaded.")

    else:
        st.error(model_error)

# ==================================
# USER DASHBOARD
# ==================================

elif st.session_state.role == "User":

    st.title("👤 User Dashboard")

    st.write(
        "Welcome to the Job Recommendation System!"
    )

    option = st.selectbox(
        "Choose an option",
        [
            "Job Recommendation",
            "Available Jobs",
            "Fake Job Detection"
        ]
    )

    # JOB RECOMMENDATION

    if option == "Job Recommendation":

        st.subheader("Find Suitable Jobs")

        skills = st.text_area(
            "Enter your skills",
            placeholder="Python, Java, SQL, Machine Learning"
        )

        if st.button("Get Recommendations"):

            if data is None:
                st.error(model_error)

            elif skills.strip():

                scores = data["job_text"].str.lower().apply(
                    lambda text: sum(
                        word in text
                        for word in skills.lower().split()
                    )
                )

                results = data.copy()
                results["Match Score"] = scores

                results = results[
                    results["Match Score"] > 0
                ]

                results = results.sort_values(
                    "Match Score",
                    ascending=False
                )

                if not results.empty:

                    st.success("Recommended Jobs")

                    for _, job in results.head(10).iterrows():

                        st.write("### " + str(job["title"]))

                        st.write(
                            "Company:",
                            str(job["company_profile"])[:250]
                        )

                        st.write(
                            str(job["description"])[:400]
                        )

                        st.divider()

                else:
                    st.warning("No matching jobs found.")

            else:
                st.warning("Please enter your skills.")

    # AVAILABLE JOBS

    elif option == "Available Jobs":

        st.subheader("Available Jobs")

        if data is not None:

            for _, job in data.head(50).iterrows():

                st.write("### " + str(job["title"]))

                st.write(
                    "Company:",
                    str(job["company_profile"])[:200]
                )

                st.write(
                    str(job["description"])[:300]
                )

                st.divider()

        else:
            st.error(model_error)

    # FAKE JOB DETECTION

    elif option == "Fake Job Detection":

        st.subheader("🔍 Fake Job Detection")

        title = st.text_input("Job Title")

        company = st.text_area("Company Information")

        description = st.text_area("Job Description")

        requirements = st.text_area("Job Requirements")

        benefits = st.text_area("Job Benefits")

        if st.button("Check Job"):

            if model is None:
                st.error(model_error)

            else:

                job_text = " ".join([
                    title,
                    company,
                    description,
                    requirements,
                    benefits
                ])

                if job_text.strip():

                    prediction = model.predict(
                        [job_text]
                    )[0]

                    probabilities = model.predict_proba(
                        [job_text]
                    )[0]

                    confidence = max(probabilities) * 100

                    if prediction == 1:
                        st.error(
                            "⚠️ WARNING: This job may be FAKE!"
                        )

                    else:
                        st.success(
                            "✅ This job is predicted to be GENUINE."
                        )

                    st.write(
                        "Prediction confidence:",
                        round(confidence, 2),
                        "%"
                    )

                    st.caption(
                        "This is an ML prediction, not a guarantee. "
                        "Verify the employer independently."
                    )

                else:
                    st.warning("Please enter job information.")

else:
    st.error("Unauthorized role. Please log in again.")
    st.session_state.logged_in = False
    st.session_state.role = ""
    st.rerun()