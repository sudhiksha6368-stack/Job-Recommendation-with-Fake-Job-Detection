import streamlit as st
from database import connect_db
from model import train_model, predict_job


@st.cache_resource
def get_model():
    return train_model("fake_job_postings.csv")


def user_dashboard():

    st.title("User Dashboard")
    st.write("Welcome! Find jobs and check job offers.")

    menu = st.selectbox(
        "Choose an option",
        [
            "Job Recommendation",
            "Available Jobs",
            "Fake Job Detection"
        ]
    )

    # JOB RECOMMENDATION
    if menu == "Job Recommendation":

        st.subheader("Get Job Recommendations")

        qualification = st.text_input("Your Qualification")
        skills = st.text_input("Your Skills")
        experience = st.text_area("Your Experience or Projects")

        if st.button("Get Job Recommendation"):

            if not qualification.strip() or not skills.strip():
                st.warning("Enter your qualification and skills.")

            else:
                conn = connect_db()
                cur = conn.cursor()

                cur.execute("""
                    SELECT title, company, description,
                           requirements, benefits
                    FROM jobs
                    WHERE status = 'Active'
                """)

                jobs = cur.fetchall()
                conn.close()

                user_words = set(
                    (qualification + " " + skills + " " + experience)
                    .lower().replace(",", " ").split()
                )

                matches = []

                for job in jobs:
                    job_text = " ".join(
                        str(x) for x in job
                    ).lower()

                    job_words = set(
                        job_text.replace(",", " ").split()
                    )

                    score = len(
                        user_words.intersection(job_words)
                    )

                    if score > 0:
                        matches.append((score, job))

                matches.sort(
                    key=lambda x: x[0],
                    reverse=True
                )

                if matches:
                    st.success("Recommended jobs for you:")

                    for score, job in matches[:10]:
                        st.markdown(f"### {job[0]}")
                        st.write("Company:", job[1])
                        st.write("Description:", job[2])
                        st.write("Requirements:", job[3])
                        st.divider()

                else:
                    st.info("No matching jobs found.")

    # AVAILABLE JOBS
    elif menu == "Available Jobs":

        st.subheader("Available Job Opportunities")

        conn = connect_db()
        cur = conn.cursor()

        cur.execute("""
            SELECT title, company, description,
                   requirements, benefits
            FROM jobs
            WHERE status = 'Active'
            ORDER BY rowid DESC
        """)

        jobs = cur.fetchall()
        conn.close()

        if jobs:
            for job in jobs:
                st.markdown(f"### {job[0]}")
                st.write("Company:", job[1])
                st.write("Description:", job[2])
                st.write("Requirements:", job[3])
                st.write("Benefits:", job[4])
                st.divider()

        else:
            st.info("No jobs have been added by the Admin yet.")

    # FAKE JOB DETECTION
    elif menu == "Fake Job Detection":

        st.subheader("Check Any Job Offer")

        st.write(
            "Enter any job offer details, even if it is not "
            "listed on this website."
        )

        company = st.text_input("Company Name")
        title = st.text_input("Job Title")
        description = st.text_area("Paste the Job Description")
        requirements = st.text_area("Job Requirements")
        benefits = st.text_area("Job Benefits (optional)")

        if st.button("Check Job"):

            if (
                not company.strip()
                or not title.strip()
                or not description.strip()
            ):
                st.warning(
                    "Enter company name, job title and description."
                )

            else:
                try:
                    with st.spinner("Analysing job details..."):

                        model = get_model()

                        result, confidence = predict_job(
                            model,
                            title,
                            company,
                            description,
                            requirements,
                            benefits
                        )

                    if result == "Potentially Fake Job":
                        st.error("Result: Potentially Fake Job")
                    else:
                        st.success("Result: Predicted Genuine Job")

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.warning(
                        "This is only an ML prediction, not a guarantee. "
                        "Verify the employer independently. Never pay "
                        "money to get a job."
                    )

                except Exception as error:
                    st.error(f"Could not analyse this job: {error}")