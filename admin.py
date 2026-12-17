import streamlit as st
import pandas as pd
from database import connect_db


def admin_dashboard():

    st.title("Admin Dashboard")
    st.write("Welcome, Admin!")

    menu = st.selectbox(
        "Choose an option",
        ["Manage Jobs", "View Users"]
    )

    # MANAGE JOBS
    if menu == "Manage Jobs":

        st.subheader("Add New Job")

        with st.form("add_job_form"):

            title = st.text_input("Job Title")
            company = st.text_input("Company Name")
            description = st.text_area("Job Description")
            requirements = st.text_area("Requirements")
            benefits = st.text_area("Benefits")

            submitted = st.form_submit_button("Add Job")

            if submitted:

                if (
                    title.strip()
                    and company.strip()
                    and description.strip()
                ):

                    conn = connect_db()
                    cur = conn.cursor()

                    cur.execute("""
                        INSERT INTO jobs
                        (title, company, description,
                         requirements, benefits, status)
                        VALUES (?, ?, ?, ?, ?, 'Active')
                    """, (
                        title,
                        company,
                        description,
                        requirements,
                        benefits
                    ))

                    conn.commit()
                    conn.close()

                    st.success("Job added successfully!")
                    st.rerun()

                else:
                    st.warning(
                        "Enter job title, company name and description."
                    )

        st.divider()
        st.subheader("Manage Existing Jobs")

        conn = connect_db()
        cur = conn.cursor()

        cur.execute("SELECT * FROM jobs ORDER BY id DESC")
        jobs = cur.fetchall()

        conn.close()

        if jobs:

            for job in jobs:

                st.markdown(f"### {job[1]}")
                st.write("Company:", job[2])
                st.write("Description:", job[3])
                st.write("Requirements:", job[4])

                if st.button(
                    "Delete Job",
                    key=f"delete_{job[0]}"
                ):

                    conn = connect_db()
                    cur = conn.cursor()

                    cur.execute(
                        "DELETE FROM jobs WHERE id = ?",
                        (job[0],)
                    )

                    conn.commit()
                    conn.close()

                    st.success("Job deleted successfully!")
                    st.rerun()

                st.divider()

        else:
            st.info("No jobs have been added yet.")

    # VIEW USERS
    elif menu == "View Users":

        st.subheader("Registered Users")

        conn = connect_db()
        cur = conn.cursor()

        cur.execute("""
            SELECT id, username, role
            FROM users
            WHERE role = 'User'
            ORDER BY id DESC
        """)

        users = cur.fetchall()
        conn.close()

        if users:

            df = pd.DataFrame(
                users,
                columns=["User ID", "Username", "Role"]
            )

            st.dataframe(
                df,
                use_container_width=True
            )

            st.write("Total Registered Users:", len(users))

        else:
            st.info("No users have registered yet.")