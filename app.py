import streamlit as st

import db
import ml

st.set_page_config(page_title="IT Helpdesk", layout="wide")
db.init()
st.title("IT Helpdesk")
new, manage, dash = st.tabs(["Create ticket", "Manage tickets", "Dashboard"])

with new:
    with st.form("new_ticket", clear_on_submit=True):
        title = st.text_input("Title")
        description = st.text_area("Describe the issue")
        submitted = st.form_submit_button("Create ticket")
    if submitted:
        if not title.strip() or not description.strip():
            st.error("Enter both a title and a description.")
        else:
            text = f"{title} {description}"
            old = db.all_tickets()
            matches = ml.similar(text, [(r.id, f"{r.title} {r.description}")
                                        for r in old.itertuples()])
            category, priority = ml.predict(text)
            ticket_id = db.add(title, description, category, priority)
            st.success(f"Ticket #{ticket_id} created: {category}, {priority} priority")
            if matches:
                st.subheader("Similar tickets")
                for match_id, score in matches:
                    row = old[old.id == match_id].iloc[0]
                    st.write(f"#{match_id} {row.title} ({row.status}, {score:.0%} similar)")

tickets = db.all_tickets()

with manage:
    if tickets.empty:
        st.info("No tickets yet. Create one in the first tab.")
    else:
        ticket_id = st.selectbox("Ticket", tickets.id.tolist())
        row = tickets[tickets.id == ticket_id].iloc[0]
        st.write(f"**{row.title}**")
        st.write(row.description)
        status = st.selectbox("Status", db.STATUSES,
                              index=db.STATUSES.index(row.status),
                              key=f"status_{ticket_id}")
        if st.button("Save status"):
            db.set_status(int(ticket_id), status)
            st.rerun()

with dash:
    for col, status in zip(st.columns(3), db.STATUSES):
        col.metric(status, int((tickets.status == status).sum()))
    if not tickets.empty:
        st.bar_chart(tickets.category.value_counts())
        st.dataframe(tickets, hide_index=True)
