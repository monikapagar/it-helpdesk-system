# AI-Powered IT Helpdesk Management System

Create and manage IT support tickets. Each new ticket gets a predicted category and priority, and similar past tickets are shown.

**Stack:** Python, Streamlit, SQLite, scikit-learn, Pandas

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Test
    python -m pytest

## How it works
TF-IDF features with Logistic Regression predict category and priority. Cosine similarity finds related tickets.

## Limitations
The models train on 20 hand-written examples, so predictions are for demonstration only. No user login.
