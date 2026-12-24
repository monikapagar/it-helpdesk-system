"""Ticket classification, priority prediction and similar-ticket search."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline

# Small hand-written sample data: (issue, category, priority)
DATA = [
    ("wifi not connecting on my laptop", "Network", "Medium"),
    ("internet is down for the whole office", "Network", "High"),
    ("vpn keeps disconnecting", "Network", "Medium"),
    ("slow internet speed while browsing", "Network", "Low"),
    ("server network outage all users affected", "Network", "High"),
    ("laptop screen is broken", "Hardware", "High"),
    ("keyboard keys are not working", "Hardware", "Medium"),
    ("printer is out of toner", "Hardware", "Low"),
    ("mouse scroll is not smooth", "Hardware", "Low"),
    ("computer will not turn on", "Hardware", "High"),
    ("application crashes on startup", "Software", "High"),
    ("need to install python on my system", "Software", "Low"),
    ("excel file is not opening", "Software", "Medium"),
    ("software update failed with error", "Software", "Medium"),
    ("please change the theme of the app", "Software", "Low"),
    ("forgot my password and cannot login", "Access", "Medium"),
    ("account locked urgent cannot work", "Access", "High"),
    ("need access to the shared folder", "Access", "Low"),
    ("request new email account for intern", "Access", "Low"),
    ("suspicious login and account hacked", "Access", "High"),
]

def _train(column):
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                          LogisticRegression(C=10, max_iter=1000))
    return model.fit([row[0] for row in DATA], [row[column] for row in DATA])

category_model = _train(1)
priority_model = _train(2)

def predict(text):
    return category_model.predict([text])[0], priority_model.predict([text])[0]

def similar(text, tickets, top=3, threshold=0.2):
    """tickets: list of (id, description). Returns [(id, score)], best first."""
    if not tickets:
        return []
    matrix = TfidfVectorizer(stop_words="english").fit_transform(
        [text] + [d for _, d in tickets])
    scores = cosine_similarity(matrix[0], matrix[1:])[0]
    ranked = sorted(zip((i for i, _ in tickets), scores), key=lambda x: -x[1])
    return [(i, float(s)) for i, s in ranked[:top] if s >= threshold]
