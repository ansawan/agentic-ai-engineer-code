"""Chapter 9: spam classifier with TF-IDF + logistic regression. Run: python ch09_classic_ml/spam.py"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

SPAM = ["Win a free iPhone now", "Claim your prize today", "Cheap loans, click here", "You won a lottery, send details",
        "Free gift card waiting", "Exclusive deal, act now to win cash"]
HAM = ["Meeting moved to 3pm", "Can you review my report?", "Lunch tomorrow?", "Here are the notes from class",
       "The invoice is attached for last month", "Let's call after the deploy"]


def train():
    texts = SPAM * 20 + HAM * 20
    labels = [1] * len(SPAM) * 20 + [0] * len(HAM) * 20
    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)
    vec = TfidfVectorizer()
    model = LogisticRegression().fit(vec.fit_transform(X_tr), y_tr)
    print(classification_report(y_te, model.predict(vec.transform(X_te))))
    return vec, model


if __name__ == "__main__":
    vec, model = train()
    print("Free prize waiting for you ->", model.predict(vec.transform(["Free prize waiting for you"]))[0])
