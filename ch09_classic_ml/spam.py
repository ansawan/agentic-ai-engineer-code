"""Chapter 9: spam classifier with TF-IDF + logistic regression. Run: python ch09_classic_ml/spam.py

This is a MECHANICS demo: 40 unique short messages are far too few to judge real performance.
Two rules it follows anyway: every message is unique (no copies shared by train and test),
and the vectoriser is fitted on the training set only."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

SPAM = ["Win a free iPhone now", "Claim your prize today", "Cheap loans, click here", "You won a lottery, send details",
        "Free gift card waiting", "Exclusive deal, act now to win cash", "Congratulations, you are our lucky winner",
        "Get rich quick with this one trick", "Limited offer: free vacation for you", "Your account won a cash reward",
        "Click to claim free bitcoin", "Lowest price pills, order now", "You have been selected for a free cruise",
        "Earn money from home fast", "Urgent: confirm your bank details to receive prize", "Free ringtones, reply WIN",
        "Hot singles want to meet you", "Double your income today, guaranteed", "Final notice: claim your reward now",
        "Act fast, free laptop giveaway"]
HAM = ["Meeting moved to 3pm", "Can you review my report?", "Lunch tomorrow?", "Here are the notes from class",
       "The invoice is attached for last month", "Let's call after the deploy", "Reminder: team standup at 10",
       "Thanks for your help yesterday", "Can we move our call to Friday?", "Your package was delivered",
       "Please send the slides before noon", "Happy birthday, have a great day", "The build passed on main",
       "Are you free for a quick chat?", "I uploaded the dataset to the shared folder", "Dinner at 8 works for me",
       "Exam schedule is posted on the portal", "Can you check the bug in the login page?",
       "Notes from today's client meeting", "Don't forget to submit the timesheet"]


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def train(seed: int = 42):
    texts, labels = SPAM + HAM, [1] * len(SPAM) + [0] * len(HAM)
    assert len({norm(t) for t in texts}) == len(texts), "duplicate messages would leak into the test set"
    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.25, random_state=seed, stratify=labels)
    assert not {norm(t) for t in X_tr} & {norm(t) for t in X_te}, "train and test share a message"
    vec = TfidfVectorizer()
    model = LogisticRegression().fit(vec.fit_transform(X_tr), y_tr)     # fit on training data only
    print(classification_report(y_te, model.predict(vec.transform(X_te)), zero_division=0))
    return vec, model, (X_tr, X_te)


if __name__ == "__main__":
    vec, model, _ = train()
    print("Free prize waiting for you ->", model.predict(vec.transform(["Free prize waiting for you"]))[0])
