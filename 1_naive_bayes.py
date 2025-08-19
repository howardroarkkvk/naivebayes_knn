from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

emails = [
    "Win a lottery prize now",      # spam
    "Congratulations you won money",# spam
    "Get cheap offers today",       # spam
    "Let’s meet for lunch tomorrow",# not spam
    "Can we schedule a meeting?",   # not spam
    "Project deadline is tomorrow"  # not spam
]

labels = ["spam", "spam", "spam", "not spam", "not spam", "not spam"]

model=make_pipeline(CountVectorizer(),MultinomialNB())

model.fit(emails,labels)
test_emails = [
    "Win money lottery now",
    "Are we still meeting tomorrow?",
    "Cheap prize offers waiting"
]

predictions=model.predict(test_emails)
print(predictions)

for email, prediction in zip(test_emails,predictions):
    print(f'Email: {email} -> prediction {prediction}')