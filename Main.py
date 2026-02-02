import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Read CSV with correct encoding
data = pd.read_csv("spam.csv", encoding="latin-1")

# 2. Keep only useful columns & rename
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

print("Dataset Preview:")
print(data.head(), "\n")

# 3. Encode labels (spam=1, ham=0)
encoder = LabelEncoder()
data['label'] = encoder.fit_transform(data['label'])

# 4. Text vectorization
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(data['message'])
y = data['label']

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# 7. Model evaluation
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 8. Test with MULTIPLE new emails
test_emails = [
    "Congratulations you won a prize",
    "Win cash now click this link",
    "Urgent your bank account is blocked",
    "Hi amma naan veetuku varren",
    "Meeting at 10 AM tomorrow",
    "Please send the assignment today",
    "Free recharge offer valid today only",
    "Let's go for dinner tonight"
]

print("\nNew Email Predictions:\n")

for mail in test_emails:
    mail_vec = vectorizer.transform([mail])
    result = model.predict(mail_vec)[0]
    print(f"{mail}  -->  {'Spam ❌' if result == 1 else 'Ham ✅'}")
