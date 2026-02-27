
import pandas as pd
import string
import gradio as gr

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("fake_news_dataset.csv")

# Simple preprocessing (No NLTK to avoid deployment errors)
def preprocess(text_data):
    text_data = text_data.lower()
    text_data = text_data.translate(str.maketrans('', '', string.punctuation))
    return text_data

data["text"] = data["text"].apply(preprocess)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2, random_state=42
)

# Model Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", LogisticRegression())
])

model.fit(X_train, y_train)

preds = model.predict(X_test)
accuracy = accuracy_score(y_test, preds)

def predict_news(text_input):
    processed = preprocess(text_input)
    prediction = model.predict([processed])
    return f"Prediction: {prediction[0]}\nModel Accuracy: {accuracy:.2f}"

app = gr.Interface(
    fn=predict_news,
    inputs=gr.Textbox(label="Enter News Text"),
    outputs="text",
    title="Fake News Detection App",
    description="Detects whether news is Real or Fake using TF-IDF + Logistic Regression."
)

if __name__ == "__main__":
    app.launch()
