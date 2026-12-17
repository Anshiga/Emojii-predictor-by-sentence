import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

data = pd.read_csv("emotions.csv")

X = data["sentence"]
y = data["emotion"]

vectorizer = CountVectorizer()
X_numbers = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_numbers, y)

print("Model trained successfully")
print("Unique words learned:", len(vectorizer.get_feature_names_out()))

emoji_map = {
    "happy": "😄",
    "sad": "😢",
    "angry": "😡",
    "love": "😍",
    "sleepy": "😴",
}

print("\nType a sentence. Type 'quit' to stop.")

while True:
    sentence = input("\nYou: ")

    if sentence.strip().lower() == "quit":
        print("Bye! 👋")
        break

    sentence_numbers = vectorizer.transform([sentence])

    if sentence_numbers.sum() == 0:
        print("Emoji: 🤔 (Enna daa solra, is it true?????")
    else:
        emotion = model.predict(sentence_numbers)[0]
        print("Emotion:", emotion)
        print("Emoji:", emoji_map[emotion])