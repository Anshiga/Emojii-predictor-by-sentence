# Sentence to Emoji Predictor

A small Machine Learning project that reads a sentence and predicts an emoji for its emotion, using Naive Bayes.

## How it works
1. `CountVectorizer` converts each sentence into word counts.
2. A `MultinomialNB` (Naive Bayes) model learns which words belong to which emotion.
3. For a new sentence, the model picks the most likely emotion and shows its emoji.
4. If none of the words are known, it shows 🤔.

## Emotions
happy 😄, sad 😢, angry 😡, love 😍, sleepy 😴

## Tools
Python, Pandas, Scikit-learn

## Files
- `main.py`: trains the model and predicts emojis in a loop
- `emotions.csv`: small practice dataset (sentences with emotion labels)

## How to run
```
python -m pip install pandas scikit-learn
python main.py
```
Type a sentence and press Enter. Type `quit` to stop.

## Example
```
You: yeahh, I love him
Emotion: love
Emoji: 😍
```

## Limitations
- The dataset is tiny, so some predictions can be wrong.
- The model only knows words from the dataset, so `love` and `loves` count as different words.
- Word order is ignored.

## Future improvements
- Train on a larger emotion dataset
- Add more emotions