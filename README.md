![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange.svg)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

# IMDB Movie Review Sentiment Analysis (Simple RNN)

An end-to-end deep learning project that classifies movie reviews as **Positive** or **Negative** using a Simple Recurrent Neural Network (RNN) trained on the IMDB dataset, deployed as an interactive Streamlit web app.

---

## Project Overview

This project builds a binary text classifier on the classic IMDB movie review dataset. A review is fed in as raw English text, tokenized against the IMDB vocabulary, embedded into dense vectors, passed through a `SimpleRNN` layer, and mapped to a single sigmoid output representing the probability that the review is positive.

The trained model is wrapped in a Streamlit app so a user can type any review and instantly get:
- A **Positive / Negative** sentiment label
- A **prediction score** between 0 and 1 (raw sigmoid output)

---

## Repository Structure

```
Simple-RNN-IMDB-Sentiment-Analysis/
│
├── simplernn.ipynb          # Model training notebook (data load, build, train, save)
├── embedding.ipynb           # Standalone word embedding fundamentals notebook
├── prediction.ipynb          # Loads saved model and runs sample predictions
├── main.py                   # Streamlit app entry point
├── simple_rnn_imdb.h5         # Trained model weights (saved after training)
├── requirements.txt           # Python dependencies
├── assets/
│   ├── positive_review_prediction.png
│   └── negative_review_prediction.png
└── README.md
```

---

## Dataset

- **Source:** `tensorflow.keras.datasets.imdb` — 50,000 movie reviews, pre-split into 25,000 train / 25,000 test, balanced 50/50 between positive and negative labels.
- **Vocabulary size:** capped at the top **10,000** most frequent words (`max_features = 10000`).
- **Input format:** each review arrives pre-tokenized as a list of integers, where each integer is the rank of a word in the frequency-sorted vocabulary.
- **Sequence length:** all reviews are padded/truncated to a fixed length of **500 tokens** (`max_len = 500`) using `pad_sequences`.

---

## Preprocessing Pipeline

**Training side (`simplernn.ipynb`):**
```python
max_features = 10000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_features)

max_len = 500
X_train = sequence.pad_sequences(X_train, maxlen=max_len)
X_test = sequence.pad_sequences(X_test, maxlen=max_len)
```

**Inference side (`main.py` / `prediction.ipynb`):**
```python
word_index = imdb.get_word_index()

def preprocess_text(text):
    words = text.lower().split()
    # +3 offset because indices 0,1,2 are reserved (padding, start, unknown)
    # unseen words fall back to index 2 (the "unknown" token)
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review
```

The `+3` offset and the reserved indices are important: Keras' IMDB dataset reserves `0` for padding, `1` for start-of-sequence, and `2` for out-of-vocabulary/unknown words, so every real word index is shifted up by 3 in the raw dataset.

---

## Model Architecture

```python
model = Sequential()
model.add(Embedding(max_features, 128, input_length=max_len))
model.add(SimpleRNN(128, activation='relu'))
model.add(Dense(1, activation='sigmoid'))
```

| Layer (type)         | Output Shape     | Param #   |
|-----------------------|------------------|-----------|
| Embedding              | (None, 500, 128) | 1,280,000 |
| SimpleRNN              | (None, 128)      | 32,896    |
| Dense                  | (None, 1)        | 129       |

**Total params:** 1,313,025 (~5.01 MB), all trainable.

**Parameter math (sanity check):**
- Embedding: `10,000 vocab × 128 dims = 1,280,000`
- SimpleRNN: `128×128 (recurrent) + 128×128 (input) + 128 (bias) = 32,896`
- Dense: `128×1 + 1 bias = 129`

**Why these choices:**
- **Embedding(128 dims):** converts sparse word indices into dense, learnable vectors that capture semantic similarity between words.
- **SimpleRNN(128, relu):** processes the sequence step by step, carrying a hidden state that summarizes everything seen so far in the review.
- **Sigmoid output:** squashes the final score into a 0–1 probability suitable for binary classification.

---

## Training

```python
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

earlystopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    callbacks=[earlystopping]
)
```

- **Optimizer:** Adam
- **Loss:** Binary Crossentropy (standard for single-output binary classification)
- **Early Stopping:** monitors `val_loss` with a patience of 5 epochs, and restores the best weights seen during training rather than the weights from the final epoch — this protects against overfitting once validation loss starts climbing.
- **Validation split:** 20% of the training set held out for validation during training.

---

## Model Saving

```python
model.save('simple_rnn_imdb.h5')
```

The entire model — architecture, trained weights, and optimizer state — is saved into a single HDF5 (`.h5`) file, which is then loaded directly at inference time with `load_model()`.

---

## Inference / Prediction Function

```python
def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)
    prediction = model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    return sentiment, prediction[0][0]
```

A **0.5 threshold** on the sigmoid output separates Positive from Negative.

---

## Streamlit App (`main.py`)

```python
import streamlit as st

st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative.')

user_input = st.text_area('Movie Review')

if st.button('Classify'):
    preprocessed_input = preprocess_text(user_input)
    prediction = model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

    st.write(f'Sentiment: {sentiment}')
    st.write(f'Prediction Score: {prediction[0][0]}')
else:
    st.write('Please enter a movie review.')
```

---

## App in Action

**Positive Review Example**

![Positive review prediction](assets/positive_review_prediction.png)

> *"This movie was fantastic! The acting was great and the plot was thrilling."*
> **Sentiment: Positive** — Prediction Score: **0.8115**

**Negative Review Example**

![Negative review prediction](assets/negative_review_prediction.png)

> *"This movie was a complete flop. The story was boring, the acting was terrible, and I regret wasting my time watching it."*
> **Sentiment: Negative** — Prediction Score: **0.2671**

Both examples confirm the model correctly separates clearly positive and clearly negative language on either side of the 0.5 decision threshold.

---

## How It Works — End-to-End Flow

```
 Raw review text
       │
       ▼
 Lowercase + split into words
       │
       ▼
 Map each word → IMDB vocabulary index (+3 offset)
 Unknown words → index 2 ("unknown")
       │
       ▼
 Pad/truncate sequence to 500 tokens
       │
       ▼
 Embedding layer → 500 × 128 dense vectors
       │
       ▼
 SimpleRNN(128, relu) → single 128-dim hidden state
 (summarizes the whole sequence)
       │
       ▼
 Dense(1, sigmoid) → probability score (0 to 1)
       │
       ▼
 Score > 0.5 → Positive
 Score ≤ 0.5 → Negative
```

---

## Local Setup

```bash
# Clone the repo
git clone https://github.com/saikrishnareddy1731/Simple-RNN-IMDB-Sentiment-Analysis.git
cd Simple-RNN-IMDB-Sentiment-Analysis

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run main.py
```

---

## Streamlit Cloud Deployment

1. Push all files (`main.py`, `simple_rnn_imdb.h5`, `requirements.txt`) to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect the repo.
3. Set the main file path to `main.py`.
4. Deploy — Streamlit Cloud installs `requirements.txt` and launches the app automatically.

---

## Tech Stack

| Category           | Tools/Libraries                    |
|---------------------|-------------------------------------|
| Language             | Python 3.11                         |
| Deep Learning        | TensorFlow 2.15.0, Keras            |
| Data Handling        | NumPy, Pandas                       |
| Model Evaluation     | Scikit-learn                        |
| Experiment Tracking  | TensorBoard                         |
| Visualization        | Matplotlib                          |
| Web App              | Streamlit                           |
| Model Format         | HDF5 (`.h5`)                        |

---

## Project Learnings

| Skill                                     | Where It Was Applied                                  |
|--------------------------------------------|--------------------------------------------------------|
| Text-to-sequence preprocessing              | Word index mapping, padding, unknown-token handling     |
| Word embeddings                             | `embedding.ipynb` fundamentals + trainable Embedding layer |
| Recurrent neural networks                   | `SimpleRNN` for sequential text data                    |
| Regularization via Early Stopping           | Preventing overfitting during training                  |
| Model persistence                           | Saving/loading full model as `.h5`                       |
| Building an inference pipeline              | Reusing training-time preprocessing at prediction time   |
| Deploying ML models                         | Streamlit app + Streamlit Cloud                          |

---

## Interview Q&A

**1. Why use a SimpleRNN instead of a plain feedforward Dense network for this task?**
Text is sequential — the meaning of a review depends on word order and context building up over time. A `SimpleRNN` maintains a hidden state that gets updated at every timestep, letting it carry information from earlier words forward, which a plain Dense network on a flattened input cannot do.

**2. What is the purpose of the Embedding layer here, and why not use one-hot vectors directly?**
One-hot vectors are sparse, high-dimensional (10,000-length), and encode no relationship between words. The Embedding layer maps each word index to a dense, trainable 128-dimensional vector, letting the model learn that semantically similar words end up with similar vector representations.

**3. Why does `preprocess_text` add 3 to each word index?**
Keras' IMDB dataset reserves indices 0, 1, and 2 for padding, start-of-sequence, and unknown/out-of-vocabulary tokens respectively. All real vocabulary words are stored shifted up by 3, so the same offset must be applied at inference time to stay consistent with how the training data was encoded.

**4. Why is `binary_crossentropy` the correct loss function here?**
This is a binary classification problem with a single sigmoid output representing the probability of the positive class. Binary crossentropy directly measures the distance between that predicted probability and the true 0/1 label, and is the standard loss for this setup.

**5. Why choose a 0.5 threshold to convert the score into Positive/Negative?**
Sigmoid outputs a probability between 0 and 1, and since the classes are balanced (50/50 in the IMDB dataset), 0.5 is the natural midpoint decision boundary. It could be tuned lower or higher if the business use case cared more about catching one class than the other.

**6. What does EarlyStopping with `restore_best_weights=True` actually do?**
It monitors validation loss after every epoch, and if it doesn't improve for 5 consecutive epochs (`patience=5`), training stops. Critically, `restore_best_weights=True` rolls the model back to the weights from the epoch with the lowest validation loss, rather than keeping the weights from whichever epoch training happened to stop on.

**7. Why is the sequence length fixed at 500? What happens to shorter or longer reviews?**
Neural networks require fixed-size input tensors for efficient batch training. `pad_sequences` truncates reviews longer than 500 tokens and pads shorter ones with zeros (the reserved padding index) at the start of the sequence by default, so every review enters the model as a uniform 500-length vector.

**8. What's a key limitation of SimpleRNN compared to LSTM/GRU, and how would you address it?**
`SimpleRNN` suffers from vanishing gradients over long sequences, so it struggles to retain information from early in a long review by the time it reaches the end. Swapping in an `LSTM` or `GRU` layer, which use gating mechanisms to control what information is kept or forgotten, would likely improve performance on longer reviews.

**9. Unseen words during inference are mapped to index 2. Is that a problem?**
It's a reasonable and common trade-off. Since the vocabulary is capped at the top 10,000 most frequent words, any rare word, typo, or word coined after the vocabulary was built collapses to the same "unknown" token, which loses some information but keeps the model robust to out-of-vocabulary input rather than crashing.

**10. How would you evaluate this model beyond accuracy?**
Accuracy alone can hide imbalanced error patterns even on a roughly balanced dataset. A confusion matrix, precision, recall, and F1-score would show whether the model is more prone to false positives or false negatives, and ROC-AUC would show how well it ranks positive reviews above negative ones across all thresholds, not just at 0.5.

---

## Author

**Sai Krishna Reddy Ragula**
Software Engineer | Transitioning into AI/ML & Agentic AI
[LinkedIn](https://www.linkedin.com/in/saikrishnareddyragula) • [GitHub](https://github.com/saikrishnareddy1731)
