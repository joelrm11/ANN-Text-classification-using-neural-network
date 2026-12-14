import re
from collections import Counter

from load_imdb import load_reviews


# Configuration
MAX_VOCAB_SIZE = 20000
MAX_LENGTH = 300

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


# 1. Tokenization
def tokenize(text):
    text = text.lower()
    tokens = re.findall(r"\b\w+\b", text)
    return tokens


# 2. Build vocabulary
def build_vocabulary(reviews):

    word_counts = Counter()

    for review in reviews:
        tokens = tokenize(review)
        word_counts.update(tokens)

    vocabulary = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1
    }

    most_common_words = word_counts.most_common(
        MAX_VOCAB_SIZE - 2
    )

    for word, count in most_common_words:
        if word not in vocabulary:
            vocabulary[word] = len(vocabulary)

    return vocabulary


# 3. Convert words into integer IDs
def encode_review(review, vocabulary):

    tokens = tokenize(review)

    ids = [
        vocabulary.get(token, vocabulary[UNK_TOKEN])
        for token in tokens
    ]

    return ids


# 4. Padding and truncation
def pad_or_truncate(ids):

    if len(ids) > MAX_LENGTH:
        ids = ids[:MAX_LENGTH]

    else:
        ids = ids + [0] * (MAX_LENGTH - len(ids))

    return ids


# Main program
if __name__ == "__main__":

    # Load 100 training reviews
    reviews, labels = load_reviews(
        "train",
        limit_per_class=50
    )

    print("Reviews loaded:", len(reviews))

    # Build vocabulary
    vocabulary = build_vocabulary(reviews)

    print("Vocabulary size:", len(vocabulary))

    # Process first review
    sample_review = reviews[0]

    tokens = tokenize(sample_review)

    print("\nOriginal review:")
    print(sample_review[:200])

    print("\nTokens:")
    print(tokens[:20])

    encoded = encode_review(
        sample_review,
        vocabulary
    )

    print("\nInteger IDs:")
    print(encoded[:20])

    padded = pad_or_truncate(encoded)

    print("\nPadded sequence length:", len(padded))
    print("First 20 padded IDs:", padded[:20])

    print("\nSpecial token IDs:")
    print("PAD:", vocabulary[PAD_TOKEN])
    print("UNK:", vocabulary[UNK_TOKEN])

    print("\nLabel:", labels[0])
