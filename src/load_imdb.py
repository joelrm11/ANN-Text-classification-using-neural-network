from pathlib import Path
import time

DATA_DIR = Path("data/aclImdb")


def load_reviews(split, limit_per_class=None):

    reviews = []
    labels = []

    for folder, label in [("pos", 1), ("neg", 0)]:

        folder_path = DATA_DIR / split / folder

        files = sorted(folder_path.glob("*.txt"))

        if limit_per_class is not None:
            files = files[:limit_per_class]

        for file_path in files:
            try:
                review = file_path.read_text(
                    encoding="utf-8",
                    errors="replace"
                )

                reviews.append(review)
                labels.append(label)

            except OSError as error:
                print("Could not read:", file_path, error)

    return reviews, labels


if __name__ == "__main__":

    start = time.time()

    train_reviews, train_labels = load_reviews(
        "train",
        limit_per_class=50
    )

    print("Training reviews loaded:", len(train_reviews))
    print("Positive labels:", train_labels.count(1))
    print("Negative labels:", train_labels.count(0))

    print("\nExample review:")
    print(train_reviews[0][:500])

    print("\nLoading time:", round(time.time() - start, 2), "seconds")
