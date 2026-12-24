import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

books = pd.read_csv("Data/clean_books.csv")
screens = pd.read_csv("Data/clean_screens.csv")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Give every movie and show its place on the "meaning map" (slow, but only once)
saved = "Data/screen_vectors.npy"
if os.path.exists(saved):
    screen_vectors = np.load(saved)
else:
    screen_vectors = model.encode(screens["overview"].tolist(),
                                  normalize_embeddings=True,
                                  show_progress_bar=True)
    np.save(saved, screen_vectors)

typed = input("Type a book you liked: ")
matches = books[books["title"].str.contains(typed, case=False, regex=False)]

if len(matches) == 0:
    print("Sorry, I don't have that book.")
else:
    book = matches.loc[matches["title"].str.len().idxmin()]
    print("Found:", book["title"], "by", book["author"])

    book_vector = model.encode(book["description"], normalize_embeddings=True)
    screens["score"] = screen_vectors @ book_vector

    print("\nTop 10 overall:")
    for row in screens.nlargest(10, "score").itertuples():
        print(" ", row.title, "-", row.kind, f"({row.original_language})")

    print("\nTop 5 in Hindi:")
    hindi = screens[screens["original_language"] == "hi"]
    for row in hindi.nlargest(5, "score").itertuples():
        print(" ", row.title, "-", row.kind)