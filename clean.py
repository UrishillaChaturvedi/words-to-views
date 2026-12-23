import pandas as pd
#1. BOOKS
books=pd.read_csv("Data/books_dataset.csv", usecols=["title", "author", "description", "genres"])
books = books.dropna(subset=["title", "description"])
books = books.drop_duplicates(subset=["title", "author"])
books.to_csv("Data/clean_books.csv", index=False)
print("books kept:", len(books))

# 2. Movies and shows
wanted = ["overview", "original_language", "vote_count", "adult", "genres"]
movies = pd.read_csv("Data/TMDB_movie_dataset_v11.csv", usecols=["title"] + wanted)
shows = pd.read_csv("Data/TMDB_tv_dataset_v3.csv", usecols=["name"] + wanted)
shows = shows.rename(columns={"name": "title"})

movies["kind"] = "movie"
shows["kind"] = "show"
screens = pd.concat([movies, shows])

screens = screens.dropna(subset=["title", "overview"])
screens = screens[screens["adult"].astype(str)!= "True"]

popular = screens["vote_count"] >= 50
hindi = (screens["original_language"] == "hi") & (screens["vote_count"] >= 10)
screens = screens[popular | hindi]

screens.to_csv("Data/clean_screens.csv", index=False)
print("movies and shows kept:", len(screens))
print("Hindi ones:", (screens["original_language"] == "hi").sum())