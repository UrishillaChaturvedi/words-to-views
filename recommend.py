import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

books= pd.read_csv("Data/clean_books.csv")
screens=pd.read_csv("Data/clean_screens.csv")

vectorizer= TfidfVectorizer(stop_words="english",max_features=50000)
screen_numbers=vectorizer.fit_transform(screens["overview"])

typed=input("type a book you liked:")
matches=books[books["title"].str.contains(typed,case=False,regex=False)]

if len(matches)==0:
	print("Sorry, our database has no recommendations for you :(")
else:
	book=matches.loc[matches["title"].str.len().idxmin()]
	print("found:", book["title"],"by", book["author"])
	
	book_numbers= vectorizer.transform([book["description"]])
	screens["score"]= (screen_numbers @ book_numbers.T).toarray().ravel()
	
	print("\n Top 10 overall:")
	for row in screens.nlargest(10, "score").itertuples():
		print("", row.title, "-", row.kind, f"({row.original_language})")
	print("\n Top 5 in hindi:")
	hindi=screens[screens["original_language"]=="hi"]
	for row in hindi.nlargest(5, "score").itertuples():
		print(" ", row.title, "-", row.kind)

