import pandas as pd
files=["books_dataset.csv","TMDB_movie_dataset_v11.csv","TMDB_tv_dataset_v3.csv"]
for name in files:
	table= pd.read_csv("Data/"+name, nrows=5)
	print(name)
	print(table.columns.tolist())