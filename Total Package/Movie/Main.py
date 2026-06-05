import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from flask import Flask, request, render_template
app = Flask(__name__)

@app.route('/')
def my_form():
    return render_template('Main.html')

@app.route('/', methods=['POST'])
def my_form_post():
    variable = request.form['Movie']
    
    df = pd.read_csv(r"D:/0_Padhayi Likhayi/0_STUDY/6th SEM/CS 323 Project/Total Package/Movie/movie_dataset.csv")
    
    features = ['keywords', 'cast', 'genres', 'director']

    for feature in features:
        df[feature] = df[feature].fillna('')


    def combine_features(row):
        return row['keywords'] + " " + row['cast'] + " " + row["genres"] + " " + row["director"]


    df["combined_features"] = df.apply(combine_features, axis=1)

    count_matrix = CountVectorizer().fit_transform(df["combined_features"])

    cosine_sim = cosine_similarity(count_matrix)


    def get_title_from_index(index):
        return df[df.index == index]["title"].values[0]


    def get_index_from_title(title):
        return df[df.title == title]["index"].values[0]

    movie_user_likes = str(variable)

    movie_index = get_index_from_title(movie_user_likes)

    similar_movies = list(enumerate(cosine_sim[movie_index]))

    sorted_similar_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)[1:]

    html="<h1>Top 5 similar movies to " + movie_user_likes + " are</h1>"
    
    for element in range(5):
        
        html += '<h3>'+get_title_from_index(sorted_similar_movies[element][0])+'</h3>'

    return html



app.run()
