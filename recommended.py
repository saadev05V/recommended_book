import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# chemin sécurisé
current_dir = os.path.dirname(__file__)
file_path = os.path.join(current_dir, "books.csv")

df = pd.read_csv(file_path)

# nettoyage
df["description"] = df["description"].fillna("")

# améliorer contenu
df["content"] = df["title"] + " " + df["description"]

# vectorisation
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["content"])

# similarité
similarity = cosine_similarity(tfidf_matrix)

# fonction recommandation
def recommend(title):
    if title not in df["title"].values:
        return ["Livre non trouvé"]

    idx = df[df["title"] == title].index[0]
    scores = list(enumerate(similarity[idx]))

    # tri amélioré
    scores = sorted(scores, key=lambda x: (x[1], df.iloc[x[0]]["rating"]), reverse=True)

    results = []
    for i in scores[1:6]:
        book = df.iloc[i[0]]
        results.append(f"{book['title']} ⭐ {book['rating']}")

    return results