import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from recommended import recommend

# config page
st.set_page_config(page_title="Book Recommender", page_icon="📚")

# charger data
df = pd.read_csv("books.csv")

# titre
st.title("📚 Smart Book Recommender")
st.markdown("### Trouvez votre prochain livre avec l'IA 🤖")

# stats
st.subheader("📊 Statistiques")
col1, col2 = st.columns(2)

col1.metric("Nombre de livres", len(df))
col2.metric("Note moyenne", round(df["rating"].mean(), 2))

# graphique
st.subheader("📈 Distribution des notes")
fig, ax = plt.subplots()
ax.hist(df["rating"], bins=5, edgecolor='black')
ax.set_xlabel("Notes")
ax.set_ylabel("Nombre de livres")
ax.set_title("Distribution des notes")
st.pyplot(fig)

# recherche
st.subheader("🔎 Recherche")
search = st.text_input("Rechercher un mot clé")

if search:
    results = df[df["description"].str.contains(search, case=False)]
    st.write(results[["title", "rating"]])

# choix livre
st.subheader("🔍 Choisissez un livre")
book = st.selectbox("Livre :", df["title"])

# recommandation
if st.button("✨ Recommander"):
    results = recommend(book)

    st.success("Voici des suggestions pour vous 👇")

    for r in results:
        st.write("👉", r)

# analyse
st.subheader("📌 Analyse")
st.write("✔ La majorité des livres ont des notes élevées")
st.write("✔ Les recommandations sont basées sur le contenu (texte)")
st.write("✔ Le modèle utilise TF-IDF et similarité cosinus")