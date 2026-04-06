import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("books.csv")

plt.hist(df["rating"])
plt.title("Distribution des notes")
plt.xlabel("Note")
plt.ylabel("Nombre de livres")
plt.show()