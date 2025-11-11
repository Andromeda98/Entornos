import pandas as pd

df = pd.read_csv("data/PruebaCordobaNormalizado.csv")
df_emb = pd.read_csv("data/embeddings_cordoba.csv")

print("Filas CSV:", len(df))
print("Filas embeddings:", len(df_emb))
print("Columnas embeddings:", df_emb.shape[1])
