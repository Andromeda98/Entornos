import pandas as pd
import numpy as np
import matplotlib.pyplot as plt #type:ignore
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

# ================= CONFIG =================
SIMILARITY_THRESHOLD = 0.6
TOP_K = 5

# ================= FUNCIONES =================
def load_embeddings(path: str) -> np.ndarray:
    df = pd.read_csv(path)
    return df.values

def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    return normalize(embeddings, axis=1)

def build_nn_index(embeddings: np.ndarray, metric='cosine', n_jobs=-1) -> NearestNeighbors:
    nn = NearestNeighbors(n_neighbors=1, metric=metric, n_jobs=n_jobs)
    nn.fit(embeddings)
    return nn

def find_best_matches(nn: NearestNeighbors, query_embeddings: np.ndarray):
    dists, idxs = nn.kneighbors(query_embeddings, n_neighbors=1)
    similarities = 1 - dists.ravel()  # Cosine similarity = 1 - distancia
    return similarities, idxs.ravel()

def summarize_results(name, similarities):
    above = (similarities >= SIMILARITY_THRESHOLD).sum()
    below = (similarities < SIMILARITY_THRESHOLD).sum()
    
    print(f"\nResultados para {name}:")
    print(f"   Total registros: {len(similarities)}")
    print(f"   Coincidencias sobre umbral ({SIMILARITY_THRESHOLD}): {above}")
    print(f"   Por debajo del umbral: {below}")
    print(f"   Similitud media: {similarities.mean():.3f}")

    top_idx = np.argsort(similarities)[-TOP_K:][::-1]
    low_idx = np.argsort(similarities)[:TOP_K]

    print(f"\nTop {TOP_K} coincidencias más similares:")
    for i in top_idx:
        print(f"   [{i}] similitud={similarities[i]:.3f}")

    print(f"\n{TOP_K} coincidencias menos similares:")
    for i in low_idx:
        print(f"   [{i}] similitud={similarities[i]:.3f}")

    # Umbral recomendado basado en 10% inferior
    recommended_threshold = np.percentile(similarities, 10)
    print(f"Umbral recomendado basado en el 10% inferior: {recommended_threshold:.3f}")

    # Gráfico
    plt.figure(figsize=(8,4))
    plt.hist(similarities, bins=50, color='skyblue', edgecolor='black')
    plt.axvline(SIMILARITY_THRESHOLD, color='red', linestyle='--', label='Umbral actual')
    plt.axvline(recommended_threshold, color='green', linestyle='--', label='Umbral recomendado (10%)')
    plt.title(f'Distribución de similitudes - {name}')
    plt.xlabel('Similitud')
    plt.ylabel('Cantidad de registros')
    plt.legend()
    plt.show()

# ================= MAIN =================
if __name__ == "__main__":
    print("Iniciando comparación de embeddings...")

    # Cargar y normalizar embeddings
    emb_inventarios = normalize_embeddings(load_embeddings("data/embeddings_inventarios.csv"))
    nn_index = build_nn_index(emb_inventarios)

    datasets = {
        "Córdoba": "data/embeddings_cordoba.csv",
        "Macarena": "data/embeddings_macarena.csv",
        "Macarena sin match": "data/embeddings_macarena_sinmatch.csv",
        "Son Espases sin match": "data/embeddings_sonespases_sinmatch.csv",
        "Virgen del Rocio sin match": "data/embeddings_virgendelrocio_sinmatch.csv"
    }

    for name, path in datasets.items():
        emb = normalize_embeddings(load_embeddings(path))
        sims, idxs = find_best_matches(nn_index, emb)
        summarize_results(name, sims)

    print("\nComparación completada.")
