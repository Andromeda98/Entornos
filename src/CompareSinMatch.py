
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

# =============================
# CONFIGURACIÓN
# =============================
DATA_FOLDER = "data"
TOP_N = 5

# Archivos sin match y nombres de columnas a usar
FILES_SINMATCH = {
    "Macarena": "InventarioMacarenaNormalizadosinMatch.csv",
    "Son Espases": "InventarioSonEspasesNormalizadosinMatch.csv",
    "Virgen del Rocio": "InventarioVirgendelRocioNormalizadosinMatch.csv"
}

# Columnas a usar en los CSV sin match
SINMATCH_COLS = ["DESCRIPCION_proy", "MARCA_proy", "MODELO_proy"]

# Embeddings correspondientes
EMB_SINMATCH = {
    "Macarena": "embeddings_macarena_sinmatch.csv",
    "Son Espases": "embeddings_sonespases_sinmatch.csv",
    "Virgen del Rocio": "embeddings_virgendelrocio_sinmatch.csv"
}

# Inventario principal
INVENTARIO_CSV = "IdentificacionInventariosNormalizado.csv"
EMB_INVENTARIO = "embeddings_inventarios.csv"

# =============================
# FUNCIONES
# =============================
def load_embeddings(path):
    df = pd.read_csv(path)
    return df.values

def build_nn_index(embeddings):
    nn = NearestNeighbors(n_neighbors=1, metric='cosine', n_jobs=-1)
    nn.fit(embeddings)
    return nn

def find_matches(nn, query_embeddings):
    dists, idxs = nn.kneighbors(query_embeddings, n_neighbors=1)
    return dists.ravel(), idxs.ravel()

# =============================
# CARGAR INVENTARIO
# =============================
inventario = pd.read_csv(f"{DATA_FOLDER}/{INVENTARIO_CSV}", encoding='latin-1')
emb_inventarios = load_embeddings(f"{DATA_FOLDER}/{EMB_INVENTARIO}")
nn_index = build_nn_index(emb_inventarios)

# =============================
# PROCESAR CADA CSV SIN MATCH
# =============================
for name, file in FILES_SINMATCH.items():
    print(f"\nComparando {name} sin match vs Inventarios...\n")

    sinmatch_csv = pd.read_csv(f"{DATA_FOLDER}/{file}", encoding='latin-1')
    emb_sinmatch = load_embeddings(f"{DATA_FOLDER}/{EMB_SINMATCH[name]}")

    dists, idxs = find_matches(nn_index, emb_sinmatch)
    similarities = 1 - dists

    # Top N con mayor similitud
    top_indices = np.argsort(similarities)[-TOP_N:][::-1]

    for i in top_indices:
        sinmatch_row = sinmatch_csv.iloc[i]
        inventario_row = inventario.iloc[idxs[i]]
        print(f"Sin match: {sinmatch_row[SINMATCH_COLS[0]]} {sinmatch_row[SINMATCH_COLS[1]]} {sinmatch_row[SINMATCH_COLS[2]]}")
        print(f"Inventario: {inventario_row['DESCRIP']} {inventario_row['FABRICANTEMARCA']} {inventario_row['MODELO']}")
        print(f"Similitud: {similarities[i]:.3f}")
        print("-" * 60)