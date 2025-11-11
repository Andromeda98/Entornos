import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import os

# ==== CONFIGURACIÓN ====
BASE_PATH = "data"
ARCHIVO_BASE = os.path.join(BASE_PATH, "IdentificacionInventariosNormalizado.csv")
EMB_BASE = os.path.join(BASE_PATH, "embeddings_inventarios.csv")

# Umbral mínimo de similitud (puedes ajustarlo)
UMBRAL_SIMILITUD = 0.85

# Archivos hospital a comparar
HOSPITALES = {
    "cordoba": ("PruebaCordobaNormalizado.csv", "embeddings_cordoba.csv"),
    "macarena": ("InventarioMacarenaNormalizado.csv", "embeddings_macarena.csv"),
    "macarena_sinmatch": ("InventarioMacarenaNormalizadosinMatch.csv", "embeddings_macarena_sinmatch.csv"),
    "sonespases_sinmatch": ("InventarioSonEspasesNormalizadosinMatch.csv", "embeddings_sonespases_sinmatch.csv"),
    "virgendelrocio_sinmatch": ("InventarioVirgendelRocioNormalizadosinMatch.csv", "embeddings_virgendelrocio_sinmatch.csv"),
}

# ==== CARGA INVENTARIO BASE ====
print("🔹 Cargando inventario base...")
emb_inv = pd.read_csv(EMB_BASE).to_numpy()
df_inv = pd.read_csv(ARCHIVO_BASE)

# Detectar columna de descripción en inventario base
if "DESCRIP" in df_inv.columns:
    col_desc_inv = "DESCRIP"
elif "DESCRIPCION" in df_inv.columns:
    col_desc_inv = "DESCRIPCION"
else:
    raise ValueError("❌ No se encontró columna de descripción en el inventario base")

# ==== COMPARACIÓN ====
for nombre, (archivo_hosp, emb_file) in HOSPITALES.items():
    print(f"\n Procesando hospital: {nombre}")

    emb_path = os.path.join(BASE_PATH, emb_file)
    csv_path = os.path.join(BASE_PATH, archivo_hosp)

    if not os.path.exists(emb_path) or not os.path.exists(csv_path):
        print(f"  ⚠️ Archivos no encontrados para {nombre}, se omite.")
        continue

    emb_hosp = pd.read_csv(emb_path).to_numpy()
    df_hosp = pd.read_csv(csv_path)

    n_hosp = emb_hosp.shape[0]
    n_inv = emb_inv.shape[0]
    print(f"   - {n_hosp} registros hospital, {n_inv} inventario")

    # Detectar columna de descripción en hospital
    if "DESCRIPCION_proy" in df_hosp.columns:
        col_desc_hosp = "DESCRIPCION_proy"
    elif "DESCRIPCION" in df_hosp.columns:
        col_desc_hosp = "DESCRIPCION"
    elif "DESCRIP" in df_hosp.columns:
        col_desc_hosp = "DESCRIP"
    else:
        raise ValueError(f"❌ No se encontró columna de descripción en {archivo_hosp}")

    # Calcular matriz de similitudes
    print("   Calculando similitudes coseno...")
    sims = cosine_similarity(emb_hosp, emb_inv)

    # Para cada descripción del hospital, obtener el mejor match del inventario
    best_match_idx = np.argmax(sims, axis=1)
    best_match_val = np.max(sims, axis=1)

    # Crear DataFrame con coincidencias
    df_out = pd.DataFrame({
        "index_hospital": np.arange(n_hosp),
        "descripcion_hospital": df_hosp[col_desc_hosp],
        "index_inventario": best_match_idx,
        "descripcion_inventario": df_inv.loc[best_match_idx, col_desc_inv].values,
        "similitud": best_match_val
    })

    # Filtrar por umbral
    df_filtrado = df_out[df_out["similitud"] >= UMBRAL_SIMILITUD].reset_index(drop=True)
    print(f"   → Coincidencias sobre umbral ({UMBRAL_SIMILITUD}): {len(df_filtrado)} / {len(df_out)}")

    # Guardar CSV con los resultados filtrados
    output_file = os.path.join(BASE_PATH, f"mapeo_{nombre}_vs_inventario_filtrado.csv")
    df_filtrado.to_csv(output_file, index=False, encoding="utf-8-sig")

    # Mostrar resumen rápido
    print(f" Archivo guardado: {output_file}")
    print("   Mejores 5 coincidencias:")
    print(df_filtrado.sort_values("similitud", ascending=False).head(5)[["index_hospital", "descripcion_hospital", "index_inventario", "similitud"]])
    print("   Peores 5 coincidencias:")
    print(df_filtrado.sort_values("similitud", ascending=True).head(5)[["index_hospital", "descripcion_hospital", "index_inventario", "similitud"]])

print("\n✅ Comparación completa con mapeos exportados filtrados por similitud.")
