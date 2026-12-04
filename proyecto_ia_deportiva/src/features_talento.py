"""Variables del Sistema 2 (detección de talento), compartidas por el entrenamiento y Flask."""
import numpy as np, pandas as pd

NUM_BASE = ["edad_cronologica", "edad_biologica", "altura_cm", "peso_kg", "envergadura_cm", "imc",
            "velocidad_20m_s", "salto_vertical_cm", "agilidad_s", "resistencia_m", "coordinacion", "historial_familiar"]
CATEGORICAS = ["sexo", "deporte"]
DERIVADAS = ["offset_maduracion", "ratio_envergadura", "salto_relativo_peso", "velocidad_ms"]
NUMERICAS = NUM_BASE + DERIVADAS
FEATURES = NUMERICAS + CATEGORICAS

def derivar(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["offset_maduracion"] = d["edad_biologica"] - d["edad_cronologica"]     # >0 = madura antes que su edad
    d["ratio_envergadura"] = d["envergadura_cm"] / d["altura_cm"]
    d["salto_relativo_peso"] = d["salto_vertical_cm"] / d["peso_kg"]
    d["velocidad_ms"] = 20 / d["velocidad_20m_s"]                             # m/s sobre los 20 m
    return d[FEATURES]
