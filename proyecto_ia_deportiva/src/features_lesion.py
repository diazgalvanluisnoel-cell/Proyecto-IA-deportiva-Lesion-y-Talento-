"""Definición ÚNICA de las variables del Sistema 1 (riesgo de lesión).
La usan tanto el script de entrenamiento como la aplicación Flask, así
el modelo recibe siempre exactamente las mismas columnas en el mismo orden."""
import numpy as np
import pandas as pd

# Variables base: resumen de la última semana de entrenamiento + km de las 2 semanas previas
BASE = ["sesiones", "dias_descanso", "km_totales", "km_max_dia", "km_Z3_4", "km_Z5_T1_T2",
        "sesiones_duras", "dias_intervalos", "horas_alternativo", "sesiones_fuerza",
        "esfuerzo_medio", "esfuerzo_max", "exito_medio", "recuperacion_media",
        "recuperacion_min", "km_sem_1", "km_sem_2"]

# Variables derivadas (feature engineering)
DERIVADAS = ["km_intensos", "pct_intensidad", "km_rel_1", "km_rel_2", "km_rel_1_2",
             "acwr_km", "carga_esfuerzo", "pico_relativo"]

FEATURES = BASE + DERIVADAS

# Correspondencia entre las columnas del CSV original (semana 0, 1 y 2) y los nombres usados aquí
MAPA_CSV = {
    "nr. sessions": "sesiones", "nr. rest days": "dias_descanso", "total kms": "km_totales",
    "max km one day": "km_max_dia", "total km Z3-4": "km_Z3_4", "total km Z5-T1-T2": "km_Z5_T1_T2",
    "nr. tough sessions (effort in Z5, T1 or T2)": "sesiones_duras",
    "nr. days with interval session": "dias_intervalos",
    "total hours alternative training": "horas_alternativo", "nr. strength trainings": "sesiones_fuerza",
    "avg exertion": "esfuerzo_medio", "max exertion": "esfuerzo_max",
    "avg training success": "exito_medio", "avg recovery": "recuperacion_media",
    "min recovery": "recuperacion_min", "total kms.1": "km_sem_1", "total kms.2": "km_sem_2",
}

def _cociente(a, b):
    """División segura: devuelve NaN si el denominador es 0 y limita valores extremos a [0, 4]."""
    r = a / b.where(b > 0)
    return r.clip(0, 4)

def derivar(d: pd.DataFrame) -> pd.DataFrame:
    """Agrega las variables derivadas a un DataFrame que ya tiene las columnas BASE."""
    d = d.copy()
    d["km_intensos"] = d["km_Z3_4"] + d["km_Z5_T1_T2"]
    d["pct_intensidad"] = _cociente(d["km_intensos"], d["km_totales"])
    d["km_rel_1"] = _cociente(d["km_totales"], d["km_sem_1"])          # semana actual / semana -1
    d["km_rel_2"] = _cociente(d["km_totales"], d["km_sem_2"])          # semana actual / semana -2
    d["km_rel_1_2"] = _cociente(d["km_sem_1"], d["km_sem_2"])          # semana -1 / semana -2
    cronica = (d["km_sem_1"] + d["km_sem_2"]) / 2                     # carga "crónica" aproximada
    d["acwr_km"] = _cociente(d["km_totales"], cronica)                 # relación carga aguda:crónica
    d["carga_esfuerzo"] = d["km_totales"] * d["esfuerzo_medio"]
    d["pico_relativo"] = _cociente(d["km_max_dia"], d["km_totales"])   # qué parte del volumen cae en un solo día
    return d[FEATURES]
