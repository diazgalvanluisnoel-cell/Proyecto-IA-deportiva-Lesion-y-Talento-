"""Prepara el dataset SoccerMon (parte subjetiva) para el riesgo de lesión.
Une carga de entrenamiento + bienestar + lesiones en una tabla jugadora-día
y crea la variable objetivo: 'nueva lesión en los próximos 7 días'."""
import json, pandas as pd, numpy as np
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "soccermon"
OUT = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
HORIZONTE = 7  # días hacia adelante que se predicen

def ancho_a_largo(ruta, nombre):
    """Convierte un CSV fecha x jugadora a formato largo (fecha, jugadora, valor)."""
    d = pd.read_csv(ruta)
    d = d.rename(columns={d.columns[0]: "fecha"})
    d["fecha"] = pd.to_datetime(d["fecha"], format="%d.%m.%Y")
    return d.melt(id_vars="fecha", var_name="jugadora", value_name=nombre)

carga = ["acwr", "atl", "ctl28", "ctl42", "monotony", "strain", "daily_load", "weekly_load"]
bien = {"fatigue": "fatiga", "mood": "animo", "readiness": "disposicion",
        "sleep_duration": "sueno_horas", "sleep_quality": "sueno_calidad",
        "soreness": "dolor_muscular", "stress": "estres"}

df = None
for n in carga:
    t = ancho_a_largo(RAW / "training-load" / f"{n}.csv", n)
    df = t if df is None else df.merge(t, on=["fecha", "jugadora"], how="outer")
for n, nombre in bien.items():
    t = ancho_a_largo(RAW / "wellness" / f"{n}.csv", nombre)
    df = df.merge(t, on=["fecha", "jugadora"], how="outer")

# RPE y minutos medios del día a partir de las sesiones (session.json)
ses = json.load(open(RAW / "training-load" / "session.json"))
filas = [dict(jugadora=j, fecha=pd.to_datetime(s["date"], format="%d.%m.%Y"),
              rpe=s["rpe"], minutos=s["duration"]) for j, l in ses.items() for s in l]
sd = pd.DataFrame(filas).groupby(["jugadora", "fecha"]).agg(
    rpe_medio=("rpe", "mean"), minutos_dia=("minutos", "sum")).reset_index()
df = df.merge(sd, on=["jugadora", "fecha"], how="left")

# Lesiones: se toma como "inicio de lesión" el reporte sin otro reporte en los 7 días previos
les = pd.read_csv(RAW / "injury" / "injury.csv")
les["fecha"] = pd.to_datetime(les["timestamp"], format="%d.%m.%Y")
les = les.rename(columns={"player_name": "jugadora"}).sort_values(["jugadora", "fecha"])
les["gap"] = les.groupby("jugadora")["fecha"].diff().dt.days
les["inicio"] = les["gap"].isna() | (les["gap"] > 7)
les["grave"] = les["type"].str.contains("major")
reportes = set(zip(les.jugadora, les.fecha))
inicios = les[les.inicio][["jugadora", "fecha"]]

df = df.sort_values(["jugadora", "fecha"]).reset_index(drop=True)
df["rep"] = [(j, f) in reportes for j, f in zip(df.jugadora, df.fecha)]
df["ini"] = df.merge(inicios.assign(ini=1), on=["jugadora", "fecha"], how="left")["ini"].fillna(0).values

g = df.groupby("jugadora")
# Objetivo: inicio de lesión en los siguientes 7 días (t+1 .. t+7)
df["y"] = g["ini"].transform(lambda s: s[::-1].rolling(HORIZONTE, min_periods=1).sum()[::-1].shift(-1).fillna(0) > 0).astype(int)
# Estado actual: ¿tuvo reporte en los últimos 7 días? (esas filas se excluyen del entrenamiento)
df["lesion_reciente"] = g["rep"].transform(lambda s: s.astype(int).rolling(7, min_periods=1).sum()) > 0
# Historial: inicios de lesión previos (más de 7 días atrás), sin usar el futuro
df["lesiones_previas"] = g["ini"].transform(lambda s: s.shift(7).fillna(0).cumsum())

df.to_csv(OUT / "lesion_base.csv", index=False)
print("filas:", len(df), "| jugadoras:", df.jugadora.nunique())
print("inicios de lesión:", int(df.ini.sum()), "| días positivos (y=1):", int(df.y.sum()))
