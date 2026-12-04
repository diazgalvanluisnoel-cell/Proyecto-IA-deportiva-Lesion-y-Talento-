"""Genera el dataset SINTÉTICO del Sistema 2 (detección de talento): 500 niños/adolescentes.
Se simula una variable latente de 'potencial' y, a partir de ella y de la maduración biológica,
se construyen la antropometría y los tests físicos con correlaciones lógicas y ruido."""
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(42)
N = 500

sexo = rng.choice(["M", "F"], N)
deporte = rng.choice(["futbol", "atletismo", "baloncesto", "natacion"], N, p=[.38, .24, .22, .16])
edad_cron = np.round(rng.uniform(9, 17, N), 1)

# Maduración: las chicas maduran antes (~1 año); la diferencia biológica-cronológica varía entre niños
offset = rng.normal(0, 0.9, N) + np.where(sexo == "F", 0.9, 0.0)
edad_bio = np.round(np.clip(edad_cron + offset, 7.5, 19), 1)

# Potencial deportivo latente (no observable) y relación con la herencia deportiva
hist_fam = rng.choice([0, 1, 2], N, p=[.45, .38, .17])           # 0 = ninguno, 1 = un progenitor, 2 = ambos
latente = rng.normal(0, 1, N) + 0.25 * hist_fam

# Antropometría ligada a la edad biológica
altura = 130 + 6.2 * (edad_bio - 10) + np.where(sexo == "M", 2.0, 0) + rng.normal(0, 5.5, N)
altura = np.round(altura + 1.2 * latente, 1)
imc = np.clip(17.0 + 0.45 * (edad_bio - 10) + rng.normal(0, 1.8, N) - 0.25 * latente, 13.5, 29)
peso = np.round(imc * (altura / 100) ** 2, 1)
envergadura = np.round(altura * (1.0 + 0.012 * latente) + rng.normal(1.0, 2.2, N), 1)
imc = np.round(peso / (altura / 100) ** 2, 1)

# Tests físicos (mejor talento = más rápido, salta más, etc.), ajustados por maduración y sexo
m = (sexo == "M").astype(float)
vel_20m = np.round(np.clip(4.55 - 0.115 * (edad_bio - 10) - 0.05 * m - 0.17 * latente + rng.normal(0, 0.14, N), 2.9, 5.6), 2)
salto = np.round(np.clip(24 + 2.3 * (edad_bio - 10) + 2.0 * m + 3.8 * latente + rng.normal(0, 3.2, N), 12, 70), 1)
agilidad = np.round(np.clip(12.0 - 0.22 * (edad_bio - 10) - 0.1 * m - 0.45 * latente + rng.normal(0, 0.45, N), 7.5, 15), 2)
resistencia = np.round(np.clip(1100 + 95 * (edad_bio - 10) + 90 * m + 190 * latente + rng.normal(0, 170, N), 500, 3000), 0)  # metros en test de 12 min
coordinacion = np.round(np.clip(55 + 1.4 * (edad_bio - 10) + 9 * latente + rng.normal(0, 7, N), 10, 100), 1)             # puntaje 0-100
# Ajuste ligero por deporte (p. ej. nadadores saltan menos)
salto = np.round(salto - np.where(deporte == "natacion", 2.5, 0) + np.where(deporte == "baloncesto", 1.5, 0), 1)

# Etiqueta de talento: la ven los entrenadores con ruido -> alto (~20%), medio (~45%), bajo (~35%)
score = latente + rng.normal(0, 0.55, N)
c1, c2 = np.quantile(score, [0.35, 0.80])
talento = np.where(score >= c2, "alto", np.where(score >= c1, "medio", "bajo"))

df = pd.DataFrame(dict(
    id_nino=[f"N{str(i+1).zfill(4)}" for i in range(N)], sexo=sexo, deporte=deporte,
    edad_cronologica=edad_cron, edad_biologica=edad_bio, altura_cm=altura, peso_kg=peso, envergadura_cm=envergadura,
    imc=imc, velocidad_20m_s=vel_20m, salto_vertical_cm=salto, agilidad_s=agilidad, resistencia_m=resistencia,
    coordinacion=coordinacion, historial_familiar=hist_fam, nivel_talento=talento))
# Valores perdidos aleatorios (~2%) para que la limpieza tenga sentido
for c in ["agilidad_s", "coordinacion", "resistencia_m"]:
    df.loc[rng.choice(N, 10, replace=False), c] = np.nan

out = BASE / "data/synthetic"; out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "dataset_talento.csv", index=False)
print(df.nivel_talento.value_counts(normalize=True).round(3).to_dict())
print(df.describe().T.round(2).to_string())
df.describe(include="all").T.to_csv(out / "estadisticas_talento.csv")
