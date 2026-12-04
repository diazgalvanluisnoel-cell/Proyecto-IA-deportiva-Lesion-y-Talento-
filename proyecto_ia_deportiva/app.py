"""Aplicación web Flask - Deporte IA.
Sistema 1: riesgo de lesión (datos reales de corredores).  Sistema 2: detección de talento (datos sintéticos).
Carga al iniciar exactamente los modelos/scalers/encoders generados por src/entrenar_*.py."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from flask import Flask, render_template, request, jsonify

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))
from features_lesion import FEATURES as F_LES, derivar as derivar_les, BASE as BASE_LES
from features_talento import derivar as derivar_tal

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

# ------------------------------------------------------------------ CARGA DE MODELOS AL INICIAR
M = BASE / "models"
try:
    les_modelo = joblib.load(M / "lesion_modelo.joblib")
    les_prep = joblib.load(M / "lesion_scaler.joblib")          # dict: imputer + scaler
    les_enc = joblib.load(M / "lesion_encoder.joblib")
    les_meta = joblib.load(M / "lesion_meta.joblib")
    tal_modelo = joblib.load(M / "talento_modelo.joblib")
    tal_prep = joblib.load(M / "talento_scaler.joblib")         # ColumnTransformer: imputer + scaler + one-hot
    tal_enc = joblib.load(M / "talento_encoder.joblib")
    tal_meta = joblib.load(M / "talento_meta.joblib")
except FileNotFoundError as e:
    sys.exit(f"Falta un modelo ({e.filename}). Ejecuta primero:  python src/entrenar_lesion.py  y  python src/entrenar_talento.py")

REF_TAL = pd.read_csv(BASE / "data/synthetic/dataset_talento.csv")
RANKING_REF = pd.read_csv(BASE / "reports/talento/ranking_dataset.csv")
EVALUADOS = []          # evaluaciones de la sesión actual (solo en memoria, anónimas)

# ------------------------------------------------------------------ DEFINICIÓN DE FORMULARIOS (única fuente para validar y dibujar)
def C(name, label, lo, hi, step, default, ayuda="", grupo=""):
    return dict(name=name, label=label, min=lo, max=hi, step=step, default=default, ayuda=ayuda, grupo=grupo)

CAMPOS_LES = [
    C("sesiones", "Sesiones de entrenamiento", 0, 14, 1, 6, "Número de sesiones en los últimos 7 días", "Volumen de la última semana"),
    C("dias_descanso", "Días de descanso", 0, 7, 1, 1, "Días sin entrenar", "Volumen de la última semana"),
    C("km_totales", "Kilómetros totales", 0, 250, 0.1, 50, "Suma de los 7 días", "Volumen de la última semana"),
    C("km_max_dia", "Km del día más largo", 0, 130, 0.1, 14, "Máximo en un solo día", "Volumen de la última semana"),
    C("horas_alternativo", "Horas de entrenamiento alternativo", 0, 30, 0.5, 1, "Bici, natación, aquajogging...", "Volumen de la última semana"),
    C("sesiones_fuerza", "Sesiones de fuerza", 0, 9, 1, 1, "", "Volumen de la última semana"),
    C("km_Z3_4", "Km en zonas 3-4 (tempo/umbral)", 0, 80, 0.1, 4, "Ritmo moderado-alto", "Intensidad"),
    C("km_Z5_T1_T2", "Km en zona 5 / T1 / T2 (muy intenso)", 0, 80, 0.1, 4, "Series, ritmo de competición, sprints", "Intensidad"),
    C("sesiones_duras", "Sesiones duras", 0, 6, 1, 1, "Con esfuerzo en Z5, T1 o T2", "Intensidad"),
    C("dias_intervalos", "Días con intervalos", 0, 7, 1, 2, "", "Intensidad"),
    C("esfuerzo_medio", "Esfuerzo percibido medio (0-10)", 0, 10, 0.1, 3.2, "Promedio de la semana", "Percepción subjetiva"),
    C("esfuerzo_max", "Esfuerzo percibido máximo (0-10)", 0, 10, 0.1, 5, "La sesión más dura", "Percepción subjetiva"),
    C("exito_medio", "Éxito del entrenamiento medio (0-10)", 0, 10, 0.1, 5.9, "Qué tan bien salieron las sesiones", "Percepción subjetiva"),
    C("recuperacion_media", "Recuperación percibida media (0-10)", 0, 10, 0.1, 2.2, "Misma escala del cuestionario original", "Percepción subjetiva"),
    C("recuperacion_min", "Recuperación percibida mínima (0-10)", 0, 10, 0.1, 1.6, "", "Percepción subjetiva"),
    C("km_sem_1", "Km de la semana anterior (-1)", 0, 250, 0.1, 48, "Para calcular el cambio de carga", "Semanas previas"),
    C("km_sem_2", "Km de hace dos semanas (-2)", 0, 250, 0.1, 50, "Para calcular el cambio de carga", "Semanas previas"),
]
ESCALA_0_1 = {"esfuerzo_medio", "esfuerzo_max", "exito_medio", "recuperacion_media", "recuperacion_min"}  # el modelo usa 0-1

CAMPOS_TAL = [
    C("edad_cronologica", "Edad cronológica (años)", 8, 18, 0.1, 13, "", "Datos generales"),
    C("edad_biologica", "Edad biológica (años)", 7, 20, 0.1, 13.5, "Estimada (p. ej. por maduración o pico de crecimiento)", "Datos generales"),
    C("historial_familiar", "Historial deportivo familiar", 0, 2, 1, 1, "0 = ninguno, 1 = un progenitor, 2 = ambos", "Datos generales"),
    C("altura_cm", "Altura (cm)", 100, 210, 0.1, 152, "", "Antropometría"),
    C("peso_kg", "Peso (kg)", 15, 120, 0.1, 44, "", "Antropometría"),
    C("envergadura_cm", "Envergadura (cm)", 100, 220, 0.1, 154, "Brazos abiertos", "Antropometría"),
    C("velocidad_20m_s", "Velocidad 20 m (s)", 2.5, 6.5, 0.01, 4.1, "Menos tiempo = más rápido", "Tests físicos"),
    C("salto_vertical_cm", "Salto vertical (cm)", 5, 80, 0.1, 33, "", "Tests físicos"),
    C("agilidad_s", "Agilidad (s)", 6, 18, 0.01, 11.1, "Opcional. Menos tiempo = mejor", "Tests físicos", ),
    C("resistencia_m", "Resistencia: metros en 12 min", 400, 3500, 1, 1500, "Opcional", "Tests físicos"),
    C("coordinacion", "Coordinación (0-100)", 0, 100, 0.1, 62, "Opcional", "Tests físicos"),
]
OPCIONALES_TAL = {"agilidad_s", "resistencia_m", "coordinacion"}
SEXOS = {"M": "Masculino", "F": "Femenino"}
DEPORTES = {"futbol": "Fútbol", "atletismo": "Atletismo", "baloncesto": "Baloncesto", "natacion": "Natación"}
NOMBRES_VAR = {  # nombres legibles para el gráfico de percentiles
    "km_totales": "Km semanales", "pct_intensidad": "% de km intensos", "esfuerzo_max": "Esfuerzo máximo", "km_intensos": "Km intensos",
    "sesiones_fuerza": "Sesiones de fuerza", "dias_descanso": "Días de descanso", "carga_esfuerzo": "Carga × esfuerzo", "acwr_km": "Carga aguda:crónica",
    "km_Z3_4": "Km zonas 3-4", "esfuerzo_medio": "Esfuerzo medio", "recuperacion_media": "Recuperación media", "sesiones": "Sesiones",
    "km_rel_1": "Km vs semana -1", "km_max_dia": "Km del día más largo", "km_Z5_T1_T2": "Km muy intensos", "sesiones_duras": "Sesiones duras",
}

# ------------------------------------------------------------------ UTILIDADES
def leer_numero(valor, campo, errores, opcional=False):
    """Convierte a número y valida el rango. Devuelve None si es opcional y está vacío."""
    txt = (valor or "").strip().replace(",", ".")
    if txt == "":
        if opcional: return None
        errores.append(f"«{campo['label']}» es obligatorio."); return None
    try:
        v = float(txt)
    except ValueError:
        errores.append(f"«{campo['label']}» debe ser un número."); return None
    if not np.isfinite(v) or v < campo["min"] or v > campo["max"]:
        errores.append(f"«{campo['label']}» debe estar entre {campo['min']} y {campo['max']}."); return None
    return v

def datos_de_peticion():
    return request.get_json(silent=True) if request.is_json else request.form

def percentil(valor, tabla):
    """Percentil (0-100) de un valor dentro de la distribución guardada (101 cuantiles)."""
    return float(np.interp(valor, tabla, np.linspace(0, 100, len(tabla))))

# ------------------------------------------------------------------ SISTEMA 1: RIESGO DE LESIÓN
def validar_lesion(datos):
    errores, v = [], {}
    for c in CAMPOS_LES:
        v[c["name"]] = leer_numero(str(datos.get(c["name"], "")), c, errores)
    if not errores:
        if v["km_max_dia"] > v["km_totales"] + 1e-9: errores.append("El día más largo no puede superar los km totales de la semana.")
        if v["km_Z3_4"] + v["km_Z5_T1_T2"] > v["km_totales"] + 1e-9: errores.append("Los km intensos (zonas 3-4 + zona 5) no pueden superar los km totales.")
        if v["sesiones"] + 0 < v["sesiones_duras"]: errores.append("Las sesiones duras no pueden superar el total de sesiones.")
        if v["esfuerzo_medio"] > v["esfuerzo_max"] + 1e-9: errores.append("El esfuerzo medio no puede superar el máximo.")
        if v["recuperacion_min"] > v["recuperacion_media"] + 1e-9: errores.append("La recuperación mínima no puede superar la media.")
    return v, errores

def predecir_lesion(v):
    d = {k: (x / 10 if k in ESCALA_0_1 else x) for k, x in v.items()}
    X = derivar_les(pd.DataFrame([d]))                                     # mismo feature engineering del entrenamiento
    Z = les_prep["scaler"].transform(les_prep["imputer"].transform(X))      # mismo imputer y scaler (ajustados solo con train)
    s = les_modelo.predict_proba(Z)[0, 1]
    p = float(les_meta["platt"].predict_proba(np.log(np.clip([[s]], 1e-6, 1 - 1e-6) / (1 - np.clip([[s]], 1e-6, 1 - 1e-6))))[0, 1])
    nivel = "alto" if p >= les_meta["umbral_alto"] else "medio" if p >= les_meta["umbral_medio"] else "bajo"
    assert nivel in les_enc.classes_
    # Percentil de las variables más importantes frente a los corredores del dataset
    imp = sorted(les_meta["importancia"].items(), key=lambda kv: -kv[1])
    barras = []
    for nombre, _ in imp:
        if nombre in NOMBRES_VAR and not pd.isna(X.iloc[0][nombre]):
            barras.append(dict(nombre=NOMBRES_VAR[nombre], valor=float(X.iloc[0][nombre]), pct=round(percentil(X.iloc[0][nombre], les_meta["percentiles"][nombre]))))
        if len(barras) == 6: break
    return dict(probabilidad=round(p, 4), nivel=nivel, tasa_base=les_meta["tasa_base"], veces_base=round(p / les_meta["tasa_base"], 2),
                umbral_medio=les_meta["umbral_medio"], umbral_alto=les_meta["umbral_alto"], barras=barras,
                auc=les_meta["metricas"]["roc_auc"], acwr=None if pd.isna(X.iloc[0]["acwr_km"]) else round(float(X.iloc[0]["acwr_km"]), 2))

# ------------------------------------------------------------------ SISTEMA 2: TALENTO
def validar_talento(datos):
    errores, v = [], {}
    if datos.get("sexo") not in SEXOS: errores.append("Selecciona el sexo.")
    if datos.get("deporte") not in DEPORTES: errores.append("Selecciona el deporte.")
    for c in CAMPOS_TAL:
        v[c["name"]] = leer_numero(str(datos.get(c["name"], "")), c, errores, opcional=c["name"] in OPCIONALES_TAL)
    if not errores and v["historial_familiar"] not in (0, 1, 2): errores.append("El historial familiar debe ser 0, 1 o 2.")
    if not errores and abs(v["edad_biologica"] - v["edad_cronologica"]) > 4: errores.append("La edad biológica difiere en más de 4 años de la cronológica: revisa los datos.")
    if not errores and not (0.85 <= v["envergadura_cm"] / v["altura_cm"] <= 1.2): errores.append("La envergadura es incoherente con la altura (debe estar cerca de la altura).")
    v["sexo"], v["deporte"] = datos.get("sexo"), datos.get("deporte")
    return v, errores

def predecir_talento(v, codigo=""):
    d = dict(v); d["imc"] = round(v["peso_kg"] / (v["altura_cm"] / 100) ** 2, 1)
    X = derivar_tal(pd.DataFrame([d]))
    P = tal_modelo.predict_proba(tal_prep.transform(X))[0]
    clases = list(tal_enc.classes_); prob = dict(zip(clases, P))
    nivel = tal_enc.inverse_transform([int(np.argmax(P))])[0]
    puntaje = float(prob["alto"] + 0.5 * prob["medio"])
    ref = tal_meta["puntaje_ref"]
    posicion = int(len(ref) - np.searchsorted(ref, puntaje, side="right") + 1)          # puesto entre los 500 niños de referencia
    pct = round(100 * np.searchsorted(ref, puntaje, side="right") / len(ref), 1)
    barras = []
    for var, etq, inv in [("velocidad_20m_s", "Velocidad 20 m", True), ("salto_vertical_cm", "Salto vertical", False), ("agilidad_s", "Agilidad", True),
                          ("resistencia_m", "Resistencia", False), ("coordinacion", "Coordinación", False)]:
        if v.get(var) is None: continue
        # comparación con niños de edad biológica similar (±1.5 años)
        grupo = REF_TAL[(REF_TAL.edad_biologica - v["edad_biologica"]).abs() <= 1.5][var].dropna()
        p_ = 100 * (grupo < v[var]).mean(); p_ = 100 - p_ if inv else p_
        barras.append(dict(nombre=etq, valor=v[var], pct=round(float(p_)), n=len(grupo)))
    res = dict(nivel=nivel, probabilidades={k: round(float(prob[k]), 3) for k in ["bajo", "medio", "alto"]}, puntaje=round(puntaje, 3),
               posicion=posicion, total=len(ref), percentil=pct, barras=barras, imc=d["imc"])
    EVALUADOS.append(dict(codigo=(codigo or f"E{len(EVALUADOS)+1:03d}")[:20], nivel=nivel, puntaje=round(puntaje, 3), edad=v["edad_cronologica"], deporte=DEPORTES[v["deporte"]]))
    return res

# ------------------------------------------------------------------ RUTAS
@app.route("/")
def inicio():
    return render_template("index.html", met_les=les_meta["metricas"], met_tal=tal_meta["metricas"], modelo_les=les_meta["nombre_modelo"], modelo_tal=tal_meta["nombre_modelo"])

@app.route("/lesion")
def form_lesion():
    return render_template("lesion.html", campos=CAMPOS_LES, valores={}, errores=[])

@app.route("/predecir_lesion", methods=["POST"])
def ruta_predecir_lesion():
    datos = datos_de_peticion() or {}
    v, errores = validar_lesion(datos)
    if errores:
        if request.is_json: return jsonify(errores=errores), 400
        return render_template("lesion.html", campos=CAMPOS_LES, valores=datos, errores=errores), 400
    res = predecir_lesion(v)
    if request.is_json: return jsonify(res)
    return render_template("resultado_lesion.html", r=res, v=v)

@app.route("/talento")
def form_talento():
    return render_template("talento.html", campos=CAMPOS_TAL, valores={}, errores=[], sexos=SEXOS, deportes=DEPORTES, opcionales=OPCIONALES_TAL)

@app.route("/predecir_talento", methods=["POST"])
def ruta_predecir_talento():
    datos = datos_de_peticion() or {}
    v, errores = validar_talento(datos)
    if errores:
        if request.is_json: return jsonify(errores=errores), 400
        return render_template("talento.html", campos=CAMPOS_TAL, valores=datos, errores=errores, sexos=SEXOS, deportes=DEPORTES, opcionales=OPCIONALES_TAL), 400
    res = predecir_talento(v, str(datos.get("codigo", "")).strip())
    if request.is_json: return jsonify(res)
    return render_template("resultado_talento.html", r=res, v=v, deportes=DEPORTES, sexos=SEXOS)

@app.route("/ranking")
def ranking():
    evaluados = sorted(EVALUADOS, key=lambda e: -e["puntaje"])
    return render_template("ranking.html", top=RANKING_REF.head(15).to_dict("records"), evaluados=evaluados, total=len(RANKING_REF))

@app.route("/etica")
def etica():
    return render_template("etica.html")

@app.errorhandler(404)
def no_encontrada(e):
    return render_template("error.html", titulo="Página no encontrada", detalle="La dirección no existe."), 404

if __name__ == "__main__":
    app.run(debug=True)
