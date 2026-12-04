# IA aplicada al deporte

Dos sistemas de machine learning con una web en Flask:

| Sistema | Qué hace | Datos |
|---|---|---|
| **1. Riesgo de lesión** | Probabilidad 0-1 de lesión de un corredor y nivel bajo / medio / alto | **Reales**: 74 corredores de élite (Lövdal et al., DataverseNL, CC0) |
| **2. Detección de talento** | Nivel de talento alto / medio / bajo y ranking de niños de 9-17 años | **Sintéticos**: 500 registros generados con `src/generar_dataset_talento.py` |

> Resultado honesto: el Sistema 1 logra AUC ≈ 0,64 en atletas nunca vistos (señal modesta). El Sistema 2 se entrenó con datos simulados, así que demuestra el método, no la capacidad sobre niños reales. Todo está explicado en `docs/Informe_tecnico.docx`.

## Requisitos
- Python 3.10 o superior (https://www.python.org/downloads/; en Windows marca «Add Python to PATH»).
- Visual Studio Code con la extensión **Python** (o cualquier terminal).

## Instalación y ejecución (Visual Studio Code, Windows)
1. Descomprime el ZIP y abre la carpeta `proyecto_ia_deportiva` en VS Code (**Archivo → Abrir carpeta**).
2. Abre un terminal (**Terminal → Nuevo terminal**).
3. Crea el entorno virtual:
   ```
   python -m venv .venv
   ```
4. Actívalo:
   ```
   .venv\Scripts\activate
   ```
   (macOS/Linux: `source .venv/bin/activate`). Si PowerShell bloquea el script, ejecuta una vez
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
5. Instala las dependencias:
   ```
   pip install -r requirements.txt
   ```
6. Inicia la aplicación (los modelos ya vienen entrenados en `models/`):
   ```
   python app.py
   ```
7. Abre **http://127.0.0.1:5000** en el navegador. Para detenerla: `Ctrl + C`.

Si el puerto 5000 está ocupado, cambia la última línea de `app.py` por `app.run(debug=True, port=5001)`.

### Reentrenar los modelos (opcional)
```
python src/generar_dataset_talento.py   # regenera el CSV sintético
python src/entrenar_lesion.py           # Sistema 1: EDA, 3 modelos, calibración, guardado (~1-2 min)
python src/entrenar_talento.py          # Sistema 2: EDA, 3 modelos, ranking, guardado
```
Tras reentrenar, reinicia `python app.py`: la web carga exactamente los archivos que generan estos scripts.
Los gráficos y métricas se guardan en `reports/lesion/` y `reports/talento/`.

### Experimento adicional con SoccerMon (opcional)
```
python src/real_01_preparar_soccermon.py
python src/real_02_entrenar_soccermon.py
```
Es una segunda validación con datos reales de fútbol femenino (resultados en `reports/real_soccermon/`).

## Estructura
```
proyecto_ia_deportiva/
├── app.py                       # Backend Flask: rutas, validación, predicción
├── requirements.txt
├── data/
│   ├── raw/corredores/          # Datos reales del Sistema 1
│   ├── raw/soccermon/           # Experimento adicional
│   ├── synthetic/               # dataset_talento.csv (500 registros) + estadísticas
│   └── processed/
├── src/
│   ├── features_lesion.py       # Variables del Sistema 1 (compartidas con Flask)
│   ├── features_talento.py      # Variables del Sistema 2 (compartidas con Flask)
│   ├── generar_dataset_talento.py
│   ├── entrenar_lesion.py
│   ├── entrenar_talento.py
│   └── real_01_… / real_02_…    # Experimento SoccerMon
├── models/                      # *_modelo, *_scaler, *_encoder, *_meta (.joblib)
├── reports/                     # Gráficos, tablas y métricas
├── templates/                   # HTML (Jinja2)
├── static/css/style.css
└── docs/
    ├── Informe_tecnico.docx     # Informe de 30 páginas
    ├── Presentacion.pptx        # 14 diapositivas con notas del orador
    └── ETICA.md
```

## Rutas de la web
`/` inicio · `/lesion` formulario · `POST /predecir_lesion` · `/talento` formulario · `POST /predecir_talento` · `/ranking` · `/etica`.
Los dos `POST` también aceptan JSON (`Content-Type: application/json`) y devuelven JSON.

## Problemas frecuentes
- **«Falta un modelo»**: ejecuta `python src/entrenar_lesion.py` y `python src/entrenar_talento.py`.
- **Versión de scikit-learn distinta**: los `.joblib` se guardaron con scikit-learn 1.x; si da error al cargar, reentrena los modelos con los comandos de arriba.
- **Visual Studio (no Code)**: abre la carpeta como «Python application», elige el intérprete de `.venv` y usa `app.py` como archivo de inicio.
