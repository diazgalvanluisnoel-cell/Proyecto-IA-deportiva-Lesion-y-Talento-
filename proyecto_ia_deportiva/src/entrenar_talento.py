"""SISTEMA 2 - Detección de talento (dataset sintético). Clasificador multiclase alto/medio/bajo + ranking."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report)

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
from features_talento import FEATURES, NUMERICAS, CATEGORICAS, derivar

OUT = BASE / "reports" / "talento"; OUT.mkdir(parents=True, exist_ok=True)
SEMILLA = 42; sns.set_theme(style="whitegrid", palette="deep")
ORDEN = ["bajo", "medio", "alto"]

# ---------------- 1. Carga y limpieza
csv = BASE / "data/synthetic/dataset_talento.csv"
if not csv.exists():
    import subprocess; subprocess.run([sys.executable, str(BASE / "src/generar_dataset_talento.py")], check=True)
df = pd.read_csv(csv)
print("Filas:", len(df), "| nulos por columna:", df.isna().sum()[df.isna().sum() > 0].to_dict())
df = df.drop_duplicates("id_nino")                        # sin duplicados; los nulos los imputa el pipeline (mediana, solo con train)
df.describe().T.round(3).to_csv(OUT / "estadisticas_descriptivas.csv")

# ---------------- 2. EDA
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
c = df.nivel_talento.value_counts().reindex(ORDEN); ax[0].bar(c.index, c.values, color=["#e9c46a", "#2a9d8f", "#264653"]); ax[0].set_title("Distribución del nivel de talento")
for i, v in enumerate(c.values): ax[0].text(i, v, str(v), ha="center", va="bottom")
sns.boxplot(data=df, x="nivel_talento", y="velocidad_20m_s", order=ORDEN, ax=ax[1], hue="nivel_talento", legend=False); ax[1].set_title("Velocidad 20 m por nivel")
sns.boxplot(data=df, x="nivel_talento", y="salto_vertical_cm", order=ORDEN, ax=ax[2], hue="nivel_talento", legend=False); ax[2].set_title("Salto vertical por nivel")
plt.tight_layout(); plt.savefig(OUT / "eda_01_distribuciones.png", dpi=130); plt.close()
plt.figure(figsize=(10, 8)); num = df[["edad_cronologica", "edad_biologica", "altura_cm", "peso_kg", "envergadura_cm", "imc", "velocidad_20m_s", "salto_vertical_cm", "agilidad_s", "resistencia_m", "coordinacion", "historial_familiar"]]
sns.heatmap(num.corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}); plt.title("Correlaciones entre variables"); plt.tight_layout(); plt.savefig(OUT / "eda_02_correlaciones.png", dpi=120); plt.close()
plt.figure(figsize=(7, 4.5)); sns.scatterplot(data=df, x="edad_biologica", y="salto_vertical_cm", hue="nivel_talento", hue_order=ORDEN, alpha=.7)
plt.title("Salto vertical según edad biológica y talento"); plt.tight_layout(); plt.savefig(OUT / "eda_03_salto_edad.png", dpi=130); plt.close()

# ---------------- 3. Feature engineering y split estratificado
X = derivar(df); y_txt = df.nivel_talento.values
le = LabelEncoder().fit(ORDEN); y = le.transform(y_txt)                          # bajo=1? -> el encoder ordena alfabéticamente; se guarda tal cual
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMILLA)
print("Train:", len(Xtr), "| Test:", len(Xte), "| clases:", dict(zip(le.classes_, np.bincount(y))))

def preprocesador():
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())])
    return ColumnTransformer([("num", num, NUMERICAS), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS)])

def construir(nombre):
    if nombre == "LogisticRegression": clf = LogisticRegression(C=1.0, max_iter=3000)
    elif nombre == "RandomForest": clf = RandomForestClassifier(300, min_samples_leaf=3, random_state=SEMILLA, n_jobs=-1)
    else: clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=SEMILLA)
    return Pipeline([("pre", preprocesador()), ("clf", clf)])

# ---------------- 4. Comparación con validación cruzada estratificada (escalado dentro de cada fold)
skf = StratifiedKFold(5, shuffle=True, random_state=SEMILLA); filas = []
for nom in ["LogisticRegression", "RandomForest", "GradientBoosting"]:
    r = cross_validate(construir(nom), Xtr, ytr, cv=skf, scoring=["accuracy", "f1_macro", "roc_auc_ovr"])
    filas.append(dict(modelo=nom, accuracy_cv=r["test_accuracy"].mean(), f1_macro_cv=r["test_f1_macro"].mean(),
                      roc_auc_cv=r["test_roc_auc_ovr"].mean(), accuracy_std=r["test_accuracy"].std()))
comp = pd.DataFrame(filas).sort_values("f1_macro_cv", ascending=False).reset_index(drop=True)
mejor = comp.loc[0, "modelo"]; print(comp.round(3).to_string(index=False)); print("Mejor modelo:", mejor)

# ---------------- 5. Evaluación en test
pipe = construir(mejor).fit(Xtr, ytr); pr = pipe.predict(Xte); pp = pipe.predict_proba(Xte)
met = dict(modelo=mejor, accuracy=accuracy_score(yte, pr), precision_macro=precision_score(yte, pr, average="macro"),
           recall_macro=recall_score(yte, pr, average="macro"), f1_macro=f1_score(yte, pr, average="macro"),
           roc_auc_ovr=roc_auc_score(yte, pp, multi_class="ovr"))
print({k: (round(v, 4) if not isinstance(v, str) else v) for k, v in met.items()})
rep = classification_report(yte, pr, target_names=le.classes_, digits=3); print(rep); open(OUT / "classification_report.txt", "w").write(rep)
comp.round(4).to_csv(OUT / "comparacion_modelos.csv", index=False); pd.Series(met).to_csv(OUT / "metricas_mejor_modelo.csv")
cm = confusion_matrix(yte, pr); plt.figure(figsize=(5.2, 4.4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_, cbar=False); plt.xlabel("Predicho"); plt.ylabel("Real")
plt.title(f"Matriz de confusión ({mejor})"); plt.tight_layout(); plt.savefig(OUT / "resultados_confusion.png", dpi=130); plt.close()

# Importancia por permutación
pi = permutation_importance(pipe, Xte, yte, scoring="f1_macro", n_repeats=10, random_state=SEMILLA, n_jobs=-1)
imp = pd.DataFrame({"variable": FEATURES, "importancia": pi.importances_mean, "std": pi.importances_std}).sort_values("importancia", ascending=False)
imp.to_csv(OUT / "importancia_variables.csv", index=False); top = imp.head(12).iloc[::-1]
plt.figure(figsize=(8, 5.5)); plt.barh(top.variable, top.importancia, xerr=top["std"], color="#1b7f5c"); plt.xlabel("Caída del F1 macro al permutar")
plt.title("Importancia de variables (test)"); plt.tight_layout(); plt.savefig(OUT / "importancia_variables.png", dpi=130); plt.close()

# Ranking: puntaje = P(alto) + 0.5·P(medio); se guarda la distribución de referencia para dar percentiles
i_alto, i_medio = list(le.classes_).index("alto"), list(le.classes_).index("medio")
puntaje = lambda p: p[:, i_alto] + 0.5 * p[:, i_medio]
ref = puntaje(pipe.predict_proba(X)); ranking = df[["id_nino", "sexo", "deporte", "edad_cronologica"]].assign(puntaje=ref.round(4)).sort_values("puntaje", ascending=False)
ranking.insert(0, "posicion", range(1, len(ranking) + 1)); ranking.to_csv(OUT / "ranking_dataset.csv", index=False)

# ---------------- 6. Guardado: modelo + preprocesador (scaler/encoder de variables) + encoder de etiquetas
joblib.dump(pipe.named_steps["clf"], BASE / "models/talento_modelo.joblib")
joblib.dump(pipe.named_steps["pre"], BASE / "models/talento_scaler.joblib")      # imputer + StandardScaler + OneHotEncoder
joblib.dump(le, BASE / "models/talento_encoder.joblib")
joblib.dump(dict(features=FEATURES, nombre_modelo=mejor, metricas=met, clases=list(le.classes_), puntaje_ref=np.sort(ref),
                 importancia=imp.set_index("variable")["importancia"].to_dict()), BASE / "models/talento_meta.joblib")
chk = joblib.load(BASE / "models/talento_modelo.joblib").predict_proba(joblib.load(BASE / "models/talento_scaler.joblib").transform(Xte.iloc[:30]))
assert np.allclose(chk, pp[:30]), "El modelo guardado no coincide"
print("Modelos de talento guardados. Verificación OK.")
