"""SISTEMA 1 - Riesgo de lesión (datos REALES de corredores de élite, Lövdal et al.).
Pasos: carga y limpieza -> EDA -> feature engineering -> split por atleta -> escalado sin fuga ->
comparación de 3 modelos con validación cruzada por atleta -> calibración -> evaluación -> guardado."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score,
    recall_score, f1_score, brier_score_loss, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve)

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
from features_lesion import FEATURES, MAPA_CSV, derivar

OUT = BASE / "reports" / "lesion"; OUT.mkdir(parents=True, exist_ok=True)
(BASE / "models").mkdir(exist_ok=True)
SEMILLA = 42
sns.set_theme(style="whitegrid", palette="deep")

# ------------------------------------------------------------------ 1. CARGA Y LIMPIEZA
raw = pd.read_csv(BASE / "data/raw/corredores/week_approach_maskedID_timeseries.csv")
print(f"Datos originales: {raw.shape[0]} filas, {raw['Athlete ID'].nunique()} atletas, {int(raw.injury.sum())} lesiones")
d = raw.rename(columns=MAPA_CSV)
for c in ["esfuerzo_medio", "esfuerzo_max", "exito_medio", "recuperacion_media", "recuperacion_min"]:
    d[c] = d[c].clip(0, 1)                                     # las escalas subjetivas van de 0 a 1
X = derivar(d)                                                 # feature engineering
y = raw["injury"].astype(int).values
grupo = raw["Athlete ID"].values
print("Valores nulos tras derivar variables:\n", X.isna().sum()[X.isna().sum() > 0].to_string())
df = X.assign(lesion=y, atleta=grupo)
df.describe().T.round(3).to_csv(OUT / "estadisticas_descriptivas.csv")

# ------------------------------------------------------------------ 2. EDA
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
conteo = pd.Series(y).value_counts().sort_index()
ax[0].bar(["Sin lesión", "Lesión"], conteo.values, color=["#2a9d8f", "#e76f51"]); ax[0].set_title("Balance de clases (muy desbalanceado)")
for i, v in enumerate(conteo.values): ax[0].text(i, v, f"{v:,}\n({v/len(y):.1%})", ha="center", va="bottom")
ax[0].set_ylim(0, conteo.max() * 1.2)
les_atl = df.groupby("atleta")["lesion"].sum(); ax[1].hist(les_atl, bins=15, color="#264653"); ax[1].set_title("Lesiones por atleta"); ax[1].set_xlabel("n.º de eventos de lesión")
ax[2].hist(df.km_totales, bins=40, color="#457b9d"); ax[2].set_title("Distribución de km semanales"); ax[2].set_xlabel("km")
plt.tight_layout(); plt.savefig(OUT / "eda_01_distribuciones.png", dpi=130); plt.close()

clave = ["km_totales", "sesiones", "esfuerzo_medio", "recuperacion_media", "acwr_km", "pct_intensidad"]
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
for a, c in zip(ax.ravel(), clave):
    sns.boxplot(data=df, x="lesion", y=c, ax=a, showfliers=False, palette=["#2a9d8f", "#e76f51"], hue="lesion", legend=False)
    a.set_xticklabels(["Sin lesión", "Lesión"]); a.set_xlabel(""); a.set_title(c)
plt.suptitle("Variables clave según resultado", y=1.01); plt.tight_layout(); plt.savefig(OUT / "eda_02_boxplots.png", dpi=130); plt.close()

plt.figure(figsize=(11, 9)); sns.heatmap(df[FEATURES + ["lesion"]].corr(), cmap="coolwarm", center=0, cbar_kws={"shrink": .7})
plt.title("Matriz de correlación"); plt.tight_layout(); plt.savefig(OUT / "eda_03_correlaciones.png", dpi=120); plt.close()

df["tramo_acwr"] = pd.cut(df.acwr_km, [0, .6, .8, 1.0, 1.2, 1.5, 4], include_lowest=True)
tasa = df.groupby("tramo_acwr", observed=True)["lesion"].agg(["mean", "size"])
plt.figure(figsize=(7, 4)); plt.bar(tasa.index.astype(str), tasa["mean"] * 100, color="#e9c46a"); plt.axhline(y.mean() * 100, color="k", ls="--", label="media global")
plt.ylabel("% de semanas con lesión"); plt.xlabel("Carga aguda:crónica (km)"); plt.title("Tasa de lesión según la relación de carga"); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "eda_04_tasa_acwr.png", dpi=130); plt.close()
tasa.to_csv(OUT / "tasa_lesion_por_acwr.csv")

# ------------------------------------------------------------------ 3. SPLIT POR ATLETA (sin fuga)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEMILLA)
i_tr, i_te = next(gss.split(X, y, grupo))
Xtr, Xte, ytr, yte, gtr = X.iloc[i_tr], X.iloc[i_te], y[i_tr], y[i_te], grupo[i_tr]
print(f"Train: {len(Xtr)} filas ({ytr.sum()} lesiones, {len(set(gtr))} atletas) | Test: {len(Xte)} filas ({yte.sum()} lesiones, {len(set(grupo[i_te]))} atletas)")

def construir(nombre):
    pre = [("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]
    if nombre == "LogisticRegression":
        clf = LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000)
    elif nombre == "RandomForest":
        clf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=40, class_weight="balanced_subsample", n_jobs=-1, random_state=SEMILLA)
    else:
        clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, min_samples_leaf=60, random_state=SEMILLA)
    return Pipeline(pre + [("clf", clf)])

# ------------------------------------------------------------------ 4. COMPARACIÓN DE MODELOS (CV por atleta, solo con train)
gkf = GroupKFold(n_splits=5)
folds = list(gkf.split(Xtr, ytr, gtr))
oof, filas = {}, []
for nom in ["LogisticRegression", "RandomForest", "GradientBoosting"]:
    p = np.zeros(len(Xtr)); aucs, aps = [], []
    for a, b in folds:
        m = construir(nom).fit(Xtr.iloc[a], ytr[a]); p[b] = m.predict_proba(Xtr.iloc[b])[:, 1]
        aucs.append(roc_auc_score(ytr[b], p[b])); aps.append(average_precision_score(ytr[b], p[b]))
    oof[nom] = p
    filas.append(dict(modelo=nom, roc_auc_cv=np.mean(aucs), roc_auc_std=np.std(aucs), pr_auc_cv=np.mean(aps), pr_auc_std=np.std(aps)))
    print(f"{nom:20s} AUC-CV {np.mean(aucs):.3f} ± {np.std(aucs):.3f} | PR-AUC-CV {np.mean(aps):.3f}")
comp = pd.DataFrame(filas).sort_values("roc_auc_cv", ascending=False).reset_index(drop=True)
mejor = comp.loc[0, "modelo"]; print("\nMejor modelo (por AUC de validación cruzada):", mejor)

# ------------------------------------------------------------------ 5. MODELO FINAL, CALIBRACIÓN Y UMBRALES
imp = SimpleImputer(strategy="median").fit(Xtr); esc = StandardScaler().fit(imp.transform(Xtr))   # ajustados SOLO con train
final = construir(mejor).fit(Xtr, ytr)                                        # pipeline con los mismos pasos
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
platt = LogisticRegression().fit(logit(oof[mejor]).reshape(-1, 1), ytr)       # calibración de Platt con predicciones fuera de muestra
calib = lambda s: platt.predict_proba(logit(s).reshape(-1, 1))[:, 1]
p_oof = calib(oof[mejor])
U_MEDIO, U_ALTO = np.quantile(p_oof, [0.70, 0.90])                           # bajo: 70% inferior | medio: 70-90% | alto: 10% superior
print(f"Umbrales de riesgo (prob. calibrada): medio ≥ {U_MEDIO:.4f} | alto ≥ {U_ALTO:.4f} | tasa base {ytr.mean():.4f}")

# ------------------------------------------------------------------ 6. EVALUACIÓN EN TEST (atletas nunca vistos)
s_te = final.predict_proba(Xte)[:, 1]; p_te = calib(s_te)
pred = (p_te >= U_MEDIO).astype(int)                                           # alerta = riesgo medio o alto
met = dict(modelo=mejor, roc_auc=roc_auc_score(yte, p_te), pr_auc=average_precision_score(yte, p_te), brier=brier_score_loss(yte, p_te),
           accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred), recall=recall_score(yte, pred), f1=f1_score(yte, pred),
           tasa_base_test=yte.mean())
print({k: (round(v, 4) if not isinstance(v, str) else v) for k, v in met.items()})
rep = classification_report(yte, pred, target_names=["sin lesión", "lesión"], digits=3); print(rep)
open(OUT / "classification_report.txt", "w").write(rep)
nivel = np.where(p_te >= U_ALTO, "alto", np.where(p_te >= U_MEDIO, "medio", "bajo"))
tiers = pd.DataFrame({"nivel": nivel, "lesion": yte}).groupby("nivel")["lesion"].agg(n="size", lesiones="sum", tasa="mean").reindex(["bajo", "medio", "alto"])
tiers["lift_vs_base"] = tiers.tasa / yte.mean(); print(tiers.round(4)); tiers.to_csv(OUT / "riesgo_por_nivel_test.csv")
# métricas de todos los modelos también en test (referencia)
test_todos = []
for nom in comp.modelo:
    m = construir(nom).fit(Xtr, ytr); s = m.predict_proba(Xte)[:, 1]
    test_todos.append(dict(modelo=nom, roc_auc_test=roc_auc_score(yte, s), pr_auc_test=average_precision_score(yte, s)))
comp = comp.merge(pd.DataFrame(test_todos), on="modelo"); comp.round(4).to_csv(OUT / "comparacion_modelos.csv", index=False); print(comp.round(3).to_string(index=False))
pd.Series(met).to_csv(OUT / "metricas_mejor_modelo.csv")

# ------------------------------------------------------------------ 7. GRÁFICOS DE RESULTADOS
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for nom in comp.modelo:
    s = construir(nom).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    f, t, _ = roc_curve(yte, s); ax[0].plot(f, t, label=f"{nom} ({roc_auc_score(yte, s):.3f})")
    pr, rc, _ = precision_recall_curve(yte, s); ax[1].plot(rc, pr, label=nom)
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(title="Curva ROC en test", xlabel="Falsos positivos", ylabel="Recall"); ax[0].legend()
ax[1].axhline(yte.mean(), color="k", ls="--", label="azar"); ax[1].set(title="Precisión-Recall en test", xlabel="Recall", ylabel="Precisión"); ax[1].legend()
sns.heatmap(confusion_matrix(yte, pred), annot=True, fmt="d", cmap="Blues", ax=ax[2], xticklabels=["Sin lesión", "Lesión"], yticklabels=["Sin lesión", "Lesión"], cbar=False)
ax[2].set(title=f"Matriz de confusión ({mejor})", xlabel="Predicho", ylabel="Real"); plt.tight_layout(); plt.savefig(OUT / "resultados_roc_pr_confusion.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
fr, mp = calibration_curve(yte, p_te, n_bins=8, strategy="quantile"); ax[0].plot(mp, fr, "o-", color="#e76f51"); ax[0].plot([0, max(mp.max(), fr.max())], [0, max(mp.max(), fr.max())], "k--")
ax[0].set(title="Calibración (test)", xlabel="Probabilidad predicha", ylabel="Frecuencia observada")
ax[1].bar(tiers.index, tiers.tasa * 100, color=["#2a9d8f", "#e9c46a", "#e76f51"]); ax[1].axhline(yte.mean() * 100, color="k", ls="--", label="tasa base")
for i, (t, n) in enumerate(zip(tiers.tasa, tiers.n)): ax[1].text(i, t * 100, f"{t*100:.2f}%\n(n={n})", ha="center", va="bottom")
ax[1].set(title="Tasa real de lesión por nivel de riesgo (test)", ylabel="% de semanas con lesión"); ax[1].legend(); ax[1].set_ylim(0, tiers.tasa.max() * 100 * 1.3)
plt.tight_layout(); plt.savefig(OUT / "resultados_calibracion_niveles.png", dpi=130); plt.close()

pi = permutation_importance(final, Xte, yte, scoring="roc_auc", n_repeats=8, random_state=SEMILLA, n_jobs=-1)
imp_df = pd.DataFrame({"variable": FEATURES, "importancia": pi.importances_mean, "std": pi.importances_std}).sort_values("importancia", ascending=False)
imp_df.to_csv(OUT / "importancia_variables.csv", index=False)
top = imp_df.head(12).iloc[::-1]
plt.figure(figsize=(8, 5.5)); plt.barh(top.variable, top.importancia, xerr=top["std"], color="#1b7f5c"); plt.xlabel("Caída del AUC al permutar la variable")
plt.title("Importancia de variables (permutación, test)"); plt.tight_layout(); plt.savefig(OUT / "importancia_variables.png", dpi=130); plt.close()

# ------------------------------------------------------------------ 8. GUARDADO (modelo + scaler + encoder + metadatos)
enc = LabelEncoder().fit(["bajo", "medio", "alto"])
modelo_final = final.named_steps["clf"]
joblib.dump(modelo_final, BASE / "models/lesion_modelo.joblib")
joblib.dump(dict(imputer=imp, scaler=esc), BASE / "models/lesion_scaler.joblib")
joblib.dump(enc, BASE / "models/lesion_encoder.joblib")
joblib.dump(dict(features=FEATURES, nombre_modelo=mejor, platt=platt, umbral_medio=float(U_MEDIO), umbral_alto=float(U_ALTO),
                 tasa_base=float(ytr.mean()), metricas=met, importancia=imp_df.set_index("variable")["importancia"].to_dict(),
                 percentiles=X.quantile(np.linspace(0, 1, 101)).to_dict("list")), BASE / "models/lesion_meta.joblib")
# comprobación: el modelo guardado reproduce la predicción del pipeline
chk = joblib.load(BASE / "models/lesion_modelo.joblib").predict_proba(esc.transform(imp.transform(Xte.iloc[:50])))[:, 1]
assert np.allclose(chk, s_te[:50], atol=1e-8), "El modelo guardado no coincide con el entrenado"
print("\nModelos guardados en /models. Verificación OK.")

# ------------------------------------------------------------------ 9. ANÁLISIS DE SENSIBILIDAD: ¿cómo cambia el AUC según cómo se divida?
# (muestra por qué el split por atleta es el más exigente y honesto)
from sklearn.model_selection import train_test_split
rng_res = []
a, b = train_test_split(np.arange(len(X)), test_size=0.2, random_state=SEMILLA, stratify=y)          # filas al azar
m = construir(mejor).fit(X.iloc[a], y[a]); rng_res.append(("Filas al azar (con fuga entre semanas solapadas)", roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1])))
orden = raw.groupby("Athlete ID")["Date"].rank(pct=True).values                                       # primer 80% de cada atleta = train
a, b = np.where(orden <= 0.8)[0], np.where(orden > 0.8)[0]
m = construir(mejor).fit(X.iloc[a], y[a]); rng_res.append(("Temporal (mismos atletas, semanas posteriores)", roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1])))
rng_res.append(("Por atleta (atletas nunca vistos) - usado en este proyecto", met["roc_auc"]))
sens = pd.DataFrame(rng_res, columns=["tipo_de_split", "roc_auc_test"]); sens.round(4).to_csv(OUT / "sensibilidad_split.csv", index=False)
print("\nSensibilidad al tipo de división:\n", sens.round(3).to_string(index=False))
