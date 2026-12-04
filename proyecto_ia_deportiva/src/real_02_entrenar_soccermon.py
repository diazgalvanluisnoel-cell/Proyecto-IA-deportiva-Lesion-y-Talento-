"""Entrena y compara 3 modelos de riesgo de lesión (próximos 7 días).
Validación por jugadora (GroupKFold): ninguna jugadora aparece a la vez en train y test."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, classification_report, roc_curve, precision_recall_curve)

BASE = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE / "data/processed/lesion_base.csv", parse_dates=["fecha"])

# ---------- Limpieza ----------
df = df[(df.daily_load > 0) | df.fatiga.notna()]          # días con actividad o reporte
df = df[~df.lesion_reciente]                              # excluye lesión en curso
df = df.sort_values(["jugadora", "fecha"]).reset_index(drop=True)

# ---------- Feature engineering (solo con datos pasados o del propio día) ----------
g = df.groupby("jugadora")
for c in ["fatiga", "dolor_muscular", "estres", "sueno_horas", "disposicion"]:
    df[f"{c}_m7"] = g[c].transform(lambda s: s.rolling(7, min_periods=2).mean())
df["fatiga_delta"] = df.fatiga - df.fatiga_m7
df["carga_pico"] = g["daily_load"].transform(lambda s: s.rolling(7, min_periods=1).max())
df["dias_descanso_7d"] = g["daily_load"].transform(lambda s: (s == 0).rolling(7, min_periods=1).sum())
df["mes"] = df.fecha.dt.month

FEATS = ["acwr", "atl", "ctl28", "ctl42", "monotony", "strain", "daily_load", "weekly_load",
         "rpe_medio", "minutos_dia", "fatiga", "animo", "disposicion", "sueno_horas", "sueno_calidad",
         "dolor_muscular", "estres", "fatiga_m7", "dolor_muscular_m7", "estres_m7", "sueno_horas_m7",
         "disposicion_m7", "fatiga_delta", "carga_pico", "dias_descanso_7d", "lesiones_previas"]
X, y, grp = df[FEATS], df.y.values, df.jugadora.values
print(f"Filas: {len(df)} | jugadoras: {df.jugadora.nunique()} | positivos: {y.sum()} ({y.mean():.1%})")
df.describe().T.to_csv(BASE / "reports/real_soccermon/estadisticas_descriptivas.csv")

# ---------- Modelos ----------
def modelo(nombre):
    pre = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    if nombre == "LogisticRegression":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1)
    elif nombre == "RandomForest":
        clf = RandomForestClassifier(300, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    else:
        clf = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=42)
    return Pipeline(pre + [("clf", clf)])

def ajustar(m, Xt, yt):
    if isinstance(m.named_steps["clf"], GradientBoostingClassifier):
        m.fit(Xt, yt, clf__sample_weight=compute_sample_weight("balanced", yt))
    else:
        m.fit(Xt, yt)
    return m

# ---------- Validación cruzada por jugadora ----------
gkf = GroupKFold(n_splits=5)
oof, resumen = {}, []
for nom in ["LogisticRegression", "RandomForest", "GradientBoosting"]:
    p = np.zeros(len(df)); aucs, aps = [], []
    for tr, te in gkf.split(X, y, grp):
        m = ajustar(modelo(nom), X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
        if y[te].sum() > 0:
            aucs.append(roc_auc_score(y[te], p[te])); aps.append(average_precision_score(y[te], p[te]))
    oof[nom] = p
    resumen.append(dict(modelo=nom, auc_cv_media=np.mean(aucs), auc_cv_std=np.std(aucs),
                        auc_global=roc_auc_score(y, p), pr_auc=average_precision_score(y, p)))
res = pd.DataFrame(resumen).sort_values("auc_global", ascending=False)
print("\n", res.round(3).to_string(index=False))
mejor = res.iloc[0].modelo
print("\nMejor modelo:", mejor, "| línea base PR-AUC (azar) =", round(y.mean(), 3))

# ---------- Umbrales de riesgo y métricas del mejor ----------
p = oof[mejor]
pr, rc, th = precision_recall_curve(y, p)
f1s = 2 * pr * rc / (pr + rc + 1e-9); umbral = th[np.argmax(f1s[:-1])]
pred = (p >= umbral).astype(int)
met = dict(modelo=mejor, umbral=float(umbral), accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
           recall=recall_score(y, pred), f1=f1_score(y, pred), roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))
print({k: (round(v, 3) if not isinstance(v, str) else v) for k, v in met.items()}); print(classification_report(y, pred, target_names=["sin lesión", "lesión 7d"]))
q_medio, q_alto = np.quantile(p, [0.70, 0.90])   # bajo <70%, medio 70-90%, alto >90% de la distribución
res.to_csv(BASE / "reports/real_soccermon/comparacion_modelos.csv", index=False)
pd.Series(met).to_csv(BASE / "reports/real_soccermon/metricas_mejor_modelo.csv")

# ---------- Gráficos ----------
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for nom, pp in oof.items():
    f, t, _ = roc_curve(y, pp); ax[0].plot(f, t, label=f"{nom} ({roc_auc_score(y, pp):.2f})")
    a, b, _ = precision_recall_curve(y, pp); ax[1].plot(b, a, label=nom)
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(title="Curva ROC (validación por jugadora)", xlabel="FPR", ylabel="TPR"); ax[0].legend()
ax[1].axhline(y.mean(), color="k", ls="--"); ax[1].set(title="Precisión-Recall", xlabel="Recall", ylabel="Precision"); ax[1].legend()
sns.heatmap(confusion_matrix(y, pred), annot=True, fmt="d", cmap="Blues", ax=ax[2], xticklabels=["Sin lesión", "Lesión"], yticklabels=["Sin lesión", "Lesión"])
ax[2].set(title=f"Matriz de confusión - {mejor}"); plt.tight_layout(); plt.savefig(BASE / "reports/real_soccermon/curvas_y_matriz.png", dpi=130); plt.close()

plt.figure(figsize=(9, 8)); sns.heatmap(df[FEATS + ["y"]].corr(), cmap="coolwarm", center=0, cbar_kws={"shrink": .7})
plt.title("Correlaciones"); plt.tight_layout(); plt.savefig(BASE / "reports/real_soccermon/eda_correlaciones.png", dpi=110); plt.close()

# ---------- Modelo final con todos los datos + importancias ----------
final = ajustar(modelo(mejor), X, y)
clf = final.named_steps["clf"]
imp = pd.Series(np.abs(clf.coef_[0]) if hasattr(clf, "coef_") else clf.feature_importances_, index=FEATS).sort_values()
imp.tail(12).plot.barh(figsize=(7, 5), color="#1b7f5c", title="Variables más importantes"); plt.tight_layout()
plt.savefig(BASE / "reports/real_soccermon/importancia_variables.png", dpi=130); plt.close()
imp.sort_values(ascending=False).to_csv(BASE / "reports/real_soccermon/importancia_variables.csv")

joblib.dump(dict(pipeline=final, features=FEATS, umbral_alerta=float(umbral),
                 umbral_medio=float(q_medio), umbral_alto=float(q_alto), nombre=mejor,
                 medianas=X.median().to_dict()), BASE / "models/real_soccermon_modelo.joblib")
print("\nUmbrales de riesgo -> medio:", round(q_medio, 3), "alto:", round(q_alto, 3))
print("Top variables:", list(imp.sort_values(ascending=False).index[:6]))
