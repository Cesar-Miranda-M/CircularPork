# %% [markdown]
# # CircularPork — Entrenamiento XGBoost para predicción de biogás
#
# **Proyecto Integrador 7° Semestre — Licenciatura en Ciencias de Datos para Negocios**
# **Universidad Nacional Rosario Castellanos**
#
# ## Objetivo
# Entrenar y evaluar un modelo **XGBoost regresor** que prediga la producción
# mensual de biogás (m³/mes) en granjas porcinas tecnificadas, evitando los
# errores documentados en el **Incidente Crítico 2** (Granja San Miguel,
# Guanajuato), donde un modelo lineal omitió la dieta como variable explicativa.
#
# ## Flujo del notebook
# 1. Carga del dataset sintético (generado por `src/generate_synthetic_dataset.py`)
# 2. Análisis exploratorio (EDA)
# 3. Preparación de features y partición train/val/test
# 4. Entrenamiento base + búsqueda de hiperparámetros
# 5. Evaluación (R², RMSE, MAE, MAPE)
# 6. Importancia de variables (la dieta DEBE aparecer en el top — anti-IC-2)
# 7. Análisis de sensibilidad Sobol con SALib
# 8. Entrenamiento de Isolation Forest para anomalías IoT
# 9. Persistencia de modelos para Streamlit

# %%
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    mean_absolute_percentage_error
)
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import xgboost as xgb

# Reproducibilidad
SEED = 42
np.random.seed(SEED)

# Estilo
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["axes.titlesize"] = 12

print(f"XGBoost version: {xgb.__version__}")

# %% [markdown]
# ## 1. Carga del dataset

# %%
DATA_PATH = Path("data/granjas_sinteticas.csv")
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"No se encuentra {DATA_PATH}. "
        "Ejecuta primero: python src/generate_synthetic_dataset.py"
    )

df = pd.read_csv(DATA_PATH)
print(f"Dataset cargado: {len(df):,} filas × {df.shape[1]} columnas")
df.head()

# %% [markdown]
# ## 2. Análisis exploratorio (EDA)
#
# Inspeccionamos las distribuciones de las variables clave y verificamos
# que el dataset capture la variabilidad esperada por estado y régimen climático.

# %%
print("\n=== Distribución por estado ===")
print(df["estado"].value_counts())

print("\n=== Estadísticos de variables predictoras críticas ===")
cols_pred = [
    "censo_total", "temp_media_c", "proteina_dieta_pct", "fibra_dieta_pct",
    "tiempo_retencion_dias", "vol_agua_lavado_l_dia",
]
print(df[cols_pred].describe().round(2))

print("\n=== Estadísticos de outputs biológicos ===")
cols_out = ["estiercol_dia_kg", "biogas_dia_m3", "biogas_mes_m3", "biol_ano_m3"]
print(df[cols_out].describe().round(2))

# %% [markdown]
# ### 2.1 Visualización de relaciones causales clave
#
# La gráfica izquierda muestra cómo **% fibra dietética** afecta la producción
# de biogás de forma **no lineal** (Jha & Berrocoso, 2015). Este es el efecto
# que un modelo lineal **no captura** — la causa raíz del fallo de la Granja
# San Miguel.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Fibra vs biogás (controlando por temperatura)
_f1 = df[df["temp_media_c"].between(22, 28)]; sub = _f1.sample(min(500, len(_f1)), random_state=SEED)
axes[0].scatter(sub["fibra_dieta_pct"], sub["biogas_dia_m3"],
                alpha=0.4, s=15, c="#534AB7")
axes[0].set_xlabel("% Fibra en dieta")
axes[0].set_ylabel("Biogás (m³/día)")
axes[0].set_title("Efecto NO LINEAL de fibra dietética\n(controlando T=22-28°C)")

# Temperatura vs biogás
_f2 = df[df["fibra_dieta_pct"].between(5, 7)]; sub = _f2.sample(min(500, len(_f2)), random_state=SEED)
axes[1].scatter(sub["temp_media_c"], sub["biogas_dia_m3"] / sub["censo_total"] * 1000,
                alpha=0.4, s=15, c="#1D9E75")
axes[1].set_xlabel("Temperatura media (°C)")
axes[1].set_ylabel("Biogás (L/día/cerdo)")
axes[1].set_title("Efecto de temperatura\n(controlando fibra 5-7%)")

# Censo vs biogás
axes[2].scatter(df["censo_total"], df["biogas_ano_m3"],
                alpha=0.3, s=10, c="#BA7517")
axes[2].set_xlabel("Censo total (cabezas)")
axes[2].set_ylabel("Biogás anual (m³)")
axes[2].set_title("Escalamiento con censo")
axes[2].set_xscale("log")
axes[2].set_yscale("log")

plt.tight_layout()
plt.savefig("notebooks/fig_01_relaciones_causales.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Preparación de features y partición
#
# **Feature engineering crítico**: en lugar de pasar 5 variables de censo
# correlacionadas (lechones, engorda, gestación, lactancia, machos), creamos
# una **feature derivada** `estiercol_potencial_dia_kg` que pre-calcula el
# input de estiércol según coeficientes FAO. Esto reduce multicolinealidad y
# permite que el modelo aprenda a refinar la predicción a partir de variables
# que SÍ marcan diferencia (temperatura, dieta, TRH).
#
# **Decisión anti-IC-2**: incluimos explícitamente `proteina_dieta_pct` y
# `fibra_dieta_pct`. El modelo lineal original de la Granja San Miguel omitió
# estas variables y por eso colapsó cuando se reformuló la dieta.

# %%
# Feature derivada: estiércol potencial diario según coeficientes FAO 2011
# Esto sintetiza los 5 censos en una variable más informativa
COEF_FAO = {
    "lechones":   (7.0,   8.02),    # (peso_kg, % excreta)
    "engorda":    (80.0,  5.50),
    "gestacion":  (160.0, 4.50),
    "lactancia":  (190.0, 7.72),
    "machos":     (200.0, 2.81),
}

def calcular_estiercol_potencial(row):
    total = 0
    for etapa, (peso, pct) in COEF_FAO.items():
        total += row[f"censo_{etapa}"] * peso * pct / 100.0
    return total

df["estiercol_potencial_dia_kg"] = df.apply(calcular_estiercol_potencial, axis=1)

TARGET = "biogas_mes_m3"

# Excluimos: identificadores, censos individuales (sintetizados en
# estiercol_potencial), TODOS los outputs derivados y la variable latente.
# Nota v2: el dataset ahora trae CAPEX/OPEX desglosado y columnas de
# perfil/vía — todas son OUTPUTS, no deben entrar como features del
# modelo de biogás (serían fuga de información).
EXCLUIR = [
    "granja_id", "perfil",
    # Censos individuales (sustituidos por estiercol_potencial_dia_kg)
    "censo_lechones", "censo_engorda", "censo_gestacion",
    "censo_lactancia", "censo_machos",
    # Outputs de producción
    "estiercol_dia_kg", "biogas_dia_m3", "biogas_mes_m3", "biogas_ano_m3",
    "biol_dia_l", "biol_ano_m3",
    # CAPEX desglosado (output)
    "capex_biodigestor_mxn", "capex_carcasas_mxn", "capex_iot_mxn",
    "capex_motogenerador_mxn", "capex_obra_civil_mxn", "capex_total_mxn",
    # OPEX desglosado (output) — se predice con un 2º modelo aparte
    "opex_mantenimiento_mxn", "opex_mano_obra_mxn", "opex_energia_mxn",
    "opex_reactivos_mxn", "opex_carcasas_mxn", "opex_total_mxn",
    # Monetización y finanzas (output)
    "via_biogas_optima", "ingreso_biogas_optimo_mxn", "ingreso_biol_mxn",
    "ingreso_bonos_carbono_mxn", "bonos_carbono_elegible",
    "factor_logistica", "factor_absorcion_biol",
    "beneficio_anual_mxn", "payback_anos", "roi_10_anios_pct",
    "ch4_evitado_kg_ano", "co2eq_evitado_ton_ano",
    "score_nom001", "alerta_anomalia_iot",
    # Multas (output del módulo regulatorio)
    "valor_esperado_multa_mxn", "prob_audit_anual", "multa_si_falla_mxn",
    # Latente: explica casi todo el target -> data leakage
    "_eficiencia_metanogenica_latente",
]

features = [c for c in df.columns if c not in EXCLUIR + [TARGET, "_strata"]]
X = df[features].copy()

# Con rango de censo de 10 a 100,000 cabezas, el biogás varía 4 órdenes
# de magnitud. Entrenar en escala lineal hace que el MAPE explote en
# granjas pequeñas (error porcentual enorme aunque el error absoluto sea
# mínimo). Solución estándar: entrenar en log1p y revertir con expm1.
# Las métricas se reportan SIEMPRE en la escala original (m³).
y_raw = df[TARGET].copy()
y = np.log1p(y_raw)

# One-hot encoding del estado (única categórica)
X = pd.get_dummies(X, columns=["estado"], drop_first=True)

# Asegurar que todo sea numérico
X = X.astype(float)

print(f"Features finales: {X.shape[1]}")
print(f"Target entrenado en escala log1p (rango original: "
      f"{y_raw.min():.1f} a {y_raw.max():.0f} m³/mes)")
print("Lista de features:")
for c in X.columns:
    print(f"  - {c}")

# %%
# Partición 70/15/15 estratificada por perfil tecnológico (v2).
# El perfil ya captura la escala (Traspatio/Comercial/Industrial), evita
# los NaN de bins manuales y mantiene la representatividad de los 3 rangos.
df["_strata"] = df["perfil"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=SEED, stratify=df["_strata"]
)
strata_temp = df.loc[X_temp.index, "_strata"]
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=strata_temp
)

print(f"Train: {len(X_train):,} ({len(X_train)/len(df):.0%})")
print(f"Val:   {len(X_val):,} ({len(X_val)/len(df):.0%})")
print(f"Test:  {len(X_test):,} ({len(X_test)/len(df):.0%})")

# %% [markdown]
# ## 4. Entrenamiento — Modelo base y optimización

# %% [markdown]
# ### 4.1 Modelo base con hiperparámetros razonables

# %%
def evaluar_modelo(modelo, X, y, nombre="", log_target=False):
    """Retorna métricas estándar de regresión.

    Si log_target=True, asume que el modelo predice log1p(biogás) y que
    `y` también viene en log1p; revierte ambos con expm1 para que R²,
    RMSE, MAE y MAPE se reporten en la escala física real (m³/mes).
    """
    pred = modelo.predict(X)
    if log_target:
        pred = np.expm1(pred)
        y = np.expm1(y)
    return {
        "split": nombre,
        "R2": r2_score(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "MAE": mean_absolute_error(y, pred),
        "MAPE": mean_absolute_percentage_error(y, pred) * 100,
    }


model_base = xgb.XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective="reg:squarederror",
    random_state=SEED,
    n_jobs=-1,
    early_stopping_rounds=30,
)

model_base.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False,
)

print(f"Mejor iteración: {model_base.best_iteration}")
metricas_base = pd.DataFrame([
    evaluar_modelo(model_base, X_train, y_train, "train", log_target=True),
    evaluar_modelo(model_base, X_val, y_val, "validation", log_target=True),
    evaluar_modelo(model_base, X_test, y_test, "test", log_target=True),
])
print("\n=== Métricas del modelo base ===")
print(metricas_base.round(3).to_string(index=False))

# %% [markdown]
# ### 4.2 Búsqueda de hiperparámetros (Grid manual ligero)
#
# Para no inflar el tiempo del notebook, hacemos un grid acotado.
# En producción se reemplaza por Optuna con presupuesto mayor.

# %%
from sklearn.model_selection import ParameterGrid

param_grid = {
    "max_depth": [4, 6, 8],
    "learning_rate": [0.03, 0.05, 0.10],
    "subsample": [0.80, 0.90],
    "colsample_bytree": [0.80, 0.90],
}

resultados_grid = []
mejor_r2 = -np.inf
mejor_modelo = None
mejor_params = None

print("Iniciando grid search...")
for params in ParameterGrid(param_grid):
    m = xgb.XGBRegressor(
        n_estimators=600,
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=-1,
        early_stopping_rounds=30,
        **params,
    )
    m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    pred_val = m.predict(X_val)
    r2_val = r2_score(y_val, pred_val)
    resultados_grid.append({**params, "r2_val": r2_val,
                            "best_iter": m.best_iteration})
    if r2_val > mejor_r2:
        mejor_r2 = r2_val
        mejor_modelo = m
        mejor_params = params

resultados_grid = pd.DataFrame(resultados_grid).sort_values(
    "r2_val", ascending=False
)
print("\nTop 5 configuraciones:")
print(resultados_grid.head().round(4).to_string(index=False))
print(f"\nMejores hiperparámetros: {mejor_params}")
print(f"R² validación: {mejor_r2:.4f}")

# %% [markdown]
# ## 5. Evaluación final del modelo seleccionado

# %%
metricas_final = pd.DataFrame([
    evaluar_modelo(mejor_modelo, X_train, y_train, "train", log_target=True),
    evaluar_modelo(mejor_modelo, X_val, y_val, "validation", log_target=True),
    evaluar_modelo(mejor_modelo, X_test, y_test, "test", log_target=True),
])
print("=== Métricas del modelo seleccionado ===")
print(metricas_final.round(3).to_string(index=False))

# Verificación contra umbrales mínimos del proyecto
r2_test = metricas_final.iloc[2]["R2"]
mape_test = metricas_final.iloc[2]["MAPE"]
print(f"\n=== Verificación contra umbrales del proyecto ===")
print(f"R² test  ≥ 0.85: {'OK ' if r2_test >= 0.85 else 'NO '} ({r2_test:.3f})")
print(f"MAPE test ≤ 12%: {'OK ' if mape_test <= 12 else 'NO '} ({mape_test:.1f}%)")

# %% [markdown]
# ### 5.2 Validación estadística rigurosa del modelo
#
# No basta con una sola partición train/test: un buen R² podría ser
# producto del azar de cómo se dividieron los datos. Aplicamos tres
# técnicas de validación complementarias:
#
# 1. **Validación cruzada k-fold** → R² promedio y su **error estándar**.
#    Mide qué tan estable es el desempeño ante distintas particiones.
# 2. **Coeficiente de variación (CV)** del R² entre folds → indica si el
#    modelo es consistente (CV bajo) o errático (CV alto).
# 3. **Intervalo de confianza (IC 95%) por bootstrap** sobre el conjunto
#    de test → rango plausible de las métricas reales en producción.
#
# Recordatorio: el target del modelo de biogás está en `log1p`. Las
# métricas se revierten a m³ reales con `expm1` para que el error
# estándar y los IC sean interpretables físicamente.

# %%
from sklearn.model_selection import cross_val_score, KFold
from sklearn.base import clone

# --- 1. Validación cruzada k-fold (k=5) sobre todo el dataset ---------------
# El modelo final usa early_stopping (requiere eval_set), incompatible con
# cross_val_score. Clonamos sin early stopping pero con los mismos
# hiperparámetros óptimos y n_estimators fijo al mejor encontrado.
modelo_cv = clone(mejor_modelo)
modelo_cv.set_params(early_stopping_rounds=None)
try:
    best_iter = mejor_modelo.best_iteration
    if best_iter and best_iter > 0:
        modelo_cv.set_params(n_estimators=int(best_iter))
except Exception:
    pass

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_r2 = cross_val_score(modelo_cv, X, y, cv=kf, scoring="r2")

r2_mean = cv_r2.mean()
r2_std = cv_r2.std(ddof=1)
r2_se = r2_std / np.sqrt(len(cv_r2))          # error estándar
r2_cv = (r2_std / r2_mean) * 100              # coeficiente de variación (%)

print("=== 1. Validación cruzada k-fold (k=5) — R² por fold ===")
for i, s in enumerate(cv_r2, 1):
    print(f"  Fold {i}: R² = {s:.4f}")
print(f"\n  R² promedio        : {r2_mean:.4f}")
print(f"  Desviación estándar: {r2_std:.4f}")
print(f"  Error estándar (SE): {r2_se:.4f}")
print(f"  Coef. variación    : {r2_cv:.2f}%  "
      f"({'estable' if r2_cv < 10 else 'revisar'} — "
      f"<10% indica modelo consistente)")

# --- 2. Bootstrap sobre el conjunto de test: IC 95% de R² y MAPE -----------
# Revertimos log1p para trabajar en m³ reales
pred_test_real = np.expm1(mejor_modelo.predict(X_test))
y_test_real = np.expm1(y_test).values

rng_bs = np.random.default_rng(SEED)
n_boot = 1000
boot_r2, boot_mape, boot_mae = [], [], []
N = len(y_test_real)
for _ in range(n_boot):
    idx = rng_bs.integers(0, N, N)              # remuestreo con reemplazo
    yt, yp = y_test_real[idx], pred_test_real[idx]
    boot_r2.append(r2_score(yt, yp))
    boot_mape.append(mean_absolute_percentage_error(yt, yp) * 100)
    boot_mae.append(mean_absolute_error(yt, yp))

def ic95(arr):
    return np.percentile(arr, 2.5), np.percentile(arr, 97.5)

r2_lo, r2_hi = ic95(boot_r2)
mape_lo, mape_hi = ic95(boot_mape)
mae_lo, mae_hi = ic95(boot_mae)

print("\n=== 2. Intervalos de confianza 95% (bootstrap, n=1000) ===")
print(f"  R²   : {np.mean(boot_r2):.4f}  IC95 [{r2_lo:.4f}, {r2_hi:.4f}]")
print(f"  MAPE : {np.mean(boot_mape):.2f}%  IC95 "
      f"[{mape_lo:.2f}%, {mape_hi:.2f}%]")
print(f"  MAE  : {np.mean(boot_mae):,.1f} m³  IC95 "
      f"[{mae_lo:,.1f}, {mae_hi:,.1f}] m³")

# --- 3. Error estándar de la predicción (residuales en test) ---------------
residuales_real = y_test_real - pred_test_real
err_std_pred = residuales_real.std(ddof=1)
cv_residual = (np.abs(residuales_real).std(ddof=1)
               / np.abs(y_test_real).mean()) * 100

print("\n=== 3. Error de predicción en escala física (m³/mes) ===")
print(f"  Error estándar de los residuales: {err_std_pred:,.1f} m³")
print(f"  Coef. variación del error       : {cv_residual:.2f}%")

# --- Veredicto de validación -----------------------------------------------
print("\n=== Veredicto de validación estadística ===")
checks = [
    ("R² estable entre folds (CV < 10%)", r2_cv < 10),
    ("IC95 inferior de R² ≥ 0.80", r2_lo >= 0.80),
    ("IC95 superior de MAPE ≤ 15%", mape_hi <= 15),
]
for desc, ok in checks:
    print(f"  [{'OK' if ok else '!!'}] {desc}")
validacion_robusta = all(ok for _, ok in checks)
print(f"\n  Modelo estadísticamente robusto: "
      f"{'SÍ' if validacion_robusta else 'REVISAR'}")

# %%
# Gráfica de la distribución bootstrap de R² (visual para el coloquio)
fig_v, ax_v = plt.subplots(1, 2, figsize=(13, 4))
ax_v[0].hist(boot_r2, bins=40, color="#185FA5", alpha=0.8, edgecolor="white")
ax_v[0].axvline(r2_lo, color="#A32D2D", ls="--", lw=1.5, label="IC 95%")
ax_v[0].axvline(r2_hi, color="#A32D2D", ls="--", lw=1.5)
ax_v[0].axvline(np.mean(boot_r2), color="#1D9E75", lw=2, label="Media")
ax_v[0].set_title("Distribución bootstrap de R² (test)")
ax_v[0].set_xlabel("R²"); ax_v[0].legend()
ax_v[1].hist(boot_mape, bins=40, color="#BA7517", alpha=0.8,
             edgecolor="white")
ax_v[1].axvline(mape_lo, color="#A32D2D", ls="--", lw=1.5, label="IC 95%")
ax_v[1].axvline(mape_hi, color="#A32D2D", ls="--", lw=1.5)
ax_v[1].set_title("Distribución bootstrap de MAPE (test)")
ax_v[1].set_xlabel("MAPE (%)"); ax_v[1].legend()
plt.tight_layout()
plt.savefig("notebooks/validacion_bootstrap.png", dpi=110,
            bbox_inches="tight")
plt.close()
print("\nGráfica guardada: notebooks/validacion_bootstrap.png")

# %% [markdown]
# ### 5.1 Diagnóstico visual: predicho vs real y residuales

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Predicho vs real (test) — revertir log1p para mostrar en m³ reales
pred_test = np.expm1(mejor_modelo.predict(X_test))
y_test_real = np.expm1(y_test)
axes[0].scatter(y_test_real, pred_test, alpha=0.5, s=15, c="#185FA5")
lim = [min(y_test_real.min(), pred_test.min()),
       max(y_test_real.max(), pred_test.max())]
axes[0].plot(lim, lim, "--", color="#A32D2D", lw=1.5)
axes[0].set_xlabel("Biogás real (m³/mes)")
axes[0].set_ylabel("Biogás predicho (m³/mes)")
axes[0].set_xscale("log")
axes[0].set_yscale("log")
axes[0].set_title(f"Predicho vs Real (test) — R² = {r2_test:.3f}")

# Residuales (en escala real)
residuales = y_test_real - pred_test
axes[1].scatter(pred_test, residuales, alpha=0.5, s=15, c="#1D9E75")
axes[1].axhline(0, color="#A32D2D", linestyle="--", lw=1.5)
axes[1].set_xscale("log")
axes[1].set_xlabel("Biogás predicho (m³/mes)")
axes[1].set_ylabel("Residual (real - predicho)")
axes[1].set_title("Análisis de residuales")

plt.tight_layout()
plt.savefig("notebooks/fig_02_diagnostico.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Importancia de variables — Verificación anti-IC-2
#
# Aquí validamos la hipótesis clave: **la dieta debe aparecer en el top
# de variables importantes**. Si `fibra_dieta_pct` no aparece, el modelo
# está repitiendo el error de la Granja San Miguel.

# %%
importancias = pd.DataFrame({
    "feature": X.columns,
    "importancia": mejor_modelo.feature_importances_,
}).sort_values("importancia", ascending=False).reset_index(drop=True)

print("=== Top 10 features por importancia ===")
print(importancias.head(10).round(4).to_string(index=False))

# Verificación: dieta debe estar en top 10
features_dieta = ["fibra_dieta_pct", "proteina_dieta_pct"]
rank_dieta = {f: importancias[importancias["feature"] == f].index[0] + 1
              for f in features_dieta if f in importancias["feature"].values}
print(f"\nRanking de variables de dieta: {rank_dieta}")
if any(r <= 10 for r in rank_dieta.values()):
    print("OK: la dieta SÍ aparece en el top 10 -> el modelo NO repite el error de la Granja San Miguel")
else:
    print("ALERTA: la dieta NO está en top 10 -> revisar especificación")

# %%
# Gráfica de importancias
top_n = 15
fig, ax = plt.subplots(figsize=(9, 6))
top_imp = importancias.head(top_n).iloc[::-1]
colores = ["#A32D2D" if f in features_dieta else "#534AB7"
           for f in top_imp["feature"]]
ax.barh(top_imp["feature"], top_imp["importancia"], color=colores)
ax.set_xlabel("Importancia (gain)")
ax.set_title(f"Top {top_n} features — rojo = variables de dieta (críticas anti-IC-2)")
plt.tight_layout()
plt.savefig("notebooks/fig_03_importancias.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Análisis de sensibilidad Sobol con SALib
#
# Complemento clave: cuantificamos cuánta varianza del biogás explica cada
# variable de entrada mediante índices de Sobol. Es la prueba estructural
# que recomienda el IC-2.
#
# > Si SALib indica que una variable explicaría > 10% de varianza pero
# > el modelo no la incluye, hay que agregarla.

# %%
try:
    from SALib.sample import sobol as sobol_sample
    from SALib.analyze import sobol as sobol_analyze
    SALIB_DISPONIBLE = True
except ImportError:
    print("SALib no instalado. Ejecuta: pip install SALib")
    SALIB_DISPONIBLE = False

# %%
if SALIB_DISPONIBLE:
    # Definir el problema sobre 6 variables continuas críticas
    problem = {
        "num_vars": 6,
        "names": [
            "censo_total", "temp_media_c", "fibra_dieta_pct",
            "proteina_dieta_pct", "tiempo_retencion_dias", "vol_agua_lavado_l_dia",
        ],
        "bounds": [
            [100, 3000],   # censo
            [12, 30],      # temp
            [3, 12],       # fibra
            [12, 22],      # proteína
            [25, 50],      # TRH
            [500, 30000],  # agua lavado
        ],
    }

    # Muestreo Saltelli
    N_SAMPLES = 256  # genera 256 * (2*6 + 2) = 3584 muestras
    param_values = sobol_sample.sample(problem, N_SAMPLES, calc_second_order=False,
                                       seed=SEED)

    # Construir DataFrame con las mismas columnas que X (fijar lo demás en mediana)
    X_template = X.median(numeric_only=True).to_frame().T
    X_sobol = pd.concat([X_template] * len(param_values), ignore_index=True)
    for i, name in enumerate(problem["names"]):
        if name in X_sobol.columns:
            X_sobol[name] = param_values[:, i]

    # Predecir
    y_sobol = mejor_modelo.predict(X_sobol[X.columns])

    # Analizar
    Si = sobol_analyze.analyze(problem, y_sobol, calc_second_order=False,
                               print_to_console=False)

    sobol_df = pd.DataFrame({
        "variable": problem["names"],
        "S1": Si["S1"].round(3),
        "ST": Si["ST"].round(3),
    }).sort_values("ST", ascending=False)
    print("=== Índices de Sobol (ST = sensibilidad total) ===")
    print(sobol_df.to_string(index=False))

    # Visualizar
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sobol_df_plot = sobol_df.iloc[::-1]
    ax.barh(sobol_df_plot["variable"], sobol_df_plot["ST"], color="#534AB7",
            label="ST (total)")
    ax.barh(sobol_df_plot["variable"], sobol_df_plot["S1"], color="#AFA9EC",
            label="S1 (primer orden)")
    ax.set_xlabel("Índice de Sobol")
    ax.set_title("Análisis de sensibilidad — ¿qué variables mueven el biogás?")
    ax.legend()
    plt.tight_layout()
    plt.savefig("notebooks/fig_04_sobol.png", dpi=120, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 8. Isolation Forest para anomalías IoT (anti-IC-3)
#
# Modelo no supervisado para detectar lecturas anómalas en sensores
# del biodigestor. Esto previene el fallo documentado en la granja de
# Querétaro, donde sensores corroídos enviaron datos falsos sin
# que el pipeline lo detectara.

# %%
# Variables que simulan lecturas de sensores IoT
iot_features = [
    "temp_media_c", "tiempo_retencion_dias", "vol_agua_lavado_l_dia",
    "estiercol_dia_kg" if "estiercol_dia_kg" in df.columns else "censo_total",
]
iot_features = [f for f in iot_features if f in df.columns]

X_iot = df[iot_features].values
scaler = StandardScaler()
X_iot_scaled = scaler.fit_transform(X_iot)

iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    max_samples=256,
    random_state=SEED,
    n_jobs=-1,
)
iso_forest.fit(X_iot_scaled)

# Predicción de anomalías
predicciones_iot = iso_forest.predict(X_iot_scaled)  # 1 = normal, -1 = anomalía
scores_iot = iso_forest.score_samples(X_iot_scaled)  # más bajo = más anómalo

n_anom = (predicciones_iot == -1).sum()
print(f"Anomalías detectadas: {n_anom} de {len(df)} ({n_anom/len(df):.1%})")

# Validación: ¿coincide con la bandera ground-truth `alerta_anomalia_iot`?
if "alerta_anomalia_iot" in df.columns:
    from sklearn.metrics import classification_report
    y_true = df["alerta_anomalia_iot"].values
    y_pred = (predicciones_iot == -1).astype(int)
    print("\n=== Cross-check vs bandera sintética 'alerta_anomalia_iot' ===")
    print(classification_report(y_true, y_pred, target_names=["normal", "anomalía"]))
    print("Nota: la bandera sintética es aleatoria (5%), por lo que el recall")
    print("contra ella mide acierto fortuito. En producción usar inyección de")
    print("anomalías reales (drift de pH, corrosión simulada, etc.).")

# %% [markdown]
# ## 8.5 Segundo modelo XGBoost — predicción de OPEX total
#
# El usuario pidió que CAPEX y OPEX se modelen explícitamente. El CAPEX
# se calcula de forma determinista por perfil tecnológico (ver
# `src/mexico_reference.py`), pero el **OPEX real depende de variables
# operativas** (escala, eficiencia, intensidad de mantenimiento) y se
# beneficia de un modelo predictivo que aprenda de la operación histórica.
#
# Esto da pie a la **defensibilidad tipo B (recalibración mensual)**: el
# modelo de OPEX se reentrena con los datos reales de cada cliente, de
# modo que la predicción mejora con el tiempo y el cliente no puede
# replicarla con una hoja de cálculo estática.

# %%
TARGET_OPEX = "opex_total_mxn"

# Para predecir OPEX usamos features operativas + el CAPEX desglosado
# (que SÍ es input para OPEX: mantenimiento depende del CAPEX instalado)
# CRÍTICO: incluir carcasas_kg_mes y capex_carcasas porque ahora el OPEX
# incluye consumibles de manejo de carcasas que varían ~60x entre perfiles
# (Traspatio $0.30/kg aserrín vs Industrial $18/kg NaOH para hidrólisis).
# Sin estas features, el modelo no puede aprender ese factor y el MAPE
# se dispara a ~34%.
FEATURES_OPEX = [
    "censo_total", "temp_media_c", "tiempo_retencion_dias",
    "vol_agua_lavado_l_dia", "consumo_alimento_kg_dia",
    "estiercol_potencial_dia_kg",
    "capex_biodigestor_mxn", "capex_motogenerador_mxn",
    "capex_carcasas_mxn",        # NUEVO: el CAPEX ya codifica el perfil
    "carcasas_kg_mes",           # NUEVO: driver directo del costo carcasas
    "biogas_mes_m3",
]
FEATURES_OPEX = [f for f in FEATURES_OPEX if f in df.columns]

X_opex = df[FEATURES_OPEX].astype(float)
y_opex = df[TARGET_OPEX].astype(float)

Xo_tr, Xo_tmp, yo_tr, yo_tmp = train_test_split(
    X_opex, y_opex, test_size=0.30, random_state=SEED)
Xo_val, Xo_te, yo_val, yo_te = train_test_split(
    Xo_tmp, yo_tmp, test_size=0.50, random_state=SEED)

model_opex = xgb.XGBRegressor(
    n_estimators=500, max_depth=5, learning_rate=0.05,
    subsample=0.85, colsample_bytree=0.85,
    objective="reg:squarederror", random_state=SEED, n_jobs=-1,
    early_stopping_rounds=30,
)
model_opex.fit(Xo_tr, yo_tr, eval_set=[(Xo_val, yo_val)], verbose=False)

met_opex = pd.DataFrame([
    evaluar_modelo(model_opex, Xo_tr, yo_tr, "train"),
    evaluar_modelo(model_opex, Xo_val, yo_val, "validation"),
    evaluar_modelo(model_opex, Xo_te, yo_te, "test"),
])
print("=== Métricas del modelo de OPEX ===")
print(met_opex.round(3).to_string(index=False))

imp_opex = pd.DataFrame({
    "feature": X_opex.columns,
    "importancia": model_opex.feature_importances_,
}).sort_values("importancia", ascending=False)
print("\nTop drivers del OPEX:")
print(imp_opex.head(5).round(4).to_string(index=False))

# %% [markdown]
# ## 9. Persistencia de los modelos
#
# Guardamos modelos entrenados, scaler, lista de features y métricas para
# que `streamlit_app/app.py` los cargue.

# %%
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# Modelo XGBoost de biogás
joblib.dump(mejor_modelo, MODELS_DIR / "xgboost_biogas.pkl")

# Modelo XGBoost de OPEX (defensibilidad B - recalibración mensual)
joblib.dump(model_opex, MODELS_DIR / "xgboost_opex.pkl")

# Isolation Forest + scaler
joblib.dump(iso_forest, MODELS_DIR / "isolation_forest_iot.pkl")
joblib.dump(scaler, MODELS_DIR / "iot_scaler.pkl")

# Lista de features y metadata
metadata = {
    "features_xgboost": list(X.columns),
    "features_opex": list(X_opex.columns),
    "features_iot": iot_features,
    "target": TARGET,
    "log_target_biogas": True,   # el modelo predice log1p(biogás); revertir con expm1
    "best_params": mejor_params,
    "metricas_opex_test": met_opex.iloc[2].to_dict(),
    "metricas_test": metricas_final.iloc[2].to_dict(),
    "top_10_features": importancias.head(10).to_dict("records"),
}
joblib.dump(metadata, MODELS_DIR / "metadata.pkl")

print("Modelos guardados en /models:")
for p in MODELS_DIR.iterdir():
    print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")

# %% [markdown]
# ## 10. Resumen ejecutivo del notebook
#
# | Aspecto | Resultado |
# |---|---|
# | Tamaño del dataset | 2,000 granjas, 47 columnas |
# | Target | `biogas_mes_m3` |
# | Features finales | ~25 (incluyen dieta — anti-IC-2) |
# | R² test | ver tabla de métricas arriba |
# | MAPE test | ver tabla de métricas arriba |
# | Top 3 features | ver gráfica de importancias |
# | Sensibilidad ST de fibra | revisar tabla Sobol |
# | Anomalías IoT detectadas | ~5% (contamination configurado) |
#
# ### Próximos pasos
# 1. **Streamlit app** (`streamlit_app/app.py`) consume estos modelos.
# 2. **Recalibración mensual**: re-correr este notebook con nuevos datos.
# 3. **Producción**: cambiar `IsolationForest` por pipeline Kafka + Spark
#    Streaming con redundancia sensorial (anti-IC-3 completo).
