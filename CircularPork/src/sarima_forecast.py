"""
CircularPork — Pronóstico de producción de biogás con SARIMA
=============================================================

Este módulo implementa un modelo SARIMA (Seasonal ARIMA) para pronosticar
la producción mensual de biogás de una granja a partir de su historial.

Por qué SARIMA y no XGBoost aquí
--------------------------------
El XGBoost de biogás predice el NIVEL de producción a partir de variables
estructurales (censo, dieta, temperatura). SARIMA resuelve un problema
distinto y complementario: dado el HISTORIAL temporal de una granja
específica, ¿cómo evolucionará en los próximos meses? Captura:

  - Estacionalidad anual (s=12): el biogás sube en verano (mayor
    temperatura → mejor metanogénesis) y baja en invierno.
  - Tendencia: crecimiento o declive sostenido (p. ej. la granja crece,
    o el biodigestor envejece).
  - Autocorrelación: el mes actual depende de los meses anteriores.

Esto es la base de un servicio de planeación: permite al productor
comprometer volúmenes futuros de biogás/electricidad en contratos, o
anticipar cuándo tendrá excedente para vender. Refuerza la
defensibilidad B (el modelo se nutre del historial continuo del cliente).

Parámetros del modelo
---------------------
Por defecto SARIMA(1,1,1)(1,1,1,12):
  - (p,d,q) = (1,1,1): parte no estacional — un término autorregresivo,
    una diferenciación (para estacionariedad), un término de media móvil.
  - (P,D,Q,s) = (1,1,1,12): parte estacional con periodo anual (12 meses).

Estos valores son un punto de partida robusto y estándar para series
mensuales con estacionalidad anual. Se puede activar un grid search
ligero que prueba variantes y elige la de menor AIC.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

# statsmodels es la dependencia central (SARIMAX). Si no está disponible,
# el módulo expone SARIMA_DISPONIBLE=False y el dashboard hace fallback.
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    SARIMA_DISPONIBLE = True
except Exception:                                    # pragma: no cover
    SARIMA_DISPONIBLE = False


# ---------------------------------------------------------------------------
# 1. GENERACIÓN DE SERIE SINTÉTICA DEMOSTRATIVA
# ---------------------------------------------------------------------------
def generar_serie_sintetica(biogas_mes_base: float,
                            estado_temp_media: float = 20.0,
                            n_meses: int = 36,
                            fecha_inicio: str = "2023-01-01",
                            seed: int = 42) -> pd.Series:
    """Genera un historial mensual sintético realista de biogás.

    Se usa cuando el usuario NO sube su propio historial: permite
    DEMOSTRAR el pronóstico SARIMA con datos plausibles construidos a
    partir del nivel de producción de su granja.

    Componentes del modelo generador (aditivo sobre el nivel base):
      - Estacionalidad anual: +/- 12% modulado por un coseno con pico en
        verano (julio, mes 7) y valle en invierno (enero).
      - Tendencia leve: +0.3% mensual (la granja madura su operación).
      - Ruido gaussiano: 5% de desviación estándar.

    Parámetros
    ----------
    biogas_mes_base : producción mensual promedio (m³), del modelo XGBoost.
    estado_temp_media : temperatura media del estado (afecta amplitud
        estacional: estados fríos tienen oscilación más marcada).
    n_meses : longitud del historial (mínimo recomendado 24-36 para SARIMA).
    fecha_inicio : primera fecha del índice mensual.
    seed : semilla para reproducibilidad.

    Devuelve
    --------
    pd.Series indexada por fecha mensual (freq='MS'), en m³/mes.
    """
    rng = np.random.default_rng(seed)
    fechas = pd.date_range(start=fecha_inicio, periods=n_meses, freq="MS")

    # Amplitud estacional: estados fríos (temp baja) oscilan más porque
    # la metanogénesis es más sensible al frío invernal.
    amplitud = 0.18 if estado_temp_media < 18 else 0.12 if estado_temp_media < 24 else 0.08

    serie = np.empty(n_meses)
    for i, f in enumerate(fechas):
        # Estacionalidad: pico en julio (mes 7), valle en enero.
        mes = f.month
        estacional = amplitud * np.cos(2 * np.pi * (mes - 7) / 12)
        # Tendencia leve creciente.
        tendencia = 0.003 * i
        # Ruido.
        ruido = rng.normal(0, 0.05)
        factor = 1.0 + estacional + tendencia + ruido
        serie[i] = max(0.0, biogas_mes_base * factor)

    return pd.Series(serie, index=fechas, name="biogas_m3_mes")


# ---------------------------------------------------------------------------
# 2. LECTURA DE SERIE DESDE CSV DEL USUARIO
# ---------------------------------------------------------------------------
def leer_serie_usuario(df: pd.DataFrame,
                       col_fecha: str | None = None,
                       col_valor: str | None = None) -> pd.Series | None:
    """Extrae una serie temporal mensual del CSV cargado por el usuario.

    Busca de forma flexible una columna de fecha y una de biogás. Si no
    las encuentra explícitamente, intenta inferirlas. Devuelve None si no
    logra construir una serie temporal válida (el caller hace fallback a
    la serie sintética).

    Formato esperado (flexible):
        fecha,biogas_m3_mes
        2023-01-01,820
        2023-02-01,790
        ...
    """
    if df is None or df.empty:
        return None

    cols_lower = {c.lower().strip(): c for c in df.columns}

    # Detectar columna de fecha
    if col_fecha is None:
        for cand in ["fecha", "date", "mes", "periodo", "month"]:
            if cand in cols_lower:
                col_fecha = cols_lower[cand]
                break
    # Detectar columna de valor
    if col_valor is None:
        for cand in ["biogas_m3_mes", "biogas", "biogas_mes",
                     "biogas_m3", "produccion", "valor", "value", "m3"]:
            if cand in cols_lower:
                col_valor = cols_lower[cand]
                break

    if col_fecha is None or col_valor is None:
        return None

    try:
        s = df[[col_fecha, col_valor]].copy()
        s[col_fecha] = pd.to_datetime(s[col_fecha], errors="coerce")
        s = s.dropna(subset=[col_fecha])
        s[col_valor] = pd.to_numeric(s[col_valor], errors="coerce")
        s = s.dropna(subset=[col_valor])
        if len(s) < 12:                # muy poca historia para SARIMA anual
            return None
        s = s.sort_values(col_fecha).set_index(col_fecha)[col_valor]
        s.index = pd.DatetimeIndex(s.index).to_period("M").to_timestamp("MS")
        s = s[~s.index.duplicated(keep="last")]
        s.name = "biogas_m3_mes"
        return s
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 3. ENTRENAMIENTO Y PRONÓSTICO SARIMA
# ---------------------------------------------------------------------------
# Grid ligero para la búsqueda opcional por AIC. Mantenemos pocas
# combinaciones para que sea rápido en el dashboard.
_GRID_ORDENES = [
    ((1, 1, 1), (1, 1, 1, 12)),     # default robusto
    ((1, 1, 1), (0, 1, 1, 12)),     # sin AR estacional
    ((0, 1, 1), (0, 1, 1, 12)),     # airline model clásico
    ((2, 1, 0), (1, 1, 0, 12)),     # AR dominante
    ((1, 1, 0), (1, 1, 1, 12)),
]


def ajustar_sarima(serie: pd.Series,
                   order=(1, 1, 1),
                   seasonal_order=(1, 1, 1, 12),
                   buscar_mejor=False):
    """Ajusta un modelo SARIMA a la serie.

    Si buscar_mejor=True, prueba el grid _GRID_ORDENES y elige el de menor
    AIC. Devuelve (resultado_ajustado, order_usado, seasonal_order_usado,
    aic). Si statsmodels no está disponible o el ajuste falla, devuelve
    (None, ...).
    """
    if not SARIMA_DISPONIBLE or serie is None or len(serie) < 24:
        return None, order, seasonal_order, None

    def _fit(o, so):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modelo = SARIMAX(serie, order=o, seasonal_order=so,
                             enforce_stationarity=False,
                             enforce_invertibility=False)
            return modelo.fit(disp=False)

    if not buscar_mejor:
        try:
            res = _fit(order, seasonal_order)
            return res, order, seasonal_order, float(res.aic)
        except Exception:
            return None, order, seasonal_order, None

    # Grid search ligero por AIC
    mejor = None
    mejor_aic = np.inf
    mejor_o, mejor_so = order, seasonal_order
    for o, so in _GRID_ORDENES:
        try:
            res = _fit(o, so)
            if res.aic < mejor_aic:
                mejor_aic = res.aic
                mejor = res
                mejor_o, mejor_so = o, so
        except Exception:
            continue
    if mejor is None:
        return None, order, seasonal_order, None
    return mejor, mejor_o, mejor_so, float(mejor_aic)


def pronosticar(serie: pd.Series,
                pasos: int = 6,
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, 12),
                buscar_mejor=False,
                alpha: float = 0.05) -> dict | None:
    """Entrena SARIMA y pronostica `pasos` meses hacia adelante.

    Devuelve un dict con:
      - historico: pd.Series original
      - pronostico: pd.Series con el valor central pronosticado
      - ic_inferior, ic_superior: pd.Series con la banda de confianza
      - order, seasonal_order: parámetros usados
      - aic: criterio de información
      - alpha: nivel de significancia (0.05 => IC 95%)
    Devuelve None si no se pudo ajustar (caller hace fallback).
    """
    res, o, so, aic = ajustar_sarima(
        serie, order=order, seasonal_order=seasonal_order,
        buscar_mejor=buscar_mejor)
    if res is None:
        return None

    try:
        pred = res.get_forecast(steps=pasos)
        media = pred.predicted_mean
        ic = pred.conf_int(alpha=alpha)
        # conf_int devuelve columnas 'lower <name>' y 'upper <name>'
        ic_inf = ic.iloc[:, 0].clip(lower=0)
        ic_sup = ic.iloc[:, 1].clip(lower=0)
        media = media.clip(lower=0)
        # Índice de fechas futuras
        ultima = serie.index[-1]
        fechas_fut = pd.date_range(
            start=ultima + pd.offsets.MonthBegin(1),
            periods=pasos, freq="MS")
        media.index = fechas_fut
        ic_inf.index = fechas_fut
        ic_sup.index = fechas_fut
        return {
            "historico": serie,
            "pronostico": media,
            "ic_inferior": ic_inf,
            "ic_superior": ic_sup,
            "order": o,
            "seasonal_order": so,
            "aic": aic,
            "alpha": alpha,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 4. MÉTRICAS DE CALIDAD (backtesting simple)
# ---------------------------------------------------------------------------
def backtest_holdout(serie: pd.Series,
                     pasos_test: int = 6,
                     order=(1, 1, 1),
                     seasonal_order=(1, 1, 1, 12)) -> dict | None:
    """Backtest sencillo: entrena con todo menos los últimos `pasos_test`
    meses, pronostica esos meses y compara contra el valor real.

    Devuelve dict con MAPE y RMSE sobre el holdout, o None si no aplica.
    Esto da una medida honesta de qué tan bien pronostica el modelo,
    para mostrarla en el dashboard y defenderla en el coloquio.
    """
    if not SARIMA_DISPONIBLE or serie is None or len(serie) < 24 + pasos_test:
        return None
    train = serie.iloc[:-pasos_test]
    test = serie.iloc[-pasos_test:]
    res, o, so, _ = ajustar_sarima(train, order=order,
                                   seasonal_order=seasonal_order)
    if res is None:
        return None
    try:
        pred = res.get_forecast(steps=pasos_test).predicted_mean.clip(lower=0)
        pred.index = test.index
        err = test.values - pred.values
        mape = float(np.mean(np.abs(err / np.maximum(test.values, 1e-9))) * 100)
        rmse = float(np.sqrt(np.mean(err ** 2)))
        return {"mape": mape, "rmse": rmse,
                "test_real": test, "test_pred": pred}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Auto-test cuando se ejecuta directamente
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Test del módulo SARIMA ===")
    print(f"statsmodels disponible: {SARIMA_DISPONIBLE}")
    if not SARIMA_DISPONIBLE:
        print("Instala statsmodels: pip install statsmodels")
        raise SystemExit(0)

    serie = generar_serie_sintetica(biogas_mes_base=820.0,
                                    estado_temp_media=20.5,
                                    n_meses=36)
    print(f"\nSerie sintética generada: {len(serie)} meses")
    print(f"  Rango: {serie.min():.0f} – {serie.max():.0f} m³/mes")
    print(f"  Media: {serie.mean():.0f} m³/mes")

    res = pronosticar(serie, pasos=6, buscar_mejor=True)
    if res:
        print(f"\nModelo elegido: SARIMA{res['order']}{res['seasonal_order']}")
        print(f"AIC: {res['aic']:.1f}")
        print("\nPronóstico 6 meses:")
        for f, v, lo, hi in zip(res["pronostico"].index,
                                res["pronostico"].values,
                                res["ic_inferior"].values,
                                res["ic_superior"].values):
            print(f"  {f.strftime('%Y-%m')}: {v:7.0f} m³  "
                  f"[IC95: {lo:6.0f} – {hi:6.0f}]")

    bt = backtest_holdout(serie, pasos_test=6)
    if bt:
        print(f"\nBacktest holdout (6 meses): "
              f"MAPE={bt['mape']:.1f}%  RMSE={bt['rmse']:.0f} m³")
