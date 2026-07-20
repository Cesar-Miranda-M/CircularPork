"""
CircularPork - Generador de dataset sintético v2.0
===================================================

Cambios vs v1:
  - Rango ampliado: 10 a 100,000 cabezas (antes 50-5000)
  - 3 perfiles tecnológicos (Traspatio/Comercial/Industrial) con su
    propia tecnología de biodigestor y de carcasas
  - CAPEX desglosado por subsistema (biodigestor, carcasas, IoT,
    motogenerador, obra civil)
  - OPEX desglosado por categoría (mantenimiento, mano de obra,
    energía, reactivos)
  - 4 vías de monetización del biogás evaluadas en paralelo:
    térmico / eléctrico / inyección a red / biometano
  - Precios y clima por estado desde src/mexico_reference.py

Anclajes empíricos (sin cambios):
  - Pino et al. (2025): 65 cerdos -> 219.5 kg/día -> 0.29 m³ biogás/día
  - FAO (2011): % excreta por etapa fisiológica
  - Jha & Berrocoso (2015): efecto no lineal de fibra

Uso:
    python src/generate_synthetic_dataset.py [--n 2000] [--seed 42]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from mexico_reference import (
    ESTADOS_MX, PRECIOS_NACIONALES, PERFILES,
    perfil_por_cabezas, normativa_vigente,
)

# ============================================================================
# CONSTANTES BIOLÓGICAS (calibradas, sin cambios respecto a v1)
# ============================================================================

# Excreta diaria como % del peso vivo, peso FRESCO (no seco).
# Valores FAO 2011 Manual de buenas prácticas, Cap. 2 Tabla 4.
# Esta convención es la que también usa Pino et al. 2025 al reportar
# 219.5 kg estiércol/día para 65 cerdos, validando la consistencia.
EXCRETA_PCT = {
    "lechon": 8.02, "engorda": 5.50, "gestacion": 4.50,
    "lactancia": 7.72, "macho": 2.81,
}
# Peso vivo promedio por etapa fisiológica (kg).
PESO_ETAPA = {
    "lechon": 7.0, "engorda": 80.0, "gestacion": 160.0,
    "lactancia": 190.0, "macho": 200.0,
}
COEF_BIOGAS_TEORICO = 0.003          # potencial óptimo (FAO 2011)
FACTOR_CALIBRACION_PINO = 0.675      # ajuste empírico vs Pino et al. 2025
COEF_BIOGAS_BASE = COEF_BIOGAS_TEORICO * FACTOR_CALIBRACION_PINO

BIOGAS_KWH_TERMICO = 6.0
BIOGAS_KWH_ELECTRICO = 2.0
BIOGAS_KG_GAS_LP = 0.45
BIOGAS_KG_BIOMETANO = 0.42


# ============================================================================
# EFECTOS BIOLÓGICOS
# ============================================================================

def factor_temperatura(temp_c):
    return np.exp(-((temp_c - 33.0) ** 2) / 200.0)


def factor_fibra(fibra_pct):
    f = np.where(
        fibra_pct <= 7.0,
        0.55 + (fibra_pct - 3.0) * 0.18,
        1.27 - (fibra_pct - 7.0) * 0.13,
    )
    return np.clip(f, 0.35, 1.40)


def factor_proteina(prot_pct):
    return 1.0 - 0.015 * np.abs(prot_pct - 18.0)


def factor_trh(trh_dias):
    return np.clip(1.0 - 0.02 * np.maximum(0, 30 - trh_dias), 0.55, 1.05)


# ============================================================================
# 4 VÍAS DE MONETIZACIÓN DEL BIOGÁS
# ============================================================================

def demanda_termica_granja_m3(censo_total):
    """
    Demanda térmica realista de la granja en m³ biogás equivalente/año.
    Una granja NO puede consumir todo su biogás como calor: solo necesita
    calefacción de lechones, agua caliente y calefacción de naves.
    Estimación: ~1.2 m³ biogás/cabeza/año. El excedente DEBE ir a otra vía.
    """
    return censo_total * 1.2


def evaluar_vias_biogas(biogas_ano_m3, perfil, costo_kwh, precio_gas_lp,
                        precio_biometano, precio_venta_red,
                        censo_total=1000):
    """
    Evalúa cada vía como destino del EXCEDENTE de biogás tras cubrir la
    demanda térmica interna. Modelo en cascada que hace competir las 4 vías.
    """
    dem_term = min(demanda_termica_granja_m3(censo_total), biogas_ano_m3)
    excedente = max(0.0, biogas_ano_m3 - dem_term)
    ingreso_termico_base = dem_term * BIOGAS_KG_GAS_LP * precio_gas_lp

    vias = {}

    if "termico" in perfil.vias_biogas:
        vias["termico"] = {
            "ingreso_ano": ingreso_termico_base,
            "capex_extra": 0,
            "biogas_aprovechado_pct": (dem_term / biogas_ano_m3 * 100
                                       if biogas_ano_m3 else 0),
            "descripcion": "Solo térmico (excedente quemado en antorcha)",
        }
    else:
        vias["termico"] = None

    if "electrico" in perfil.vias_biogas:
        vias["electrico"] = {
            "ingreso_ano": (ingreso_termico_base
                            + excedente * BIOGAS_KWH_ELECTRICO * costo_kwh),
            "capex_extra": 0,
            "biogas_aprovechado_pct": 100.0,
            "descripcion": "Térmico + excedente a motogenerador (sustituye CFE)",
        }
    else:
        vias["electrico"] = None

    if "red" in perfil.vias_biogas:
        vias["red"] = {
            "ingreso_ano": (ingreso_termico_base
                            + excedente * BIOGAS_KWH_ELECTRICO * precio_venta_red),
            "capex_extra": 85_000,
            "biogas_aprovechado_pct": 100.0,
            "descripcion": "Térmico + venta de excedente eléctrico a red (CRE)",
        }
    else:
        vias["red"] = None

    if "biometano" in perfil.vias_biogas:
        vias["biometano"] = {
            "ingreso_ano": (ingreso_termico_base
                            + excedente * BIOGAS_KG_BIOMETANO * precio_biometano),
            "capex_extra": 1_800_000,
            "biogas_aprovechado_pct": 100.0,
            "descripcion": "Térmico + upgrade de excedente a biometano (GNV)",
        }
    else:
        vias["biometano"] = None

    return vias


def mejor_via(vias, capex_base, horizonte=10, r=0.10):
    mejor, mejor_vpn = None, -np.inf
    for nombre, v in vias.items():
        if v is None:
            continue
        capex_v = capex_base + v["capex_extra"]
        flujo = v["ingreso_ano"]
        vpn = -capex_v + sum(flujo / (1 + r) ** t
                             for t in range(1, horizonte + 1))
        if vpn > mejor_vpn:
            mejor_vpn, mejor = vpn, nombre
    return mejor, mejor_vpn


# ============================================================================
# GENERADOR PRINCIPAL
# ============================================================================

def generate_dataset(n=2000, seed=42):
    rng = np.random.default_rng(seed)

    estados_lista = [k for k in ESTADOS_MX if not k.startswith("_")]
    pesos = np.array([ESTADOS_MX[e]["inv_pct"] for e in estados_lista])
    pesos = pesos / pesos.sum()
    estados = rng.choice(estados_lista, size=n, p=pesos)

    tipo = rng.choice(["traspatio", "comercial", "industrial"],
                      size=n, p=[0.45, 0.45, 0.10])
    censo_total = np.empty(n, dtype=int)
    mask_t, mask_c, mask_i = tipo == "traspatio", tipo == "comercial", tipo == "industrial"
    censo_total[mask_t] = np.clip(
        np.exp(rng.normal(3.9, 0.7, mask_t.sum())), 10, 200).astype(int)
    censo_total[mask_c] = np.clip(
        np.exp(rng.normal(7.0, 0.8, mask_c.sum())), 200, 5000).astype(int)
    censo_total[mask_i] = np.clip(
        np.exp(rng.normal(9.5, 0.9, mask_i.sum())), 5000, 100000).astype(int)

    p_lechon = rng.uniform(0.35, 0.45, n)
    p_engorda = rng.uniform(0.35, 0.45, n)
    p_gestacion = rng.uniform(0.06, 0.10, n)
    p_lactancia = rng.uniform(0.04, 0.08, n)
    p_macho = rng.uniform(0.005, 0.020, n)
    s = p_lechon + p_engorda + p_gestacion + p_lactancia + p_macho
    p_lechon, p_engorda = p_lechon / s, p_engorda / s
    p_gestacion, p_lactancia, p_macho = p_gestacion / s, p_lactancia / s, p_macho / s

    censo_lechones = (censo_total * p_lechon).astype(int)
    censo_engorda = (censo_total * p_engorda).astype(int)
    censo_gestacion = (censo_total * p_gestacion).astype(int)
    censo_lactancia = (censo_total * p_lactancia).astype(int)
    censo_machos = (censo_total * p_macho).astype(int)

    temp_media = np.array([
        rng.normal(ESTADOS_MX[e]["temp"][0], ESTADOS_MX[e]["temp"][1])
        for e in estados]).clip(8, 35)
    precipitacion = rng.gamma(2.5, 30.0, n).clip(5, 300)
    humedad_rel = rng.uniform(55, 90, n)

    agua_unit = rng.uniform(7, 15, n)
    vol_agua_lavado = (censo_total * agua_unit).round(1)
    proteina_dieta = rng.normal(18.0, 2.5, n).clip(12, 24)
    fibra_dieta = rng.normal(6.0, 1.8, n).clip(3, 12)
    desperdicio_alimento = (censo_total * rng.uniform(0.05, 0.15, n)).round(2)
    consumo_alimento = (censo_total * rng.uniform(2.0, 3.5, n)).round(2)
    tiempo_retencion = rng.normal(33, 5, n).clip(20, 60)
    # Tasa de mortalidad ANUAL (%). Beta(2,50)*50 da media ~1.9% con
    # cola hasta ~8%, rango realista de porcicultura mexicana
    # (FIRA Panorama Agroalimentario reporta 4-8% anual en sistemas
    # tecnificados, hasta 15% en traspatio mal manejado).
    # Versiones anteriores usaban mortalidad mensual con la misma
    # distribución, lo que daba ~35% anualizada (irreal). Esto solo
    # importaba cuando las carcasas eran un detalle decorativo; con
    # opex_carcasas explícito, la diferencia es relevante.
    # Se usa para generar carcasas, NO se descuenta del censo activo
    # porque éste ya representa el inventario VIVO en operación de
    # estado estacionario (los muertos se reemplazan por
    # nacimientos/compras).
    tasa_mortalidad_anual = rng.beta(2, 50, n) * 50

    peso_prom = np.array([
        (cl * 7 + ce * 80 + cg * 160 + cla * 190 + cm * 200) / max(ct, 1)
        for cl, ce, cg, cla, cm, ct in zip(
            censo_lechones, censo_engorda, censo_gestacion,
            censo_lactancia, censo_machos, censo_total)])
    # carcasas_kg_mes = (censo × mortalidad_anual × peso) / 12
    carcasas_kg_mes = (censo_total * tasa_mortalidad_anual / 100
                       * peso_prom / 12).round(1)

    costo_kwh = np.array([rng.normal(ESTADOS_MX[e]["kwh"], 0.25)
                          for e in estados]).clip(2.0, 5.5).round(2)
    precio_gas_lp = np.array([rng.normal(ESTADOS_MX[e]["gas_lp"], 2.0)
                              for e in estados]).clip(15, 32).round(2)
    precio_biol_m3 = np.array([rng.normal(ESTADOS_MX[e]["biol_m3"], 20)
                               for e in estados]).clip(50, 200).round(1)
    valor_urea = rng.normal(PRECIOS_NACIONALES["urea_mxn_ton"]["valor"],
                            PRECIOS_NACIONALES["urea_mxn_ton"]["sigma"], n).clip(5000, 13000)
    precio_bono = rng.normal(PRECIOS_NACIONALES["bono_carbono_mxn_ton"]["valor"],
                             PRECIOS_NACIONALES["bono_carbono_mxn_ton"]["sigma"], n).clip(80, 400)
    precio_biometano = rng.normal(PRECIOS_NACIONALES["biometano_mxn_kg"]["valor"],
                                  PRECIOS_NACIONALES["biometano_mxn_kg"]["sigma"], n).clip(10, 25)
    precio_venta_red = rng.normal(PRECIOS_NACIONALES["venta_red_mxn_kwh"]["valor"],
                                  PRECIOS_NACIONALES["venta_red_mxn_kwh"]["sigma"], n).clip(0.6, 2.0)
    distancia_cliente = rng.gamma(2, 25, n).clip(0, 200).round(1)

    est = (censo_lechones * PESO_ETAPA["lechon"] * EXCRETA_PCT["lechon"]
           + censo_engorda * PESO_ETAPA["engorda"] * EXCRETA_PCT["engorda"]
           + censo_gestacion * PESO_ETAPA["gestacion"] * EXCRETA_PCT["gestacion"]
           + censo_lactancia * PESO_ETAPA["lactancia"] * EXCRETA_PCT["lactancia"]
           + censo_machos * PESO_ETAPA["macho"] * EXCRETA_PCT["macho"]) / 100.0
    estiercol_dia = est.round(2)

    f_t = factor_temperatura(temp_media)
    f_f = factor_fibra(fibra_dieta)
    f_p = factor_proteina(proteina_dieta)
    f_trh = factor_trh(tiempo_retencion)
    eficiencia_met = (f_t * f_f * f_p * f_trh).clip(0.20, 1.20)
    ruido = rng.normal(1.0, 0.07, n).clip(0.80, 1.20)

    # Alimento desperdiciado como cosubstrato del biodigestor.
    # Es más biodegradable que el estiércol (3x más biogás por kg de
    # masa seca según FAO Cogestión Anaerobia 2019), pero solo
    # ~70% del alimento desperdiciado llega al biodigestor (resto se
    # pierde como derrame, secado, alimentación de aves, etc).
    FRAC_ALIMENTO_DIGERIBLE = 0.70
    FACTOR_BIOGAS_ALIMENTO = 3.0     # vs estiércol
    biogas_alimento_dia = (desperdicio_alimento * FRAC_ALIMENTO_DIGERIBLE
                            * COEF_BIOGAS_BASE * FACTOR_BIOGAS_ALIMENTO
                            * eficiencia_met * ruido)

    biogas_dia = (estiercol_dia * COEF_BIOGAS_BASE * eficiencia_met * ruido
                   + biogas_alimento_dia).round(3)
    biogas_ano = (biogas_dia * 365).round(1)
    biol_dia = (estiercol_dia * 0.83 * 4.0 * rng.normal(1.0, 0.05, n)).round(1)
    biol_ano_m3 = (biol_dia * 365 / 1000.0).round(2)

    capex_biodig = np.empty(n); capex_carc = np.empty(n)
    capex_iot = np.empty(n); capex_moto = np.empty(n)
    capex_obra = np.empty(n); capex_total = np.empty(n)
    opex_mant = np.empty(n); opex_mo = np.empty(n)
    opex_ener = np.empty(n); opex_react = np.empty(n)
    opex_carc = np.empty(n)
    opex_total = np.empty(n)
    perfil_nombre, via_optima = [], []
    ingreso_biogas_optimo = np.empty(n)

    for i in range(n):
        perfil = perfil_por_cabezas(censo_total[i])
        perfil_nombre.append(perfil.nombre)
        cap = dict(perfil.capex_total(censo_total[i]))
        # El biodigestor se dimensiona por volumen ≈ caudal × TRH. Un TRH
        # mayor exige reactor más grande -> más CAPEX. 30 días = diseño
        # de referencia; exponente 0.85 (economía de escala parcial del
        # tanque). DEBE coincidir con streamlit_app/app.py:calcular_todo.
        factor_trh_capex = (tiempo_retencion[i] / 30.0) ** 0.85
        cap["biodigestor"] = cap["biodigestor"] * factor_trh_capex
        cap["total"] = (cap["biodigestor"] + cap["carcasas"]
                        + cap["iot_sensores"] + cap["motogenerador"]
                        + cap["obra_civil"])
        capex_biodig[i] = cap["biodigestor"]
        capex_carc[i] = cap["carcasas"]
        capex_iot[i] = cap["iot_sensores"]
        capex_moto[i] = cap["motogenerador"]
        capex_obra[i] = cap["obra_civil"]
        capex_total[i] = cap["total"]

        valor_biogas_aprox = biogas_ano[i] * BIOGAS_KG_GAS_LP * precio_gas_lp[i]
        carcasas_kg_ano_i = carcasas_kg_mes[i] * 12
        op = perfil.opex_total(censo_total[i], cap, valor_biogas_aprox,
                                carcasas_kg_ano=carcasas_kg_ano_i)
        opex_mant[i] = op["mantenimiento"]
        opex_mo[i] = op["mano_obra"]
        opex_ener[i] = op["energia"]
        opex_react[i] = op["reactivos"]
        opex_carc[i] = op["carcasas"]
        opex_total[i] = op["total"]

        vias = evaluar_vias_biogas(
            biogas_ano[i], perfil, costo_kwh[i], precio_gas_lp[i],
            precio_biometano[i], precio_venta_red[i],
            censo_total=int(censo_total[i]))
        mejor, _ = mejor_via(vias, cap["total"])
        via_optima.append(mejor)
        ingreso_biogas_optimo[i] = vias[mejor]["ingreso_ano"] if mejor else 0.0

    f_log = np.where(distancia_cliente <= 30, 1.0,
                     np.where(distancia_cliente <= 80,
                              np.maximum(0.30, 1.0 - (distancia_cliente - 30) * 0.012),
                              0.20))
    # Factor de absorción del mercado de biol (saturación local).
    # Sincronizado con streamlit_app/app.py:factor_absorcion_biol v3.1.
    # CALIBRACIÓN v3.1 más estricta: piso plano <200 m³ (era <500). Una
    # granja de 150 cabezas produce ~680 m³/año, que NO se vende al 100%
    # del precio listado en mercados rurales. Corrige la sobrestimación
    # del ingreso de biol en traspatios.
    f_abs = np.where(biol_ano_m3 <= 200, 1.0,
            np.where(biol_ano_m3 <= 1000,
                     np.maximum(0.50, 1.0 - (biol_ano_m3 - 200) / 800 * 0.50),
                     np.where(biol_ano_m3 <= 5000,
                              np.maximum(0.30, 0.50 - (biol_ano_m3 - 1000) / 4000 * 0.20),
                              0.20)))
    ingreso_biol = (biol_ano_m3 * precio_biol_m3 * f_log * f_abs).round(0)
    ch4_evitado = (biogas_ano * 0.60 * 0.717).round(1)
    co2eq_ano = (ch4_evitado * 28 / 1000.0).round(2)
    # P5: bonos solo elegibles si co2eq >= 300 t/año (umbral MRV).
    # Si elegibles, restar costo MRV anual (~$30k para verificador externo).
    UMBRAL_MRV_TCO2 = 300.0
    COSTO_MRV_ANUAL_MXN = 30_000.0
    bonos_elegible = (co2eq_ano >= UMBRAL_MRV_TCO2).astype(int)
    ingreso_bonos_bruto = co2eq_ano * precio_bono
    ingreso_bonos = np.where(bonos_elegible == 1,
                             ingreso_bonos_bruto - COSTO_MRV_ANUAL_MXN,
                             0.0).round(0)

    # Score NOM-001 (proxy de cumplimiento, SCREENING TOOL — ver app.py)
    cap_rel = np.clip(
        (capex_biodig / 1000) / np.maximum(estiercol_dia * 3 / 1000, 0.01),
        0.3, 2.0)
    score_nom001 = np.clip(
        0.5 * eficiencia_met + 0.2 * np.clip(tiempo_retencion / 40, 0.5, 1.2)
        + 0.3 * cap_rel / 2.0, 0.4, 1.0).round(3)
    alerta_iot = (rng.random(n) < 0.05).astype(int)

    # CRÍTICO 3: multas escaladas por perfil — sincronizado con
    # streamlit_app/app.py:calcular_todo. Necesario para que el modelo
    # XGBoost se entrene con el mismo beneficio que muestra el dashboard.
    perfil_arr = np.array(perfil_nombre)
    multa_base = np.where(perfil_arr == "Industrial", 500_000.0,
                  np.where(perfil_arr == "Comercial / PyME", 120_000.0, 25_000.0))
    prob_audit_max = np.where(perfil_arr == "Industrial", 0.12,
                       np.where(perfil_arr == "Comercial / PyME", 0.06, 0.02))
    prob_audit_min = np.where(perfil_arr == "Industrial", 0.02,
                       np.where(perfil_arr == "Comercial / PyME", 0.01, 0.005))
    factor_severidad = np.clip((0.85 - score_nom001) / 0.45, 0.0, 1.0)
    prob_audit_anual = prob_audit_min + factor_severidad * (prob_audit_max - prob_audit_min)
    multa_si_falla_mxn = multa_base
    valor_esperado_multa = (factor_severidad * multa_base * prob_audit_anual).round(0)

    beneficio_anual = (ingreso_biogas_optimo + ingreso_biol + ingreso_bonos
                       - opex_total - valor_esperado_multa).round(0)
    payback = np.where(beneficio_anual > 0,
                       capex_total / beneficio_anual, 99.0).round(2)
    roi_10 = ((beneficio_anual * 10 - capex_total)
              / capex_total * 100).round(1)

    df = pd.DataFrame({
        "granja_id": [f"FARM-{i:05d}" for i in range(1, n + 1)],
        "estado": estados,
        "perfil": perfil_nombre,
        "censo_total": censo_total,
        "censo_lechones": censo_lechones,
        "censo_engorda": censo_engorda,
        "censo_gestacion": censo_gestacion,
        "censo_lactancia": censo_lactancia,
        "censo_machos": censo_machos,
        "temp_media_c": temp_media.round(1),
        "precipitacion_mm": precipitacion.round(1),
        "humedad_rel_pct": humedad_rel.round(1),
        "vol_agua_lavado_l_dia": vol_agua_lavado,
        "proteina_dieta_pct": proteina_dieta.round(2),
        "fibra_dieta_pct": fibra_dieta.round(2),
        "desperdicio_alimento_kg_dia": desperdicio_alimento,
        "consumo_alimento_kg_dia": consumo_alimento,
        "tiempo_retencion_dias": tiempo_retencion.round(1),
        "tasa_mortalidad_anual_pct": tasa_mortalidad_anual.round(3),
        "carcasas_kg_mes": carcasas_kg_mes,
        "costo_kwh_mxn": costo_kwh,
        "precio_gas_lp_mxn": precio_gas_lp,
        "precio_biol_mxn_m3": precio_biol_m3,
        "valor_urea_mxn_ton": valor_urea.round(0),
        "precio_bono_carbono_mxn": precio_bono.round(0),
        "precio_biometano_mxn_kg": precio_biometano.round(2),
        "precio_venta_red_mxn_kwh": precio_venta_red.round(3),
        "distancia_cliente_km": distancia_cliente,
        "estiercol_dia_kg": estiercol_dia,
        "biogas_dia_m3": biogas_dia,
        "biogas_mes_m3": (biogas_dia * 30).round(2),
        "biogas_ano_m3": biogas_ano,
        "biol_dia_l": biol_dia,
        "biol_ano_m3": biol_ano_m3,
        "capex_biodigestor_mxn": capex_biodig.round(0),
        "capex_carcasas_mxn": capex_carc.round(0),
        "capex_iot_mxn": capex_iot.round(0),
        "capex_motogenerador_mxn": capex_moto.round(0),
        "capex_obra_civil_mxn": capex_obra.round(0),
        "capex_total_mxn": capex_total.round(0),
        "opex_mantenimiento_mxn": opex_mant.round(0),
        "opex_mano_obra_mxn": opex_mo.round(0),
        "opex_energia_mxn": opex_ener.round(0),
        "opex_reactivos_mxn": opex_react.round(0),
        "opex_carcasas_mxn": opex_carc.round(0),
        "opex_total_mxn": opex_total.round(0),
        "via_biogas_optima": via_optima,
        "ingreso_biogas_optimo_mxn": ingreso_biogas_optimo.round(0),
        "ingreso_biol_mxn": ingreso_biol,
        "ingreso_bonos_carbono_mxn": ingreso_bonos,
        "bonos_carbono_elegible": bonos_elegible,
        "factor_logistica": f_log.round(3),
        "factor_absorcion_biol": f_abs.round(3),
        "beneficio_anual_mxn": beneficio_anual,
        "payback_anos": payback,
        "roi_10_anios_pct": roi_10,
        "ch4_evitado_kg_ano": ch4_evitado,
        "co2eq_evitado_ton_ano": co2eq_ano,
        "score_nom001": score_nom001,
        "valor_esperado_multa_mxn": valor_esperado_multa,
        "prob_audit_anual": prob_audit_anual.round(4),
        "multa_si_falla_mxn": multa_si_falla_mxn,
        "alerta_anomalia_iot": alerta_iot,
        "_eficiencia_metanogenica_latente": eficiencia_met.round(3),
    })
    return df


# ============================================================================
# VALIDACIÓN Y RESUMEN
# ============================================================================

def validar_anclaje_pino(df):
    sub = df[
        (df["censo_total"].between(50, 80))
        & (df["temp_media_c"].between(22, 26))
        & (df["fibra_dieta_pct"].between(5, 7))
        & (df["tiempo_retencion_dias"].between(30, 36))]
    print(f"\nValidación contra Pino et al. (2025) - n={len(sub)} similares:")
    if len(sub):
        print(f"  Estiércol/día: {sub['estiercol_dia_kg'].mean():.1f} kg (Pino: 219.5)")
        print(f"  Biogás/día:    {sub['biogas_dia_m3'].mean():.3f} m³ (Pino: 0.29)")
        print(f"  Biol/día:      {sub['biol_dia_l'].mean():.0f} L (Pino: 729)")
    else:
        print("  (sin granjas en rango; re-genera con n mayor)")


def resumen(df):
    print(f"\n{'=' * 64}")
    print(f"Dataset v2: {len(df):,} granjas, {df.shape[1]} columnas")
    print(f"{'=' * 64}")
    print("\nGranjas por perfil tecnológico:")
    print(df["perfil"].value_counts().to_string())
    print("\nRango de censo por perfil:")
    for perf in df["perfil"].unique():
        s = df[df["perfil"] == perf]["censo_total"]
        print(f"  {perf:18s}: {s.min():>6}-{s.max():>6} cabezas (n={len(s)})")
    print("\nVía de biogás óptima (frecuencia):")
    print(df["via_biogas_optima"].value_counts().to_string())
    print(f"\nCAPEX total: ${df['capex_total_mxn'].min():,.0f} a "
          f"${df['capex_total_mxn'].max():,.0f}")
    print(f"OPEX total/año: ${df['opex_total_mxn'].min():,.0f} a "
          f"${df['opex_total_mxn'].max():,.0f}")
    print(f"Beneficio anual: ${df['beneficio_anual_mxn'].quantile(0.05):,.0f} "
          f"(p5) a ${df['beneficio_anual_mxn'].quantile(0.95):,.0f} (p95)")
    pos = df[df['beneficio_anual_mxn'] > 0]
    if len(pos):
        print(f"Payback mediano (rentables): {pos['payback_anos'].median():.1f} años")
    print(f"ROI 10 años mediano: {df['roi_10_anios_pct'].median():.0f}%")
    print(f"Granjas con beneficio anual positivo: "
          f"{(df['beneficio_anual_mxn'] > 0).mean() * 100:.0f}%")


def main():
    ap = argparse.ArgumentParser(description="Generador CircularPork v2")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=str, default="data/granjas_sinteticas.csv")
    args = ap.parse_args()
    print(f"Generando {args.n:,} granjas v2 (seed={args.seed})...")
    df = generate_dataset(args.n, args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Guardado en: {out.resolve()}")
    resumen(df)
    validar_anclaje_pino(df)
    print("\nListo. El dataset está listo para entrenar XGBoost.")


if __name__ == "__main__":
    main()
