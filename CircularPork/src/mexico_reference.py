"""
CircularPork - Base de datos de referencia para México
========================================================

Fuente única de verdad para precios, clima, normativa y perfiles
tecnológicos. Centraliza todos los parámetros que antes estaban
dispersos y hardcodeados en el generador y el app.

IMPORTANTE SOBRE LAS CIFRAS
---------------------------
Los valores aquí son ESTIMACIONES REALISTAS calibradas según rangos
públicos conocidos (tarifa CFE GDMTH, normales climatológicas del SMN,
series de precios SIAP/SNIIM). NO son descargas oficiales en vivo.

Antes de usar en producción, reemplazar con fuentes primarias:
  - Tarifas eléctricas: https://app.cfe.mx/Aplicaciones/CCFE/Tarifas/
  - Clima: https://smn.conagua.gob.mx/es/climatologia/informacion-climatologica
  - Precios agropecuarios: http://www.economia-sniim.gob.mx/
  - Gas LP: https://www.gob.mx/cre (precios máximos regionales)

Cada diccionario tiene un campo `_fuente` y `_vigencia` para trazabilidad.
La función `cargar_overrides_csv()` permite inyectar datos reales sin
tocar el código.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import json


# ============================================================================
# 1. DATOS POR ESTADO (32 entidades federativas)
# ============================================================================
# Estructura por estado:
#   temp_media_c      : (media_anual, desviacion) °C  [SMN normales 1991-2020]
#   costo_kwh_mxn     : tarifa industrial media MXN/kWh [CFE GDMTH aprox]
#   precio_gas_lp_mxn : MXN/kg [CRE precio máximo regional aprox]
#   precio_biol_mxn_m3: valor local del biofertilizante líquido MXN/m³
#   inventario_pct    : % del inventario porcino nacional [SIAP 2025 aprox]

ESTADOS_MX = {
    "Jalisco":         {"temp": (20.5, 2.5), "kwh": 3.05, "gas_lp": 23.5, "biol_m3": 125, "inv_pct": 20.0},
    "Sonora":          {"temp": (24.0, 4.0), "kwh": 3.35, "gas_lp": 25.0, "biol_m3": 110, "inv_pct": 14.0},
    "Puebla":          {"temp": (16.5, 2.5), "kwh": 3.10, "gas_lp": 24.0, "biol_m3": 130, "inv_pct": 10.0},
    "Veracruz":        {"temp": (25.0, 2.0), "kwh": 3.20, "gas_lp": 23.0, "biol_m3": 120, "inv_pct": 9.0},
    "Yucatán":         {"temp": (26.5, 1.8), "kwh": 3.40, "gas_lp": 25.5, "biol_m3": 105, "inv_pct": 7.0},
    "Guanajuato":      {"temp": (19.5, 2.8), "kwh": 3.05, "gas_lp": 23.5, "biol_m3": 128, "inv_pct": 5.5},
    "Michoacán":       {"temp": (20.0, 2.6), "kwh": 3.10, "gas_lp": 23.5, "biol_m3": 122, "inv_pct": 4.0},
    "Oaxaca":          {"temp": (22.0, 3.0), "kwh": 3.15, "gas_lp": 24.5, "biol_m3": 100, "inv_pct": 3.0},
    "Nuevo León":      {"temp": (22.5, 5.0), "kwh": 3.30, "gas_lp": 24.5, "biol_m3": 115, "inv_pct": 2.5},
    "Chihuahua":       {"temp": (17.5, 5.5), "kwh": 3.25, "gas_lp": 25.0, "biol_m3": 108, "inv_pct": 2.0},
    "Tamaulipas":      {"temp": (24.5, 3.5), "kwh": 3.25, "gas_lp": 24.0, "biol_m3": 110, "inv_pct": 1.8},
    "Coahuila":        {"temp": (20.0, 5.0), "kwh": 3.25, "gas_lp": 24.5, "biol_m3": 110, "inv_pct": 1.6},
    "Sinaloa":         {"temp": (25.0, 3.0), "kwh": 3.30, "gas_lp": 24.5, "biol_m3": 108, "inv_pct": 1.5},
    "México (Edomex)": {"temp": (15.0, 2.5), "kwh": 3.10, "gas_lp": 24.0, "biol_m3": 132, "inv_pct": 1.4},
    "Querétaro":       {"temp": (18.5, 2.5), "kwh": 3.05, "gas_lp": 23.5, "biol_m3": 128, "inv_pct": 1.3},
    "Hidalgo":         {"temp": (16.0, 2.8), "kwh": 3.10, "gas_lp": 24.0, "biol_m3": 125, "inv_pct": 1.2},
    "San Luis Potosí": {"temp": (21.0, 3.0), "kwh": 3.15, "gas_lp": 24.0, "biol_m3": 118, "inv_pct": 1.1},
    "Chiapas":         {"temp": (24.5, 2.5), "kwh": 3.20, "gas_lp": 24.0, "biol_m3": 100, "inv_pct": 1.0},
    "Tabasco":         {"temp": (27.0, 1.8), "kwh": 3.25, "gas_lp": 23.5, "biol_m3": 98,  "inv_pct": 0.9},
    "Durango":         {"temp": (18.0, 5.0), "kwh": 3.20, "gas_lp": 24.5, "biol_m3": 112, "inv_pct": 0.9},
    "Zacatecas":       {"temp": (17.0, 3.5), "kwh": 3.15, "gas_lp": 24.0, "biol_m3": 115, "inv_pct": 0.8},
    "Aguascalientes":  {"temp": (18.5, 2.8), "kwh": 3.05, "gas_lp": 23.5, "biol_m3": 125, "inv_pct": 0.8},
    "Morelos":         {"temp": (22.0, 2.0), "kwh": 3.10, "gas_lp": 24.0, "biol_m3": 128, "inv_pct": 0.7},
    "Guerrero":        {"temp": (25.5, 2.5), "kwh": 3.20, "gas_lp": 24.5, "biol_m3": 100, "inv_pct": 0.6},
    "Nayarit":         {"temp": (25.0, 2.5), "kwh": 3.25, "gas_lp": 24.0, "biol_m3": 105, "inv_pct": 0.6},
    "Campeche":        {"temp": (27.0, 1.8), "kwh": 3.30, "gas_lp": 24.0, "biol_m3": 98,  "inv_pct": 0.5},
    "Tlaxcala":        {"temp": (15.5, 2.5), "kwh": 3.10, "gas_lp": 24.0, "biol_m3": 130, "inv_pct": 0.5},
    "Colima":          {"temp": (26.0, 2.0), "kwh": 3.25, "gas_lp": 24.0, "biol_m3": 102, "inv_pct": 0.4},
    "Quintana Roo":    {"temp": (27.0, 1.5), "kwh": 3.40, "gas_lp": 25.0, "biol_m3": 95,  "inv_pct": 0.3},
    "Baja California": {"temp": (19.0, 4.5), "kwh": 3.35, "gas_lp": 25.5, "biol_m3": 105, "inv_pct": 0.3},
    "B. California Sur":{"temp": (24.0, 3.5), "kwh": 3.45, "gas_lp": 26.0, "biol_m3": 100, "inv_pct": 0.2},
    "CDMX":            {"temp": (16.5, 2.0), "kwh": 3.15, "gas_lp": 24.5, "biol_m3": 135, "inv_pct": 0.1},
}

ESTADOS_META = {
    "_fuente": "Estimaciones calibradas: CFE GDMTH, SMN normales 1991-2020, "
               "SIAP 2025, CRE precios LP regionales",
    "_vigencia": "2026-Q1 (parametrizable)",
    "_advertencia": "Cifras de referencia, NO oficiales en vivo. "
                    "Reemplazar con fuentes primarias antes de producción.",
}


# ============================================================================
# 2. PRECIOS NACIONALES (no varían tanto por estado)
# ============================================================================

PRECIOS_NACIONALES = {
    "urea_mxn_ton":          {"valor": 8500,  "sigma": 1200},   # SNIIM aprox
    "dap_mxn_ton":           {"valor": 12000, "sigma": 1800},
    "bono_carbono_mxn_ton":  {"valor": 200,   "sigma": 50},     # MEXICO2 voluntario
    "biometano_mxn_kg":      {"valor": 16.0,  "sigma": 2.5},    # equiv GNV
    "venta_red_mxn_kwh":     {"valor": 1.20,  "sigma": 0.20},   # contrato pequeño productor
    "diesel_mxn_l":          {"valor": 25.5,  "sigma": 2.0},
    "_fuente": "SNIIM, MEXICO2, CRE pequeña generación",
    "_vigencia": "2026-Q1 (parametrizable)",
}


# ============================================================================
# 3. PERFILES TECNOLÓGICOS (Traspatio / Comercial / Industrial)
# ============================================================================

@dataclass
class PerfilTecnologico:
    """Define la tecnología y la estructura de costos de un rango de granja."""
    nombre: str
    rango_cabezas: tuple            # (min, max)
    biodigestor_tipo: str
    carcasas_tipo: str
    # --- CAPEX por subsistema: MXN. Modelo a*cabezas^b (economía de escala) ---
    # capex_subsistema = base + coef * (cabezas ** exp)
    capex_biodigestor: dict         # {base, coef, exp}
    capex_carcasas: dict
    capex_iot: dict
    capex_motogenerador: dict       # 0 si no aplica
    capex_obra_civil: dict
    # --- OPEX por categoría: fracción anual o fórmula ---
    opex_mantenimiento_pct: float   # % del CAPEX biodigestor/año
    opex_mano_obra_anual: dict      # {base, coef, exp} MXN/año
    opex_energia_pct_biogas: float  # % del biogás consumido en operar el sistema
    opex_reactivos_mxn_cabeza: float  # MXN/cabeza/año (buffer pH, inoculante)
    # --- OPEX consumibles del manejo de carcasas ---
    # MXN por kg de carcasa procesada. Refleja insumos recurrentes:
    # - Traspatio: aserrín/paja para cama de compostaje (~$0.30/kg)
    # - Comercial: bolsas, lonas, energía del agitador (~$2.50/kg)
    # - Industrial: hidróxido de sodio para hidrólisis (~$18/kg)
    opex_carcasas_mxn_kg: float
    # --- Vías de monetización viables para este perfil ---
    vias_biogas: list               # subset de ["termico","electrico","red","biometano"]

    def capex_total(self, cabezas: int) -> dict:
        """Calcula CAPEX desglosado por subsistema para n cabezas."""
        def _calc(p):
            return p["base"] + p["coef"] * (cabezas ** p["exp"])
        desglose = {
            "biodigestor":   _calc(self.capex_biodigestor),
            "carcasas":      _calc(self.capex_carcasas),
            "iot_sensores":  _calc(self.capex_iot),
            "motogenerador": _calc(self.capex_motogenerador),
            "obra_civil":    _calc(self.capex_obra_civil),
        }
        desglose["total"] = sum(desglose.values())
        return {k: round(v, 0) for k, v in desglose.items()}

    def opex_total(self, cabezas: int, capex_desglose: dict,
                   valor_biogas_anual: float,
                   carcasas_kg_ano: float = 0.0) -> dict:
        """Calcula OPEX desglosado por categoría."""
        def _calc(p):
            return p["base"] + p["coef"] * (cabezas ** p["exp"])
        mantenimiento = (capex_desglose["biodigestor"]
                         + capex_desglose["motogenerador"]) * self.opex_mantenimiento_pct
        mano_obra = _calc(self.opex_mano_obra_anual)
        energia = valor_biogas_anual * self.opex_energia_pct_biogas
        reactivos = cabezas * self.opex_reactivos_mxn_cabeza
        carcasas_consumibles = carcasas_kg_ano * self.opex_carcasas_mxn_kg
        desglose = {
            "mantenimiento": mantenimiento,
            "mano_obra":     mano_obra,
            "energia":       energia,
            "reactivos":     reactivos,
            "carcasas":      carcasas_consumibles,
        }
        desglose["total"] = sum(desglose.values())
        return {k: round(v, 0) for k, v in desglose.items()}


PERFILES = {
    "Traspatio": PerfilTecnologico(
        nombre="Traspatio",
        rango_cabezas=(10, 200),
        biodigestor_tipo="Bolsa de polietileno (salchicha), flujo pistón",
        carcasas_tipo="Compostaje manual en cama de aserrín",
        capex_biodigestor={"base": 18_000, "coef": 350, "exp": 0.85},
        capex_carcasas={"base": 5_000, "coef": 60, "exp": 0.80},
        capex_iot={"base": 8_000, "coef": 25, "exp": 0.70},
        capex_motogenerador={"base": 0, "coef": 0, "exp": 1.0},
        capex_obra_civil={"base": 12_000, "coef": 120, "exp": 0.80},
        opex_mantenimiento_pct=0.05,
        opex_mano_obra_anual={"base": 18_000, "coef": 150, "exp": 0.75},
        opex_energia_pct_biogas=0.03,
        opex_reactivos_mxn_cabeza=12.0,
        opex_carcasas_mxn_kg=0.30,         # aserrín/paja
        vias_biogas=["termico"],
    ),
    "Comercial": PerfilTecnologico(
        nombre="Comercial / PyME",
        rango_cabezas=(200, 5_000),
        biodigestor_tipo="Domo fijo de concreto o laguna cubierta (HDPE)",
        carcasas_tipo="Compostaje mecanizado en bunker techado",
        capex_biodigestor={"base": 120_000, "coef": 480, "exp": 0.80},
        capex_carcasas={"base": 35_000, "coef": 90, "exp": 0.75},
        capex_iot={"base": 25_000, "coef": 18, "exp": 0.70},
        capex_motogenerador={"base": 80_000, "coef": 140, "exp": 0.75},
        capex_obra_civil={"base": 60_000, "coef": 150, "exp": 0.78},
        opex_mantenimiento_pct=0.07,
        opex_mano_obra_anual={"base": 90_000, "coef": 220, "exp": 0.70},
        opex_energia_pct_biogas=0.06,
        opex_reactivos_mxn_cabeza=9.0,
        opex_carcasas_mxn_kg=2.50,         # bolsas, lonas, energía agitador
        vias_biogas=["termico", "electrico", "red"],
    ),
    "Industrial": PerfilTecnologico(
        nombre="Industrial",
        rango_cabezas=(5_000, 100_000),
        biodigestor_tipo="CSTR múltiple con calentamiento y agitación mecánica",
        carcasas_tipo="Hidrólisis alcalina + compostaje termofílico",
        capex_biodigestor={"base": 1_200_000, "coef": 620, "exp": 0.78},
        capex_carcasas={"base": 280_000, "coef": 110, "exp": 0.72},
        capex_iot={"base": 90_000, "coef": 12, "exp": 0.68},
        capex_motogenerador={"base": 450_000, "coef": 180, "exp": 0.74},
        capex_obra_civil={"base": 400_000, "coef": 160, "exp": 0.76},
        opex_mantenimiento_pct=0.08,
        opex_mano_obra_anual={"base": 350_000, "coef": 260, "exp": 0.68},
        opex_energia_pct_biogas=0.09,
        opex_reactivos_mxn_cabeza=7.0,
        opex_carcasas_mxn_kg=18.0,         # NaOH/KOH para hidrólisis
        vias_biogas=["termico", "electrico", "red", "biometano"],
    ),
}


def perfil_por_cabezas(cabezas: int) -> PerfilTecnologico:
    """Selecciona el perfil tecnológico según el censo total."""
    if cabezas <= 200:
        return PERFILES["Traspatio"]
    if cabezas <= 5_000:
        return PERFILES["Comercial"]
    return PERFILES["Industrial"]


# ============================================================================
# 3b. VALORES TÍPICOS Y CONFIGURACIÓN ÓPTIMA POR PERFIL
# ============================================================================
# El modo "Rápido" del dashboard usa estos valores cuando el usuario solo
# conoce cabezas + estado. Son condiciones de operación REALISTAS y
# alcanzables para cada perfil (no teóricas), calibradas con la literatura
# de referencia (Pino et al. 2025; FAO 2011).

VALORES_TIPICOS = {
    # perfil -> (fibra_%, proteina_%, TRH_dias) representativos de la
    # práctica común SIN optimizar
    "Traspatio":  {"fibra": 5.0, "proteina": 17.0, "trh": 28},
    "Comercial":  {"fibra": 5.5, "proteina": 18.0, "trh": 32},
    "Industrial": {"fibra": 6.0, "proteina": 18.5, "trh": 35},
}

# Configuración ÓPTIMA alcanzable por perfil: la combinación que maximiza
# la eficiencia metanogénica SIN salir de lo físicamente viable para esa
# tecnología (un biodigestor de bolsa no soporta TRH de 50 días).
CONFIG_OPTIMA = {
    "Traspatio":  {"fibra": 6.5, "proteina": 18.0, "trh": 35,
                   "nota": "TRH limitado por volumen del reactor de bolsa"},
    "Comercial":  {"fibra": 6.5, "proteina": 18.0, "trh": 40,
                   "nota": "Domo fijo permite mayor retención"},
    "Industrial": {"fibra": 7.0, "proteina": 18.0, "trh": 45,
                   "nota": "CSTR con control de proceso permite TRH alto"},
}


def valores_tipicos(perfil_nombre: str) -> dict:
    """Devuelve los valores operativos típicos (sin optimizar) del perfil."""
    clave = perfil_nombre.split()[0]  # "Comercial / PyME" -> "Comercial"
    return VALORES_TIPICOS.get(clave, VALORES_TIPICOS["Comercial"])


def config_optima(perfil_nombre: str) -> dict:
    """Devuelve la configuración óptima alcanzable para el perfil."""
    clave = perfil_nombre.split()[0]
    return CONFIG_OPTIMA.get(clave, CONFIG_OPTIMA["Comercial"])


# ============================================================================
# 4. MARCO NORMATIVO POR VIGENCIA (para Compliance-as-a-service)
# ============================================================================

NORMATIVA_MX = [
    {
        "id": "LGEC-2026",
        "nombre": "Ley General de Economía Circular",
        "vigencia_desde": "2026-01-01",
        "ambito": "federal",
        "obligacion": "Responsabilidad Extendida del Productor; integración "
                      "de residuos a cadena de valor; reporte anual.",
        "aplica_perfiles": ["Traspatio", "Comercial", "Industrial"],
        "peso_score": 0.30,
    },
    {
        "id": "NOM-001-SEMARNAT-2021",
        "nombre": "Límites de contaminantes en descargas de agua residual",
        "vigencia_desde": "2023-04-03",
        "ambito": "federal",
        "obligacion": "Cumplir límites de DBO, SST, N, P, coliformes en el "
                      "efluente del biodigestor antes de descarga.",
        "aplica_perfiles": ["Comercial", "Industrial"],
        "peso_score": 0.30,
    },
    {
        "id": "NOM-052-SEMARNAT-2005",
        "nombre": "Clasificación de residuos peligrosos",
        "vigencia_desde": "2006-08-23",
        "ambito": "federal",
        "obligacion": "Clasificar correctamente residuos; el estiércol a "
                      "escala es de manejo especial, no peligroso.",
        "aplica_perfiles": ["Comercial", "Industrial"],
        "peso_score": 0.15,
    },
    {
        "id": "NOM-087-SEMARNAT-SSA1-2002",
        "nombre": "Residuos biológico-infecciosos (carcasas)",
        "vigencia_desde": "2003-02-17",
        "ambito": "federal",
        "obligacion": "Manejo sanitario de carcasas; tratamiento in situ o "
                      "disposición autorizada.",
        "aplica_perfiles": ["Traspatio", "Comercial", "Industrial"],
        "peso_score": 0.15,
    },
    {
        "id": "ISO-14001",
        "nombre": "Sistema de gestión ambiental (voluntaria)",
        "vigencia_desde": "2015-09-15",
        "ambito": "voluntaria",
        "obligacion": "Certificación opcional; habilita financiamiento verde "
                      "(FIRA, FND) y mejora acceso a mercados.",
        "aplica_perfiles": ["Comercial", "Industrial"],
        "peso_score": 0.10,
    },
]


def normativa_vigente(fecha_iso: str, perfil: str) -> list:
    """Devuelve las normas vigentes a una fecha para un perfil dado.

    Esto es el corazón del Compliance-as-a-service: la lista de normas
    cambia con el tiempo (la LGEC es nueva en 2026), por lo que el cliente
    necesita el servicio de forma continua, no una sola vez.

    Nota: el perfil "Comercial / PyME" (nombre completo con sufijo) se
    normaliza a "Comercial" antes del match con `aplica_perfiles`, igual
    que en `valores_tipicos` y `config_optima`. Sin este paso, las normas
    no aplicaban al perfil Comercial porque el `in` no encontraba el match.
    """
    clave = perfil.split()[0]   # "Comercial / PyME" -> "Comercial"
    return [
        n for n in NORMATIVA_MX
        if n["vigencia_desde"] <= fecha_iso
        and clave in n["aplica_perfiles"]
    ]


# ============================================================================
# 5. OVERRIDE CON DATOS REALES (hook para producción)
# ============================================================================

def cargar_overrides_json(ruta: str | Path) -> bool:
    """
    Permite inyectar datos reales sin tocar el código.
    Espera un JSON con la misma estructura que ESTADOS_MX o
    PRECIOS_NACIONALES. Devuelve True si cargó algo.

    Ejemplo de uso en producción:
        cargar_overrides_json("data/precios_cfe_2026q2.json")
    """
    ruta = Path(ruta)
    if not ruta.exists():
        return False
    with open(ruta, encoding="utf-8") as f:
        data = json.load(f)
    if "estados" in data:
        for estado, valores in data["estados"].items():
            if estado in ESTADOS_MX:
                ESTADOS_MX[estado].update(valores)
    if "precios_nacionales" in data:
        PRECIOS_NACIONALES.update(data["precios_nacionales"])
    return True


# ============================================================================
# AUTOTEST
# ============================================================================

if __name__ == "__main__":
    print("=" * 64)
    print("CircularPork - Base de datos de referencia México")
    print("=" * 64)
    print(f"\nEstados cargados: {len([k for k in ESTADOS_MX if not k.startswith('_')])}")
    print(f"Suma inventario %: "
          f"{sum(v['inv_pct'] for v in ESTADOS_MX.values()):.1f}%")

    print("\n--- Perfiles tecnológicos ---")
    for nombre, p in PERFILES.items():
        print(f"\n{p.nombre} [{p.rango_cabezas[0]}-{p.rango_cabezas[1]} cabezas]")
        print(f"  Biodigestor: {p.biodigestor_tipo}")
        print(f"  Carcasas:    {p.carcasas_tipo}")
        print(f"  Vías biogás: {', '.join(p.vias_biogas)}")
        # Ejemplo de CAPEX en el punto medio del rango
        n_demo = int((p.rango_cabezas[0] + min(p.rango_cabezas[1], 20000)) / 2)
        capex = p.capex_total(n_demo)
        print(f"  CAPEX @ {n_demo} cabezas:")
        for k, v in capex.items():
            print(f"    {k:15s}: ${v:,.0f}")
        opex = p.opex_total(n_demo, capex, valor_biogas_anual=capex["total"] * 0.3)
        print(f"  OPEX @ {n_demo} cabezas:")
        for k, v in opex.items():
            print(f"    {k:15s}: ${v:,.0f}/año")

    print("\n--- Test normativa vigente ---")
    for fecha in ["2025-06-01", "2026-03-01"]:
        normas = normativa_vigente(fecha, "Industrial")
        print(f"  {fecha} (Industrial): {len(normas)} normas -> "
              f"{[n['id'] for n in normas]}")

    print("\n--- Selección de perfil por censo ---")
    for n in [50, 800, 25000]:
        print(f"  {n:>6} cabezas -> {perfil_por_cabezas(n).nombre}")

    print("\nOK - módulo de referencia funcional")
