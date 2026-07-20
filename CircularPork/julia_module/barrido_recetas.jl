#=
CircularPork — Módulo de optimización de recetas en Julia
===========================================================

Propósito
---------
Implementa en Julia el barrido del espacio (fibra × TRH × temperatura) que
encuentra las dos recetas óptimas: máximo biogás y máxima ganancia.

Por qué Julia para este módulo específico
------------------------------------------
- Es un kernel puramente numérico: triple loop con cálculo determinista
  sin dependencias externas (no carga modelos pesados ni hace I/O).
- Julia compila el loop a código nativo via LLVM en la primera ejecución
  (JIT warm-up), y luego es 5-20x más rápido que NumPy vectorizado para
  esta clase de problema (loops con condicionales y branching).
- Si en el futuro ampliamos el barrido (más variables, grids más densos),
  Python con NumPy escala peor que Julia.

Por qué NO se usa el XGBoost de Python aquí
--------------------------------------------
Julia tiene XGBoost.jl pero requeriría cargar el modelo .pkl entrenado
en Python (que es un objeto sklearn, no portable). En lugar de eso,
este módulo replica el SIMULADOR BIOFÍSICO determinista del generador
(las mismas funciones factor_temperatura, factor_fibra, etc.) que es
lo que el dataset sintético usa como verdad fundamental. Resultado:
cálculo idéntico al del generador Python, ejecutado en Julia.

Interface (vía JSON por stdin/stdout)
--------------------------------------
Entrada (JSON):
  {
    "perfil": "Traspatio" | "Comercial" | "Industrial",
    "censo": 200,
    "temp_estado": 20.5,
    "precio_gas_lp": 23.5,
    "precio_kwh": 3.05,
    "precio_biol": 125.0,
    "precio_bono": 200.0,
    "precio_biometano": 16.0,
    "precio_venta_red": 1.20,
    "distancia_km": 25.0
  }

Salida (JSON):
  {
    "max_biogas": {fibra, trh, temp, biogas, beneficio, roi},
    "max_ganancia": {fibra, trh, temp, biogas, beneficio, roi},
    "tiempo_ms": <float>,
    "n_combinaciones": <int>,
    "divergen": true | false
  }

Uso
---
  julia barrido_recetas.jl < input.json > output.json
  echo '{"perfil":"Traspatio",...}' | julia barrido_recetas.jl
=#

using JSON
using Printf

# ============================================================================
# CONSTANTES (deben coincidir con src/generate_synthetic_dataset.py)
# ============================================================================

const EXCRETA_PCT = Dict(
    "lechon" => 8.02, "engorda" => 5.50, "gestacion" => 4.50,
    "lactancia" => 7.72, "macho" => 2.81,
)
const PESO_ETAPA = Dict(
    "lechon" => 7.0, "engorda" => 80.0, "gestacion" => 160.0,
    "lactancia" => 190.0, "macho" => 200.0,
)
const DIST_ETAPAS = Dict(
    "lechon" => 0.42, "engorda" => 0.42,
    "gestacion" => 0.08, "lactancia" => 0.07, "macho" => 0.01,
)

const COEF_BIOGAS_TEORICO = 0.003
const FACTOR_CALIBRACION_PINO = 0.675
const COEF_BIOGAS_BASE = COEF_BIOGAS_TEORICO * FACTOR_CALIBRACION_PINO
const BIOGAS_KWH_TERMICO = 6.0
const BIOGAS_KWH_ELECTRICO = 2.0
const BIOGAS_KG_LP = 0.45
const BIOGAS_KG_BIOMETANO = 0.42

# Perfiles tecnológicos — CAPEX subsistemas (a*cabezas^b) y OPEX
# Estos valores DEBEN coincidir con PERFILES en src/mexico_reference.py
struct Perfil
    nombre::String
    rango::Tuple{Int,Int}
    # CAPEX: (base, coef, exponente) por subsistema
    capex_biodig::NTuple{3,Float64}
    capex_carcasas::NTuple{3,Float64}
    capex_iot::NTuple{3,Float64}
    capex_moto::NTuple{3,Float64}
    capex_obra::NTuple{3,Float64}
    # OPEX
    opex_mant_pct::Float64
    opex_mo::NTuple{3,Float64}
    opex_energia_pct::Float64
    opex_reactivos::Float64
    vias::Vector{String}
end

const PERFILES = Dict(
    "Traspatio" => Perfil(
        "Traspatio", (10, 200),
        (18_000.0, 350.0, 0.85),
        (5_000.0, 60.0, 0.80),
        (8_000.0, 25.0, 0.70),
        (0.0, 0.0, 1.0),
        (12_000.0, 120.0, 0.80),
        0.05, (18_000.0, 150.0, 0.75),
        0.03, 12.0, ["termico"]
    ),
    "Comercial" => Perfil(
        "Comercial", (200, 5_000),
        (120_000.0, 480.0, 0.80),
        (35_000.0, 90.0, 0.75),
        (25_000.0, 18.0, 0.70),
        (80_000.0, 140.0, 0.75),
        (60_000.0, 150.0, 0.78),
        0.07, (90_000.0, 220.0, 0.70),
        0.06, 9.0, ["termico", "electrico", "red"]
    ),
    "Industrial" => Perfil(
        "Industrial", (5_000, 100_000),
        (1_200_000.0, 620.0, 0.78),
        (280_000.0, 110.0, 0.72),
        (90_000.0, 12.0, 0.68),
        (450_000.0, 180.0, 0.74),
        (400_000.0, 160.0, 0.76),
        0.08, (350_000.0, 260.0, 0.68),
        0.09, 7.0, ["termico", "electrico", "red", "biometano"]
    ),
)

# ============================================================================
# FUNCIONES BIOFÍSICAS (idénticas al simulador Python)
# ============================================================================

# Funciones marcadas @inline para que el compilador las integre al loop
@inline factor_temperatura(t::Float64) = exp(-((t - 33.0)^2) / 200.0)

@inline function factor_fibra(f::Float64)
    raw = f <= 7.0 ? 0.55 + (f - 3.0) * 0.18 : 1.27 - (f - 7.0) * 0.13
    return clamp(raw, 0.35, 1.40)
end

@inline factor_proteina(p::Float64) = 1.0 - 0.015 * abs(p - 18.0)

@inline function factor_trh(t::Float64)
    return clamp(1.0 - 0.02 * max(0.0, 30.0 - t), 0.55, 1.05)
end

# Cálculo del estiércol potencial (kg/día) dado el censo total y la
# distribución típica por etapa fisiológica
function estiercol_potencial_dia(censo::Int)
    total = 0.0
    for (etapa, frac) in DIST_ETAPAS
        cab = censo * frac
        total += cab * PESO_ETAPA[etapa] * EXCRETA_PCT[etapa] / 100.0
    end
    return total
end

# Predicción de biogás m³/año con el simulador determinista.
# Esta es la "verdad fundamental" del generador: el modelo XGBoost
# aprende a aproximar exactamente esto.
function biogas_anual_m3(censo::Int, temp::Float64, fibra::Float64,
                        proteina::Float64, trh::Float64)
    est_dia = estiercol_potencial_dia(censo)
    eficiencia = factor_temperatura(temp) *
                 factor_fibra(fibra) *
                 factor_proteina(proteina) *
                 factor_trh(trh)
    eficiencia = clamp(eficiencia, 0.20, 1.20)
    biogas_dia = est_dia * COEF_BIOGAS_BASE * eficiencia
    return biogas_dia * 365.0
end

# ============================================================================
# CAPEX Y OPEX (coherente con app.py y mexico_reference.py)
# ============================================================================

@inline function capex_subsistema(censo::Int, params::NTuple{3,Float64})
    base, coef, expon = params
    return base + coef * (censo ^ expon)
end

function capex_total(perfil::Perfil, censo::Int, trh::Float64)
    capex_bio = capex_subsistema(censo, perfil.capex_biodig)
    # Factor TRH-CAPEX (idéntico al de calcular_todo en app.py)
    capex_bio *= (trh / 30.0) ^ 0.85
    capex_carc = capex_subsistema(censo, perfil.capex_carcasas)
    capex_iot = capex_subsistema(censo, perfil.capex_iot)
    capex_moto = capex_subsistema(censo, perfil.capex_moto)
    capex_obra = capex_subsistema(censo, perfil.capex_obra)
    total = capex_bio + capex_carc + capex_iot + capex_moto + capex_obra
    return (biodigestor=capex_bio, carcasas=capex_carc, iot=capex_iot,
            moto=capex_moto, obra=capex_obra, total=total)
end

function opex_total(perfil::Perfil, censo::Int, cap, valor_biogas::Float64)
    mant = (cap.biodigestor + cap.moto) * perfil.opex_mant_pct
    base, coef, expon = perfil.opex_mo
    mo = base + coef * (censo ^ expon)
    energia = valor_biogas * perfil.opex_energia_pct
    reactivos = censo * perfil.opex_reactivos
    return mant + mo + energia + reactivos
end

# ============================================================================
# VÍAS DE BIOGÁS — modelo en cascada (idéntico a app.py)
# ============================================================================

function demanda_termica_por_cabeza(perfil_nombre::String)
    # H6: demanda térmica anual de biogás por cabeza (m³/cab/año).
    # Sincronizado con streamlit_app/app.py:demanda_termica_por_cabeza.
    # Traspatio 1.5 (cocina + calefacción artesanal de lechones),
    # Comercial 1.0 (manuales SAGARPA; Cisneros 2008 ~0.9-1.3),
    # Industrial 0.6 (economía de escala térmica, granjas FIRA).
    if occursin("Traspatio", perfil_nombre)
        return 1.5
    elseif occursin("Industrial", perfil_nombre)
        return 0.6
    else
        return 1.0  # Comercial / default
    end
end

function mejor_via_ingreso(biogas_ano::Float64, perfil::Perfil, censo::Int,
                            precio_gas_lp::Float64, precio_kwh::Float64,
                            precio_biometano::Float64, precio_venta_red::Float64,
                            capex_base::Float64)
    dem_per_cab = demanda_termica_por_cabeza(perfil.nombre)
    dem_term = min(censo * dem_per_cab, biogas_ano)
    exced = max(0.0, biogas_ano - dem_term)
    ing_term = dem_term * BIOGAS_KG_LP * precio_gas_lp

    mejor_ing = 0.0
    mejor_capex_extra = 0.0
    mejor_vpn = -Inf
    for via in perfil.vias
        ing = 0.0
        capex_extra = 0.0
        if via == "termico"
            ing = ing_term
            # Antorcha externa en Traspatio (sincronizado con app.py).
            if occursin("Traspatio", perfil.nombre)
                capex_extra = 5_000.0
            end
        elseif via == "electrico"
            ing = ing_term + exced * BIOGAS_KWH_ELECTRICO * precio_kwh
        elseif via == "red"
            ing = ing_term + exced * BIOGAS_KWH_ELECTRICO * precio_venta_red
            capex_extra = 85_000.0
        elseif via == "biometano"
            ing = ing_term + exced * BIOGAS_KG_BIOMETANO * precio_biometano
            capex_extra = 1_800_000.0
        end
        # VPN simplificado a 10 años con r=10%
        capex_v = capex_base + capex_extra
        # Suma geométrica de flujos descontados
        vpn = -capex_v
        for t in 1:10
            vpn += ing / (1.10 ^ t)
        end
        if vpn > mejor_vpn
            mejor_vpn = vpn
            mejor_ing = ing
            mejor_capex_extra = capex_extra
        end
    end
    return (ingreso=mejor_ing, capex_extra=mejor_capex_extra)
end

@inline function factor_logistica(km::Float64)
    km <= 30.0 && return 1.0
    km <= 80.0 && return max(0.30, 1.0 - (km - 30.0) * 0.012)
    return 0.20
end

# ============================================================================
# CÁLCULO COMPLETO PARA UNA COMBINACIÓN (fibra, TRH, temp)
# ============================================================================

function evaluar_combinacion(perfil::Perfil, censo::Int, fibra::Float64,
                              proteina::Float64, trh::Float64, temp::Float64,
                              precio_gas_lp::Float64, precio_kwh::Float64,
                              precio_biol::Float64, precio_bono::Float64,
                              precio_biometano::Float64,
                              precio_venta_red::Float64, distancia_km::Float64)
    biogas = biogas_anual_m3(censo, temp, fibra, proteina, trh)
    cap = capex_total(perfil, censo, trh)

    # Biol e ingresos
    est_dia = estiercol_potencial_dia(censo)
    biol_ano_m3 = est_dia * 0.83 * 4.0 * 365.0 / 1000.0
    f_log = factor_logistica(distancia_km)
    ingreso_biol = biol_ano_m3 * precio_biol * f_log

    # Bonos
    ch4 = biogas * 0.60 * 0.717
    co2eq = ch4 * 28.0 / 1000.0
    ingreso_bonos = co2eq * precio_bono

    # Mejor vía de biogás
    via = mejor_via_ingreso(biogas, perfil, censo, precio_gas_lp,
                             precio_kwh, precio_biometano,
                             precio_venta_red, cap.total)

    # OPEX (necesita una estimación del valor del biogás)
    valor_biogas = biogas * BIOGAS_KG_LP * precio_gas_lp
    opex = opex_total(perfil, censo, cap, valor_biogas)

    capex_efectivo = cap.total + via.capex_extra
    beneficio = via.ingreso + ingreso_biol + ingreso_bonos - opex
    roi = (beneficio * 10.0 - capex_efectivo) / capex_efectivo * 100.0

    return (fibra=fibra, trh=trh, temp=temp,
            biogas=biogas, beneficio=beneficio, roi=roi)
end

# ============================================================================
# BARRIDO COMPLETO
# ============================================================================

function barrido_completo(perfil_nombre::String, censo::Int,
                           temp_estado::Float64, proteina::Float64,
                           precio_gas_lp::Float64, precio_kwh::Float64,
                           precio_biol::Float64, precio_bono::Float64,
                           precio_biometano::Float64,
                           precio_venta_red::Float64, distancia_km::Float64)
    perfil = get(PERFILES, perfil_nombre, PERFILES["Comercial"])

    # Grids del barrido (idénticas a las del app.py)
    fibras = collect(4.0:0.5:8.0)
    trh_max = perfil_nombre == "Traspatio" ? 35 :
              perfil_nombre == "Comercial" ? 40 : 45
    trhs = collect(Float64, 25:5:(trh_max + 5))
    temps = unique([temp_estado, min(33.0, temp_estado + 4.0), 33.0])
    sort!(temps)

    # El barrido: nada de allocaciones por iteración
    best_biogas_val = -Inf
    best_biogas_res = (fibra=0.0, trh=0.0, temp=0.0, biogas=0.0, beneficio=0.0, roi=0.0)
    best_dinero_val = -Inf
    best_dinero_res = best_biogas_res

    n_combos = 0
    @inbounds for fb in fibras
        for th in trhs
            for tp in temps
                r = evaluar_combinacion(
                    perfil, censo, fb, proteina, th, tp,
                    precio_gas_lp, precio_kwh, precio_biol, precio_bono,
                    precio_biometano, precio_venta_red, distancia_km
                )
                n_combos += 1
                if r.biogas > best_biogas_val
                    best_biogas_val = r.biogas
                    best_biogas_res = r
                end
                if r.beneficio > best_dinero_val
                    best_dinero_val = r.beneficio
                    best_dinero_res = r
                end
            end
        end
    end

    divergen = (best_biogas_res.fibra != best_dinero_res.fibra ||
                best_biogas_res.trh != best_dinero_res.trh ||
                best_biogas_res.temp != best_dinero_res.temp)

    return (max_biogas=best_biogas_res, max_ganancia=best_dinero_res,
            n_combinaciones=n_combos, divergen=divergen)
end

# ============================================================================
# INTERFAZ JSON (stdin -> stdout)
# ============================================================================

function tup2dict(t)
    Dict("fibra" => t.fibra, "trh" => t.trh, "temp" => t.temp,
         "biogas" => t.biogas, "beneficio" => t.beneficio, "roi" => t.roi)
end

function main()
    # Leer JSON de stdin
    input = JSON.parse(read(stdin, String))

    perfil = get(input, "perfil", "Comercial")
    censo = Int(input["censo"])
    temp_estado = Float64(input["temp_estado"])
    proteina = Float64(get(input, "proteina", 18.0))
    precio_gas_lp = Float64(input["precio_gas_lp"])
    precio_kwh = Float64(input["precio_kwh"])
    precio_biol = Float64(input["precio_biol"])
    precio_bono = Float64(get(input, "precio_bono", 200.0))
    precio_biometano = Float64(get(input, "precio_biometano", 16.0))
    precio_venta_red = Float64(get(input, "precio_venta_red", 1.20))
    distancia_km = Float64(get(input, "distancia_km", 25.0))

    # Warm-up + medición
    t0 = time_ns()
    res = barrido_completo(perfil, censo, temp_estado, proteina,
                            precio_gas_lp, precio_kwh, precio_biol,
                            precio_bono, precio_biometano, precio_venta_red,
                            distancia_km)
    elapsed_ms = (time_ns() - t0) / 1e6

    out = Dict(
        "max_biogas" => tup2dict(res.max_biogas),
        "max_ganancia" => tup2dict(res.max_ganancia),
        "n_combinaciones" => res.n_combinaciones,
        "divergen" => res.divergen,
        "tiempo_ms" => elapsed_ms,
        "lenguaje" => "julia",
        "version_julia" => string(VERSION),
    )
    println(JSON.json(out))
end

# Ejecutar solo si se llama como script
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
