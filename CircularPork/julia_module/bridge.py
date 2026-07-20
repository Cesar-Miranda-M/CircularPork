"""
CircularPork — Bridge Python ↔ Julia
======================================

Invoca el módulo Julia `barrido_recetas.jl` desde Python pasando los
parámetros por JSON en stdin y leyendo el resultado por stdout.

Si Julia no está disponible (no instalado, primera vez sin paquete JSON,
o cualquier error), retorna `None` y el dashboard usa el cálculo Python
como fallback transparente.

Esto es un módulo de DEMOSTRACIÓN de portabilidad multilenguaje:
- El motor principal sigue siendo Python.
- Julia se usa para acelerar el barrido numérico de la pestaña
  "Configuración óptima".
- Si Julia está instalado, el dashboard lo aprovecha automáticamente.
- Si no, todo sigue funcionando en Python sin cambios.
"""

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional


JULIA_SCRIPT = Path(__file__).resolve().parent / "barrido_recetas.jl"


def julia_disponible() -> bool:
    """¿Está Julia instalado y en el PATH?"""
    return shutil.which("julia") is not None


def info_julia() -> Optional[str]:
    """Versión de Julia o None si no está disponible."""
    if not julia_disponible():
        return None
    try:
        out = subprocess.run(
            ["julia", "--version"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip()
    except Exception:
        return None


def barrido_julia(perfil: str, censo: int, temp_estado: float,
                  precio_gas_lp: float, precio_kwh: float,
                  precio_biol: float,
                  precio_bono: float = 200.0,
                  precio_biometano: float = 16.0,
                  precio_venta_red: float = 1.20,
                  distancia_km: float = 25.0,
                  proteina: float = 18.0,
                  timeout_s: int = 60) -> Optional[dict]:
    """
    Ejecuta el barrido en Julia. Devuelve un dict con:
      - max_biogas:   {fibra, trh, temp, biogas, beneficio, roi}
      - max_ganancia: {fibra, trh, temp, biogas, beneficio, roi}
      - tiempo_ms, n_combinaciones, divergen
      - lenguaje: "julia"
      - tiempo_total_ms: incluye overhead de subprocess (medido en Python)

    Si algo falla (Julia no instalado, error de ejecución, timeout, JSON
    mal formado), devuelve None y el caller debe usar la versión Python.
    """
    if not julia_disponible():
        return None
    if not JULIA_SCRIPT.exists():
        return None

    # Normalizamos el nombre del perfil al que entiende el script Julia
    # (acepta "Comercial / PyME" pero internamente usa "Comercial")
    perfil_norm = perfil.split("/")[0].strip()

    payload = {
        "perfil": perfil_norm,
        "censo": int(censo),
        "temp_estado": float(temp_estado),
        "proteina": float(proteina),
        "precio_gas_lp": float(precio_gas_lp),
        "precio_kwh": float(precio_kwh),
        "precio_biol": float(precio_biol),
        "precio_bono": float(precio_bono),
        "precio_biometano": float(precio_biometano),
        "precio_venta_red": float(precio_venta_red),
        "distancia_km": float(distancia_km),
    }

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            ["julia", "--startup-file=no", str(JULIA_SCRIPT)],
            input=json.dumps(payload),
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None
    except Exception:
        return None
    elapsed = (time.perf_counter() - t0) * 1000.0

    if proc.returncode != 0:
        # El error de Julia se imprime en stderr; lo guardamos para debug
        # pero retornamos None para que el caller use Python.
        return None

    try:
        # Julia puede imprimir warnings antes del JSON; tomamos la última línea
        last_line = proc.stdout.strip().split("\n")[-1]
        result = json.loads(last_line)
    except (json.JSONDecodeError, IndexError):
        return None

    result["tiempo_total_ms"] = elapsed
    return result


# ===========================================================================
# Modo CLI para benchmark manual:
#   python bridge.py
# ===========================================================================
if __name__ == "__main__":
    print("=== CircularPork Bridge Julia ===")
    info = info_julia()
    if info is None:
        print("Julia NO está disponible en el PATH.")
        print("Para activar el módulo Julia:")
        print("  1. Instalar Julia (https://julialang.org/downloads/)")
        print("  2. Desde Julia REPL: using Pkg; Pkg.add(\"JSON\")")
        print("  3. Reiniciar el dashboard.")
        raise SystemExit(0)

    print(f"Julia detectado: {info}")
    print("\nEjecutando barrido de prueba (granja Traspatio 150 cab.)...")
    r = barrido_julia(
        perfil="Traspatio", censo=150, temp_estado=20.5,
        precio_gas_lp=23.5, precio_kwh=3.05, precio_biol=125.0,
    )
    if r is None:
        print("Falló la ejecución de Julia. Revisa que JSON.jl esté instalado.")
        raise SystemExit(1)

    print(f"  Combinaciones evaluadas: {r['n_combinaciones']}")
    print(f"  Tiempo Julia (cómputo):  {r['tiempo_ms']:.1f} ms")
    print(f"  Tiempo total (subprocess): {r['tiempo_total_ms']:.1f} ms")
    print(f"  ¿Las dos recetas divergen? {r['divergen']}")
    print("\n  Receta de MÁXIMO BIOGÁS:")
    mb = r["max_biogas"]
    print(f"    fibra={mb['fibra']:.1f}%  TRH={mb['trh']:.0f}d  "
          f"temp={mb['temp']:.0f}°C  "
          f"→ {mb['biogas']:,.0f} m³  ROI {mb['roi']:.0f}%")
    print("  Receta de MÁXIMA GANANCIA:")
    mg = r["max_ganancia"]
    print(f"    fibra={mg['fibra']:.1f}%  TRH={mg['trh']:.0f}d  "
          f"temp={mg['temp']:.0f}°C  "
          f"→ {mg['biogas']:,.0f} m³  ROI {mg['roi']:.0f}%")
