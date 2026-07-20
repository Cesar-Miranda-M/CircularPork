"""user_data.py — Gestión de datos persistentes por usuario.

Cada usuario tiene su propio subdirectorio en data/usuarios/{username}/.
Dentro se guardan:
  - perfil.json       : última configuración de la granja (sliders)
  - mediciones.csv    : mediciones reales subidas en "Mis Datos"
  - sarima_serie.csv  : serie temporal histórica para SARIMA
  - historial.json    : historial de cálculos (últimas 30 consultas)

Esto garantiza que ningún usuario vea ni modifique los datos de otro.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Directorio raíz de datos de usuarios
# Se resuelve relativo al directorio de este módulo (src/).
# ---------------------------------------------------------------------------
_SRC_DIR   = Path(__file__).resolve().parent
BASE_DIR   = _SRC_DIR.parent
USERS_DIR  = BASE_DIR / "data" / "usuarios"


def user_dir(username: str) -> Path:
    """Devuelve (y crea si no existe) el directorio del usuario."""
    d = USERS_DIR / username
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# PERFIL / CONFIGURACIÓN DE GRANJA
# ---------------------------------------------------------------------------

def guardar_perfil(username: str, params: dict) -> None:
    """Guarda los parámetros actuales de la granja del usuario."""
    p = user_dir(username) / "perfil.json"
    datos = {
        "ultima_actualizacion": datetime.now().isoformat(timespec="seconds"),
        "params": params,
    }
    p.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")


def cargar_perfil(username: str) -> Optional[dict]:
    """Carga el último perfil guardado. Devuelve None si no existe."""
    p = user_dir(username) / "perfil.json"
    if not p.exists():
        return None
    try:
        datos = json.loads(p.read_text(encoding="utf-8"))
        return datos.get("params")
    except Exception:
        return None


def fecha_perfil(username: str) -> Optional[str]:
    """Devuelve la fecha de la última actualización del perfil."""
    p = user_dir(username) / "perfil.json"
    if not p.exists():
        return None
    try:
        datos = json.loads(p.read_text(encoding="utf-8"))
        return datos.get("ultima_actualizacion")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# MEDICIONES REALES (CSV subido en "Mis Datos")
# ---------------------------------------------------------------------------

def guardar_mediciones(username: str, df: pd.DataFrame) -> None:
    """Guarda el DataFrame de mediciones reales del usuario."""
    ruta = user_dir(username) / "mediciones.csv"
    df.to_csv(ruta, index=False, encoding="utf-8")


def cargar_mediciones(username: str):
    """Carga las mediciones guardadas del usuario.

    Devuelve siempre un tuple (DataFrame, metadata_dict).
    Si no existe el archivo devuelve (None, None) — nunca None solo,
    para que el caller pueda hacer: df, meta = ud.cargar_mediciones(u)
    """
    ruta = user_dir(username) / "mediciones.csv"
    meta_ruta = user_dir(username) / "mediciones_meta.json"
    if not ruta.exists():
        return None, None
    try:
        df = pd.read_csv(ruta, encoding="utf-8")
        meta = {}
        if meta_ruta.exists():
            try:
                import json
                meta = json.loads(meta_ruta.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        return df, meta
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# SERIE TEMPORAL SARIMA
# ---------------------------------------------------------------------------

def guardar_serie_sarima(username: str, serie: pd.Series) -> None:
    """Guarda la serie temporal histórica de biogás del usuario."""
    ruta = user_dir(username) / "sarima_serie.csv"
    df = serie.reset_index()
    df.columns = ["fecha", "biogas_m3_mes"]
    df.to_csv(ruta, index=False, encoding="utf-8")


def cargar_serie_sarima(username: str) -> Optional[pd.Series]:
    """Carga la serie temporal guardada. Devuelve None si no existe."""
    ruta = user_dir(username) / "sarima_serie.csv"
    if not ruta.exists():
        return None
    try:
        df = pd.read_csv(ruta, encoding="utf-8", parse_dates=["fecha"])
        serie = pd.Series(df["biogas_m3_mes"].values,
                          index=pd.DatetimeIndex(df["fecha"]),
                          name="biogas_m3_mes")
        return serie
    except Exception:
        return None


# ---------------------------------------------------------------------------
# HISTORIAL DE CÁLCULOS
# ---------------------------------------------------------------------------

_MAX_HISTORIAL = 30

def registrar_calculo(username: str, params: dict, resultado: dict) -> None:
    """Agrega una entrada al historial de cálculos del usuario (máx 30)."""
    ruta = user_dir(username) / "historial.json"
    historial = []
    if ruta.exists():
        try:
            historial = json.loads(ruta.read_text(encoding="utf-8"))
        except Exception:
            historial = []

    entrada = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "censo": params.get("censo_total"),
        "estado": params.get("estado"),
        "perfil": resultado.get("perfil_nombre", ""),
        "beneficio": round(resultado.get("beneficio", 0), 0),
        "roi_10": round(resultado.get("roi_10", 0), 1),
        "payback": round(resultado.get("payback", 99), 1),
        "biogas_ano": round(resultado.get("biogas_ano", 0), 0),
    }
    historial.insert(0, entrada)
    historial = historial[:_MAX_HISTORIAL]
    ruta.write_text(json.dumps(historial, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def cargar_historial(username: str) -> list[dict]:
    """Carga el historial de cálculos del usuario."""
    ruta = user_dir(username) / "historial.json"
    if not ruta.exists():
        return []
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except Exception:
        return []


# ---------------------------------------------------------------------------
# UTILIDADES
# ---------------------------------------------------------------------------

def listar_archivos_usuario(username: str) -> dict[str, Any]:
    """Devuelve un resumen de los archivos guardados del usuario."""
    d = user_dir(username)
    resumen = {}
    for nombre in ["perfil.json", "mediciones.csv",
                   "sarima_serie.csv", "historial.json"]:
        ruta = d / nombre
        if ruta.exists():
            stat = ruta.stat()
            resumen[nombre] = {
                "existe": True,
                "tamanio_kb": round(stat.st_size / 1024, 1),
                "modificado": datetime.fromtimestamp(
                    stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            }
        else:
            resumen[nombre] = {"existe": False}
    return resumen


def borrar_datos_usuario(username: str) -> None:
    """Elimina todos los datos guardados del usuario (excepto el directorio)."""
    d = user_dir(username)
    for nombre in ["perfil.json", "mediciones.csv",
                   "sarima_serie.csv", "historial.json",
                   "privacy.json"]:
        ruta = d / nombre
        if ruta.exists():
            ruta.unlink()


# ─────────────────────────────────────────────────────────────────────────────
# Aviso de privacidad por usuario
# ─────────────────────────────────────────────────────────────────────────────

def privacidad_aceptada(username: str) -> bool:
    """True si este usuario ya aceptó el aviso de privacidad (persiste entre sesiones)."""
    f = user_dir(username) / "privacy.json"
    if not f.exists():
        return False
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        return bool(d.get("aceptado", False))
    except Exception:
        return False


def registrar_aceptacion(username: str, version: str, opciones: dict) -> None:
    """Guarda la aceptación del aviso con timestamp, versión y casillas elegidas."""
    f = user_dir(username) / "privacy.json"
    f.write_text(json.dumps({
        "aceptado":  True,
        "version":   version,
        "timestamp": datetime.now().isoformat(),
        "opciones":  opciones,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def revocar_consentimiento(username: str) -> None:
    """Elimina el registro de aceptación; el gate de privacidad aparecerá de nuevo."""
    f = user_dir(username) / "privacy.json"
    if f.exists():
        f.unlink()
