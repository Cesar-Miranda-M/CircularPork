"""user_storage.py — Gestión de datos persistentes por usuario.

Cada usuario tiene su propio directorio en config/user_data/<username>/
con los siguientes archivos:

  profile.json        → parámetros guardados del dashboard (estado, censo, etc.)
  privacy.json        → registro de aceptación del aviso de privacidad
  mediciones.csv      → CSV de mediciones reales subido por el usuario
  sarima_series.csv   → serie temporal SARIMA generada/subida

De esta forma, cuando dos usuarios distintos abren el dashboard,
cada uno ve SOLO sus propios datos.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

# Directorio raíz de datos de usuario, relativo a este archivo
_BASE_DIR = Path(__file__).resolve().parent.parent / "config" / "user_data"


def _dir(username: str) -> Path:
    """Devuelve (y crea si no existe) el directorio del usuario."""
    d = _BASE_DIR / username
    d.mkdir(parents=True, exist_ok=True)
    return d


# ─────────────────────────────────────────────────────────────────────────────
# Perfil y parámetros del dashboard
# ─────────────────────────────────────────────────────────────────────────────

def cargar_perfil(username: str) -> dict:
    """Carga los parámetros guardados del usuario. Devuelve {} si no existen."""
    f = _dir(username) / "profile.json"
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def guardar_perfil(username: str, params: dict) -> None:
    """Guarda los parámetros del dashboard del usuario."""
    f = _dir(username) / "profile.json"
    data = {**params, "_actualizado": datetime.now().isoformat()}
    f.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Registro de aceptación del aviso de privacidad
# ─────────────────────────────────────────────────────────────────────────────

def privacidad_aceptada(username: str) -> bool:
    """True si este usuario ya aceptó el aviso de privacidad."""
    f = _dir(username) / "privacy.json"
    if f.exists():
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            return bool(d.get("aceptado", False))
        except Exception:
            return False
    return False


def registrar_aceptacion(username: str, version: str, opciones: dict) -> None:
    """Guarda la aceptación del aviso de privacidad con timestamp."""
    f = _dir(username) / "privacy.json"
    f.write_text(json.dumps({
        "aceptado":   True,
        "version":    version,
        "timestamp":  datetime.now().isoformat(),
        "opciones":   opciones,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def revocar_consentimiento(username: str) -> None:
    """Elimina el registro de aceptación del usuario."""
    f = _dir(username) / "privacy.json"
    if f.exists():
        f.unlink()


# ─────────────────────────────────────────────────────────────────────────────
# Mediciones reales (CSV de Mis Datos)
# ─────────────────────────────────────────────────────────────────────────────

def guardar_mediciones(username: str, contenido_bytes: bytes,
                       nombre_archivo: str) -> Path:
    """Guarda el CSV de mediciones subido por el usuario."""
    import hashlib
    d = _dir(username)
    dest = d / "mediciones.csv"
    dest.write_bytes(contenido_bytes)
    # Guardar metadata del archivo
    meta = d / "mediciones_meta.json"
    meta.write_text(json.dumps({
        "nombre_original": nombre_archivo,
        "bytes":           len(contenido_bytes),
        "sha256":          hashlib.sha256(contenido_bytes).hexdigest()[:12],
        "subido":          datetime.now().isoformat(),
    }, indent=2), encoding="utf-8")
    return dest


def cargar_mediciones(username: str):
    """Devuelve (DataFrame, metadata_dict) o (None, None) si no hay CSV."""
    import pandas as pd
    f = _dir(username) / "mediciones.csv"
    meta_f = _dir(username) / "mediciones_meta.json"
    if not f.exists():
        return None, None
    try:
        df = pd.read_csv(f)
        meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
        return df, meta
    except Exception:
        return None, None


def tiene_mediciones(username: str) -> bool:
    return (_dir(username) / "mediciones.csv").exists()


# ─────────────────────────────────────────────────────────────────────────────
# Resumen de sesión para el header
# ─────────────────────────────────────────────────────────────────────────────

def resumen_sesion(username: str, user_info: dict) -> dict:
    """Devuelve un dict con la información a mostrar en el header."""
    perfil = cargar_perfil(username)
    mediciones = tiene_mediciones(username)
    return {
        "username":      username,
        "nombre":        user_info.get("name", username),
        "granja":        user_info.get("granja", "—"),
        "estado":        perfil.get("estado", user_info.get("estado", "—")),
        "tiene_csv":     mediciones,
        "ultimo_acceso": datetime.now().strftime("%d/%m/%Y %H:%M"),
    }
