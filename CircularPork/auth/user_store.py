"""user_store.py — Persistencia de datos por usuario en CircularPork.

Cada usuario tiene un archivo JSON en auth/user_data/{username}.json
que almacena:
  - Sus últimos parámetros del sidebar (estado, censo, etc.)
  - Su historial de aceptaciones del aviso de privacidad
  - Metadatos de su serie temporal SARIMA (si la subió)

El almacenamiento es local (archivo JSON por usuario). En producción
esto se reemplazaría por una base de datos (PostgreSQL, Firestore, etc.),
pero para el proyecto académico el JSON es suficiente y auditable.
"""
from __future__ import annotations
import json
import os
from datetime import datetime
from pathlib import Path

# Ruta base al directorio de datos de usuario.
# Se resuelve relativa a la ubicación de este módulo (auth/).
_BASE = Path(__file__).resolve().parent / "user_data"
_BASE.mkdir(parents=True, exist_ok=True)


def _ruta(username: str) -> Path:
    """Devuelve la ruta del JSON de un usuario (sanitiza el nombre)."""
    safe = "".join(c for c in username if c.isalnum() or c in "-_")
    return _BASE / f"{safe}.json"


def cargar(username: str) -> dict:
    """Carga el perfil del usuario. Devuelve dict vacío si no existe."""
    ruta = _ruta(username)
    if not ruta.exists():
        return {}
    try:
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def guardar(username: str, datos: dict) -> bool:
    """Guarda (sobrescribe) el perfil completo del usuario."""
    try:
        with open(_ruta(username), "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2, default=str)
        return True
    except OSError:
        return False


def actualizar(username: str, parcial: dict) -> bool:
    """Actualiza solo las claves indicadas sin borrar el resto."""
    datos = cargar(username)
    datos.update(parcial)
    return guardar(username, datos)


def registrar_consentimiento(username: str, version: str, opciones: dict) -> None:
    """Registra el timestamp y las opciones del aviso de privacidad aceptado."""
    datos = cargar(username)
    historial = datos.get("consentimientos", [])
    historial.append({
        "timestamp": datetime.now().isoformat(),
        "version_aviso": version,
        "opciones": opciones,
    })
    datos["consentimientos"] = historial[-10:]   # conservar últimos 10
    datos["ultimo_consentimiento"] = historial[-1]
    guardar(username, datos)


def obtener_params(username: str) -> dict:
    """Devuelve los últimos parámetros guardados del sidebar."""
    return cargar(username).get("params_sidebar", {})


def guardar_params(username: str, params: dict) -> None:
    """Persiste los parámetros del sidebar para la próxima sesión."""
    actualizar(username, {"params_sidebar": params,
                           "ultima_sesion": datetime.now().isoformat()})


def listar_usuarios_con_datos() -> list[dict]:
    """Lista todos los usuarios que tienen datos guardados (para admin)."""
    resultado = []
    for archivo in _BASE.glob("*.json"):
        datos = cargar(archivo.stem)
        resultado.append({
            "username": archivo.stem,
            "ultima_sesion": datos.get("ultima_sesion", "—"),
            "tiene_params": "params_sidebar" in datos,
            "n_consentimientos": len(datos.get("consentimientos", [])),
        })
    return sorted(resultado, key=lambda x: x["ultima_sesion"], reverse=True)
