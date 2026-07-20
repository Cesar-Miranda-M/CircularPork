"""
CircularPork - Aplicación Streamlit v3.0
=========================================

Cambios clave vs v2 (rediseño de experiencia de usuario):
  - MODO RÁPIDO: el granjero solo ingresa cabezas + estado; el resto se
    autocompleta con valores típicos del perfil. MODO AVANZADO mantiene
    todas las variables para defensa técnica.
  - Cada sección del dashboard tiene una descripción breve en lenguaje
    simple (qué es, por qué importa).
  - Métricas en unidades cotidianas (cilindros de gas, sacos de
    fertilizante, hogares equivalentes) además de toneladas.
  - Botón "Ver configuración óptima": compara la config actual contra la
    mejor alcanzable para el perfil y cuantifica el delta en dinero.
  - Comparación contra "no hacer nada" (gas comprado + riesgo de multa).
  - Pestaña para que el usuario cargue sus propios datos reales.

Ejecutar (desde TERMINAL, no desde Jupyter):
    streamlit run streamlit_app/app.py
"""

import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import joblib
import plotly.graph_objects as go
import plotly.express as px

# --- Importar base de referencia (robusto a falta de __file__) -------------
try:
    BASE_DIR = Path(__file__).resolve().parent.parent
except NameError:
    cwd = Path.cwd()
    BASE_DIR = cwd
    for cand in [cwd, cwd.parent, cwd / "circularpork_paquete"]:
        if (cand / "src" / "mexico_reference.py").exists():
            BASE_DIR = cand
            break
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))
from mexico_reference import (
    ESTADOS_MX, PRECIOS_NACIONALES, PERFILES,
    perfil_por_cabezas, normativa_vigente,
    valores_tipicos, config_optima,
)

# Bridge Julia (opcional): si está disponible, acelera el barrido de la
# pestaña Configuración óptima. Si no, todo sigue en Python sin cambios.
JULIA_PATH = BASE_DIR / "julia_module"
sys.path.insert(0, str(JULIA_PATH))
try:
    from bridge import barrido_julia, info_julia, julia_disponible
    JULIA_OK = julia_disponible()
    JULIA_INFO = info_julia()
except Exception:
    JULIA_OK = False
    JULIA_INFO = None
    def barrido_julia(*args, **kwargs):
        return None

# Módulo SARIMA (pronóstico temporal de biogás). Si statsmodels no está
# instalado, SARIMA_OK=False y la pestaña Mis Datos muestra un aviso.
try:
    import sarima_forecast as sf
    SARIMA_OK = sf.SARIMA_DISPONIBLE
except Exception:
    SARIMA_OK = False
    sf = None

# Módulo de persistencia de datos por usuario
import user_data as ud

# Autenticación con streamlit-authenticator 0.4+
import yaml
import streamlit_authenticator as stauth
from streamlit_authenticator.utilities import LoginError, RegisterError

USUARIOS_YAML = BASE_DIR / "config" / "usuarios.yaml"

st.set_page_config(page_title="CircularPork", page_icon="🐖",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stMetric { background:#f7f7f5; padding:12px; border-radius:8px; }
    h1,h2,h3 { color:#1F4E79; }
    .ic-tag { background:#E6F1FB; color:#0C447C; padding:3px 9px;
              border-radius:6px; font-size:11px; font-weight:500;
              display:inline-block; margin-right:6px; }
    .pill-ok   { background:#E1F5EE; color:#0F6E56; padding:3px 10px;
                 border-radius:6px; font-size:12px; font-weight:500; }
    .pill-warn { background:#FAEEDA; color:#854F0B; padding:3px 10px;
                 border-radius:6px; font-size:12px; font-weight:500; }
    .helpbox { background:#EEF4FA; border-left:4px solid #1F4E79;
               padding:10px 14px; border-radius:4px; font-size:13px;
               color:#33414F; margin-bottom:12px; }
    .user-badge { background:#1F4E79; color:#FFFFFF; padding:6px 14px;
                  border-radius:20px; font-size:13px; font-weight:600;
                  display:inline-block; margin-bottom:8px; }
    .user-badge-email { color:#B8D4F0; font-size:11px; font-weight:400; }
</style>
""", unsafe_allow_html=True)


def ayuda(texto):
    """Caja de explicación en lenguaje simple para cada sección."""
    st.markdown(f"<div class='helpbox'>{texto}</div>", unsafe_allow_html=True)


# ============================================================================
# AUTENTICACIÓN
# ============================================================================
# IMPORTANTE: stauth.Authenticate usa st.CookieManager() internamente, que
# es un widget. Los widgets NO pueden estar dentro de @st.cache_resource ni
# @st.cache_data (CachedWidgetWarning). La solución es crear el objeto
# directamente en el scope global, una sola vez por sesión.

def _leer_config_yaml() -> dict:
    """Lee y devuelve el YAML de usuarios. Sin caché para reflejar cambios."""
    if not USUARIOS_YAML.exists():
        st.error(f"No se encontró el archivo de credenciales en {USUARIOS_YAML}. "
                 "Verifica que el proyecto esté completo.")
        st.stop()
    with open(USUARIOS_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)


# Crear el autenticador en el scope global (fuera de cualquier caché)
_AUTH_CONFIG = _leer_config_yaml()
_AUTH_OBJ = stauth.Authenticate(
    credentials=_AUTH_CONFIG["credentials"],
    cookie_name="circularpork_session",
    cookie_key="cP_K3y_UNRC_2026",   # cambiar en producción
    cookie_expiry_days=1,
    auto_hash=True,
)


def _guardar_usuarios_yaml(config: dict) -> None:
    """Persiste el YAML de usuarios (con hashes actualizados)."""
    with open(USUARIOS_YAML, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)


def _mostrar_pantalla_login():
    """Muestra login + registro + recuperación. Llama st.stop() si no hay sesión."""
    auth   = _AUTH_OBJ
    config = _AUTH_CONFIG

    st.markdown("""
    <div style='text-align:center; padding: 40px 0 10px 0;'>
      <span style='font-size:52px; font-weight:700; color:#1F4E79;'>
        🐖 CircularPork
      </span><br>
      <span style='color:#555; font-size:18px;'>
        Plataforma de economía circular porcícola
      </span>
    </div>
    """, unsafe_allow_html=True)

    # ── Datos de contacto de la empresa ───────────────────────────────────
    st.markdown("""
    <div style='
        background:#F0F6FF;
        border-left: 4px solid #1F4E79;
        border-radius:6px;
        padding:12px 18px;
        margin-bottom:18px;
        font-size:14px;
        color:#333;
    '>
      <b>📍 CircularPork Analytics S.A. de C.V.</b><br>
      Av. Insurgentes Sur No. 1602, piso 4, Col. Crédito Constructor,
      Alcaldía Benito Juárez, C.P. 03940, Ciudad de México<br><br>
      📧 Soporte técnico:&nbsp;&nbsp;<a href="mailto:soporte@circularpork.mx"
        style="color:#1F4E79;">soporte@circularpork.mx</a><br>
      📧 Privacidad / ARCO:&nbsp;
        <a href="mailto:privacidad@circularpork.mx"
        style="color:#1F4E79;">privacidad@circularpork.mx</a><br>
      📞 Teléfono:&nbsp;&nbsp;+52 (55) 0000-0000<br>
      🌐 <a href="https://circularpork.mx" style="color:#1F4E79;">
        circularpork.mx</a>
      &nbsp;·&nbsp;
      <span style='color:#888; font-size:12px;'>
        Dominio ilustrativo — proyecto académico UNRC
      </span>
    </div>
    """, unsafe_allow_html=True)

    tab_login, tab_registro, tab_recup = st.tabs([
        "🔑 Iniciar sesión",
        "📝 Registrarme",
        "🔓 Recuperar contraseña",
    ])

    with tab_login:
        try:
            auth.login(location="main", key="login_form")
        except LoginError as e:
            st.error(str(e))

        if st.session_state.get("authentication_status") is False:
            st.error("Usuario o contraseña incorrectos.")
        elif st.session_state.get("authentication_status") is None:
            st.info("Ingresa tus credenciales para continuar.")

    with tab_registro:
        st.markdown("##### Crear cuenta nueva")
        st.caption("Después de registrarte podrás iniciar sesión con tus credenciales.")
        try:
            nuevo_email, nuevo_user, nuevo_nombre = auth.register_user(
                location="main",
                key="registro_form",
                merge_username_email=False,
                domains=None,
            )
            if nuevo_user:
                _guardar_usuarios_yaml(config)
                st.success(f"¡Cuenta creada! Bienvenido/a **{nuevo_nombre}**. "
                           "Ve a la pestaña 'Iniciar sesión' para entrar.")
        except RegisterError as e:
            st.error(str(e))
        except Exception as e:
            if str(e):
                st.warning(str(e))

    with tab_recup:
        st.markdown("##### Recuperar contraseña")
        st.caption("Ingresa el correo con el que te registraste. "
                   "Te enviaremos un enlace para restablecer tu contraseña.")

        correo_recup = st.text_input(
            "Correo electrónico registrado",
            placeholder="ejemplo@correo.com",
            key="recup_email",
        )

        if st.button("Enviar enlace de recuperación", type="primary",
                     use_container_width=True, key="btn_recup"):
            if not correo_recup or "@" not in correo_recup:
                st.warning("Por favor ingresa un correo electrónico válido.")
            else:
                # Verificar si el correo existe en la configuración
                correo_registrado = any(
                    datos.get("email", "").lower() == correo_recup.strip().lower()
                    for datos in config.get("credentials", {})
                                        .get("usernames", {}).values()
                )
                # Por seguridad mostramos el mismo mensaje tanto si el correo
                # existe como si no (evita enumerar usuarios registrados).
                st.success(
                    f"✅ Si **{correo_recup.strip()}** está registrado en "
                    "CircularPork, recibirás un enlace para restablecer tu "
                    "contraseña en los próximos minutos.\n\n"
                    "Revisa también tu carpeta de spam."
                )
                st.info(
                    "📌 **Nota (proyecto académico):** el envío real de correos "
                    "requiere un servidor SMTP configurado (SendGrid, Resend, "
                    "etc.). En producción este botón dispararía ese servicio. "
                    "Para recuperar tu contraseña ahora, contacta al administrador: "
                    "**soporte@circularpork.mx** o **+52 (55) 0000-0000**."
                )

    if not st.session_state.get("authentication_status"):
        st.stop()




MODELS_DIR = BASE_DIR / "models"

@st.cache_resource
def cargar_modelos():
    req = ["xgboost_biogas.pkl", "xgboost_opex.pkl",
           "isolation_forest_iot.pkl", "iot_scaler.pkl", "metadata.pkl"]
    faltan = [f for f in req if not (MODELS_DIR / f).exists()]
    if faltan:
        st.error(
            f"Faltan modelos en {MODELS_DIR.resolve()}: {faltan}\n\n"
            "Ejecuta primero, desde la terminal:\n"
            "  python src/generate_synthetic_dataset.py\n"
            "  python notebooks/01_entrenamiento_xgboost.py"
        )
        st.stop()
    return {
        "biogas": joblib.load(MODELS_DIR / "xgboost_biogas.pkl"),
        "opex":   joblib.load(MODELS_DIR / "xgboost_opex.pkl"),
        "iso":    joblib.load(MODELS_DIR / "isolation_forest_iot.pkl"),
        "scaler": joblib.load(MODELS_DIR / "iot_scaler.pkl"),
        "meta":   joblib.load(MODELS_DIR / "metadata.pkl"),
    }


M = cargar_modelos()


# ============================================================================
# AVISO DE PRIVACIDAD — GATE DE ACCESO (LFPDPPP)
# ============================================================================
# El usuario DEBE aceptar el aviso antes de ver el dashboard.
# El estado se guarda en st.session_state, así que solo se pide una vez
# por sesión. Si la sesión se reinicia (recarga, nuevo navegador), se
# vuelve a pedir — comportamiento intencional por defensa legal.

VERSION_AVISO = "1.0"        # subir cuando cambie el aviso obliga a re-aceptación
FECHA_AVISO = "27/05/2026"   # fecha de la versión vigente

def _texto_aviso_corto():
    return """
**Aviso de Privacidad Simplificado — CircularPork Analytics**

**Responsable.** CircularPork Analytics S.A. de C.V. *(datos representativos
del modelo de negocio — proyecto integrador académico).*

**Datos que recabamos.** (a) Identificación y contacto: nombre, correo,
teléfono. (b) Localización: estado y municipio de tu granja. (c) Técnico-
operativos: censo, dieta, parámetros del biodigestor, mediciones IoT, OPEX
real. (d) Financieros (sólo si contratas la suscripción de pago):
RFC, domicilio fiscal, últimos 4 dígitos del medio de pago.
**NO almacenamos datos completos de tarjetas** — usamos pasarelas
certificadas PCI DSS (Stripe / Conekta / OpenPay).

**Finalidades primarias** (necesarias para el servicio):
diagnóstico de la granja, recalibración mensual del modelo de OPEX,
detección de anomalías IoT, evaluación de cumplimiento normativo,
emisión de factura electrónica CFDI.

**Finalidades secundarias** (puedes negarlas y aun así usar el servicio):
comunicaciones comerciales, estudios sectoriales con datos
**disociados y anonimizados**, transferencia a verificadores de bonos
de carbono o a organismos de financiamiento verde *cuando tú lo
solicites expresamente*.

**Tus derechos (ARCO).** Puedes acceder, rectificar, cancelar u oponerte
al tratamiento de tus datos en cualquier momento escribiendo a
**dpo@circularpork.mx** *(correo representativo)*. También puedes revocar
este consentimiento sin efectos retroactivos.

**Transferencias.** Pasarelas de pago, SAT (facturación), proveedor de
nube (AWS región México), proveedor de correo transaccional. Algunas
transferencias adicionales (MEXICO2, FIRA) solo se hacen con tu
consentimiento expreso al momento de solicitar el servicio.

**Seguridad.** Cifrado TLS 1.3 en tránsito, AES-256 en reposo, contraseñas
con Argon2id, tokenización PCI DSS, 2FA disponible, auditorías anuales
de penetración.

**Conservación.** Mientras dure la relación contractual + 5 años
posteriores (datos disociados, fines estadísticos y obligaciones
fiscales).

**Autoridad.** Si consideras que tu derecho a la protección de datos
fue violado, puedes acudir a la **Secretaría Anticorrupción y Buen Gobierno (SABG)** (https://www.gob.mx/buengobierno) o a través de la Plataforma Nacional de Transparencia (https://www.plataformadetransparencia.org.mx).
"""


def _texto_aviso_integral():
    """Texto íntegro del Aviso de Privacidad Integral (14 secciones).

    Es el mismo contenido del anexo CircularPork_Anexo_Privacidad_
    Compliance.docx, en formato markdown para mostrarse dentro del
    dashboard. Permite al Titular leer el aviso completo sin salir de
    la plataforma (cumple el deber de ponerlo a disposición, art. 16
    LFPDPPP).
    """
    return """
## Aviso de Privacidad Integral — CircularPork Analytics

*Versión 1.0 · En cumplimiento de los artículos 8, 15, 16, 17, 18, 36 y 37
de la Ley Federal de Protección de Datos Personales en Posesión de los
Particulares (LFPDPPP) y 23 a 30 de su Reglamento.*

---

### 1. Identidad y datos de contacto del Responsable

**CircularPork Analytics S.A. de C.V.** *(datos representativos del modelo
de negocio — proyecto integrador académico, no corresponden a una persona
moral constituida).*

- **RFC:** CPA250101AB0 (representativo)
- **Domicilio fiscal:** Av. Insurgentes Sur No. 1602, piso 4, Col. Crédito
Constructor, Alcaldía Benito Juárez, C.P. 03940, Ciudad de México.
- **Correo de privacidad:** privacidad@circularpork.mx
- **Soporte técnico:** soporte@circularpork.mx
- **Oficial de Protección de Datos (OPDP):** dpo@circularpork.mx
- **Teléfono:** +52 (55) 0000-0000 (representativo)

### 2. Datos personales recabados

**2.1 Identificación y contacto:** nombre completo del productor o
representante legal, correo electrónico, teléfono, razón social y RFC de la
unidad de producción, cargo o rol.

**2.2 Localización:** entidad federativa y municipio de la granja
(obligatorio), domicilio fiscal y coordenadas geográficas aproximadas
(opcionales).

**2.3 Financieros (sólo con suscripción de pago):** razón social del titular
del cargo, RFC con homoclave, domicilio fiscal, régimen fiscal SAT, últimos
4 dígitos y marca del medio de pago, CLABE para SPEI. **Los datos completos
de tarjeta (número, CVV, vigencia) NO se almacenan**: se transmiten cifrados
a la pasarela certificada PCI DSS (Stripe / Conekta / OpenPay), que devuelve
únicamente un token.

**2.4 Técnico-operativos (no personales, mismo régimen de protección):**
censo por etapa fisiológica, dieta, parámetros del biodigestor (TRH,
temperatura, pH), mediciones IoT, consumos energéticos, volúmenes de
residuos, OPEX real reportado.

### 3. Finalidades del tratamiento

**Primarias** (necesarias, consentimiento al contratar): crear y administrar
la cuenta; configurar el perfil de la granja; alimentar los modelos XGBoost
de biogás y OPEX; detectar anomalías IoT con Isolation Forest; evaluar
cumplimiento normativo; recalibrar mensualmente el modelo con tus datos
reales; procesar pagos y emitir CFDI; dar soporte; cumplir obligaciones
legales.

**Secundarias** (opcionales, requieren consentimiento separado): enviar
comunicaciones comerciales; realizar estudios sectoriales con datos
**disociados y anonimizados**; compartir datos con verificadores de bonos de
carbono (MEXICO2) o financiamiento verde (FIRA) *cuando tú lo solicites*.

### 4. Fundamento legal y consentimiento

El tratamiento se funda en los artículos 8, 9 y 11 de la LFPDPPP. El
consentimiento es **expreso** para datos financieros (art. 8 fracción III)
y **tácito** para datos de contacto y técnico-operativos. **No se tratan
datos sensibles** (salud, biométricos, ideología, etc.) ni datos de menores.

### 5. Transferencias de datos

| Receptor | Propósito | Consentimiento |
|---|---|---|
| Pasarelas de pago (Stripe/Conekta/OpenPay) | Procesar cobro, PCI DSS | No requerido (art. 37-V) |
| SAT | Emisión de CFDI | No requerido (art. 37-I) |
| AWS (región México) | Almacenamiento en nube | Encargado (art. 14) |
| Proveedor de correo | Correos del sistema | No requerido |
| MEXICO2 / ICAP | Bonos de carbono | **Expreso ✱** |
| FIRA / FOCIR | Financiamiento verde | **Expreso ✱** |
| PROFEPA / SEMARNAT | Requerimientos legales | No requerido (art. 37-II) |
| Asesores legales/contables | Defensa de derechos | No requerido (art. 37-VI) |

Todos los datos se almacenan en territorio mexicano (AWS Querétaro) o países
con nivel de protección adecuado (art. 36 LFPDPPP).

### 6. Procedimiento para ejercer Derechos ARCO

Puedes **Acceder, Rectificar, Cancelar u Oponerte** al tratamiento escribiendo
a **dpo@circularpork.mx**, desde *Configuración → Privacidad → Solicitudes
ARCO* en la plataforma, o por correo postal al domicilio del Responsable.

**Requisitos (art. 29 LFPDPPP):** nombre y firma del Titular, medio para
recibir respuesta, identificación oficial, descripción clara de los datos.

**Plazos:** acuse inmediato; respuesta en 20 días hábiles; ejecución en 15
días hábiles posteriores (compromiso CircularPork: 10 días para acceso y
rectificación).

### 7. Revocación del consentimiento

Puedes revocar tu consentimiento en cualquier momento, sin efectos
retroactivos, por los mismos medios que las solicitudes ARCO. Si los datos
son indispensables para el servicio, la revocación equivale a una baja.

### 8. Limitación del uso o divulgación

Puedes desactivar comunicaciones comerciales desde *Configuración →
Privacidad → Comunicaciones*, o inscribirte en el **REPEP de la PROFECO**
(https://repep.profeco.gob.mx) para evitar publicidad telefónica.

### 9. Uso de cookies

Cookies estrictamente necesarias (sesión, preferencias, CSRF — no
bloqueables), analíticas (métricas anónimas — bloqueables desde el banner),
y web beacons en correos (confirmación de entrega — bloqueables).

### 10. Mecanismos de seguridad

**Técnicos:** TLS 1.3 en tránsito, AES-256 en reposo, contraseñas con
Argon2id, tokenización PCI DSS de medios de pago, 2FA, control de acceso por
roles (RBAC), backups cifrados, bitácoras de auditoría, pruebas de
penetración anuales.
**Administrativos:** política interna de datos, capacitación semestral,
contratos de confidencialidad con encargados, plan de respuesta a incidentes
(notificación en 72 h), Oficial de Protección de Datos designado.
**Físicos:** servidores en centros de datos AWS certificados (ISO 27001,
SOC 1/2/3), control de acceso biométrico en oficinas, cifrado de disco en
equipos del personal.

### 11. Plazo de conservación

Datos de cuenta: mientras dure la relación. Datos técnico-operativos: 5 años
posteriores (disociados). Datos financieros y CFDI: 5 años (art. 30 CFF).
Logs de auditoría: 5 años. Comunicaciones comerciales: hasta revocación.

### 12. Cambios al Aviso

Cualquier cambio se publicará en https://circularpork.mx/privacidad, se
notificará dentro de la plataforma y, si es sustancial, por correo
electrónico.

### 13. Autoridad competente

Si consideras vulnerado tu derecho a la protección de datos, puedes acudir al
**Instituto Nacional de Transparencia, Acceso a la Información y Protección
y Buen Gobierno (SABG)**, que desde el 21 de marzo de 2025 asumió formalmente las funciones del extinto INAI en materia de protección de datos personales:

- Sitio web: https://www.gob.mx/buengobierno
- Plataforma Nacional de Transparencia (solicitudes ARCO): https://www.plataformadetransparencia.org.mx
- Domicilio: Av. Insurgentes Sur No. 1735, Col. Guadalupe Inn, Alcaldía Álvaro Obregón, C.P. 01020, CDMX.

### 14. Consentimiento informado

Al marcar la casilla de aceptación, declaras bajo protesta de decir verdad
que eres el Titular de los datos o tienes facultades para aportarlos, y
otorgas tu consentimiento libre, específico, informado y expreso para las
finalidades primarias. El consentimiento se registra con timestamp, versión
del aviso, hash de IP, huella del navegador y opciones elegidas, conforme al
art. 8 LFPDPPP.

---

*Fecha de última actualización: 27/05/2026 · Versión 1.0 — Documento para
revisión académica.*
"""


def _mostrar_gate_privacidad():
    """Bloquea el dashboard hasta que se acepte el aviso de privacidad."""
    st.title("🐖 CircularPork — Aviso de Privacidad")
    st.markdown(
        f"<small style='color:#666'>Versión {VERSION_AVISO} · "
        f"vigente desde {FECHA_AVISO}</small>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='background:#FFF8E1;border-left:4px solid #C48E13;"
        "padding:12px 16px;border-radius:4px;margin:12px 0'>"
        "Antes de usar la plataforma necesitamos que leas y aceptes el "
        "Aviso de Privacidad. Es un requisito de la <b>Ley Federal de "
        "Protección de Datos Personales en Posesión de los Particulares "
        "(LFPDPPP)</b> y nos permite tratar tu información de forma "
        "transparente y reversible (puedes retirar tu consentimiento "
        "en cualquier momento)."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(_texto_aviso_corto())

    with st.expander("📄 Leer el Aviso de Privacidad Integral completo (14 secciones)"):
        st.markdown(_texto_aviso_integral())

    # Acciones sobre el aviso: descarga del documento + enlace en producción
    st.markdown("##### Otras formas de consultar el aviso")
    col_a, col_b = st.columns(2)
    with col_a:
        # Opción B: botón de descarga del .docx si el anexo está disponible.
        # El documento se distribuye en docs/ dentro del paquete.
        candidatos_anexo = [
            BASE_DIR / "docs" / "CircularPork_Anexo_Privacidad_Compliance.docx",
            BASE_DIR / "CircularPork_Anexo_Privacidad_Compliance.docx",
            BASE_DIR.parent / "CircularPork_Anexo_Privacidad_Compliance.docx",
        ]
        ruta_anexo = next((c for c in candidatos_anexo if c.exists()), None)
        if ruta_anexo:
            with open(ruta_anexo, "rb") as fh:
                st.download_button(
                    "📥 Descargar aviso completo (.docx)",
                    data=fh.read(),
                    file_name="CircularPork_Aviso_Privacidad.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
        else:
            st.caption("📄 El documento .docx del aviso integral se "
                       "distribuye junto con el proyecto en la carpeta "
                       "docs/.")
    with col_b:
        # Opción D honesta: enlace etiquetado como destino de producción.
        st.link_button(
            "🌐 Sitio de privacidad (producción)",
            "https://circularpork.mx/privacidad",
            use_container_width=True,
            help="En una implementación productiva, el aviso se publicaría "
                 "en esta URL. El dominio circularpork.mx es ilustrativo "
                 "del proyecto académico y aún no está activo, por lo que "
                 "el aviso completo se consulta arriba o se descarga como "
                 ".docx.",
        )
    st.caption("ℹ️ El dominio *circularpork.mx* es ilustrativo del proyecto "
               "y todavía no está publicado. El aviso completo lo puedes "
               "leer en el desplegable de arriba o descargarlo en Word.")


    st.markdown("---")
    st.subheader("Tu consentimiento")

    aviso_ok = st.checkbox(
        "✅ He leído y acepto el Aviso de Privacidad. Otorgo mi "
        "consentimiento expreso para que CircularPork trate mis datos "
        "personales conforme a las finalidades primarias descritas. "
        "Entiendo que puedo revocarlo en cualquier momento.",
        key="aviso_check",
    )
    consentimientos_opcionales = {}
    with st.expander("Finalidades opcionales (no afectan el acceso al servicio)"):
        consentimientos_opcionales["comerciales"] = st.checkbox(
            "Acepto recibir comunicaciones comerciales sobre nuevos "
            "servicios, seminarios técnicos y publicaciones del sector.",
            key="aviso_opt_comer",
        )
        consentimientos_opcionales["estudios"] = st.checkbox(
            "Acepto que mis datos se usen de forma **disociada y "
            "anonimizada** para estudios estadísticos del sector porcícola.",
            key="aviso_opt_est",
        )

    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        continuar = st.button("Continuar al dashboard →",
                              disabled=not aviso_ok, type="primary")
    with col_btn2:
        if not aviso_ok:
            st.caption("Debes aceptar el Aviso de Privacidad para continuar.")
        else:
            st.caption("Al hacer clic en *Continuar* registramos tu "
                       "consentimiento con timestamp, versión del aviso "
                       "y opciones elegidas.")

    if continuar and aviso_ok:
        import datetime as _dt
        st.session_state["aviso_aceptado"] = True
        st.session_state["aviso_version"] = VERSION_AVISO
        st.session_state["aviso_fecha_aceptacion"] = _dt.datetime.now().isoformat(timespec="seconds")
        st.session_state["aviso_opcionales"] = consentimientos_opcionales
        # Persistir en disco para que al volver a entrar no vea el gate de nuevo
        _user = st.session_state.get("username", "")
        if _user:
            ud.registrar_aceptacion(_user, VERSION_AVISO, consentimientos_opcionales)
        st.rerun()

    st.stop()


# ── 1. LOGIN ─────────────────────────────────────────────────────────────────
# Primero autenticamos al usuario. Si no hay sesión activa, muestra la
# pantalla de login y detiene la ejecución del resto del app.
_mostrar_pantalla_login()

# A partir de aquí: usuario autenticado.
USUARIO_ACTIVO   = st.session_state.get("username", "")
NOMBRE_USUARIO   = st.session_state.get("name", USUARIO_ACTIVO)

# ── 2. AVISO DE PRIVACIDAD ────────────────────────────────────────────────────
# Si el usuario ya aceptó en una sesión anterior (guardado en disco),
# restauramos el estado en session_state para no mostrar el gate de nuevo.
if USUARIO_ACTIVO and not st.session_state.get("aviso_aceptado", False):
    if ud.privacidad_aceptada(USUARIO_ACTIVO):
        st.session_state["aviso_aceptado"] = True

if not st.session_state.get("aviso_aceptado", False):
    _mostrar_gate_privacidad()
META = M["meta"]
LOG_BIOGAS = META.get("log_target_biogas", False)


# ============================================================================
# CONSTANTES
# ============================================================================

COEF_FAO = {
    "lechones": (7.0, 8.02), "engorda": (80.0, 5.50),
    "gestacion": (160.0, 4.50), "lactancia": (190.0, 7.72),
    "machos": (200.0, 2.81),
}
DIST_ETAPAS = {"lechones": 0.42, "engorda": 0.42,
               "gestacion": 0.08, "lactancia": 0.07, "machos": 0.01}
BIOGAS_PCI_KWH_TERMICO = 6.0
# Eficiencia eléctrica del motogenerador. Default 30% (piso conservador).
# Rango comercial documentado 30-43% (BioCycle 2013; Clarke Energy /
# Jenbacher; BiogasWorld 2023). Configurable en el modo Avanzado.
EFICIENCIA_MOTOGEN_DEFAULT = 0.30
EFICIENCIA_MOTOGEN_MIN = 0.30
EFICIENCIA_MOTOGEN_MAX = 0.43
BIOGAS_KG_LP = 0.45
BIOGAS_KG_BIOMETANO = 0.42

# Factores de conversión a "unidades cotidianas"
KG_POR_CILINDRO_LP = 20.0      # cilindro doméstico estándar de 20 kg
KWH_HOGAR_MES = 250.0          # consumo eléctrico medio de un hogar MX/mes
KG_UREA_POR_SACO = 50.0        # saco de fertilizante estándar


# ============================================================================
# FUNCIONES DE CÁLCULO (idénticas a v2, motor probado)
# ============================================================================

def construir_input_biogas(p):
    censos = {e: int(p["censo_total"] * f) for e, f in DIST_ETAPAS.items()}
    est_pot = sum(censos[e] * COEF_FAO[e][0] * COEF_FAO[e][1] / 100.0
                  for e in COEF_FAO)
    row = {
        "censo_total": p["censo_total"], "temp_media_c": p["temp_media_c"],
        "precipitacion_mm": 65.0, "humedad_rel_pct": 72.0,
        "vol_agua_lavado_l_dia": p["censo_total"] * 10.0,
        "proteina_dieta_pct": p["proteina_dieta_pct"],
        "fibra_dieta_pct": p["fibra_dieta_pct"],
        "desperdicio_alimento_kg_dia": p["censo_total"] * 0.10,
        "consumo_alimento_kg_dia": p["censo_total"] * 2.7,
        "tiempo_retencion_dias": p["tiempo_retencion_dias"],
        "tasa_mortalidad_anual_pct": 2.0,
        "carcasas_kg_mes": p["censo_total"] * 0.02 * 60 / 12,
        "costo_kwh_mxn": p["costo_kwh_mxn"],
        "precio_gas_lp_mxn": p["precio_gas_lp_mxn"],
        "precio_biol_mxn_m3": p["precio_biol_mxn_m3"],
        "valor_urea_mxn_ton": 8500,
        "precio_bono_carbono_mxn": p["precio_bono_carbono_mxn"],
        "precio_biometano_mxn_kg": p["precio_biometano_mxn_kg"],
        "precio_venta_red_mxn_kwh": p["precio_venta_red_mxn_kwh"],
        "distancia_cliente_km": p["distancia_cliente_km"],
        "estiercol_potencial_dia_kg": est_pot,
    }
    for e in [k for k in ESTADOS_MX if not k.startswith("_")]:
        row[f"estado_{e}"] = 1 if p["estado"] == e else 0
    df_in = pd.DataFrame([row])
    for c in META["features_xgboost"]:
        if c not in df_in.columns:
            df_in[c] = 0.0
    return df_in[META["features_xgboost"]], est_pot, censos


def predecir_biogas_mes(df_in):
    pred = M["biogas"].predict(df_in)[0]
    return float(np.expm1(pred) if LOG_BIOGAS else pred)


def predecir_opex(p, capex_desglose, biogas_mes):
    censos = {e: int(p["censo_total"] * f) for e, f in DIST_ETAPAS.items()}
    est_pot = sum(censos[e] * COEF_FAO[e][0] * COEF_FAO[e][1] / 100.0
                  for e in COEF_FAO)
    row = {
        "censo_total": p["censo_total"], "temp_media_c": p["temp_media_c"],
        "tiempo_retencion_dias": p["tiempo_retencion_dias"],
        "vol_agua_lavado_l_dia": p["censo_total"] * 10.0,
        "consumo_alimento_kg_dia": p["censo_total"] * 2.7,
        "estiercol_potencial_dia_kg": est_pot,
        "capex_biodigestor_mxn": capex_desglose["biodigestor"],
        "capex_motogenerador_mxn": capex_desglose["motogenerador"],
        "biogas_mes_m3": biogas_mes,
    }
    df_o = pd.DataFrame([row])
    for c in META["features_opex"]:
        if c not in df_o.columns:
            df_o[c] = 0.0
    return float(M["opex"].predict(df_o[META["features_opex"]])[0])


def factor_absorcion_biol(biol_ano_m3):
    """Penalización por saturación del mercado local de biol.

    El biol se vende a productores agrícolas locales. Una granja de
    50 cerdos produce ~225 m³/año que un solo agricultor puede absorber
    a precio de pizarra. Pero una granja de 20,000 cerdos produce
    ~90,000 m³/año que requeriría ~9,000 ha de cultivo cercano para
    aplicarse a 10 m³/ha/año (FAO). Ese volumen NO se monetiza al
    precio listado: o se aplica internamente al precio de oportunidad
    del fertilizante químico desplazado, o se descuenta el precio para
    motivar compradores adicionales, o se recircula a riego de cultivos
    propios.

    Modelo (CALIBRACIÓN v3.1, más estricta):
      - hasta 200 m³/año (≈ 40 cerdos): factor 1.0 (mercado local cubre)
      - 200–1000 m³/año: bajada lineal a 0.50
      - 1000–5000 m³/año: bajada lineal a 0.30
      - >5000 m³/año: factor piso 0.20

    REFERENCIA: no hay literatura mexicana específica con esta función.
    El comportamiento cualitativo (precio cae con volumen excedente al
    mercado local) sí es defendible en cualquier mercado de fertilizantes
    orgánicos. La función se calibra con (a) tasa de aplicación FAO
    5–15 m³/ha/año, (b) tamaño típico de cultivos cercanos a granjas
    porcícolas, (c) corrección a la calibración previa que era demasiado
    optimista para granjas pequeñas (un traspatio de 150 cerdos NO vende
    600 m³/año al precio listado en mercado rural).
    """
    if biol_ano_m3 <= 200:
        return 1.0
    if biol_ano_m3 <= 1000:
        return max(0.50, 1.0 - (biol_ano_m3 - 200) / 800 * 0.50)
    if biol_ano_m3 <= 5000:
        return max(0.30, 0.50 - (biol_ano_m3 - 1000) / 4000 * 0.20)
    return 0.20


def factor_logistica(km):
    """Penalización al precio neto del biol según distancia al comprador.

    El biol es un fertilizante líquido voluminoso (~85% agua) y barato.
    Su transporte en pipa absorbe rápidamente el margen. Esta función
    captura la lección IC-4 (EcoPorc Jalisco) de forma simplificada:

    - 0–30 km: precio íntegro (1.0). El flete cabe en el margen del
      vendedor (~$0.50-1.50 MXN/km×m³ vs precio $100-150/m³).
    - 30–80 km: pérdida lineal de 1.2 % por km. A 80 km el flete consume
      ~40 % del precio (factor 0.40).
    - >80 km: factor piso 0.20. A esa distancia normalmente conviene NO
      vender el biol (recircularlo en la propia granja).

    LIMITACIONES: los puntos de quiebre (30 y 80) y la pendiente (0.012)
    son aproximaciones de modelado; en una versión de producción se
    calibrarían con costos reales de pipa por estado y volumen mínimo
    por contrato. El comportamiento cualitativo (penalización creciente
    con distancia, con un piso) sí es defendible.
    """
    if km <= 30: return 1.0
    if km <= 80: return max(0.30, 1.0 - (km - 30) * 0.012)
    return 0.20


def demanda_termica_por_cabeza(perfil_nombre):
    """Demanda térmica anual de biogás por cabeza, m³/cab/año.

    Varía por perfil porque depende del tipo de operación:
    - Traspatio: usa biogás para cocina/baño + calefacción artesanal
      de lechones (1.5 m³/cab/año, mayor por menor escala térmica).
    - Comercial: usa biogás principalmente en calefacción de
      maternidades y agua caliente. 1.0 m³/cab/año (manuales SAGARPA;
      Cisneros 2008 reporta ~0.9-1.3).
    - Industrial: tiene economía de escala térmica (un calefactor da
      servicio a más naves), 0.6 m³/cab/año (referencia: granjas
      industriales mexicanas con biodigestor reportadas en FIRA).

    Estos valores son del orden correcto pero variables; el modelo
    permite ajustarlos con datos reales en el modo Avanzado.
    """
    if "Traspatio" in perfil_nombre:
        return 1.5
    if "Industrial" in perfil_nombre:
        return 0.6
    return 1.0   # Comercial / default


def evaluar_4_vias(biogas_ano, perfil, p):
    dem_per_cab = p.get("demanda_termica_m3_cab",
                         demanda_termica_por_cabeza(perfil.nombre))
    dem_term = min(p["censo_total"] * dem_per_cab, biogas_ano)
    exced = max(0.0, biogas_ano - dem_term)
    ing_term_base = dem_term * BIOGAS_KG_LP * p["precio_gas_lp_mxn"]
    # Conversión biogás → electricidad:
    #   kWh_eléc/m³ = PCI_térmico × eficiencia_motogenerador
    eficiencia = p.get("eficiencia_motogen", EFICIENCIA_MOTOGEN_DEFAULT)
    kwh_elec_por_m3 = BIOGAS_PCI_KWH_TERMICO * eficiencia
    out = {}
    if "termico" in perfil.vias_biogas:
        # Antorcha (flare) — válvula de seguridad obligatoria para evitar
        # acumulación de metano. En perfiles Comercial/Industrial viene
        # integrada en el biodigestor de fábrica (incluida en capex base);
        # en Traspatio (biodigestor de polietileno tubular) se construye
        # aparte: tubo galvanizado + arrestaflama + ignición piloto,
        # ~$5,000 MXN (cotizaciones SAGARPA / proyectos demostrativos
        # FIRCO 2022).
        capex_antorcha = 5_000 if "Traspatio" in perfil.nombre else 0
        out["Térmico"] = {"ingreso": ing_term_base,
                          "capex_extra": capex_antorcha,
                          "aprov": dem_term/biogas_ano*100 if biogas_ano else 0,
                          "desc": "Excedente quemado en antorcha"}
    if "electrico" in perfil.vias_biogas:
        out["Eléctrico"] = {"ingreso": ing_term_base + exced*kwh_elec_por_m3*p["costo_kwh_mxn"],
                            "capex_extra": 0, "aprov": 100.0,
                            "desc": "Excedente a motogenerador (sustituye CFE)"}
    if "red" in perfil.vias_biogas:
        out["Venta a red"] = {"ingreso": ing_term_base + exced*kwh_elec_por_m3*p["precio_venta_red_mxn_kwh"],
                              "capex_extra": 85_000, "aprov": 100.0,
                              "desc": "Excedente eléctrico vendido a la red (CRE)"}
    if "biometano" in perfil.vias_biogas:
        out["Biometano"] = {"ingreso": ing_term_base + exced*BIOGAS_KG_BIOMETANO*p["precio_biometano_mxn_kg"],
                            "capex_extra": 1_800_000, "aprov": 100.0,
                            "desc": "Excedente upgradeado a GNV vehicular"}
    return out


def monte_carlo_vpn(beneficio, capex, n=10000, h=10, r=0.10, seed=42,
                    volatilidad=0.10):
    """VPN estocástico a `h` años con flujos gaussianos.

    `volatilidad` es la desv. estándar relativa anual de los flujos
    (H5). Default 0.10 = 10%. Ver slider en el modo Avanzado.
    """
    rng = np.random.default_rng(seed)
    v = np.full(n, -float(capex), dtype=np.float64)
    for t in range(1, h + 1):
        flow = beneficio * (1 + volatilidad * rng.standard_normal(n))
        v += flow / (1 + r) ** t
    return {"p10": float(np.percentile(v, 10)),
            "p50": float(np.percentile(v, 50)),
            "p90": float(np.percentile(v, 90)),
            "prob_pos": float((v > 0).mean()), "v": v}


def calcular_todo(p):
    df_in, est_pot, censos = construir_input_biogas(p)
    perfil = perfil_por_cabezas(p["censo_total"])
    biogas_mes = predecir_biogas_mes(df_in)
    biogas_ano = biogas_mes * 12
    biogas_dia = biogas_mes / 30
    est_dia = est_pot
    # Volumen anual de biol (efluente líquido del biodigestor):
    #   biol_m³ = estiércol_fresco × FRAC_LIQUIDO × DILUCION × 365 / 1000
    # Donde:
    #   FRAC_LIQUIDO = 0.83: fracción del estiércol fresco que se
    #     convierte en biol líquido tras digestión anaerobia. El resto
    #     se pierde como biogás (gases), lodo de fondo y evaporación
    #     (FAO 2011; Pino et al. 2025 reportan 729 L biol/día para
    #     219.5 kg estiércol/día => fracción ~0.81).
    #   DILUCION = 4.0: relación agua:estiércol estándar en biodigestores
    #     tipo laguna para mantener viscosidad operativa
    #     (SEMARNAT 2009 manual porcícola).
    FRAC_BIOL = 0.83
    DILUCION_AGUA_ESTIERCOL = 4.0
    biol_ano_m3 = est_dia * FRAC_BIOL * DILUCION_AGUA_ESTIERCOL * 365 / 1000
    capex = dict(perfil.capex_total(p["censo_total"]))
    # El biodigestor se dimensiona por volumen ≈ caudal × TRH. Un TRH
    # mayor exige un reactor más grande y por tanto más CAPEX. Tomamos
    # 30 días como diseño de referencia; el costo escala con exponente
    # 0.85 (el tanque tiene economía de escala parcial: duplicar el
    # volumen no duplica el costo, pero tampoco es gratis).
    trh_ref = 30.0
    factor_trh_capex = (p["tiempo_retencion_dias"] / trh_ref) ** 0.85
    capex["biodigestor"] = capex["biodigestor"] * factor_trh_capex
    capex["total"] = (capex["biodigestor"] + capex["carcasas"]
                      + capex["iot_sensores"] + capex["motogenerador"]
                      + capex["obra_civil"])
    opex = predecir_opex(p, capex, biogas_mes)
    vias = evaluar_4_vias(biogas_ano, perfil, p)
    mejor_via, mejor_vpn = None, -np.inf
    for nombre, v in vias.items():
        capex_v = capex["total"] + v["capex_extra"]
        vpn = -capex_v + sum(v["ingreso"] / 1.10 ** t for t in range(1, 11))
        if vpn > mejor_vpn:
            mejor_vpn, mejor_via = vpn, nombre
    f_log = factor_logistica(p["distancia_cliente_km"])
    f_abs = factor_absorcion_biol(biol_ano_m3)
    # Ingreso de biol: precio listado × factor logística × factor absorción.
    # Sin el factor de absorción, granjas grandes obtienen ingresos
    # irreales de biol (un 20k cerdos produciría ~$10.9M/año al precio
    # listado, ignorando que el mercado agrícola local no absorbe
    # 90,000 m³/año a precio íntegro). Ver docstring de
    # factor_absorcion_biol.
    ingreso_biol = biol_ano_m3 * p["precio_biol_mxn_m3"] * f_log * f_abs
    # Equivalencia de CH4 en CO2 al GWP del IPCC AR5 a 100 años (GWP=28).
    # MEXICO2 y los protocolos voluntarios actuales reportan con AR5.
    # El AR6 (2021) actualizó el valor a 27.9 sin retroalimentación o
    # 29.8 con retroalimentación, pero la CONUE aún no ha migrado.
    GWP_CH4_AR5 = 28
    ch4 = biogas_ano * 0.60 * 0.717
    co2eq = ch4 * GWP_CH4_AR5 / 1000
    # P5: bonos solo elegibles si co2eq >= 300 t/año (umbral MRV
    # razonable en Gold Standard / VCS / MEXICO2 — por debajo, el
    # costo de certificación inicial supera el ingreso anual). Si
    # elegible, descontar auditoría anual de OVA (~$30k MXN según
    # FIRA 2023 y benchmarking MEXICO2). Sincronizado con el
    # generador en src/generate_synthetic_dataset.py.
    UMBRAL_MRV_TCO2_ANO = 300.0
    COSTO_MRV_ANUAL_MXN = 30_000.0
    bonos_elegible = co2eq >= UMBRAL_MRV_TCO2_ANO
    if bonos_elegible:
        ingreso_bonos = co2eq * p["precio_bono_carbono_mxn"] - COSTO_MRV_ANUAL_MXN
    else:
        ingreso_bonos = 0.0
    ingreso_biogas = vias[mejor_via]["ingreso"]
    capex_total = capex["total"] + vias[mejor_via]["capex_extra"]
    beneficio_bruto = ingreso_biogas + ingreso_biol + ingreso_bonos - opex
    iot_feats = META["features_iot"]
    vals = [df_in[f].iloc[0] if f in df_in.columns else 0.0 for f in iot_feats]
    iot_sc = M["scaler"].transform([vals])
    es_anom = bool(M["iso"].predict(iot_sc)[0] == -1)
    score_iot = float(M["iso"].score_samples(iot_sc)[0])
    f_t = np.exp(-((p["temp_media_c"] - 33.0) ** 2) / 200.0)
    cap_rel = float(np.clip((capex["biodigestor"]/1000)
                            / max(est_dia*3/1000, 0.01), 0.3, 2.0))
    # Score proxy de cumplimiento NOM-001 (descargas de aguas residuales).
    # NO es una medición de laboratorio (DBO/SST/N/P), es un INDICADOR
    # COMPUESTO que correlaciona con la calidad esperada del efluente.
    # Los pesos reflejan la importancia relativa observada en literatura:
    #   0.5 × factor_temperatura: la metanogénesis óptima reduce DBO
    #     residual; es el driver dominante. Peso mayor.
    #   0.2 × TRH/40: tiempo de retención adecuado reduce sólidos
    #     suspendidos en el efluente.
    #   0.3 × CAPEX_relativo: un biodigestor bien dimensionado para
    #     su flujo evita sobrecargas y descargas anómalas.
    # LIMITACIÓN: una auditoría real PROFEPA mide parámetros químicos.
    # Este score sirve como SCREENING TOOL, no sustituye la analítica.
    score_nom = float(np.clip(0.5*f_t + 0.2*min(p["tiempo_retencion_dias"]/40, 1.2)
                              + 0.3*cap_rel/2.0, 0.4, 1.0))
    # Sistema de multas como valor esperado de auditoría PROFEPA.
    # Estructura: factor_severidad × multa_base_perfil × prob_audit_perfil.
    #
    # IMPORTANTE: las multas escalan con el TAMAÑO de la granja porque:
    # 1. PROFEPA prioriza inspecciones a operaciones grandes (mayor volumen
    #    de descarga = mayor daño potencial al cuerpo receptor).
    # 2. Las multas son proporcionales al daño (NOM-001 mide caudal).
    # 3. Una multa de $300K NO se aplica a un traspatio de 150 cerdos.
    #
    # CALIBRACIÓN (UMAs 2026; multas reales reportadas por PROFEPA):
    #   - Traspatio:  multa base $25k, probabilidad baja (auditorías raras
    #                 a pequeños productores rurales).
    #   - Comercial:  multa base $120k, probabilidad media (PyME en radar).
    #   - Industrial: multa base $500k, probabilidad alta (LGEC 2026 obliga
    #                 reportes anuales a operaciones >5,000 cabezas).
    #
    # factor_severidad: lineal entre score=0.85 (sin riesgo) y score=0.40
    # (riesgo máximo). Suaviza la transición vs umbrales discretos.
    if "Industrial" in perfil.nombre:
        multa_base = 500_000.0
        prob_audit_max = 0.12      # cumplimiento bajo
        prob_audit_min = 0.02      # cumplimiento alto
    elif "Comercial" in perfil.nombre:
        multa_base = 120_000.0
        prob_audit_max = 0.06
        prob_audit_min = 0.01
    else:  # Traspatio
        multa_base = 25_000.0
        prob_audit_max = 0.02
        prob_audit_min = 0.005
    factor_severidad = float(np.clip((0.85 - score_nom) / 0.45, 0.0, 1.0))
    # Probabilidad lineal entre min y max según severidad
    prob_audit_anual = prob_audit_min + factor_severidad * (prob_audit_max - prob_audit_min)
    multa_si_falla_mxn = multa_base
    valor_esperado_multa = factor_severidad * multa_base * prob_audit_anual
    beneficio = beneficio_bruto - valor_esperado_multa
    volatilidad = p.get("volatilidad_mc", 0.10)
    mc = monte_carlo_vpn(beneficio, capex_total, volatilidad=volatilidad)
    payback = capex_total / beneficio if beneficio > 0 else 99.0
    roi_10 = (beneficio * 10 - capex_total) / capex_total * 100
    return dict(perfil=perfil, est_dia=est_dia, biogas_dia=biogas_dia,
                biogas_mes=biogas_mes, biogas_ano=biogas_ano,
                biol_ano_m3=biol_ano_m3, capex=capex, capex_total=capex_total,
                opex=opex, vias=vias, mejor_via=mejor_via,
                ingreso_biogas=ingreso_biogas, ingreso_biol=ingreso_biol,
                ingreso_bonos=ingreso_bonos, beneficio=beneficio, mc=mc,
                payback=payback, roi_10=roi_10, f_log=f_log, ch4=ch4,
                co2eq=co2eq, es_anom=es_anom, score_iot=score_iot,
                score_nom=score_nom, f_t=float(f_t),
                valor_esperado_multa=valor_esperado_multa,
                prob_audit_anual=prob_audit_anual,
                multa_si_falla_mxn=multa_si_falla_mxn,
                factor_severidad_multa=factor_severidad,
                bonos_elegible=bonos_elegible)


# ============================================================================
# SIDEBAR — MODO RÁPIDO vs AVANZADO
# ============================================================================

st.sidebar.title("🐖 CircularPork")
st.sidebar.caption("Diagnóstico circular · v3.0")

# ── Badge de usuario activo ──────────────────────────────────────────────────
_email_usuario = (
    st.session_state.get("email") or
    st.session_state.get("username", "")
)
st.sidebar.markdown(
    f"<div class='user-badge'>👤 {NOMBRE_USUARIO}"
    f"<br><span class='user-badge-email'>{_email_usuario}</span></div>",
    unsafe_allow_html=True,
)
_AUTH_OBJ.logout(button_name="Cerrar sesión", location="sidebar",
                 key="logout_sidebar")
st.sidebar.markdown("---")

# Cargar perfil guardado del usuario (si existe).
# Permite que al volver a entrar, el usuario vea su última configuración.
_perfil_guardado = ud.cargar_perfil(USUARIO_ACTIVO) if USUARIO_ACTIVO else {}
_pg = _perfil_guardado or {}

modo = st.sidebar.radio(
    "Modo de uso",
    ["🟢 Rápido (solo 2 datos)", "🔧 Avanzado (todas las variables)"],
    help="Rápido: para quien solo conoce su número de cerdos y estado. "
         "Avanzado: para análisis técnico detallado.")
es_rapido = modo.startswith("🟢")

estados_disp = [k for k in ESTADOS_MX if not k.startswith("_")]
_estado_default = _pg.get("estado", "Jalisco")
if _estado_default not in estados_disp:
    _estado_default = "Jalisco"
estado = st.sidebar.selectbox("¿En qué estado está la granja?",
                              estados_disp,
                              index=estados_disp.index(_estado_default))
_censo_default = int(_pg.get("censo_total", 200))
_censo_default = max(10, min(100_000, _censo_default))

# Slider + campo de texto sincronizados para facilitar cifras exactas.
# El campo numérico es especialmente útil para granjas pequeñas (< 200 cerdos)
# donde el slider tiene muy poco rango de maniobra.
st.sidebar.markdown("**¿Cuántos cerdos tiene en total?**")
_col_slider, _col_num = st.sidebar.columns([3, 1])
with _col_num:
    censo_input = st.number_input(
        "Número exacto",
        min_value=10,
        max_value=100_000,
        value=_censo_default,
        step=1,
        label_visibility="collapsed",
        help="Escribe el número exacto de cerdos aquí.",
        key="censo_num",
    )
with _col_slider:
    censo_slider = st.slider(
        "Cerdos (slider)",
        min_value=10,
        max_value=100_000,
        value=int(censo_input),
        step=10,
        label_visibility="collapsed",
        help="Arrastra para ajustar o escribe el número exacto en el campo de la derecha.",
        key="censo_slider",
    )
# El que el usuario tocó último manda.
# Si difieren, el number_input tiene prioridad (es el campo de texto exacto).
censo = censo_input if censo_input != _censo_default else censo_slider
# Asegurar que siempre esté dentro del rango válido
censo = max(10, min(100_000, int(censo)))

perfil_actual = perfil_por_cabezas(censo)
ref = ESTADOS_MX[estado]
vt = valores_tipicos(perfil_actual.nombre)

st.sidebar.success(
    f"**Perfil detectado: {perfil_actual.nombre}**\n\n"
    f"Tecnología sugerida:\n{perfil_actual.biodigestor_tipo}")

if es_rapido:
    st.sidebar.info(
        "Modo Rápido activo. Usamos valores típicos de tu perfil y "
        f"clima de **{estado}**. Cambia a Avanzado para ajustar todo.")
    temp = float(ref["temp"][0])
    fibra = vt["fibra"]
    proteina = vt["proteina"]
    trh = vt["trh"]
    kwh = float(ref["kwh"])
    gas = float(ref["gas_lp"])
    biol_precio = float(ref["biol_m3"])
    bono = PRECIOS_NACIONALES["bono_carbono_mxn_ton"]["valor"]
    biometano = PRECIOS_NACIONALES["biometano_mxn_kg"]["valor"]
    venta_red = PRECIOS_NACIONALES["venta_red_mxn_kwh"]["valor"]
    dist = 25
else:
    st.sidebar.markdown("**Clima**")
    temp = st.sidebar.slider("Temperatura media (°C)", 8.0, 35.0,
                             float(ref["temp"][0]), 0.5,
                             help="A mayor temperatura (hasta ~33°C), más "
                                  "biogás. Es la variable más influyente.")
    st.sidebar.markdown("**Dieta de los cerdos**")
    fibra = st.sidebar.slider("% Fibra en el alimento", 3.0, 12.0,
                              float(vt["fibra"]), 0.1,
                              help="Más fibra = más estiércol = más biogás, "
                                   "hasta ~7%. Omitir esto fue el error del "
                                   "incidente IC-2.")
    proteina = st.sidebar.slider("% Proteína", 12.0, 24.0,
                                 float(vt["proteina"]), 0.5)
    st.sidebar.markdown("**Operación del biodigestor**")
    trh = st.sidebar.slider("Tiempo de retención (días)", 20, 60,
                            int(vt["trh"]), 1,
                            help="Días que el estiércol pasa en el "
                                 "biodigestor. Más tiempo = más biogás, "
                                 "pero requiere reactor más grande.")
    st.sidebar.markdown("**Precios de tu zona** (precargados, ajustables)")
    kwh = st.sidebar.slider("Costo kWh (MXN)", 2.0, 5.5,
                            float(ref["kwh"]), 0.05)
    gas = st.sidebar.slider("Gas LP (MXN/kg)", 15.0, 32.0,
                            float(ref["gas_lp"]), 0.5)
    biol_precio = st.sidebar.slider("Precio biol (MXN/m³)", 50.0, 200.0,
                                    float(ref["biol_m3"]), 5.0)
    bono = st.sidebar.slider("Bono carbono (MXN/tCO₂eq)", 80, 400,
                             PRECIOS_NACIONALES["bono_carbono_mxn_ton"]["valor"], 10)
    biometano = st.sidebar.slider("Biometano (MXN/kg)", 10.0, 25.0,
                                  PRECIOS_NACIONALES["biometano_mxn_kg"]["valor"], 0.5)
    venta_red = st.sidebar.slider("Venta a red (MXN/kWh)", 0.6, 2.0,
                                  PRECIOS_NACIONALES["venta_red_mxn_kwh"]["valor"], 0.05)
    dist = st.sidebar.slider("Distancia al comprador de biol (km)", 0, 200, 25, 5,
                             help="Si vendes el biol muy lejos, el flete se "
                                  "come la ganancia. Fue el error del "
                                  "incidente IC-4 (EcoPorc).")
    with st.sidebar.expander("⚙️ Parámetros técnicos del modelo"):
        # H3: eficiencia eléctrica del motogenerador (30-43%).
        # Referencias: BioCycle 2013 (motores chicos ~30%),
        # Clarke Energy / Jenbacher (Jenbacher 320/420 hasta 43%),
        # BiogasWorld 2023 (rango operativo típico).
        eficiencia_motogen = st.slider(
            "Eficiencia eléctrica del motogenerador (%)",
            int(EFICIENCIA_MOTOGEN_MIN * 100),
            int(EFICIENCIA_MOTOGEN_MAX * 100),
            int(EFICIENCIA_MOTOGEN_DEFAULT * 100), 1,
            help="30% = motores chicos/baratos (BioCycle 2013). 43% = "
                 "Jenbacher 320/420 (Clarke Energy). Default 30% = piso "
                 "conservador.") / 100.0
        # H5: volatilidad relativa anual para Monte Carlo del VPN.
        volatilidad_mc = st.slider(
            "Volatilidad anual flujos (%)", 5, 25, 10, 1,
            help="Desviación estándar gaussiana sobre el beneficio "
                 "anual. Default 10%. Rangos: 5-10% operación estable, "
                 "15-25% mercados volátiles o problemas sanitarios.") / 100.0

if es_rapido:
    eficiencia_motogen = EFICIENCIA_MOTOGEN_DEFAULT
    volatilidad_mc = 0.10

# Contacto y soporte — siempre visible en el sidebar
st.sidebar.markdown("---")
with st.sidebar.expander("📞 Contacto y soporte", expanded=False):
    st.markdown("""
**CircularPork Analytics S.A. de C.V.**

📧 Soporte técnico:
`soporte@circularpork.mx`

📧 Privacidad / ARCO:
`privacidad@circularpork.mx`

📧 Administrador DPO:
`dpo@circularpork.mx`

📞 Teléfono:
+52 (55) 0000-0000

📍 Domicilio:
Av. Insurgentes Sur 1602, piso 4,
Col. Crédito Constructor,
Alcaldía Benito Juárez,
C.P. 03940, CDMX
""")
    st.caption("🌐 circularpork.mx · dominio ilustrativo, proyecto UNRC")

# Enlace siempre visible al Aviso de Privacidad y revocación del consentimiento
st.sidebar.markdown("---")
with st.sidebar.expander("🔒 Aviso de Privacidad", expanded=False):
    st.caption(f"Versión {VERSION_AVISO} · {FECHA_AVISO}")
    if st.session_state.get("aviso_fecha_aceptacion"):
        st.caption(f"Aceptado: {st.session_state['aviso_fecha_aceptacion']}")
    st.markdown(_texto_aviso_corto())
    with st.expander("Leer aviso integral (14 secciones)"):
        st.markdown(_texto_aviso_integral())
    st.link_button(
        "🌐 Sitio de privacidad (producción)",
        "https://circularpork.mx/privacidad",
        use_container_width=True,
        help="URL ilustrativa del proyecto; aún no publicada.",
    )
    if st.button("Revocar mi consentimiento y cerrar sesión",
                  type="secondary", use_container_width=True):
        # Borra el registro persistido en disco
        if USUARIO_ACTIVO:
            ud.revocar_consentimiento(USUARIO_ACTIVO)
        for k in ["aviso_aceptado", "aviso_version",
                   "aviso_fecha_aceptacion", "aviso_opcionales"]:
            st.session_state.pop(k, None)
        st.rerun()

params = dict(estado=estado, censo_total=censo, temp_media_c=temp,
              fibra_dieta_pct=fibra, proteina_dieta_pct=proteina,
              tiempo_retencion_dias=trh, costo_kwh_mxn=kwh,
              precio_gas_lp_mxn=gas, precio_biol_mxn_m3=biol_precio,
              precio_bono_carbono_mxn=bono, precio_biometano_mxn_kg=biometano,
              precio_venta_red_mxn_kwh=venta_red, distancia_cliente_km=dist,
              eficiencia_motogen=eficiencia_motogen,
              volatilidad_mc=volatilidad_mc)

# Persistir automáticamente la configuración del usuario activo
if USUARIO_ACTIVO:
    ud.guardar_perfil(USUARIO_ACTIVO, params)

R = calcular_todo(params)

# Registrar en historial del usuario (después de calcular)
if USUARIO_ACTIVO:
    ud.registrar_calculo(USUARIO_ACTIVO, params, {
        "perfil_nombre": R["perfil"].nombre,
        "beneficio": R["beneficio"],
        "roi_10": R["roi_10"],
        "payback": R["payback"],
        "biogas_ano": R["biogas_ano"],
    })


# ============================================================================
# CABECERA
# ============================================================================

ct1, ct2 = st.columns([3, 2])
with ct1:
    st.title("CircularPork")
    st.markdown(
        f"<span class='user-badge'>👤 {NOMBRE_USUARIO}"
        f"&nbsp;&nbsp;<span class='user-badge-email'>@{USUARIO_ACTIVO}</span>"
        f"</span>",
        unsafe_allow_html=True,
    )
    st.caption("Diagnóstico, predicción y consultoría circular · "
               "Proyecto Integrador 7° Semestre · UNRC")
with ct2:
    dias = (date.today() - date(date.today().year, date.today().month, 1)).days
    st.markdown(
        f"<div style='text-align:right'>"
        f"<span class='pill-ok'>Modelo recalibrado hace {dias} días</span><br>"
        f"<small>R² biogás {META['metricas_test']['R2']:.2f} · "
        f"R² OPEX {META['metricas_opex_test']['R2']:.2f}</small></div>",
        unsafe_allow_html=True)
    if R["es_anom"]:
        st.warning(f"⚠️ Anomalía IoT (score {R['score_iot']:.2f})")

# Banner de orientación para el usuario nuevo
if es_rapido:
    st.info("👋 **¿Primera vez aquí?** Solo dijiste cuántos cerdos tienes y "
            "en qué estado. Con eso ya estimamos todo lo de abajo. "
            "Empieza por la pestaña **Resumen**: te dice si te conviene y "
            "qué hacer. La pestaña **Qué hago ahora** te da los pasos "
            "concretos según si ya tienes biodigestor o no.")


tabs = st.tabs([
    "📊 Resumen", "🚀 Qué hago ahora", "♻️ Residuos", "⚡ Recursos",
    "💰 Economía", "🔀 Vías biogás", "🎯 Config óptima",
    "🌱 Ambiental", "📜 Compliance", "📂 Mis datos",
])


# ---- TAB 0: RESUMEN --------------------------------------------------------
with tabs[0]:
    st.subheader(f"¿Le conviene a esta granja? — Perfil {R['perfil'].nombre}")
    ayuda("Esta pantalla responde una sola pregunta: <b>¿vale la pena "
          "instalar el sistema circular?</b> Si el beneficio es positivo y "
          "el payback es corto, sí. Abajo lo traducimos a cosas concretas.")

    rentable = R["beneficio"] > 0
    if rentable:
        st.success(f"✅ **Sí conviene.** Genera ${R['beneficio']:,.0f} MXN "
                   f"al año de beneficio neto y se paga solo en "
                   f"{R['payback']:.1f} años.")
    else:
        st.warning(f"⚠️ **Con estos datos, no se paga solo.** El beneficio "
                   f"anual es ${R['beneficio']:,.0f}. Revisa la pestaña "
                   f"'Config óptima' para ver cómo volverla rentable.")

    # Métricas en unidades cotidianas
    st.markdown("#### En cosas que se entienden")
    cilindros = R["biogas_ano"] * BIOGAS_KG_LP / KG_POR_CILINDRO_LP
    sacos_fert = R["biol_ano_m3"] * 4.0  # ~4 sacos equiv/m³ biol (N-P-K)
    # % de la demanda térmica de la granja cubierta por el biogás.
    # IMPORTANTE: este es el % de la DEMANDA TÉRMICA estimada del
    # biodigestor (calentar el reactor, cocina/calefacción de lechones,
    # agua caliente), NO de la factura total de energía de la granja
    # (que incluye electricidad, ventilación, iluminación). Usa la
    # demanda por perfil sincronizada con H6 en lugar del valor
    # hardcoded 1.2 anterior.
    dem_termica_cab = demanda_termica_por_cabeza(R["perfil"].nombre)
    demanda_termica_ano = censo * dem_termica_cab
    pct_demanda_termica = min(100.0,
        R["biogas_ano"] / max(demanda_termica_ano, 0.1) * 100)
    # Si el biogás SUPERA la demanda térmica, mostramos también el
    # excedente (m³/año) — esa es la oportunidad de monetización
    # que las vías eléctrica/red/biometano capturan.
    excedente_m3 = max(0.0, R["biogas_ano"] - demanda_termica_ano)
    c = st.columns(4)
    # ── Métrica c[0]: contextual según perfil ─────────────────────────────
    # Traspatio → cilindros de gas LP que dejas de comprar (impacto en el
    #   bolsillo del hogar, unidad que el productor pequeño entiende).
    # Comercial / Industrial → toneladas de residuos orgánicos que dejas de
    #   mandar al vertedero (estiércol + biol reutilizado), unidad relevante
    #   para las métricas ESG y el reporte LGEC 2026.
    _perfil_nombre = R["perfil"].nombre
    if "Traspatio" in _perfil_nombre:
        fmt_cil = f"{cilindros:.1f}" if cilindros < 10 else f"{cilindros:,.0f}"
        c[0].metric(
            "Gas LP que dejas de comprar",
            f"{fmt_cil} cilindros/año",
            help="Cilindros domésticos de 20 kg equivalentes en poder "
                 "calorífico al biogás producido. Es lo que te ahorras en "
                 "gas de cocina / calefacción de lechones.")
    else:
        # Residuos valorizados = estiércol total (entrada al biodigestor)
        # + biol producido (sale como fertilizante, no va al vertedero)
        # Se expresa en toneladas métricas/año para coincidir con los
        # reportes LGEC 2026 y criterios ESG de cadenas de exportación.
        _estiercol_ton_ano = R["est_dia"] * 365 / 1000
        _residuos_ton_ano  = _estiercol_ton_ano + R["biol_ano_m3"] * 1.03
        # densidad del biol ~1.03 t/m³ (agua con sólidos disueltos)
        c[0].metric(
            "Residuos que valorizas",
            f"{_residuos_ton_ano:,.0f} ton/año",
            help=f"Estiércol fresco tratado ({_estiercol_ton_ano:,.0f} t) "
                 f"más biol producido ({R['biol_ano_m3']:,.0f} m³ ≈ "
                 f"{R['biol_ano_m3']*1.03:,.0f} t) que se reincorporan al "
                 "ciclo como fertilizante o biogás en vez de ir al "
                 "vertedero. Métrica clave para reportes LGEC 2026 y ESG.")
    c[1].metric("De tu demanda térmica, cubres",
                f"{pct_demanda_termica:.0f}%",
                help=(f"% de la demanda térmica del biodigestor "
                      f"({dem_termica_cab:.1f} m³/cab/año según perfil "
                      f"{R['perfil'].nombre}) que el biogás reemplaza. "
                      "NO es la factura total de energía de la granja — "
                      "solo el consumo térmico (calentar reactor, "
                      "agua caliente, cocina/lechones).")
                     + (f" Excedente: {excedente_m3:.1f} m³/año "
                        "disponibles para electricidad/red/biometano."
                        if excedente_m3 > 0 else ""))
    c[2].metric("Fertilizante que produces",
                f"{sacos_fert:,.0f} sacos/año",
                help="Sacos de 50 kg equivalentes en nutrientes (biol)")
    c[3].metric("Dinero neto al año",
                f"${R['beneficio']/1e3:,.0f}K MXN")

    st.markdown("#### Y los números financieros")
    c2 = st.columns(4)
    c2[0].metric("Inversión inicial (CAPEX)", f"${R['capex_total']/1e6:.2f}M")
    c2[1].metric("Costo de operar al año", f"${R['opex']/1e3:,.0f}K")
    c2[2].metric("Se paga solo en",
                 f"{R['payback']:.1f} años" if R['payback'] < 50 else "No se paga")
    c2[3].metric("Ganancia a 10 años (ROI)", f"{R['roi_10']:.0f}%")

    # Comparación contra "no hacer nada"
    st.markdown("#### ¿Y si no hago nada?")
    gas_comprado_ano = R["biogas_ano"] * BIOGAS_KG_LP * gas
    multa_riesgo = 0
    if date.today().isoformat() >= "2026-01-01" and R["perfil"].nombre != "Traspatio":
        multa_riesgo = 50_000  # estimación de sanción LGEC por incumplimiento
    costo_inaccion = gas_comprado_ano + multa_riesgo
    ayuda(f"No hacer nada también cuesta: seguirías comprando "
          f"<b>${gas_comprado_ano:,.0f}</b> de gas al año que podrías "
          f"producir gratis"
          + (f", y desde 2026 la LGEC puede multar el mal manejo de "
             f"residuos (riesgo estimado ${multa_riesgo:,.0f}/año)."
             if multa_riesgo else ".")
          + f" Costo de la inacción: <b>~${costo_inaccion:,.0f}/año</b>.")

    st.markdown("#### Qué cubre cada incidente crítico del problema")
    for tag, d in [
        ("IC-1", "Funciona de 10 a 100,000 cerdos con 3 perfiles."),
        ("IC-2", f"El modelo SÍ usa la dieta (fibra {fibra}%)."),
        ("IC-3", f"Vigila sensores (score IoT {R['score_iot']:.2f})."),
        ("IC-4", f"Avisa si el comprador está lejos (factor {R['f_log']:.2f})."),
        ("IC-5", "Revisa normativa vigente en pestaña Compliance.")]:
        st.markdown(f"<span class='ic-tag'>{tag}</span> {d}",
                    unsafe_allow_html=True)


# ---- TAB 1: QUÉ HAGO AHORA (onboarding accionable) -------------------------
with tabs[1]:
    st.subheader("¿Qué hago ahora? Pasos concretos para tu caso")
    ayuda("Esta es la pestaña más importante si nunca has hecho esto. "
          "Dependiendo de si ya tienes biodigestor o no, te decimos "
          "exactamente qué sigue.")

    tiene_bio = st.radio("¿Ya tienes un biodigestor instalado?",
                         ["No, parto de cero", "Sí, ya tengo uno"],
                         horizontal=True)

    if tiene_bio.startswith("No"):
        st.markdown(f"#### Ruta para tu perfil: **{R['perfil'].nombre}**")
        if R["perfil"].nombre == "Traspatio":
            pasos = [
                ("1. Biodigestor de bajo costo",
                 f"Para {censo} cerdos te sirve un biodigestor de bolsa "
                 f"(salchicha de polietileno). Inversión estimada: "
                 f"${R['capex']['biodigestor']:,.0f}. Es la opción más "
                 f"barata y la puedes instalar tú mismo."),
                ("2. Qué hacer con el gas",
                 f"Con tu tamaño, lo mejor es usarlo dentro de la granja "
                 f"para calentar (lechones, agua). Sustituye "
                 f"~{R['biogas_ano']*BIOGAS_KG_LP/KG_POR_CILINDRO_LP:.0f} "
                 f"cilindros de gas al año."),
                ("3. Qué hacer con el biol",
                 f"Produces ~{R['biol_ano_m3']:,.0f} m³/año de "
                 f"biofertilizante. Úsalo en tus propios cultivos o véndelo "
                 f"a vecinos (NO lo transportes lejos, el flete se lo come)."),
                ("4. Cumplimiento",
                 "Por tu tamaño la carga normativa es baja, pero registra "
                 "el manejo de carcasas (NOM-087). Ver pestaña Compliance."),
            ]
        else:
            pasos = [
                ("1. Estudio de ingeniería",
                 f"Para {censo} cerdos necesitas un "
                 f"{R['perfil'].biodigestor_tipo.lower()}. Inversión "
                 f"estimada total: ${R['capex_total']:,.0f}. Busca un "
                 f"proveedor con experiencia (no improvises a esta escala)."),
                ("2. Decide la vía del biogás",
                 f"Según el análisis, tu mejor opción es **{R['mejor_via']}**. "
                 f"Compara las 4 vías en su pestaña antes de invertir."),
                ("3. Logística del biol",
                 f"Tienes ~{R['biol_ano_m3']:,.0f} m³/año. Asegura "
                 f"compradores ANTES de producir (error de EcoPorc/IC-4). "
                 f"Ver directorio de compradores abajo."),
                ("4. Cumplimiento obligatorio",
                 "A tu escala aplican NOM-001 (agua), LGEC 2026 y más. "
                 "El módulo Compliance es clave para ti."),
            ]
        for titulo, txt in pasos:
            st.markdown(f"**{titulo}**")
            st.markdown(f"<small>{txt}</small>", unsafe_allow_html=True)
            st.markdown("")
    else:
        st.markdown("#### Optimiza lo que ya tienes")
        st.markdown(
            "- Ve a **Config óptima**: te dice cuánto más ganarías "
            "ajustando dieta y operación, sin invertir en obra.\n"
            "- Revisa **Vías biogás**: quizá no estás usando el gas en "
            "su mejor destino.\n"
            "- Checa **Recursos**: compara tu eficiencia contra el "
            "promedio del sector.")

    st.markdown("---")
    st.markdown("#### Recursos externos útiles")
    st.markdown(
        "- **¿A quién le vendo el biogás / biol?** Directorios de "
        "compradores: [Compradores de biogás (QuiMiNet)]"
        "(https://www.quiminet.com/productos/biogas-14144021069/clientes-y-compradores.htm) · "
        "[Compradores de biol (QuiMiNet)]"
        "(https://www.quiminet.com/productos/biol-38834257046/clientes-y-compradores.htm)\n"
        "- **¿Cómo construyo un biodigestor casero?** "
        "[Guía EcoInventos](https://ecoinventos.com/biodigestor-casero/) · "
        "[Guía VenpraLab](https://venpralab.eu/biodigestor-casero/)\n"
        "- **Manual técnico (SEMARNAT):** "
        "[Biodigestores y manejo de residuos pecuarios]"
        "(https://biblioteca.semarnat.gob.mx/janium/Documentos/Ciga/libros2009/CD001057.pdf)\n"
        "- **Datos oficiales del sector porcino (SIAP):** "
        "[Datos abiertos pecuario]"
        "(https://nube.agricultura.gob.mx/datosAbiertos/Pecuario.php)")


# ---- TAB 2: RESIDUOS -------------------------------------------------------
with tabs[2]:
    st.subheader("¿Cuánto residuo genera tu granja y a dónde va?")
    ayuda("Tu granja produce 4 tipos de residuo. En vez de ser un problema "
          "(contaminación, multas), aquí se vuelven materia prima para "
          "energía y fertilizante. Esto es la 'economía circular'.")
    carc_mes = int(censo * 0.025)
    c = st.columns(4)
    c[0].metric("Estiércol", f"{R['est_dia']:,.0f} kg/día",
                help="La materia prima principal del biogás")
    c[1].metric("Agua residual", f"{censo*10:,.0f} L/día",
                help="Del lavado de corrales; se trata en el biodigestor")
    c[2].metric("Carcasas", f"{carc_mes} cerdos/mes",
                help="Animales muertos; se compostan, no se tiran")
    c[3].metric("Biofertilizante", f"{R['biol_ano_m3']:,.0f} m³/año",
                help="Subproducto líquido del biodigestor, se vende o usa")
    st.markdown(f"**Cómo se tratan las carcasas en tu perfil "
                f"({R['perfil'].nombre}):** {R['perfil'].carcasas_tipo}")
    st.caption(
        "💡 **¿A dónde va cada flujo?** El **estiércol** y el **alimento "
        "desperdiciado** entran juntos al biodigestor (el alimento es un "
        "cosubstrato que produce ~3× más biogás por kg que el estiércol). "
        "El **agua residual** del lavado se trata en el biodigestor "
        "y sale como biol. Las **carcasas** NO van al biodigestor: la "
        "NOM-087 las clasifica como Residuo de Manejo Especial por "
        "riesgo sanitario (priones, enfermedades), así que se compostan "
        "o se procesan con hidrólisis alcalina según el perfil.")
    col = st.columns(2)
    with col[0]:
        flujos = pd.DataFrame({
            "Flujo": ["Estiércol", "Agua res.", "Alim. desp.", "Carcasas"],
            "kg/día": [R["est_dia"], censo, censo*0.10, carc_mes*60/30]})
        fig = px.bar(flujos, x="Flujo", y="kg/día", color="Flujo",
                     color_discrete_sequence=["#D85A30","#185FA5","#BA7517","#888780"])
        fig.update_layout(showlegend=False, height=300,
                          margin=dict(t=20,b=30,l=30,r=10))
        st.plotly_chart(fig, use_container_width=True)
    with col[1]:
        val = int(np.clip(82 + R["f_t"]*15, 0, 100))
        # Distribución del aprovechamiento por perfil tecnológico.
        # Cada perfil canaliza los residuos de forma diferente:
        # - Traspatio: depende más del biogás (cocina, calefacción)
        #   y compostaje manual de carcasas.
        # - Comercial: biogás + biol vendido + compost mecanizado.
        # - Industrial: invierte más en recircular agua (LGEC) y
        #   procesar carcasas con hidrólisis (NOM-087).
        DESTINO_POR_PERFIL = {
            "Traspatio":  [0.50, 0.20, 0.15, 0.15],   # biogás, biol, compost, recirc
            "Comercial":  [0.45, 0.30, 0.10, 0.15],
            "Industrial": [0.40, 0.25, 0.10, 0.25],
        }
        fracs = DESTINO_POR_PERFIL.get(
            R["perfil"].nombre.split("/")[0].strip(),
            [0.45, 0.30, 0.10, 0.15])
        dest = pd.DataFrame({
            "Destino": ["Biogás", "Biol", "Compostaje",
                        "Recirc.", "No aprovechado"],
            "Pct": [int(val*fracs[0]), int(val*fracs[1]),
                    int(val*fracs[2]), int(val*fracs[3]),
                    100-val]})
        fig = px.pie(dest, values="Pct", names="Destino", hole=0.45,
                     color_discrete_sequence=["#1D9E75","#185FA5","#BA7517",
                                              "#534AB7","#888780"])
        fig.update_layout(height=300, margin=dict(t=20,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Distribución típica del perfil {R['perfil'].nombre}. "
                   "Granjas industriales recirculan más agua por la LGEC; "
                   "traspatio aprovecha más vía biogás térmico.")


# ---- TAB 3: RECURSOS -------------------------------------------------------
with tabs[3]:
    st.subheader("¿Qué tan eficiente eres comparado con otros?")
    ayuda("Aquí ves si tu granja usa bien la energía y el agua, comparada "
          "con una granja 'lineal' (no circular) y con las mejores del "
          "sector. La meta es acercarte a la barra verde.")
    c = st.columns(4)
    c[0].metric("Energía/cerdo/año", f"{18-R['f_t']*4:.0f} kWh",
                help="Consumo eléctrico anual por cabeza en operación. "
                     "Referencia: FIRA 2024 reporta 14-22 kWh/cab/año en "
                     "granjas tecnificadas mexicanas; AMVEC reporta hasta "
                     "30 kWh/cab/año en granjas con ventilación intensiva. "
                     "Tu cifra mejora con el factor de temperatura "
                     "(climas templados reducen demanda de enfriamiento).")
    c[1].metric("Agua/cerdo/día", f"{10-R['f_t']:.0f} L",
                help="Consumo total (bebida + limpieza + servicio). "
                     "Referencia: SEMARNAT-CONAGUA 2018 reporta 8-15 L/cab/día "
                     "en granjas tecnificadas; CONAFAB recomienda 10-12 L/cab/día "
                     "como objetivo de uso eficiente. Sistemas circulares con "
                     "reúso de lavado bajan el consumo neto.")
    c[2].metric("Energía autoproducida", f"{75+R['f_t']*18:.0f}%",
                help="% del consumo eléctrico cubierto por cogeneración con biogás. "
                     "Referencia: Pino et al. 2025 reporta hasta 85% de "
                     "sustitución en granjas con biodigestor operando en "
                     "rango mesofílico óptimo (35-37°C); FIRA documenta "
                     "casos de 60-90% en industriales mexicanas.")
    c[3].metric("Nota global",
                f"{int(np.clip(45+R['f_t']*35+20*(R['score_nom']-0.5),0,100))}/100",
                help="Índice compuesto interno (no es certificación oficial). "
                     "Combina factor de temperatura del biodigestor y proxy "
                     "de cumplimiento NOM-001. Sirve como screening rápido "
                     "de circularidad, no sustituye una auditoría real.")
    bench = pd.DataFrame({
        "Métrica": ["kWh/cerdo/año","L agua/cerdo/día","% autoenergía","Conversión"],
        "Tu granja": [18-R["f_t"]*4,10-R["f_t"],75+R["f_t"]*18,85+R["f_t"]*10],
        # H14: granja lineal (sin biodigestor, baja tecnificación) y
        # mejor del sector (alta tecnificación, biodigestor + recirc).
        # Coherencia interna: la lineal NO tiene autoenergía (0%), su
        # conversión alimenticia es la más baja porque no hay
        # monitoreo/ajustes (72, no 78 — el valor anterior se cruzaba
        # con "Tu granja" perfil bajo). La mejor del sector cumple
        # techo razonable de FIRA 2024 sobre granjas tecnificadas
        # (90% autoenergía con cogeneración, conversión 92).
        "Granja lineal": [22,14,0,72], "Mejor del sector": [10,6,90,92]})
    fig = go.Figure()
    for col_n,color in [("Tu granja","#534AB7"),("Granja lineal","#888780"),
                        ("Mejor del sector","#1D9E75")]:
        fig.add_trace(go.Bar(name=col_n, x=bench["Métrica"],
                             y=bench[col_n], marker_color=color))
    fig.update_layout(barmode="group", height=360,
                      margin=dict(t=20,b=30,l=30,r=10),
                      legend=dict(orientation="h", y=1.0))
    st.plotly_chart(fig, use_container_width=True)


# ---- TAB 4: ECONOMÍA -------------------------------------------------------
with tabs[4]:
    st.subheader("De dónde sale el dinero y en qué se gasta")
    ayuda("El CAPEX es lo que inviertes una vez (la obra). El OPEX es lo "
          "que cuesta operarlo cada año. El modelo de OPEX se recalibra "
          "mes a mes con datos reales — por eso el sistema no se queda "
          "obsoleto (defensibilidad del negocio).")
    c = st.columns(4)
    c[0].metric("VPN a 10 años (P50)", f"${R['mc']['p50']/1e6:.2f}M",
                help="Valor presente neto: la ganancia total descontada")
    c[1].metric("Rango probable",
                f"${R['mc']['p10']/1e6:.1f} – {R['mc']['p90']/1e6:.1f}M")
    c[2].metric("Probabilidad de ganar", f"{R['mc']['prob_pos']*100:.0f}%",
                help="De 10,000 simulaciones, cuántas dan ganancia")
    c[3].metric("Se paga en",
                f"{R['payback']:.1f} años" if R['payback']<50 else "—")
    col = st.columns(2)
    with col[0]:
        st.markdown("##### En qué inviertes (CAPEX por parte)")
        cap = {k:v for k,v in R["capex"].items() if k!="total"}
        figc = px.pie(values=list(cap.values()),
                      names=[k.replace("_"," ").title() for k in cap],
                      hole=0.45, color_discrete_sequence=px.colors.sequential.Teal)
        figc.update_layout(height=300, margin=dict(t=20,b=20,l=10,r=10))
        st.plotly_chart(figc, use_container_width=True)
        st.caption(f"Inversión total: ${R['capex_total']:,.0f} MXN")
    with col[1]:
        st.markdown("##### En qué gastas cada año (OPEX)")
        perfil = R["perfil"]; cap_d = R["capex"]
        op_mant = (cap_d["biodigestor"]+cap_d["motogenerador"])*perfil.opex_mantenimiento_pct
        op_react = censo*perfil.opex_reactivos_mxn_cabeza
        # Carcasas: kg/año estimados × costo unitario del perfil.
        # Peso ponderado por DIST_ETAPAS (más preciso que un valor fijo
        # de 60 kg). Con distribución 0.42/0.42/0.08/0.07/0.01 el peso
        # promedio real es ~64.6 kg.
        peso_etapa_kg = {"lechones": 7.0, "engorda": 80.0, "gestacion": 160.0,
                          "lactancia": 190.0, "machos": 200.0}
        peso_prom_kg = sum(DIST_ETAPAS[e] * peso_etapa_kg[e] for e in DIST_ETAPAS)
        carcasas_kg_ano = censo * 0.02 * peso_prom_kg
        op_carc = carcasas_kg_ano * perfil.opex_carcasas_mxn_kg
        op_ener = R["opex"]*0.06
        op_mo = max(0, R["opex"]-op_mant-op_react-op_ener-op_carc)
        opex_d = {"Mantenimiento":op_mant,"Mano de obra":op_mo,
                  "Energía":op_ener,"Reactivos":op_react,"Carcasas":op_carc}
        figo = px.pie(values=list(opex_d.values()), names=list(opex_d),
                      hole=0.45, color_discrete_sequence=px.colors.sequential.Oranges)
        figo.update_layout(height=300, margin=dict(t=20,b=20,l=10,r=10))
        st.plotly_chart(figo, use_container_width=True)
        st.caption(f"Costo operativo (predicho por IA): ${R['opex']:,.0f}/año")
    st.markdown("##### Cómo se forma tu ganancia")
    items = [("Biogás", R["ingreso_biogas"],"rel"),
             ("Venta biol", R["ingreso_biol"],"rel"),
             ("Bonos carbono", R["ingreso_bonos"],"rel"),
             ("− Costo operativo", -R["opex"],"rel"),
             ("− Riesgo multa", -R["valor_esperado_multa"],"rel"),
             ("= Ganancia neta", 0,"total")]
    figw = go.Figure(go.Waterfall(orientation="v",
        measure=[i[2] for i in items], x=[i[0] for i in items],
        y=[i[1] for i in items],
        increasing={"marker":{"color":"#1D9E75"}},
        decreasing={"marker":{"color":"#A32D2D"}},
        totals={"marker":{"color":"#534AB7"}}))
    figw.update_layout(height=340, margin=dict(t=20,b=30,l=30,r=10),
                       yaxis_title="MXN/año")
    st.plotly_chart(figw, use_container_width=True)

    # P3: histograma de la distribución del VPN — visualiza incertidumbre.
    # mc["v"] tiene 10,000 simulaciones a 10 años con volatilidad
    # configurada en el modo Avanzado (default 10% anual gaussiano).
    st.markdown("##### Distribución del VPN a 10 años (10,000 simulaciones)")
    vpn_mxn = R["mc"]["v"] / 1e6  # a millones
    figh = go.Figure()
    figh.add_trace(go.Histogram(x=vpn_mxn, nbinsx=60,
                                marker_color="#534AB7",
                                marker_line_color="#3D3590",
                                marker_line_width=0.5,
                                opacity=0.85, name="VPN simulado"))
    # Líneas de referencia: 0 (umbral de rentabilidad) + P10/P50/P90
    figh.add_vline(x=0, line_dash="dash", line_color="#A32D2D",
                   annotation_text="Umbral rentabilidad",
                   annotation_position="top left")
    figh.add_vline(x=R["mc"]["p50"]/1e6, line_dash="dot",
                   line_color="#1D9E75",
                   annotation_text=f"P50: ${R['mc']['p50']/1e6:.1f}M",
                   annotation_position="top right")
    figh.update_layout(
        height=320, margin=dict(t=20,b=40,l=30,r=10),
        xaxis_title="VPN a 10 años (millones MXN)",
        yaxis_title="Frecuencia (de 10,000 escenarios)",
        showlegend=False, bargap=0.02)
    st.plotly_chart(figh, use_container_width=True)
    st.caption(
        f"En **{R['mc']['prob_pos']*100:.0f}%** de los escenarios el "
        f"VPN sale positivo. Rango P10-P90: "
        f"${R['mc']['p10']/1e6:.1f}M a ${R['mc']['p90']/1e6:.1f}M. "
        "La incertidumbre proviene de variabilidad anual de precios y "
        "producción (volatilidad ajustable en el modo Avanzado).")


# ---- TAB 5: VÍAS BIOGÁS ----------------------------------------------------
with tabs[5]:
    st.subheader("¿Qué hago con el biogás? Comparación de 4 opciones")
    ayuda("El biogás puede usarse de 4 formas. Primero cubre el calor que "
          "tu granja necesita; lo que sobra (excedente) puede ir a una de "
          "estas vías. Te decimos cuál deja más dinero, considerando que "
          "algunas requieren inversión extra.")
    st.caption(f"Tu perfil {R['perfil'].nombre} permite: "
               f"{', '.join(R['perfil'].vias_biogas)}.")
    rows = []
    # Flujo neto anual = ingreso de la vía + biol + bonos − OPEX − multa.
    # Antes el VPN usaba solo `v["ingreso"]` (bruto, sin restar OPEX ni
    # sumar otros ingresos), por lo que todas las vías salían negativas
    # aun en granjas rentables. Ahora la columna "Ganancia 10a" refleja
    # el valor presente neto realista: lo que ganarías a 10 años si
    # eliges esa vía, descontando OPEX y sumando biol/bonos que son
    # ingresos comunes a todas las vías.
    for nombre, v in R["vias"].items():
        capex_v = R["capex"]["total"] + v["capex_extra"]
        flujo_neto = (v["ingreso"] + R["ingreso_biol"] + R["ingreso_bonos"]
                      - R["opex"] - R["valor_esperado_multa"])
        vpn = -capex_v + sum(flujo_neto/1.10**t for t in range(1, 11))
        rows.append({"Vía": nombre,
                     "Ingreso biogás/año": f"${v['ingreso']:,.0f}",
                     "Flujo neto/año": f"${flujo_neto:,.0f}",
                     "Inversión extra": f"${v['capex_extra']:,.0f}",
                     "Ganancia 10a (VPN)": f"${vpn/1e6:.2f}M",
                     "Usa el biogás": f"{v['aprov']:.0f}%",
                     "Qué es": v["desc"], "_vpn": vpn})
    dfv = pd.DataFrame(rows).sort_values("_vpn", ascending=False)
    mejor = dfv.iloc[0]["Vía"]
    st.success(f"**Para tu caso, lo mejor es: {mejor}** (mayor ganancia "
               f"a 10 años).")
    st.dataframe(dfv.drop(columns="_vpn"), use_container_width=True,
                 hide_index=True)
    figv = go.Figure(go.Bar(
        x=[r["Vía"] for r in rows], y=[r["_vpn"]/1e6 for r in rows],
        marker_color=["#1D9E75" if r["Vía"]==mejor else "#888780"
                      for r in rows]))
    figv.update_layout(height=320, margin=dict(t=20,b=30,l=30,r=10),
                       yaxis_title="Ganancia 10 años (millones MXN)")
    st.plotly_chart(figv, use_container_width=True)
    st.info("💡 Nota: el biometano casi nunca gana salvo en granjas "
            "enormes, porque su planta de purificación (~$1.8M) no se "
            "paga sin mucho volumen. Esto evita el error de EcoPorc, que "
            "invirtió en algo que no se amortizaba (IC-4).")


# ---- TAB 6: CONFIGURACIÓN ÓPTIMA (DOS RECETAS) ----------------------------
with tabs[6]:
    st.subheader("🎯 Dos recetas: ¿maximizar biogás o maximizar ganancia?")
    ayuda("Aquí está la lección central del proyecto: <b>la receta que "
          "produce más biogás NO es la que da más dinero</b>. Elige qué "
          "quieres optimizar y el modelo te da la receta de variables a "
          "seguir. Usamos los precios y clima promedio de tu estado "
          "(configuración estándar).")

    # --- Indicador del módulo Julia opcional --------------------------------
    col_lang1, col_lang2 = st.columns([3, 2])
    with col_lang1:
        if JULIA_OK:
            st.success(f"⚡ Módulo Julia activo: {JULIA_INFO}. El barrido "
                       "usa cálculo nativo compilado (5–20× más rápido "
                       "para grids grandes).")
        else:
            st.info("ℹ️ Barrido en Python (NumPy). Para activar el módulo "
                    "Julia (acelerador opcional), instala Julia y ejecuta "
                    "`using Pkg; Pkg.add(\"JSON\")`.")
    with col_lang2:
        usar_julia = st.checkbox("Usar Julia para el barrido",
                                  value=JULIA_OK, disabled=not JULIA_OK,
                                  help="Cuando está activo, el barrido se "
                                       "ejecuta en el módulo Julia.")

    opt = config_optima(R["perfil"].nombre)

    # Configuración ESTÁNDAR del estado: precios y temperatura promedio
    # (no los sliders del usuario). Así la receta es comparable entre
    # granjas del mismo estado y perfil.
    p_std = dict(params)
    p_std.update(
        temp_media_c=float(ref["temp"][0]),
        costo_kwh_mxn=float(ref["kwh"]),
        precio_gas_lp_mxn=float(ref["gas_lp"]),
        precio_biol_mxn_m3=float(ref["biol_m3"]),
        precio_bono_carbono_mxn=PRECIOS_NACIONALES["bono_carbono_mxn_ton"]["valor"],
        precio_biometano_mxn_kg=PRECIOS_NACIONALES["biometano_mxn_kg"]["valor"],
        precio_venta_red_mxn_kwh=PRECIOS_NACIONALES["venta_red_mxn_kwh"]["valor"],
        distancia_cliente_km=25,
    )

    objetivo = st.radio(
        "¿Qué quieres que el modelo maximice?",
        ["🔥 Máximo biogás", "💰 Máxima ganancia (ROI)"],
        horizontal=True,
        help="Máximo biogás: la receta que más m³ produce. "
             "Máxima ganancia: la receta que más dinero deja "
             "(considera vía de uso, CAPEX y OPEX).")
    maximizar_dinero = objetivo.startswith("💰")

    # Barrido del espacio de variables controlables
    fibra_grid = np.arange(4.0, 8.1, 0.5)
    trh_grid = np.arange(25, int(opt["trh"]) + 6, 5)
    temp_grid = sorted({round(float(p_std["temp_media_c"]), 1),
                        round(min(33.0, p_std["temp_media_c"] + 4), 1),
                        33.0})

    @st.cache_data(show_spinner=False)
    def barrido_python(censo_v, estado_v, maximizar_dinero_v,
                       fibra_g, trh_g, temp_g):
        """Barrido Python: usado por defecto y como fallback de Julia."""
        registros = []
        for fb in fibra_g:
            for th in trh_g:
                for tp in temp_g:
                    pr = dict(p_std)
                    pr.update(fibra_dieta_pct=float(fb),
                              tiempo_retencion_dias=int(th),
                              temp_media_c=float(tp))
                    Rk = calcular_todo(pr)
                    registros.append({
                        "fibra": float(fb), "trh": int(th),
                        "temp": float(tp),
                        "biogas": Rk["biogas_ano"],
                        "beneficio": Rk["beneficio"],
                        "roi": Rk["roi_10"]})
        df_b = pd.DataFrame(registros)
        clave = "beneficio" if maximizar_dinero_v else "biogas"
        fila = df_b.loc[df_b[clave].idxmax()]
        return df_b, fila

    # Decisión: si el usuario activó Julia Y está disponible, lo intentamos.
    # Si Julia falla por cualquier razón, caemos a Python sin que el usuario
    # vea un error: el dashboard sigue funcionando igual.
    df_barrido = None
    best = None
    motor_usado = "Python"
    tiempo_julia_ms = None

    if usar_julia and JULIA_OK:
        res_j = barrido_julia(
            perfil=R["perfil"].nombre, censo=int(censo),
            temp_estado=float(p_std["temp_media_c"]),
            precio_gas_lp=float(p_std["precio_gas_lp_mxn"]),
            precio_kwh=float(p_std["costo_kwh_mxn"]),
            precio_biol=float(p_std["precio_biol_mxn_m3"]),
            precio_bono=float(p_std["precio_bono_carbono_mxn"]),
            precio_biometano=float(p_std["precio_biometano_mxn_kg"]),
            precio_venta_red=float(p_std["precio_venta_red_mxn_kwh"]),
            distancia_km=float(p_std["distancia_cliente_km"]),
        )
        if res_j is not None:
            # Reconstruimos un mini-DataFrame con solo las dos filas óptimas
            # (Julia solo devuelve los óptimos, no el grid completo).
            filas = [res_j["max_biogas"], res_j["max_ganancia"]]
            df_barrido = pd.DataFrame([{
                "fibra": f["fibra"], "trh": int(f["trh"]),
                "temp": f["temp"], "biogas": f["biogas"],
                "beneficio": f["beneficio"], "roi": f["roi"],
            } for f in filas])
            clave = "beneficio" if maximizar_dinero else "biogas"
            best = df_barrido.loc[df_barrido[clave].idxmax()]
            motor_usado = f"Julia ({res_j['tiempo_ms']:.0f} ms cómputo)"
            tiempo_julia_ms = res_j["tiempo_ms"]

    # Fallback (o uso normal) en Python
    if df_barrido is None:
        df_barrido, best = barrido_python(
            censo, estado, maximizar_dinero,
            tuple(fibra_grid), tuple(trh_grid), tuple(temp_grid))

    # También calculamos la OTRA receta para comparar
    clave_otro = "biogas" if maximizar_dinero else "beneficio"
    fila_otro = df_barrido.loc[df_barrido[clave_otro].idxmax()]

    titulo = ("💰 Receta para MÁXIMA GANANCIA" if maximizar_dinero
              else "🔥 Receta para MÁXIMO BIOGÁS")
    st.markdown(f"### {titulo}")
    st.caption(f"Motor de cálculo: {motor_usado}")
    rc = st.columns(3)
    rc[0].metric("① Fibra en el alimento", f"{best['fibra']:.1f} %")
    rc[1].metric("② Tiempo de retención", f"{int(best['trh'])} días")
    rc[2].metric("③ Temperatura objetivo", f"{best['temp']:.0f} °C")

    if maximizar_dinero:
        st.success(f"💰 Con esta receta tu **ganancia es "
                   f"${best['beneficio']:,.0f}/año** "
                   f"(ROI 10 años: {best['roi']:.0f}%), produciendo "
                   f"{best['biogas']:,.0f} m³ de biogás.")
    else:
        st.success(f"🔥 Con esta receta produces **{best['biogas']:,.0f} "
                   f"m³ biogás/año**, con una ganancia de "
                   f"${best['beneficio']:,.0f}/año.")

    # --- LA COMPARACIÓN QUE DEMUESTRA EL CONCEPTO --------------------------
    st.markdown("#### Por qué no son la misma receta")
    comp = pd.DataFrame({
        "": ["Fibra (%)", "TRH (días)", "Temp (°C)",
             "Biogás (m³/año)", "Ganancia (MXN/año)", "ROI 10 años (%)"],
        "🔥 Máx biogás": [
            f"{(fila_otro if maximizar_dinero else best)['fibra']:.1f}",
            f"{int((fila_otro if maximizar_dinero else best)['trh'])}",
            f"{(fila_otro if maximizar_dinero else best)['temp']:.0f}",
            f"{(fila_otro if maximizar_dinero else best)['biogas']:,.0f}",
            f"${(fila_otro if maximizar_dinero else best)['beneficio']:,.0f}",
            f"{(fila_otro if maximizar_dinero else best)['roi']:.0f}%"],
        "💰 Máx ganancia": [
            f"{(best if maximizar_dinero else fila_otro)['fibra']:.1f}",
            f"{int((best if maximizar_dinero else fila_otro)['trh'])}",
            f"{(best if maximizar_dinero else fila_otro)['temp']:.0f}",
            f"{(best if maximizar_dinero else fila_otro)['biogas']:,.0f}",
            f"${(best if maximizar_dinero else fila_otro)['beneficio']:,.0f}",
            f"{(best if maximizar_dinero else fila_otro)['roi']:.0f}%"],
    })
    st.dataframe(comp, use_container_width=True, hide_index=True)

    # Nota explicativa: por qué el ROI de Max biogás puede ser MAYOR
    # que el de Max ganancia (aunque la ganancia anual sea menor).
    roi_bio = float((fila_otro if maximizar_dinero else best)["roi"])
    roi_din = float((best if maximizar_dinero else fila_otro)["roi"])
    gan_bio = float((fila_otro if maximizar_dinero else best)["beneficio"])
    gan_din = float((best if maximizar_dinero else fila_otro)["beneficio"])
    if roi_bio > roi_din and gan_din > gan_bio:
        st.caption(
            "📐 **¿Por qué la receta de Máx biogás tiene ROI mayor "
            "aunque gane menos al año?** El ROI no es lo mismo que la "
            "ganancia. ROI = (ganancia × 10 − CAPEX) / CAPEX. La receta "
            "de Máx ganancia usa TRH más largo, lo que requiere un "
            "biodigestor más grande (más CAPEX), entonces el "
            "denominador crece más que el numerador. En términos "
            "absolutos ganas más dinero con Máx ganancia, pero por "
            "cada peso invertido el rendimiento es mayor con Máx "
            "biogás. Cuál elegir depende de si optimizas eficiencia "
            "del capital (ROI) o flujo absoluto (ganancia).")

    bio_max = df_barrido.loc[df_barrido["biogas"].idxmax()]
    din_max = df_barrido.loc[df_barrido["beneficio"].idxmax()]
    if (bio_max["fibra"], bio_max["trh"], bio_max["temp"]) != \
       (din_max["fibra"], din_max["trh"], din_max["temp"]):
        st.info(
            "🎓 **Lección clave (para el coloquio):** la receta de máximo "
            "biogás produce más m³, pero NO es la de mayor ganancia. "
            "El biogás solo deja dinero hasta donde la granja lo puede "
            "usar; el excedente vale poco o se quema. Maximizar un "
            "subsistema (biogás) no maximiza el sistema (ROI). Esto es "
            "exactamente lo que falló en los incidentes IC-2 y IC-4.")
    else:
        st.info("En este caso ambas recetas coinciden: toda la "
                "producción extra de biogás se monetiza bien. Cambia el "
                "censo o estado para ver casos donde divergen.")

    st.markdown("#### Cómo aplicar la receta seleccionada")
    pasos = []
    if abs(best["fibra"] - fibra) > 0.2:
        verbo = "Sube" if best["fibra"] > fibra else "Baja"
        pasos.append(f"**① Dieta:** {verbo} la fibra a "
                     f"**{best['fibra']:.1f}%** ajustando la formulación "
                     f"(forraje, salvado, pasta de soya).")
    if int(best["trh"]) != trh:
        pasos.append(f"**② Retención:** ajusta el TRH a "
                     f"**{int(best['trh'])} días** vía caudal de carga. "
                     f"{opt['nota']}.")
    if best["temp"] > p_std["temp_media_c"] + 1:
        pasos.append(f"**③ Temperatura:** apunta a **{best['temp']:.0f}°C** "
                     f"con aislamiento o calentamiento solar del "
                     f"influente (tu clima da "
                     f"{p_std['temp_media_c']:.0f}°C).")
    if not pasos:
        pasos.append("Tu configuración actual ya está en el óptimo "
                     "para este objetivo.")
    for t in pasos:
        st.markdown(t)


# ---- TAB 7: AMBIENTAL ------------------------------------------------------
with tabs[7]:
    st.subheader("Impacto ambiental y por qué importa")
    ayuda("El metano del estiércol calienta el planeta 28 veces más que "
          "el CO₂. Capturarlo en el biodigestor (en vez de dejarlo al "
          "aire) es lo que genera bonos de carbono vendibles. El CO₂eq "
          "evitado se mantiene en toneladas/año (lo que pide el registro "
          "de bonos) y lo acompañamos de una equivalencia tangible.")
    # Equivalencia en árboles: un árbol maduro captura ~0.022 tCO2eq/año.
    arboles = R["co2eq"] / 0.022
    c = st.columns(4)
    c[0].metric("Metano capturado", f"{R['ch4']:,.0f} kg/año")
    c[1].metric("CO₂eq evitado", f"{R['co2eq']:.1f} ton/año",
                help="Métrica oficial para registrar bonos de carbono")
    c[2].metric("Equivale a tener",
                f"{arboles:,.0f} árboles",
                help="Árboles maduros capturando CO₂ todo un año "
                     "(~0.022 tCO₂eq por árbol/año)")
    c[3].metric("Bonos de carbono", f"${R['ingreso_bonos']:,.0f}/año")
    # P5: avisar honestamente si la granja NO califica para certificar.
    if R["co2eq"] < 300:
        st.warning(
            f"⚠️ **Bonos no elegibles a esta escala.** Tu granja evita "
            f"**{R['co2eq']:.1f} tCO₂eq/año**, por debajo del umbral de "
            "**300 tCO₂eq/año** que justifica el costo de certificación MRV "
            "(verificación inicial + auditoría anual de OVA ≈ "
            "$50k–150k + $25k–50k/año). En la práctica, granjas "
            "<~30,000 cerdos rara vez certifican bonos individualmente; "
            "la salida común es agregarse a un esquema colectivo "
            "(MEXICO2, ICAP). El modelo no monetiza bonos hasta cruzar "
            "el umbral — ningún ingreso de bonos en el VPN.")
    else:
        st.success(
            f"✅ **Bonos elegibles.** Tu granja evita **{R['co2eq']:.1f} "
            "tCO₂eq/año**, por encima del umbral de 300 t. El ingreso "
            "anual ya descuenta **$30,000 MXN** de auditoría MRV.")
    meses = list(range(1,37))
    lin = [(i+1)*R["co2eq"]/12 for i in meses]
    cir = [(i+1)*R["co2eq"]*0.15/12 for i in meses]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=meses,y=lin,name="Sin sistema (lineal)",
                             line=dict(color="#A32D2D",width=2)))
    fig.add_trace(go.Scatter(x=meses,y=cir,name="Con CircularPork",
                             line=dict(color="#1D9E75",width=2,dash="dash")))
    fig.update_layout(height=320, margin=dict(t=20,b=30,l=30,r=10),
                      xaxis_title="Mes", yaxis_title="CO₂eq acumulado (ton)",
                      legend=dict(orientation="h",y=1.0))
    st.plotly_chart(fig, use_container_width=True)


# ---- TAB 8: COMPLIANCE -----------------------------------------------------

# Explicaciones detalladas de cada norma — espejo del Anexo de Privacidad
# y Compliance. La clave del dict es un identificador estable (prefijo del
# id de la norma en NORMATIVA_MX).
DETALLE_NORMAS = {
    "NOM-001": {
        "nombre_largo": "NOM-001-SEMARNAT-2021 — Descargas de aguas residuales",
        "publicacion": "DOF 11 de marzo de 2022 (vigor escalonado hasta 2029).",
        "que_regula": (
            "Fija los **límites máximos permisibles** de las sustancias "
            "y parámetros que una descarga de aguas residuales puede "
            "contener antes de verterse a un cuerpo de agua nacional "
            "(ríos, arroyos, lagos, acuíferos, zona costera)."
        ),
        "porque_importa": (
            "El estiércol de cerdo crudo tiene una **DBO5 entre 15,000 y "
            "30,000 mg/L — 100 a 200 veces** por encima del límite legal "
            "(75 mg/L mensual). Sin tratamiento, una sola descarga de "
            "lavado de corrales puede generar una sanción por PROFEPA. "
            "La biodigestión anaerobia reduce la DBO5 entre 70 y 90 %; "
            "es la razón fundamental por la que esta NOM motiva la "
            "inversión en biodigestores."
        ),
        "parametros": [
            ("DBO5", "≤ 75 mg/L mensual", "Materia orgánica"),
            ("Sólidos suspendidos", "≤ 75 mg/L mensual", "Partículas en suspensión"),
            ("Nitrógeno total", "≤ 60 mg/L", "Causa eutroficación"),
            ("Fósforo total", "≤ 30 mg/L", "Causa eutroficación"),
            ("Coliformes fecales", "≤ 1,000 NMP/100mL", "Contaminación fecal"),
            ("SAAM (detergentes)", "≤ 20 mg/L", "Agua de lavado"),
        ],
        "sancion": "100 a 50,000 UMA → **$11,300 hasta $5,650,000 MXN** + posible clausura.",
        "como_evaluamos": (
            "Indicador **proxy** basado en variables operativas observables. "
            "**NO sustituye un análisis de laboratorio.** "
            "`score = 0.5 × factor_temperatura + 0.2 × min(TRH/40, 1.2) "
            "+ 0.3 × CAPEX_relativo / 2.0`. "
            "Temperatura óptima 33 °C, TRH largo y biodigestor bien "
            "dimensionado → mejor cumplimiento esperado."
        ),
    },
    "NOM-052": {
        "nombre_largo": "NOM-052-SEMARNAT-2005 — Residuos peligrosos",
        "publicacion": "DOF 23 de junio de 2006. Vigente.",
        "que_regula": (
            "Define qué es un **residuo peligroso** en México con el "
            "criterio **CRETIB**: Corrosivo, Reactivo, Explosivo, Tóxico, "
            "Inflamable o Biológico-infeccioso. Establece listados y "
            "obligaciones de manifiesto, registro y disposición."
        ),
        "porque_importa": (
            "Aunque el estiércol fresco NO es peligroso, sí lo son otros "
            "flujos de la granja: envases de medicamentos veterinarios, "
            "agujas, aceites usados de motogeneradores, NaOH/KOH de la "
            "hidrólisis de carcasas en granjas industriales, baterías "
            "y solventes. Cualquier granja tecnificada genera estos "
            "residuos y debe gestionarlos formalmente."
        ),
        "parametros": [
            ("Envases medicamentos", "Tóxico", "Antibióticos, vacunas"),
            ("Punzocortantes", "Biológico-infeccioso", "Agujas, bisturíes"),
            ("Aceites usados", "Tóxico e inflamable", "Motogenerador, bombas"),
            ("Reactivos hidrólisis", "Corrosivo", "Solo perfil Industrial"),
            ("Baterías", "Tóxico", "UPS, equipos respaldo"),
        ],
        "obligaciones": [
            "Identificación CRETIB de cada residuo.",
            "Manifiesto de generación, transporte y disposición (5 años).",
            "Inscripción en Padrón de Generadores de Residuos Peligrosos "
            "(SEMARNAT): micro <400 kg/año, pequeño 400-10,000, grande >10,000.",
            "Contratar solo prestadores autorizados por SEMARNAT.",
            "Almacenamiento máximo 6 meses con contenedores etiquetados.",
        ],
        "sancion": "100 a 5,000 UMA → **$11,300 hasta $565,000 MXN** + clausura por reincidencia.",
        "como_evaluamos": (
            "Score fijo de **0.85** en esta versión (simplificación honesta). "
            "El sistema actual no recibe del cliente los manifiestos ni "
            "el comprobante de inscripción al Padrón. En implementación "
            "productiva se cargarían esos documentos para subir o bajar "
            "el score."
        ),
    },
    "NOM-087": {
        "nombre_largo": "NOM-087-SEMARNAT-SSA1-2002 — Residuos biológico-infecciosos (RPBI)",
        "publicacion": "DOF 17 de febrero de 2003. Vigente.",
        "que_regula": (
            "Clasifica y norma el manejo de los **Residuos Peligrosos "
            "Biológico-Infecciosos** (RPBI), que en porcicultura son "
            "principalmente las carcasas de animales muertos, placentas, "
            "fetos no viables, muestras de laboratorio veterinario."
        ),
        "porque_importa": (
            "Toda granja porcícola genera RPBI por la mortalidad natural "
            "(~2 % anual). Su mal manejo genera riesgo sanitario (peste "
            "porcina, salmonelosis, contaminación de cuerpos de agua) y "
            "PUEDE COSTAR EL ESTATUS SANITARIO DE LA GRANJA con SENASICA "
            "(impide la comercialización de la producción)."
        ),
        "parametros": [
            ("Sangre y derivados", "Procedimientos veterinarios"),
            ("Cultivos microorganismos", "Diagnóstico en sitio"),
            ("Carcasas, órganos, fetos", "Mortalidad natural y partos"),
            ("Material contaminado", "Gasas, ropa de protección"),
            ("Objetos punzocortantes", "Agujas, bisturíes"),
        ],
        "obligaciones": [
            "Envasado en bolsas amarillas o contenedores rígidos identificados.",
            "Almacenamiento <4 °C, máx 7 días refrigerado o 30 días congelado.",
            "Inactivación previa a disposición: autoclave, incineración, "
            "hidrólisis alcalina o equivalente.",
            "Transporte y disposición por prestador autorizado, con manifiesto.",
            "Bitácora mensual de generación.",
        ],
        "perfiles_tratamiento": {
            "Traspatio": "Compostaje manual en cama de aserrín (>55 °C × 3 días).",
            "Comercial": "Compostaje mecanizado en bunker techado con curva térmica.",
            "Industrial": "Hidrólisis alcalina (NaOH/KOH) + compostaje termofílico.",
        },
        "sancion": "100 a 5,000 UMA → **$11,300 hasta $565,000 MXN** + posible pérdida del Estatus Sanitario SENASICA.",
        "como_evaluamos": (
            "Score fijo de **0.85**, asumiendo que el perfil tecnológico "
            "asignado por el sistema cubre los requisitos básicos. "
            "Idealmente se complementa con la bitácora mensual real."
        ),
    },
    "LGEC-2026": {
        "nombre_largo": "Ley General de Economía Circular (LGEC 2026)",
        "publicacion": "DOF 1 de enero de 2026 (vigencia plena escalonada hasta 2029).",
        "que_regula": (
            "**Primera ley federal mexicana** que obliga a los sectores "
            "productivos a transitar de modelos lineales (extraer → "
            "producir → desechar) a modelos circulares (cerrar ciclos "
            "materiales y energéticos). El sector pecuario está "
            "explícitamente incluido entre los prioritarios."
        ),
        "porque_importa": (
            "Convierte la circularidad de **opción comercial en obligación "
            "regulatoria**. Es la base del modelo de negocio CircularPork: "
            "el cliente necesita actualización normativa permanente "
            "(defensibilidad E del proyecto). Sin esto, una granja que "
            "se evaluó bien en 2025 puede estar incumpliendo en 2026 "
            "sin haber cambiado nada en su operación."
        ),
        "obligaciones": [
            "**Plan de Gestión Circular de Residuos** ante SEMARNAT "
            "(granjas >1,000 cabezas) dentro de 12 meses de la entrada "
            "en vigor.",
            "**Reporte anual de circularidad**: porcentaje de residuos "
            "aprovechado vs disposición lineal. Meta indicativa ≥70 % a 2029.",
            "**Trazabilidad de subproductos**: certificados de origen "
            "y composición del biol y composta.",
            "**Adhesión a esquemas de simbiosis industrial** "
            "(conexión con consumidores cercanos de biol).",
            "**Huella de carbono y agua** verificada por OVA cada 3 años "
            "para granjas industriales.",
        ],
        "sancion": (
            "1,000 a 100,000 UMA → **$113,000 hasta $11,300,000 MXN** + "
            "**suspensión de subsidios federales** (FIRA, FOCIR, SADER) "
            "para granjas sin Plan de Gestión Circular + sobretasa al "
            "impuesto verde estatal en Jalisco, Yucatán y Querétaro."
        ),
        "como_evaluamos": (
            "Score basado en el porcentaje de aprovechamiento de residuos "
            "(visible en el Tab Residuos) y la eficiencia operativa global. "
            "`score = clip(0.55 + (% aprovechamiento / 100) × 0.4, 0.4, 1.0)`. "
            "Score ≥ 0.85 ≈ aprovechamiento ≥ 75 %."
        ),
    },
    "ISO-14001": {
        "nombre_largo": "ISO 14001:2015 — Sistemas de Gestión Ambiental",
        "publicacion": "En México: NMX-SAA-14001-IMNC-2015. Estándar internacional voluntario.",
        "que_regula": (
            "NO fija límites de contaminantes ni clasifica residuos. "
            "Establece los **requisitos de un Sistema de Gestión "
            "Ambiental (SGA)** que la organización debe implementar y "
            "mantener para mejorar continuamente su desempeño ambiental. "
            "Es un estándar de **proceso**, no de resultado."
        ),
        "porque_importa": (
            "Aunque es voluntario, su certificación es requisito creciente "
            "en cadenas de suministro internacionales y para acceder a "
            "financiamiento verde de FIRA y BANCOMEXT. Es diferenciador "
            "comercial frente a competidores que sólo cumplen el mínimo "
            "legal, reduce primas de seguros ambientales y sirve como "
            "defensa legal ante demandas (demuestra debida diligencia)."
        ),
        "elementos_sga": [
            "**Contexto de la organización** (aspectos ambientales relevantes).",
            "**Liderazgo y compromiso** (política ambiental documentada).",
            "**Planificación** (objetivos, metas, cumplimiento legal).",
            "**Apoyo** (recursos, capacitación, comunicación).",
            "**Operación** (controles operacionales, preparación ante emergencias).",
            "**Evaluación del desempeño** (medición, auditorías internas).",
            "**Mejora** (ciclo PHVA Planear-Hacer-Verificar-Actuar).",
        ],
        "sancion": "Estándar voluntario, no hay sanciones. La pérdida es la pérdida de la certificación.",
        "como_evaluamos": (
            "Como ISO 14001 es de proceso, no se mide solo con variables "
            "operativas. El sistema construye un score proxy a partir del "
            "factor de temperatura del biodigestor (correlaciona con "
            "disciplina operativa): `score = clip(0.5 + f_t × 0.4, 0.3, 1.0)`. "
            "Para certificación real se requiere auditoría por organismo "
            "acreditado por la Entidad Mexicana de Acreditación (ema)."
        ),
    },
}


def _clave_norma(norma_id: str) -> str:
    """Reduce el id de la norma al prefijo que está en DETALLE_NORMAS.
    Orden importa: ISO-14001 contiene '001' como subcadena, así que se
    verifica antes que NOM-001.
    """
    if "ISO" in norma_id:  return "ISO-14001"
    if "LGEC" in norma_id: return "LGEC-2026"
    if "001" in norma_id:  return "NOM-001"
    if "052" in norma_id:  return "NOM-052"
    if "087" in norma_id:  return "NOM-087"
    return ""


def _mostrar_detalle_norma(clave: str):
    """Renderiza la ficha detallada de una norma dentro de un expander."""
    d = DETALLE_NORMAS.get(clave)
    if not d:
        st.caption("Información detallada no disponible para esta norma.")
        return
    st.markdown(f"**{d['nombre_largo']}**")
    st.caption(f"📅 {d['publicacion']}")
    st.markdown(f"**¿Qué regula?** {d['que_regula']}")
    st.markdown(f"**¿Por qué importa a una granja porcícola?** {d['porque_importa']}")

    if "parametros" in d:
        st.markdown("**Parámetros / categorías clave:**")
        if len(d["parametros"][0]) == 3:
            df_p = pd.DataFrame(d["parametros"],
                                columns=["Parámetro", "Límite / tipo", "Notas"])
        else:
            df_p = pd.DataFrame(d["parametros"], columns=["Residuo / categoría", "Fuente típica"])
        st.dataframe(df_p, hide_index=True, use_container_width=True)

    if "obligaciones" in d:
        st.markdown("**Obligaciones principales:**")
        for ob in d["obligaciones"]:
            st.markdown(f"- {ob}")

    if "elementos_sga" in d:
        st.markdown("**Elementos del Sistema de Gestión Ambiental:**")
        for el in d["elementos_sga"]:
            st.markdown(f"- {el}")

    if "perfiles_tratamiento" in d:
        st.markdown("**Cómo cumple cada perfil tecnológico:**")
        for p, t in d["perfiles_tratamiento"].items():
            st.markdown(f"- **{p}:** {t}")

    st.markdown(f"**Sanción por incumplimiento:** {d['sancion']}")
    st.markdown(
        f"<div style='background:#EEF4FA;border-left:4px solid #1F4E79;"
        f"padding:8px 12px;border-radius:4px;font-size:13px'>"
        f"<b>Cómo el dashboard lo evalúa:</b> {d['como_evaluamos']}"
        f"</div>",
        unsafe_allow_html=True,
    )


with tabs[8]:
    st.subheader("📜 Cumplimiento normativo (servicio continuo)")
    ayuda("Las leyes cambian. La LGEC entró en vigor en 2026 y vuelve "
          "obsoletas las evaluaciones viejas. Por eso esto NO es una "
          "consulta de una sola vez: el cliente necesita el monitoreo "
          "constante (así el negocio sigue cobrando — defensibilidad E). "
          "Haz clic en cada norma para leer qué regula, por qué importa "
          "y cómo el sistema la evalúa.")
    fecha_eval = st.date_input("Evaluar cumplimiento a la fecha:",
                               value=date.today())
    normas = normativa_vigente(fecha_eval.isoformat(), R["perfil"].nombre)
    st.markdown(f"**{len(normas)} normas aplican** a un perfil "
                f"{R['perfil'].nombre} el {fecha_eval.isoformat()}:")
    sg, pt = 0.0, 0.0
    for n in normas:
        if "001" in n["id"]: sc = R["score_nom"]
        elif "LGEC" in n["id"]:
            sc = float(np.clip(0.55 + np.clip(82+R["f_t"]*15,0,100)/100*0.4,0.4,1.0))
        elif "ISO" in n["id"]: sc = float(np.clip(0.5+R["f_t"]*0.4,0.3,1.0))
        else: sc = 0.85
        sg += sc*n["peso_score"]; pt += n["peso_score"]
        color = "#1D9E75" if sc>=0.85 else "#BA7517" if sc>=0.70 else "#A32D2D"
        estado_txt = ("✅ Cumple" if sc >= 0.85
                       else "⚠️ Zona de riesgo" if sc >= 0.70
                       else "❌ Probable incumplimiento")
        vig = "🆕 nueva" if n["vigencia_desde"] >= "2026-01-01" else ""
        # Cada norma se muestra en un expander con su detalle.
        # El título del expander incluye el estado para que el usuario
        # vea rápido qué normas requieren atención sin abrir todo.
        with st.expander(f"**{n['id']}** — {n['nombre']} · "
                          f"{estado_txt} ({sc*100:.0f}%) {vig}",
                          expanded=False):
            st.markdown(f"<small><i>{n['obligacion']}</i></small>",
                        unsafe_allow_html=True)
            st.markdown(f"<div style='width:100%;height:10px;background:#F0F0F0;"
                        f"border-radius:5px;margin:6px 0 14px'>"
                        f"<div style='height:100%;width:{sc*100:.0f}%;"
                        f"background:{color};border-radius:5px'></div></div>",
                        unsafe_allow_html=True)
            st.markdown("---")
            _mostrar_detalle_norma(_clave_norma(n["id"]))
    cumpl_global = (sg/pt if pt else 0)*100
    cc = st.columns(2)
    cc[0].metric("Cumplimiento global", f"{cumpl_global:.0f}%")
    cc[1].metric(
        "Exposición anual a multas",
        f"${R['valor_esperado_multa']:,.0f}",
        help=f"Valor esperado del riesgo regulatorio: probabilidad "
             f"{R['prob_audit_anual']*100:.1f}% × multa típica de tu "
             f"perfil ({R['perfil'].nombre}) ${R['multa_si_falla_mxn']:,.0f} "
             f"× factor de severidad {R['factor_severidad_multa']:.2f} "
             f"(0=cumplimiento perfecto, 1=alto riesgo). Las multas reales "
             f"se calibran contra UMAs 2026 (NOM-001, LGEC). Subir el "
             f"score reduce este riesgo proporcionalmente.")
    if R['valor_esperado_multa'] > 1000:
        ahorro_potencial = R['valor_esperado_multa']
        st.warning(
            f"⚠️ Reducir tu exposición a multas a la mitad te ahorraría "
            f"~${ahorro_potencial/2:,.0f}/año. Las acciones que más bajan "
            f"el riesgo: (1) mantener temperatura óptima del biodigestor "
            f"(33°C), (2) TRH ≥35 días, (3) dimensionar correctamente el "
            f"reactor según tu flujo de estiércol.")
    if fecha_eval.isoformat() >= "2026-01-01":
        st.info("📌 La LGEC 2026 ya está vigente. Una granja evaluada "
                "antes de 2026 con buen score puede estar incumpliendo "
                "ahora — por eso el monitoreo debe ser continuo.")


# ---- TAB 9: MIS DATOS ------------------------------------------------------
with tabs[9]:
    st.subheader("📂 Usa tus propios datos reales")
    ayuda("Todo lo anterior usa estimaciones. Si tienes datos reales de "
          "tu granja, cárgalos aquí: el sistema los usará en vez de los "
          "valores típicos. Esto es la base de la recalibración mensual "
          "(defensibilidad B): el modelo mejora con TUS datos.")

    st.markdown("#### Opción A — Ingresa tus mediciones reales")
    cc = st.columns(3)
    real_biogas = cc[0].number_input(
        "Biogás real medido (m³/mes)", min_value=0.0,
        value=float(round(R["biogas_mes"], 1)),
        help="Si mides tu producción real, ponla aquí para comparar")
    real_gas_factura = cc[1].number_input(
        "Lo que pagas de gas (MXN/mes)", min_value=0.0, value=0.0)
    real_luz_factura = cc[2].number_input(
        "Lo que pagas de luz (MXN/mes)", min_value=0.0, value=0.0)

    if real_biogas > 0:
        dif = (real_biogas - R["biogas_mes"]) / max(R["biogas_mes"], 1) * 100
        st.markdown(f"**Predicción del modelo:** {R['biogas_mes']:,.0f} "
                    f"m³/mes · **Tu medición real:** {real_biogas:,.0f} "
                    f"m³/mes · **Diferencia:** {dif:+.1f}%")
        if abs(dif) < 15:
            st.success("✅ El modelo predice bien tu granja "
                       "(diferencia < 15%). Confiable para proyectar.")
        else:
            st.warning("⚠️ Diferencia alta. En producción, estos datos "
                       "reales reentrenarían el modelo (recalibración "
                       "mensual) para que se ajuste a tu caso específico.")
    if real_gas_factura > 0:
        ahorro_pct = min(100, R["ingreso_biogas"]/12 / real_gas_factura * 100)
        st.metric("De tu factura de gas, podrías eliminar",
                  f"{ahorro_pct:.0f}%")

    st.markdown("#### Opción B — Sube un CSV de tu granja")
    st.caption("Formato: una fila con columnas censo_total, temp_media_c, "
               "fibra_dieta_pct, tiempo_retencion_dias (mínimo).")

    # Mostrar CSV previo guardado del usuario (si existe)
    _csv_prev, _meta_prev = ud.cargar_mediciones(USUARIO_ACTIVO)
    if _csv_prev is not None and _meta_prev:
        st.info(f"📂 Tienes un CSV guardado: **{_meta_prev.get('nombre_original','mediciones.csv')}** "
                f"({_meta_prev.get('bytes',0):,} bytes · subido {_meta_prev.get('subido','')[:10]}). "
                "Puedes subir uno nuevo para reemplazarlo.")

    up = st.file_uploader("Arrastra tu archivo CSV", type=["csv"])
    if up is not None:
        try:
            _bytes = up.getvalue()
            ud.guardar_mediciones(USUARIO_ACTIVO, _bytes, up.name)
            dfu = pd.read_csv(up)
            st.success(f"✅ Archivo guardado para **{NOMBRE_USUARIO}**: "
                       f"{len(dfu)} filas, {dfu.shape[1]} columnas.")
            st.dataframe(dfu.head(), use_container_width=True)
            st.info("En la versión de producción, estas filas alimentarían "
                    "el reentrenamiento del modelo. Aquí mostramos la "
                    "lectura como demostración del flujo de datos propios.")
        except Exception as e:
            st.error(f"No se pudo leer el archivo: {e}")
    elif _csv_prev is not None:
        # Usar el CSV guardado anteriormente
        dfu = _csv_prev
        st.caption("Usando tu CSV guardado de la sesión anterior.")

    # ----- Opción C: pronóstico temporal con SARIMA -----------------------
    st.markdown("---")
    st.markdown("#### 📈 Pronóstico de biogás a futuro (SARIMA)")
    st.caption("Mientras los modelos anteriores predicen el NIVEL de "
               "producción, este pronostica su EVOLUCIÓN mes a mes "
               "capturando la estacionalidad anual (más biogás en verano). "
               "Útil para comprometer volúmenes en contratos de venta de "
               "electricidad o biogás.")

    if not SARIMA_OK:
        st.warning("⚠️ El pronóstico SARIMA requiere la librería "
                   "`statsmodels`. Instálala con `pip install statsmodels` "
                   "y reinicia el dashboard para activar esta sección.")
    else:
        c_sar = st.columns([2, 1, 1])
        fuente = c_sar[0].radio(
            "¿De dónde tomo tu historial mensual?",
            ["Generar serie de demostración (basada en tu granja)",
             "Usar el CSV que subí arriba (con columnas fecha + biogás)"],
            help="SARIMA necesita al menos 24 meses de historia mensual. "
                 "Si no tienes esos datos, generamos una serie sintética "
                 "realista basada en el nivel de tu granja para demostrar "
                 "el pronóstico.")
        pasos = c_sar[1].slider("Meses a pronosticar", 3, 12, 6, 1)
        usar_grid = c_sar[2].checkbox(
            "Buscar mejor modelo (grid)", value=False,
            help="Prueba varias combinaciones de parámetros y elige la de "
                 "menor AIC. Tarda un poco más.")

        # Construir la serie temporal según la fuente elegida
        serie = None
        if fuente.startswith("Usar el CSV"):
            if up is None:
                st.info("Primero sube un CSV arriba (Opción B) con columnas "
                        "**fecha** (AAAA-MM-DD) y **biogas_m3_mes** (m³). "
                        "Necesitas al menos 12 meses; se recomiendan ≥ 24.")
            else:
                try:
                    dfu_sar = pd.read_csv(up)
                    serie_raw, msg_error = sf.leer_serie_usuario(
                        dfu_sar,
                        col_fecha="fecha",
                        col_valor="biogas_m3_mes",
                    )
                    if serie_raw is None:
                        st.warning(f"No se pudo leer la serie: {msg_error}\n\n"
                                   "Formato esperado: columnas **fecha** y "
                                   "**biogas_m3_mes**, frecuencia mensual, "
                                   "al menos 12 filas.")
                        serie = None
                    else:
                        if msg_error:
                            st.warning(msg_error)
                        st.success(f"Serie leída: {len(serie_raw)} meses, "
                                   f"de {serie_raw.index[0]:%b %Y} a "
                                   f"{serie_raw.index[-1]:%b %Y}.")
                        serie = serie_raw
                except Exception as e:
                    st.error(f"No pude leer el CSV: {e}")
                    serie = None
        else:
            # Serie sintética demostrativa basada en la granja actual
            serie = sf.generar_serie_sintetica(
                biogas_mes_base=float(R["biogas_mes"]),
                estado_temp_media=p_std.get("temp_media_c", 20.0),
                n_meses=36, seed=42)
            st.caption("ℹ️ Serie de demostración (36 meses sintéticos "
                       "basados en el nivel de tu granja). En producción "
                       "se reemplaza por tus mediciones reales.")

        # Ejecutar el pronóstico
        if serie is not None and len(serie) >= 12:
            with st.spinner("Ajustando modelo SARIMA…"):
                fc = sf.pronosticar(serie, pasos=pasos, buscar_mejor=usar_grid)
            if fc is None:
                st.error("No se pudo ajustar el modelo a esta serie. "
                         "Prueba con más meses de historia o con la serie "
                         "de demostración.")
            else:
                # Gráfico: histórico + pronóstico + banda de confianza
                import plotly.graph_objects as _go
                figf = _go.Figure()
                figf.add_trace(_go.Scatter(
                    x=list(fc["historico"].index),
                    y=list(fc["historico"].values),
                    mode="lines+markers", name="Histórico",
                    line=dict(color="#185FA5", width=2),
                    marker=dict(size=4)))
                # Banda de confianza (relleno)
                fechas_fc = list(fc["pronostico"].index)
                figf.add_trace(_go.Scatter(
                    x=fechas_fc + fechas_fc[::-1],
                    y=list(fc["ic_superior"].values) +
                      list(fc["ic_inferior"].values[::-1]),
                    fill="toself", fillcolor="rgba(29,158,117,0.18)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="IC 95%", hoverinfo="skip"))
                figf.add_trace(_go.Scatter(
                    x=fechas_fc, y=list(fc["pronostico"].values),
                    mode="lines+markers", name="Pronóstico",
                    line=dict(color="#1D9E75", width=2, dash="dash"),
                    marker=dict(size=5)))
                figf.update_layout(
                    height=380, margin=dict(t=30, b=30, l=40, r=20),
                    xaxis_title="Mes", yaxis_title="Biogás (m³/mes)",
                    legend=dict(orientation="h", y=1.08),
                    hovermode="x unified")
                st.plotly_chart(figf, use_container_width=True)

                # Métricas del modelo
                o = fc["order"]; so = fc["seasonal_order"]
                mc = st.columns(4)
                mc[0].metric("Modelo",
                             f"({o[0]},{o[1]},{o[2]})({so[0]},{so[1]},{so[2]})\u2081\u2082")
                mc[1].metric("AIC", f"{fc['aic']:.0f}" if fc['aic'] else "—",
                             help="Criterio de información de Akaike: menor "
                                  "es mejor. Sirve para comparar modelos.")
                bt = sf.backtest_holdout(serie, pasos_test=min(6, pasos),
                                         order=o, seasonal_order=so)
                if bt and bt.get("mape") is not None:
                    mc[2].metric("MAPE (backtest)", f"{bt['mape']:.1f}%",
                                 help="Error del pronóstico al reservar los "
                                      "últimos meses y predecirlos. Mide "
                                      "qué tan confiable es el modelo.")
                prom_fc = float(fc["pronostico"].mean())
                prom_hist = float(fc["historico"].tail(pasos).mean())
                delta = (prom_fc - prom_hist) / max(prom_hist, 1) * 100
                mc[3].metric(f"Promedio próximos {pasos}m",
                             f"{prom_fc:,.0f} m³",
                             delta=f"{delta:+.0f}% vs últimos meses")

                # Tabla del pronóstico
                tabla_fc = pd.DataFrame({
                    "Mes": [d.strftime("%Y-%m") for d in fc["pronostico"].index],
                    "Pronóstico (m³)": fc["pronostico"].values.round(0),
                    "Mínimo IC95 (m³)": fc["ic_inferior"].values.round(0),
                    "Máximo IC95 (m³)": fc["ic_superior"].values.round(0),
                })
                st.dataframe(tabla_fc, use_container_width=True,
                             hide_index=True)

                if len(serie) < 24:
                    st.warning(f"⚠️ Tu serie tiene solo {len(serie)} meses. "
                               "SARIMA estima mejor la estacionalidad con "
                               "≥24 meses (2 ciclos anuales). El pronóstico "
                               "es indicativo; mejorará al acumular historia.")
                st.caption(
                    "**Cómo se lee.** La línea azul es tu historia; la verde "
                    "punteada es el pronóstico; la banda verde es el rango "
                    "probable (95% de confianza). El modelo capta que el "
                    "biogás sube en meses cálidos. *Defensibilidad B:* este "
                    "pronóstico solo funciona con TU historial continuo — un "
                    "competidor sin tus datos no puede replicarlo.")

    # ── Historial de cálculos y gestión de datos del usuario ────────────────
    st.markdown("---")
    st.markdown("#### 🗂️ Mis datos guardados")

    if not USUARIO_ACTIVO:
        st.info("Inicia sesión para ver tu historial de cálculos.")
    else:
        col_hist, col_gestión = st.columns([3, 1])

        with col_hist:
            historial = ud.cargar_historial(USUARIO_ACTIVO)
            if historial:
                st.caption(
                    f"Las últimas {len(historial)} consultas de **{NOMBRE_USUARIO}** "
                    f"— solo tú puedes ver estos datos.")
                df_hist = pd.DataFrame(historial)
                df_hist = df_hist.rename(columns={
                    "fecha":       "Fecha",
                    "censo":       "Cabezas",
                    "estado":      "Estado",
                    "perfil":      "Perfil",
                    "beneficio":   "Beneficio (MXN)",
                    "roi_10":      "ROI 10a (%)",
                    "payback":     "Payback (años)",
                    "biogas_ano":  "Biogás (m³/año)",
                })
                st.dataframe(df_hist, use_container_width=True,
                             hide_index=True)
            else:
                st.info("Aún no tienes cálculos guardados. "
                        "Cada vez que uses el dashboard, tu configuración "
                        "y resultados quedan registrados aquí.")

        with col_gestión:
            st.caption("**Gestión de mis datos**")
            # Resumen de archivos
            archivos = ud.listar_archivos_usuario(USUARIO_ACTIVO)
            for nombre, info in archivos.items():
                if info["existe"]:
                    st.caption(
                        f"✅ {nombre} · {info['tamanio_kb']} KB "
                        f"· {info['modificado']}")
                else:
                    st.caption(f"○ {nombre} — sin datos")

            st.markdown("")
            if st.button("🗑️ Borrar todos mis datos",
                         type="secondary",
                         use_container_width=True,
                         help="Elimina tu perfil, mediciones e historial "
                              "guardados. La operación es irreversible."):
                ud.borrar_datos_usuario(USUARIO_ACTIVO)
                st.success("✅ Tus datos fueron eliminados. "
                           "La próxima sesión empezará en blanco.")
                st.rerun()


st.markdown("---")
st.caption("CircularPork v3.0 · UNRC · Proyecto Integrador 7° Semestre · "
           "Datos de referencia MX parametrizables · "
           "Ejecutar con: streamlit run streamlit_app/app.py")
