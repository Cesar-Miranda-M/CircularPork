<p align="center">
  <img src="images/banner.svg" alt="CircularPork banner" width="100%"/>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-2.0-006400">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.30-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="statsmodels" src="https://img.shields.io/badge/SARIMA-statsmodels-4B8BBE">
  <img alt="Julia" src="https://img.shields.io/badge/Julia-optional_accelerator-9558B2?logo=julia&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-yellow.svg">
  <img alt="Version" src="https://img.shields.io/badge/version-3.5-informational">
</p>

<h1 align="center">CircularPork</h1>

<p align="center">
  Plataforma de diagnóstico, predicción y consultoría para la implementación de<br/>
  economía circular en porcicultura tecnificada en México.
</p>

<p align="center">
  <b>Proyecto Integrador · 7° semestre · Licenciatura en Ciencias de Datos para Negocios · UNRC</b>
</p>

---

## Tabla de contenido

- [¿Qué problema resuelve?](#qué-problema-resuelve)
- [Arquitectura](#arquitectura)
- [Tecnologías](#tecnologías)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Instalación y ejecución](#instalación-y-ejecución)
- [Modelos y resultados](#modelos-y-resultados)
- [Perfiles tecnológicos](#perfiles-tecnológicos)
- [Mecanismos de defensibilidad](#mecanismos-de-defensibilidad)
- [Mapeo a incidentes críticos del sector](#mapeo-a-incidentes-críticos-del-sector)
- [Seguridad y credenciales](#seguridad-y-credenciales)
- [Limitaciones](#limitaciones)
- [Licencia](#licencia)
- [Créditos](#créditos)

---

## ¿Qué problema resuelve?

Una granja porcina tecnificada genera excretas que pueden convertirse en
biogás, fertilizante y valor económico mediante un biodigestor — o
representar una multa por incumplimiento ambiental si se ignoran. La
decisión de invertir depende de variables que casi ningún productor mide o
cruza al mismo tiempo: censo, dieta, clima regional, tarifas eléctricas,
precios del gas LP y marco normativo vigente.

CircularPork centraliza esas variables en un dashboard interactivo que
responde, para una granja concreta, tres preguntas: **¿conviene
instalarlo?**, **¿cuál es la configuración óptima?** y **¿qué tan expuesta
está la granja al incumplimiento normativo?**

## Arquitectura

```
                 ┌────────────────────────────┐
                 │  src/generate_synthetic_    │
                 │  dataset.py (simulador      │
                 │  biofísico, seed=42)        │
                 └──────────────┬───────────────┘
                                │  granjas_sinteticas.csv
                                ▼
                 ┌────────────────────────────┐
                 │  notebooks/01_entrenamiento │
                 │  _xgboost.py                │
                 │  · XGBoost → biogás (m³/mes)│
                 │  · XGBoost → OPEX (MXN/año) │
                 │  · Isolation Forest (IoT)   │
                 │  · CV k=5 + bootstrap IC95% │
                 └──────────────┬───────────────┘
                                │  models/*.pkl
                                ▼
   ┌───────────────┐   ┌───────────────────────┐   ┌────────────────────┐
   │ src/mexico_    │──▶│  streamlit_app/app.py │◀──│ auth/ + config/     │
   │ reference.py   │   │  dashboard 10 pestañas│   │ streamlit-authent.  │
   │ (32 estados,   │   │  Modo Rápido/Avanzado │   │ bcrypt + LFPDPPP    │
   │ 3 perfiles)    │   └──────────┬─────────────┘   └────────────────────┘
   └───────────────┘              │
                     ┌─────────────┼─────────────┐
                     ▼             ▼             ▼
           src/sarima_forecast  julia_module/    src/user_storage.py
           (pronóstico mensual  (barrido de       (datos reales del
            por granja)         recetas, opcional) cliente → recalibración)
```

> El módulo Julia es un acelerador **opcional** del barrido numérico de la
> pestaña "Configuración óptima"; si no está instalado, el mismo cálculo
> corre en Python sin que el usuario note la diferencia. Ver
> [`julia_module/README.md`](julia_module/README.md) para el detalle y la
> justificación técnica de por qué solo ese módulo usa Julia.

## Tecnologías

| Capa | Herramientas |
|---|---|
| Modelado | XGBoost, scikit-learn (Isolation Forest), statsmodels (SARIMA), SALib (Sobol) |
| Datos | pandas, numpy, dataset sintético calibrado con anclajes empíricos |
| Aplicación | Streamlit, Plotly, streamlit-authenticator (bcrypt) |
| Aceleración opcional | Julia (kernel numérico vía subprocess) |
| Cumplimiento | Aviso de privacidad LFPDPPP integrado, anexo de compliance en `docs/` |

## Estructura del repositorio

```
CircularPork/
├── streamlit_app/
│   └── app.py                       # dashboard (10 pestañas, Rápido/Avanzado)
├── src/
│   ├── generate_synthetic_dataset.py
│   ├── mexico_reference.py          # fuente única de verdad MX (32 estados, 3 perfiles)
│   ├── sarima_forecast.py           # pronóstico mensual de biogás por granja
│   ├── user_data.py                 # datos de granja por usuario
│   └── user_storage.py              # recalibración con datos reales del cliente
├── auth/                            # streamlit-authenticator
│   ├── credentials.example.yaml     # plantilla — copiar a credentials.yaml
│   └── user_store.py
├── config/
│   ├── usuarios.example.yaml        # plantilla — copiar a usuarios.yaml
│   └── auth_config.example.yaml     # plantilla — copiar a auth_config.yaml
├── notebooks/
│   ├── 01_entrenamiento_xgboost.ipynb
│   ├── 01_entrenamiento_xgboost.py  # mismo notebook en formato jupytext
│   └── figures/                     # figuras generadas por el notebook
├── julia_module/                    # acelerador opcional (ver su propio README)
│   ├── barrido_recetas.jl
│   └── bridge.py
├── docs/
│   └── CircularPork_Anexo_Privacidad_Compliance.docx
├── images/                          # assets del README
├── data/                            # CSV generado — no versionado
├── models/                          # modelos .pkl entrenados — no versionado
├── tests/                           # scaffold para pruebas unitarias (próximo paso)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

> **Nota sobre la reorganización.** Las carpetas `auth/`, `config/`,
> `models/` y `data/` viven en la raíz porque `streamlit_app/app.py`
> resuelve sus rutas como hermanas de `streamlit_app/`
> (`Path(__file__).resolve().parent.parent`). Moverlas dentro de un
> paquete anidado rompería la app, así que la estructura respeta esa
> restricción en vez de forzar una plantilla genérica.

## Instalación y ejecución

> **Importante:** `app.py` es una aplicación Streamlit, no un notebook.
> Ejecútala desde la terminal, no con "Run All" en Jupyter.

```bash
git clone <tu-repo>
cd CircularPork

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1. Crear tus credenciales locales a partir de las plantillas
cp auth/credentials.example.yaml auth/credentials.yaml
cp config/usuarios.example.yaml config/usuarios.yaml
cp config/auth_config.example.yaml config/auth_config.yaml

# 2. Generar el dataset sintético
python src/generate_synthetic_dataset.py --n 2000 --seed 42

# 3. Entrenar y validar los modelos
python notebooks/01_entrenamiento_xgboost.py

# 4. Lanzar el dashboard
streamlit run streamlit_app/app.py
```

## Modelos y resultados

| Modelo | Objetivo | Métrica (test) |
|---|---|---|
| XGBoost — biogás | m³ de biogás/mes (escala log1p) | R² ≈ 0.89 · MAPE ≈ 9 % |
| XGBoost — OPEX | OPEX total, MXN/año | R² ≈ 0.99 · MAPE ≈ 1 % |
| Isolation Forest | detección de anomalías IoT | no supervisado |
| SARIMA(1,1,1)(1,1,1,12) | pronóstico mensual por granja | estacionalidad s=12 |

Validación estadística (sección 5.2 del notebook, no solo un split
train/test):

| Técnica | Qué mide | Resultado típico |
|---|---|---|
| Validación cruzada k=5 | estabilidad (error estándar, CV) | CV ≈ 0.03 % |
| Bootstrap IC 95 % | rango plausible de R² y MAPE | R² ∈ [0.84, 0.97] · MAPE ∈ [8 %, 10 %] |

<p align="center">
  <img src="notebooks/figures/fig_02_diagnostico.png" width="48%" alt="Diagnóstico del modelo">
  <img src="notebooks/figures/fig_03_importancias.png" width="48%" alt="Importancia de variables">
</p>
<p align="center"><sub>Diagnóstico del modelo XGBoost e importancia de variables — la dieta aparece en el top (control anti-IC-2).</sub></p>

## Perfiles tecnológicos

| Perfil | Rango (cabezas) | Biodigestor | Manejo de sólidos | Vías de biogás |
|---|---|---|---|---|
| Traspatio | 10–200 | Bolsa de polietileno | Compostaje manual | Térmico |
| Comercial / PyME | 200–5,000 | Domo fijo / laguna cubierta | Compostaje mecanizado | Térmico, eléctrico, red |
| Industrial | 5,000–100,000 | CSTR múltiple | Hidrólisis + compostaje | + biometano |

## Mecanismos de defensibilidad

- **Recalibración mensual (B):** el modelo de OPEX se reentrena con la
  operación real de cada cliente (pestaña "Mis datos"), algo que una hoja
  de cálculo estática no puede replicar.
- **Compliance-as-a-service (E):** la pestaña de cumplimiento evalúa contra
  la normativa vigente a una fecha dada; el marco LGEC 2026 vuelve
  obsoletas las evaluaciones previas, por lo que el servicio necesita
  continuidad.

## Mapeo a incidentes críticos del sector

| Incidente | Cómo lo aborda CircularPork |
|---|---|
| Escala de mega-granjas | 3 perfiles tecnológicos, rango hasta 100,000 cabezas |
| Modelo lineal que ignoró la dieta | XGBoost con variables de dieta + validación de importancias |
| Sensores IoT corroídos / datos erróneos | Isolation Forest para anomalías |
| Fracaso comercial por logística | Factor de logística + comparador de vías + onboarding guiado |
| Cambios en el marco normativo (LGEC 2026) | Compliance-as-a-service evaluado por vigencia |

## Seguridad y credenciales

Los archivos `auth/credentials.yaml`, `config/usuarios.yaml` y
`config/auth_config.yaml` contienen usuarios de demostración y **no se
versionan** (ver `.gitignore`). El repositorio incluye las plantillas
`*.example.yaml` correspondientes; cópialas y ajústalas antes de correr la
app (ver [Instalación](#instalación-y-ejecución)). `streamlit-authenticator`
hashea las contraseñas con bcrypt en el primer inicio de sesión exitoso.

## Limitaciones

- El dataset es **sintético**, calibrado con anclajes empíricos
  (Pino et al. 2025; FAO 2011; Jha & Berrocoso 2015); no sustituye datos
  de campo.
- Las proyecciones para granjas industriales representan un **límite
  superior optimista**.
- La base de referencia de México (`src/mexico_reference.py`) es
  parametrizable pero no se conecta a fuentes oficiales en vivo (CFE, SMN,
  SIAP/SNIIM); cada valor incluye su fuente y vigencia para trazabilidad.

## Licencia

Distribuido bajo licencia [MIT](LICENSE).

## Créditos

Proyecto Integrador desarrollado por **Cesar**, 7° semestre de la
Licenciatura en Ciencias de Datos para Negocios, Universidad Nacional
Rosario Castellanos (UNRC).
