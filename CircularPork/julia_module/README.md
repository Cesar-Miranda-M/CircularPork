# Módulo Julia opcional — Barrido de optimización de recetas

Este módulo es una **demostración de portabilidad multilenguaje**. El
sistema CircularPork está escrito en Python (motor principal, modelos
XGBoost, dashboard Streamlit), pero el barrido del espacio de variables
para encontrar las dos recetas óptimas (sección 10 del documento) se
puede ejecutar en Julia para aprovechar su velocidad numérica.

## Por qué Julia para este módulo en particular

El barrido es un kernel puramente numérico: triple loop sobre fibra ×
TRH × temperatura, sin dependencias de modelos pesados ni I/O. Julia
compila este loop a código nativo vía LLVM, y para grids grandes
(>500 combinaciones) puede ser entre 5× y 20× más rápido que NumPy
vectorizado.

**Pero el resto del sistema sigue en Python** porque:
- XGBoost, scikit-learn y Streamlit están maduros en Python.
- La validación estadística (k-fold, bootstrap) ya fue completada.
- Cambiar el stack completo no aporta valor proporcional al trabajo.

Esta es la decisión técnica de "la herramienta correcta para cada
problema": Python donde el ecosistema importa, Julia donde la velocidad
numérica importa.

## Estructura

```
julia_module/
├── barrido_recetas.jl   # Kernel Julia (lee JSON de stdin, escribe a stdout)
├── bridge.py            # Invoca Julia desde Python, con fallback automático
└── README.md            # Este archivo
```

## Instalación de Julia

Si Julia no está instalado, el dashboard sigue funcionando: el barrido
se ejecuta en Python como antes. La integración Julia es **estrictamente
opcional**.

Para activar el acelerador:

### 1. Instalar Julia
- **Windows / Mac / Linux:** `curl -fsSL https://install.julialang.org | sh`
  (instalador oficial `juliaup`).
- O descargar desde https://julialang.org/downloads/

### 2. Instalar la dependencia JSON
Una sola vez, desde el REPL de Julia:
```julia
using Pkg
Pkg.add("JSON")
```
(esto descarga ~5 MB y tarda < 1 min)

### 3. Verificar instalación
Desde la terminal del proyecto:
```bash
python julia_module/bridge.py
```
Si todo está bien, verás algo así:
```
Julia detectado: julia version 1.10.0
Ejecutando barrido de prueba (granja Traspatio 150 cab.)...
  Combinaciones evaluadas: 81
  Tiempo Julia (cómputo):  3.2 ms
  Tiempo total (subprocess): 850.0 ms
  ...
```

### 4. Usar desde el dashboard
Recargar el dashboard: la pestaña "Configuración óptima" mostrará un
banner verde "⚡ Módulo Julia activo" y un checkbox para elegir entre
Python y Julia.

## Sobre el "tiempo total" vs "tiempo de cómputo"

Hay dos números importantes en el benchmark:

- **Tiempo de cómputo Julia**: lo que tarda el kernel puro (~3-10 ms).
  Es lo que medirías si Julia estuviera embebido en el proceso.
- **Tiempo total (subprocess)**: incluye el arranque de la JVM... digo,
  del proceso Julia (~700-900 ms en primera ejecución por compilación
  JIT). Esto es el costo de comunicar Python ↔ Julia vía `subprocess`.

**Interpretación honesta**: para un barrido único como el actual (162
combinaciones), Python en realidad es más rápido en tiempo de pared
porque el overhead de `subprocess` domina. Julia gana cuando:
1. El grid es mucho más grande (miles de combinaciones).
2. Se hacen muchas evaluaciones consecutivas en la misma sesión
   (warm-up amortizado).
3. Se usa `PyJulia` o `juliacall` para embeber Julia en el proceso
   Python (eliminando el overhead de subprocess).

Para esta demostración usamos `subprocess` porque es el método más
robusto y portable. La línea de evolución natural sería migrar a
`juliacall` para producción.

## Coherencia matemática con el motor Python

El módulo Julia **replica exactamente** las fórmulas del simulador
biofísico que está en `src/generate_synthetic_dataset.py`:

| Componente | Python | Julia |
|---|---|---|
| `factor_temperatura` | `np.exp(-(T-33)²/200)` | `exp(-(t - 33.0)^2 / 200.0)` |
| `factor_fibra` | partida con saturación en 7 % | idéntica |
| `factor_TRH` | clamp lineal | idéntico |
| CAPEX biodigestor | `a + b * n^c` | `a + b * n^c` |
| Factor TRH→CAPEX | `(TRH/30)^0.85` | `(trh/30.0)^0.85` |
| Cascada de vías biogás | demanda térmica + excedente | idéntica |

El kernel Julia NO usa el modelo XGBoost (eso requeriría cargar un .pkl
de scikit-learn, no portable a Julia). En su lugar, usa el simulador
biofísico determinista que es la "verdad fundamental" del dataset
sintético. Los resultados serán matemáticamente equivalentes para los
mismos parámetros de entrada.

## Defensa del módulo en el coloquio

Si te preguntan por qué Julia solo para este módulo, la respuesta es:

> *Elegimos Julia para el módulo donde sus ventajas son medibles —
> cómputo numérico repetitivo sin dependencias pesadas — y mantuvimos
> Python para el resto del sistema donde la madurez del ecosistema es
> el factor dominante. Es la herramienta correcta para cada problema,
> y demuestra que el equipo entiende los trade-offs de cada lenguaje.*

Si te preguntan por qué no Cython, Numba o JAX (que también aceleran
Python), la respuesta es:

> *Todas esas alternativas son válidas. Julia tiene una ventaja
> pedagógica añadida: nos obliga a pensar en estabilidad de tipos y
> en el modelo de compilación, conocimientos transferibles a sistemas
> de producción más exigentes. Y técnicamente, Julia compila kernels
> con condicionales mejor que Numba, sin las restricciones de Cython.*
