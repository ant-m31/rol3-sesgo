# Rol 3: Sesgo físico y estadística

Mide cuánto altera la selección de la CNN la relación entre la fracción de gas
de los progenitores (f_gas,prog) y el realce de formación estelar (Δlog sSFR).

## Estado
- Código completo y probado con **datos sintéticos** (con un sesgo inyectado a propósito).
- **Pendiente:** correrlo con las tablas reales de los Roles 1 y 2.

## Archivos
| Archivo | Qué hace |
|---|---|
| `sesgo.py` | Funciones: unir tablas, completitud/pureza, ajustes, bootstrap pareado |
| `rol3_analisis.py` | Corre todo y genera tablas y las 4 figuras en `resultados/` |
| `sintetico.py` | Genera datos falsos con las mismas columnas que los reales |
| `test_sesgo.py` | Pruebas: si imprime OK, el código funciona |

## Cómo correr (Windows, en la carpeta rol3)
    pip install -r requirements.txt
    py test_sesgo.py
    py rol3_analisis.py                       # con datos sintéticos
    py rol3_analisis.py --maestra ../tabla_rol1.csv --cnn ../predicciones_rol2.csv

## Lo que necesitamos de los otros roles (CSV, una fila por galaxia)
**Rol 1:** `sub_id`, `es_pm` (True/False), `fgas`, `dlog_ssfr`
- Debe incluir **todas** las galaxias, no solo los post-mergers (para la pureza).
- Opcional: `fgas_actual` (fracción de gas actual de las galaxias sin fusión;
  sin ella no se puede calcular la pureza por bin de f_gas).

**Rol 2:** `sub_id`, `prob_cnn`, `etiqueta_cnn` (0/1), `split` (train/val/test)
- El análisis usa solo `split == test`. Con `--todas` usa todas.

## Las tres relaciones que se comparan
- `intrinseca`: todas las fusiones reales (verdad de SubLink)
- `cnn_vp`: fusiones reales que la CNN detecta (efecto de la incompletitud)
- `cnn_total`: todo lo que la CNN selecciona, contaminación incluida

## Decisiones abiertas
- Definición final de f_gas,prog (el Rol 1 hoy la mide justo antes de la
  coalescencia, no en el máximo de masa estelar de la secundaria).
- Sustituto de f_gas para los falsos positivos.
- Número de bins de f_gas (hoy 4, con igual número de fusiones por bin).
