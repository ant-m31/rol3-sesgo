"""
Rol 3 - Sesgo físico y estadística.

Funciones para medir cuánto altera la selección de la CNN la relación
f_gas,prog -> Δlog sSFR. Solo usa numpy y pandas.

Tablas de entrada (una fila por galaxia):
  Rol 1 (maestra): sub_id, es_pm (True/False), fgas, dlog_ssfr
                   opcional: fgas_actual (sustituto de fgas para galaxias sin fusión)
  Rol 2 (CNN):     sub_id, prob_cnn, etiqueta_cnn (0/1)
                   opcional: split ("train"/"val"/"test")
"""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- unir tablas
def unir(maestra, cnn, solo_test=True):
    """Une la tabla del Rol 1 con las predicciones del Rol 2 por sub_id.
    Si hay columna 'split', se queda solo con el conjunto de prueba."""
    df = maestra.merge(cnn, on="sub_id", how="inner")
    if solo_test and "split" in df.columns:
        df = df[df.split == "test"]
    df = df.copy()
    df["es_pm"] = df.es_pm.astype(bool)
    df["etiqueta_cnn"] = df.etiqueta_cnn.astype(int).astype(bool)
    # fgas usada para la pureza: la de los progenitores si es fusión real;
    # si no lo es (falso positivo), el sustituto 'fgas_actual' si existe.
    if "fgas_actual" in df.columns:
        df["fgas_sel"] = np.where(df.es_pm, df.fgas, df.fgas_actual)
    else:
        df["fgas_sel"] = np.where(df.es_pm, df.fgas, np.nan)
    return df.reset_index(drop=True)


# ------------------------------------------------- completitud y pureza
def wilson(k, n, z=1.0):
    """Intervalo de Wilson para una proporción k/n (z=1 -> ~68%)."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / den
    medio = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, centro - medio, centro + medio


def metricas_globales(df):
    """Matriz de confusión, completitud y pureza de toda la muestra."""
    real, cnn = df.es_pm.values, df.etiqueta_cnn.values
    vp = int(np.sum(real & cnn)); fn = int(np.sum(real & ~cnn))
    fp = int(np.sum(~real & cnn)); vn = int(np.sum(~real & ~cnn))
    c, c_lo, c_hi = wilson(vp, vp + fn)
    p, p_lo, p_hi = wilson(vp, vp + fp)
    return dict(VP=vp, FN=fn, FP=fp, VN=vn,
                completitud=c, completitud_lo=c_lo, completitud_hi=c_hi,
                pureza=p, pureza_lo=p_lo, pureza_hi=p_hi)


def bordes_fgas(df, n_bins=4):
    """Bordes de bins con el mismo número de fusiones reales en cada uno."""
    f = df.loc[df.es_pm, "fgas"].dropna().values
    b = np.quantile(f, np.linspace(0, 1, n_bins + 1))
    b[0], b[-1] = -np.inf, np.inf          # que no se escape nadie por los extremos
    return b


def metricas_por_fgas(df, n_bins=4):
    """Completitud y pureza en bins de f_gas,prog.
    Completitud: usa las fusiones reales (tienen fgas de progenitores).
    Pureza: usa lo que la CNN seleccionó; los falsos positivos necesitan
    'fgas_actual' como sustituto. Si no existe, la pureza por bin queda NaN."""
    b = bordes_fgas(df, n_bins)
    reales = df[df.es_pm & df.fgas.notna()]
    sel = df[df.etiqueta_cnn & df.fgas_sel.notna()]
    filas = []
    for i in range(n_bins):
        r = reales[(reales.fgas > b[i]) & (reales.fgas <= b[i + 1])]
        s = sel[(sel.fgas_sel > b[i]) & (sel.fgas_sel <= b[i + 1])]
        c, c_lo, c_hi = wilson(int(r.etiqueta_cnn.sum()), len(r))
        p, p_lo, p_hi = wilson(int(s.es_pm.sum()), len(s))
        if df.loc[df.etiqueta_cnn & ~df.es_pm, "fgas_sel"].isna().any():
            p = p_lo = p_hi = np.nan        # faltan fgas de falsos positivos
        filas.append(dict(bin=i, fgas_mediana=r.fgas.median(), n_reales=len(r),
                          completitud=c, completitud_lo=c_lo, completitud_hi=c_hi,
                          n_seleccionadas=len(s),
                          pureza=p, pureza_lo=p_lo, pureza_hi=p_hi))
    return pd.DataFrame(filas)


# ------------------------------------------------------------ ajustes
def ajuste(x, y):
    """Recta y = a + b x por mínimos cuadrados.
    Devuelve pendiente, ordenada, dispersión (desv. estándar de residuos),
    correlación de Spearman y N."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return dict(pendiente=np.nan, ordenada=np.nan, dispersion=np.nan,
                    spearman=np.nan, N=len(x))
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    rho = np.corrcoef(rx, ry)[0, 1]
    return dict(pendiente=b, ordenada=a, dispersion=resid.std(ddof=2),
                spearman=rho, N=len(x))


def muestras(df):
    """Las tres muestras que se comparan:
    intrinseca : todas las fusiones reales (verdad de SubLink)
    cnn_vp     : fusiones reales que la CNN detecta (efecto de la incompletitud)
    cnn_total  : todo lo que la CNN selecciona, contaminación incluida
                 (lo que vería un observador; necesita fgas_actual)"""
    return {
        "intrinseca": df[df.es_pm],
        "cnn_vp": df[df.es_pm & df.etiqueta_cnn],
        "cnn_total": df[df.etiqueta_cnn],
    }


def ajustar_todo(df):
    """Ajusta las tres relaciones. Usa fgas_sel (= fgas para fusiones reales)."""
    return {k: ajuste(m.fgas_sel, m.dlog_ssfr) for k, m in muestras(df).items()}


# ---------------------------------------------------------- bootstrap
CLAVES = ["pendiente", "dispersion", "spearman"]


def bootstrap_pareado(df, n=5000, semilla=42):
    """Remuestrea galaxias con reemplazo. En CADA iteración ajusta la relación
    intrínseca y la seleccionada con la MISMA remuestra y guarda la diferencia
    (seleccionada - intrínseca). Devuelve un DataFrame con una fila por iteración."""
    rng = np.random.default_rng(semilla)
    x = df.fgas_sel.values.astype(float)
    y = df.dlog_ssfr.values.astype(float)
    real = df.es_pm.values
    cnn = df.etiqueta_cnn.values
    filas = []
    for _ in range(n):
        i = rng.integers(0, len(df), len(df))
        xi, yi, ri, ci = x[i], y[i], real[i], cnn[i]
        intr = ajuste(xi[ri], yi[ri])
        fila = {f"intrinseca_{k}": intr[k] for k in CLAVES}
        for nombre, m in (("cnn_vp", ri & ci), ("cnn_total", ci)):
            sel = ajuste(xi[m], yi[m])
            for k in CLAVES:
                fila[f"{nombre}_{k}"] = sel[k]
                fila[f"dif_{nombre}_{k}"] = sel[k] - intr[k]
        filas.append(fila)
    return pd.DataFrame(filas)


def resumir_bootstrap(boot):
    """Mediana e intervalos de 68% y 95% de cada columna del bootstrap."""
    q = boot.quantile([0.025, 0.16, 0.5, 0.84, 0.975]).T
    q.columns = ["p2.5", "p16", "mediana", "p84", "p97.5"]
    q["N_validas"] = boot.notna().sum()
    return q
