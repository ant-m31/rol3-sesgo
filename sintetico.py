"""
Genera datos FALSOS con las mismas columnas que entregarán los Roles 1 y 2,
para probar el código del Rol 3 antes de tener los datos reales.

Se mete un sesgo conocido a propósito: la CNN detecta mejor las fusiones
ricas en gas y con más formación estelar. Si el análisis funciona, debe
encontrar ese sesgo.
"""
import numpy as np
import pandas as pd

# "Verdad" de los datos falsos
PENDIENTE_REAL = 0.8      # Δlog sSFR = 0.1 + 0.8 * fgas + ruido
ORDENADA_REAL = 0.1
RUIDO_REAL = 0.25


def generar(n=4000, frac_pm=0.15, semilla=0, con_fgas_actual=True):
    rng = np.random.default_rng(semilla)
    es_pm = rng.random(n) < frac_pm

    # --- tabla del Rol 1
    fgas = np.where(es_pm, rng.beta(2, 5, n), np.nan)          # fgas de progenitores
    dlog = np.where(es_pm,
                    ORDENADA_REAL + PENDIENTE_REAL * np.nan_to_num(fgas)
                    + rng.normal(0, RUIDO_REAL, n),
                    rng.normal(0, 0.3, n))                       # no fusiones: ~0
    maestra = pd.DataFrame({
        "sub_id": np.arange(n) + 100000,
        "m_star": 10 ** rng.uniform(10, 12, n),
        "es_pm": es_pm,
        "fgas": fgas,
        "dlog_ssfr": dlog,
    })
    if con_fgas_actual:
        maestra["fgas_actual"] = np.where(es_pm, np.nan, rng.beta(2, 6, n))

    # --- tabla del Rol 2 (CNN con sesgo inyectado)
    z = -1.0 + 6.0 * np.nan_to_num(fgas) + 1.5 * dlog            # más gas -> más visible
    p_detect = 1 / (1 + np.exp(-z))
    prob = np.where(es_pm,
                    np.clip(p_detect + rng.normal(0, 0.1, n), 0, 1),
                    np.clip(rng.beta(1, 8, n), 0, 1))           # no fusiones: prob baja
    split = rng.choice(["train", "val", "test"], n, p=[0.6, 0.2, 0.2])
    cnn = pd.DataFrame({
        "sub_id": maestra.sub_id,
        "prob_cnn": prob,
        "etiqueta_cnn": (prob >= 0.5).astype(int),
        "split": split,
    })
    return maestra, cnn


if __name__ == "__main__":
    m, c = generar()
    m.to_csv("sintetico_maestra.csv", index=False)
    c.to_csv("sintetico_cnn.csv", index=False)
    print("Guardados sintetico_maestra.csv y sintetico_cnn.csv")
