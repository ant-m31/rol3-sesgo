"""Pruebas del código del Rol 3. Correr con:  py test_sesgo.py
Si todo está bien, imprime OK al final."""
import numpy as np
import pandas as pd
import sesgo
import sintetico

# 1) Completitud y pureza con un caso hecho a mano
#    4 fusiones reales (CNN detecta 3) y 6 no fusiones (CNN marca 1 por error)
maestra = pd.DataFrame({"sub_id": range(10),
                        "es_pm": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                        "fgas": [.1, .2, .3, .4] + [np.nan] * 6,
                        "dlog_ssfr": np.zeros(10)})
cnn = pd.DataFrame({"sub_id": range(10),
                    "prob_cnn": [.9, .8, .7, .1, .6, .1, .1, .1, .1, .1],
                    "etiqueta_cnn": [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]})
g = sesgo.metricas_globales(sesgo.unir(maestra, cnn))
assert (g["VP"], g["FN"], g["FP"], g["VN"]) == (3, 1, 1, 5)
assert abs(g["completitud"] - 0.75) < 1e-9          # 3 de 4
assert abs(g["pureza"] - 0.75) < 1e-9               # 3 de 4
print("OK 1: completitud y pureza globales")

# 2) Sin fgas_actual, la pureza por bin queda NaN (no se inventa)
t = sesgo.metricas_por_fgas(sesgo.unir(maestra, cnn), n_bins=2)
assert t.pureza.isna().all() and t.completitud.notna().all()
print("OK 2: pureza por fgas no se inventa sin sustituto")

# 3) El ajuste recupera una recta exacta
x = np.linspace(0, 1, 50)
a = sesgo.ajuste(x, 0.3 + 2.0 * x)
assert abs(a["pendiente"] - 2.0) < 1e-9 and abs(a["ordenada"] - 0.3) < 1e-9
assert a["dispersion"] < 1e-9 and abs(a["spearman"] - 1) < 1e-9
print("OK 3: ajuste lineal y Spearman")

# 4) Con los datos falsos, la relación intrínseca recupera la pendiente real
m, c = sintetico.generar(n=20000, semilla=1)
df = sesgo.unir(m, c, solo_test=False)
r = sesgo.ajustar_todo(df)
assert abs(r["intrinseca"]["pendiente"] - sintetico.PENDIENTE_REAL) < 0.1
print("OK 4: pendiente intrínseca =", round(r["intrinseca"]["pendiente"], 3),
      "(real:", sintetico.PENDIENTE_REAL, ")")

# 5) El sesgo inyectado se detecta: la completitud sube con fgas
t = sesgo.metricas_por_fgas(df)
assert t.completitud.iloc[-1] > t.completitud.iloc[0]
print("OK 5: completitud sube con fgas:", t.completitud.round(2).tolist())

# 6) El bootstrap pareado corre y da intervalos con sentido
boot = sesgo.bootstrap_pareado(df.sample(3000, random_state=0), n=200)
res = sesgo.resumir_bootstrap(boot)
assert res.loc["dif_cnn_vp_pendiente", "p16"] <= res.loc["dif_cnn_vp_pendiente", "p84"]
print("OK 6: bootstrap pareado")

print("\nOK: todas las pruebas del Rol 3 pasaron")
