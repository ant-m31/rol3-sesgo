"""
Rol 3 - Análisis completo: métricas, ajustes, bootstrap y figuras.

Uso:
  Con datos falsos (para probar):
      py rol3_analisis.py
  Con datos reales:
      py rol3_analisis.py --maestra tabla_rol1.csv --cnn predicciones_rol2.csv

Todo se guarda en la carpeta  resultados/
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sesgo
import sintetico

# ---------------------------------------------------------------- estilo
GRIS, AZUL, NARANJA = "#9a9a9a", "#257de0", "#f47230"
TEXTO, TEXTO2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})
NOMBRES = {"intrinseca": "Intrínseca (SubLink)",
           "cnn_vp": "CNN: solo fusiones reales",
           "cnn_total": "CNN: toda la selección"}
COLORES = {"intrinseca": GRIS, "cnn_vp": AZUL, "cnn_total": NARANJA}


def marca_sintetico(fig, es_sintetico):
    if es_sintetico:
        fig.text(0.99, 1.0, "DATOS SINTÉTICOS (prueba)", ha="right", va="bottom",
                 color=NARANJA, fontsize=9, fontweight="bold")


# ------------------------------------------------------------ figuras
def fig_completitud_pureza(tabla, glob, ruta, sint):
    fig, ax = plt.subplots(figsize=(6, 4))
    x = tabla.fgas_mediana
    for col, color, nombre in (("completitud", AZUL, "Completitud"),
                               ("pureza", NARANJA, "Pureza")):
        if tabla[col].notna().any():
            err = [tabla[col] - tabla[f"{col}_lo"], tabla[f"{col}_hi"] - tabla[col]]
            ax.errorbar(x, tabla[col], yerr=err, color=color, marker="o", ms=7,
                        capsize=3, label=nombre)
            ax.axhline(glob[col], color=color, lw=1, ls="--", alpha=0.6)
    ax.set_xlabel(r"$f_{\rm gas,prog}$ (mediana del bin)")
    ax.set_ylabel("Fracción")
    ax.set_ylim(0, 1.05)
    ax.set_title("Completitud y pureza de la CNN frente a la fracción de gas",
                 color=TEXTO, fontsize=10, loc="left")
    ax.legend(loc="lower right")
    if tabla.pureza.isna().all():
        ax.text(0.02, 0.04, "Pureza por bin no disponible: falta fgas_actual\n"
                "para los falsos positivos", transform=ax.transAxes,
                color=TEXTO2, fontsize=8)
    marca_sintetico(fig, sint)
    fig.savefig(ruta); plt.close(fig)


def fig_relaciones(df, ajustes, ruta, sint):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    m = sesgo.muestras(df)
    ax.scatter(m["intrinseca"].fgas_sel, m["intrinseca"].dlog_ssfr, s=10,
               color=GRIS, alpha=0.35, lw=0, label="Fusiones reales no detectadas")
    ax.scatter(m["cnn_vp"].fgas_sel, m["cnn_vp"].dlog_ssfr, s=12,
               color=AZUL, alpha=0.6, lw=0, label="Detectadas por la CNN")
    xs = np.linspace(np.nanmin(df.fgas_sel), np.nanmax(df.fgas_sel), 50)
    for k, a in ajustes.items():
        if np.isfinite(a["pendiente"]):
            ax.plot(xs, a["ordenada"] + a["pendiente"] * xs, color=COLORES[k],
                    ls="-" if k != "cnn_total" else "--",
                    label=f"{NOMBRES[k]}: b = {a['pendiente']:.2f}")
    ax.axhline(0, color=TEXTO2, lw=0.8)
    ax.set_xlabel(r"$f_{\rm gas,prog}$")
    ax.set_ylabel(r"$\Delta \log_{10}\,$sSFR (vs. controles)")
    ax.set_title("Relación intrínseca frente a relación seleccionada por la CNN",
                 color=TEXTO, fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    marca_sintetico(fig, sint)
    fig.savefig(ruta); plt.close(fig)


def fig_diferencias(res, ruta, sint):
    etiquetas = {"pendiente": "Δ pendiente", "dispersion": "Δ dispersión",
                 "spearman": "Δ Spearman ρ"}
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, k in zip(axes, sesgo.CLAVES):
        for j, nombre in enumerate(("cnn_vp", "cnn_total")):
            fila = f"dif_{nombre}_{k}"
            if fila not in res.index or res.loc[fila, "N_validas"] == 0:
                continue
            r = res.loc[fila]
            if not np.isfinite(r.mediana):
                continue
            ax.plot([r["p2.5"], r["p97.5"]], [j, j], color=COLORES[nombre], lw=1.5)
            ax.plot([r.p16, r.p84], [j, j], color=COLORES[nombre], lw=5,
                    solid_capstyle="round")
            ax.plot(r.mediana, j, "o", color="white", mec=COLORES[nombre], mew=2, ms=8)
        ax.axvline(0, color=TEXTO, lw=1)
        ax.set_title(etiquetas[k], fontsize=10, color=TEXTO)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels([NOMBRES["cnn_vp"], NOMBRES["cnn_total"]])
    axes[0].set_ylim(-0.6, 1.6)
    fig.suptitle("Seleccionada − intrínseca (barra gruesa: 68%, fina: 95%; bootstrap)",
                 x=0.01, y=1.06, ha="left", fontsize=10, color=TEXTO)
    marca_sintetico(fig, sint)
    fig.savefig(ruta); plt.close(fig)


def fig_calibracion(df, ruta, sint, n_bins=10):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    b = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(df.prob_cnn, b) - 1, 0, n_bins - 1)
    centros, frac, n = [], [], []
    for i in range(n_bins):
        s = df[idx == i]
        if len(s):
            centros.append(s.prob_cnn.mean()); frac.append(s.es_pm.mean()); n.append(len(s))
    a1.plot([0, 1], [0, 1], color=TEXTO2, lw=1, ls="--", label="Calibración perfecta")
    a1.plot(centros, frac, "o-", color=AZUL, ms=7, label="CNN")
    a1.set_xlabel("Probabilidad predicha por la CNN")
    a1.set_ylabel("Fracción de fusiones reales")
    a1.set_title("Diagrama de calibración", fontsize=10, color=TEXTO, loc="left")
    a1.legend(loc="upper left")
    a2.hist(df.loc[~df.es_pm, "prob_cnn"], bins=b, color=GRIS, label="Sin fusión",
            histtype="step", linewidth=2)
    a2.hist(df.loc[df.es_pm, "prob_cnn"], bins=b, color=AZUL,
            label="Fusión real", histtype="step", linewidth=2)
    a2.set_yscale("log")
    a2.set_xlabel("Probabilidad predicha por la CNN"); a2.set_ylabel("N galaxias")
    a2.set_title("Distribución de probabilidades", fontsize=10, color=TEXTO, loc="left")
    a2.legend()
    marca_sintetico(fig, sint)
    fig.savefig(ruta); plt.close(fig)


# -------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maestra", help="CSV del Rol 1 (todas las galaxias)")
    p.add_argument("--cnn", help="CSV del Rol 2 (predicciones)")
    p.add_argument("--bins", type=int, default=4, help="bins de fgas (def. 4)")
    p.add_argument("--nboot", type=int, default=5000, help="iteraciones bootstrap")
    p.add_argument("--todas", action="store_true",
                   help="usar todas las galaxias, no solo split == test")
    p.add_argument("--salida", default="resultados")
    a = p.parse_args()

    sint = a.maestra is None or a.cnn is None
    if sint:
        print("No se dieron --maestra y --cnn: usando DATOS SINTÉTICOS de prueba.")
        maestra, cnn = sintetico.generar()
    else:
        maestra, cnn = pd.read_csv(a.maestra), pd.read_csv(a.cnn)

    out = Path(a.salida); out.mkdir(exist_ok=True)
    df = sesgo.unir(maestra, cnn, solo_test=not a.todas)
    print(f"Galaxias analizadas: {len(df)}  (fusiones reales: {int(df.es_pm.sum())})")

    glob = sesgo.metricas_globales(df)
    tabla = sesgo.metricas_por_fgas(df, a.bins)
    ajustes = sesgo.ajustar_todo(df)
    print(f"Bootstrap con {a.nboot} iteraciones...")
    boot = sesgo.bootstrap_pareado(df, n=a.nboot)
    res = sesgo.resumir_bootstrap(boot)

    pd.DataFrame([glob]).to_csv(out / "metricas_globales.csv", index=False)
    tabla.to_csv(out / "metricas_por_fgas.csv", index=False)
    pd.DataFrame(ajustes).T.to_csv(out / "ajustes.csv")
    res.to_csv(out / "bootstrap_resumen.csv")

    fig_completitud_pureza(tabla, glob, out / "fig_completitud_pureza.png", sint)
    fig_relaciones(df, ajustes, out / "fig_relaciones.png", sint)
    fig_diferencias(res, out / "fig_diferencias.png", sint)
    fig_calibracion(df, out / "fig_calibracion.png", sint)

    print("\n=== RESUMEN ===")
    print(f"Completitud global: {glob['completitud']:.2f}   Pureza global: {glob['pureza']:.2f}")
    print("\nCompletitud por bin de fgas:", tabla.completitud.round(2).tolist())
    print("\nAjustes:\n", pd.DataFrame(ajustes).T.round(3).to_string())
    print("\nDiferencias (seleccionada - intrínseca), mediana [16%, 84%]:")
    for fila in res.index:
        if fila.startswith("dif_"):
            r = res.loc[fila]
            print(f"  {fila:32s} {r.mediana:+.3f}  [{r.p16:+.3f}, {r.p84:+.3f}]")
    print(f"\nTodo guardado en la carpeta '{out}/'")


if __name__ == "__main__":
    main()
