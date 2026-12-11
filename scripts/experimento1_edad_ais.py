# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Experimento 1: sensibilidad de la correlación a la edad de los mensajes AIS.

Compara la barrera **normalizada** (coste d / √(σ_det² + σ_ais²), la σ del AIS
crece con su edad) con una barrera **fija** en metros, igual para todos los AIS.

Diseño:

- Se barre un retraso fijo de todos los mensajes AIS (``ais_delay_s``): la
  edad de cada mensaje es ``retraso + U[0, intervalo de su clase]``.
- Dos densidades de barcos en la zona (``n_vessels``). Contexto de uso: el
  sistema vigila buques que entran y salen de una zona en vuelos puntuales,
  así que lo normal son pocos barcos por foto (escenario «representativo»,
  5 barcos); una foto en un muelle con mucha densidad es un caso secundario
  (prueba de «estrés», 20 barcos).
- Para cada densidad, retraso y semilla se genera **un** escenario y se
  correlaciona en los dos modos (números aleatorios comunes). Como el retraso
  no extrae números aleatorios, con la misma semilla y densidad los barcos y
  las detecciones son idénticos en todos los retrasos: solo cambia la edad.
- Escala del modo fijo: ``√(sigma_geo_m² + sigma_gps_m²)``, la duda combinada
  de un mensaje de edad 0. Con edad 0 los dos costes coinciden; la diferencia
  que aparece al envejecer los mensajes se debe solo a la edad.
- Cada detección se clasifica frente a la verdad de identidades
  (``evaluation.outcomes``). Los ``ais_sin_deteccion`` no se evalúan aquí.

Salidas (en ``runs/experimento1/``, carpeta no versionada):

- ``resultados.csv``: una fila por (densidad, retraso, semilla, modo).
- ``resumen.csv``: por (densidad, retraso, modo), media, desviación típica e
  intervalo de confianza del 95 % de cada caso, en % de las detecciones.
- ``diferencias_pareadas.csv``: por (densidad, retraso) y métrica, diferencia
  normalizado − fijo escenario a escenario (en puntos de %), con su IC 95 % y
  si es significativa (el IC no incluye el 0).
- ``figura_edad_ais_n5`` y ``figura_edad_ais_n20`` (PNG y PDF): una figura de
  2 × 2 paneles por densidad, para la memoria.

Uso (desde la raíz del repo): uv run --no-sync python scripts/experimento1_edad_ais.py
"""

import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
# Figure (y no pyplot): crea la figura sin ventana ni sistema gráfico; solo
# se guarda en ficheros.
from matplotlib.figure import Figure

from tfg_uas_ais.ais.estimation import AISConfig, estimate_positions
from tfg_uas_ais.correlation.correlate import CorrelationConfig, correlate
from tfg_uas_ais.evaluation.outcomes import (
    OUTCOMES,
    build_true_mmsi_by_detection,
    count_detection_outcomes,
)
from tfg_uas_ais.scenarios.generator import ScenarioConfig, generate_scenario

# --- Parámetros del experimento ------------------------------------------------

N_BARCOS = (5, 20)  # barcos en la zona: las dos densidades
ETIQUETA_DENSIDAD = {5: "representativo", 20: "estrés"}
RETRASOS_S = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 120.0)  # s, retraso fijo del AIS
SEMILLAS = tuple(range(100))  # una semilla = un escenario por densidad y retraso
MODOS = ("normalizado", "fijo")
CARPETA_SALIDA = Path("runs/experimento1")

# El resto de parámetros, por defecto.
CONFIG_ESCENARIO = ScenarioConfig()
CONFIG_AIS = AISConfig()
CONFIG_CORRELACION = CorrelationConfig()

# Intervalo de confianza del 95 % de la media: media ± Z_95 · s / √n, con la
# aproximación normal (adecuada con n ≈ 100 escenarios por grupo).
Z_95 = 1.96

# Agrupaciones de casos para la figura. Se resumen a partir de la suma por
# escenario (la desviación típica de una suma no es la suma de desviaciones).
GRUPOS = {
    "pareja_correcta": ("acierto", "ambigua_correcta"),
    "pareja_equivocada": ("error_peligroso", "ambigua_incorrecta"),
}
# Qué casos suma cada métrica del resumen: cada caso por separado y los grupos.
COMPONENTES = {caso: (caso,) for caso in OUTCOMES} | GRUPOS

# Comparación pareada: métricas en las que se calcula, escenario a escenario,
# la diferencia normalizado − fijo (en puntos porcentuales).
METRICAS_PAREADAS = ("pareja_correcta", "falsa_alarma", "discrepancia_correcta",
                     "error_peligroso", "pareja_equivocada")

# Paneles de la figura: (métrica del resumen, título).
PANELES = (
    ("acierto", "(A) Acierto"),
    ("pareja_correcta", "(B) Pareja correcta\n(acierto + ambigua correcta)"),
    ("falsa_alarma", "(C) Falsa alarma"),
    ("pareja_equivocada", "(D) Pareja equivocada\n(error peligroso + ambigua incorrecta)"),
)

# Estilo de la figura. Colores: dos primeros tonos de una paleta categórica
# validada para daltonismo; además cambia el marcador, para que el modo no
# dependa solo del color (impresión en blanco y negro).
ESTILO_MODO = {
    "normalizado": {"color": "#2a78d6", "marker": "o"},
    "fijo": {"color": "#eb6834", "marker": "s"},
}
COLOR_TEXTO = "#0b0b0b"
COLOR_TEXTO_SECUNDARIO = "#52514e"
COLOR_EJES = "#c3c2b7"
COLOR_REJILLA = "#e1e0d9"
COLOR_LINEA_MAX_EDAD = "#898781"
# Desplazamiento horizontal de cada modo para que sus barras de error no se
# tapen cuando coinciden (−1 s y +1 s): es solo visual, no cambia los datos.
DESPLAZAMIENTO_S = {"normalizado": -1.0, "fijo": 1.0}
PPP_PNG = 200  # puntos por pulgada de la imagen PNG


# --- Cálculo -----------------------------------------------------------------------


def fixed_scale_m(config_escenario: ScenarioConfig, config_ais: AISConfig) -> float:
    """Escala del modo fijo: duda combinada de un mensaje de edad 0, en metros.

    Con edad 0, σ_det = ``sigma_geo_m`` (la σ de las detecciones simuladas) y
    σ_ais = ``sigma_gps_m`` (la que usa la estimación AIS). ``math.hypot``
    calcula √(a² + b²).
    """
    return math.hypot(config_escenario.sigma_geo_m, config_ais.sigma_gps_m)


def correlation_configs(
    config_escenario: ScenarioConfig, config_ais: AISConfig
) -> dict[str, CorrelationConfig]:
    """Configuración de la correlación de cada modo; solo cambia ``fixed_scale_m``."""
    return {
        "normalizado": CONFIG_CORRELACION,
        "fijo": replace(CONFIG_CORRELACION,
                        fixed_scale_m=fixed_scale_m(config_escenario, config_ais)),
    }


def run_scenario(
    config_escenario: ScenarioConfig, config_ais: AISConfig, semilla: int
) -> list[dict]:
    """Genera un escenario y lo evalúa en los dos modos.

    Devuelve una fila por modo con la densidad (``n_vessels``), el retraso, la
    semilla, el modo, el número de detecciones y los recuentos de los seis
    casos. Recibe las configuraciones como parámetro para que el script de
    diagnóstico pueda reutilizarla con otros valores.
    """
    escenario = generate_scenario(config_escenario, semilla)
    posiciones = estimate_positions(escenario.ais_messages, config_escenario.image_timestamp_utc,
                                    config_ais)
    verdad = build_true_mmsi_by_detection(escenario)

    filas = []
    for modo, config_correlacion in correlation_configs(config_escenario, config_ais).items():
        resultados = correlate(escenario.detections, posiciones, escenario.footprint,
                               config_correlacion)
        recuentos, n = count_detection_outcomes(resultados, verdad)
        filas.append({"n_vessels": config_escenario.n_vessels,
                      "retraso_s": config_escenario.ais_delay_s,
                      "semilla": semilla, "modo": modo,
                      "n_detecciones": n, **recuentos})
    return filas


def percentage(fila: dict, metrica: str) -> float:
    """Porcentaje de las detecciones del escenario que caen en la métrica."""
    suma = sum(fila[caso] for caso in COMPONENTES[metrica])
    return 100.0 * suma / fila["n_detecciones"]


def summarize(filas: list[dict]) -> list[dict]:
    """Resume cada métrica, en %, por (densidad, retraso, modo).

    - El porcentaje se calcula por escenario y después se promedia entre
      semillas: cada escenario pesa lo mismo, tenga más o menos detecciones.
    - Desviación típica muestral (``ddof=1``) e intervalo de confianza del
      95 % de la media: ``Z_95 · dt / √n``, con n = ``n_escenarios``.
    - Los escenarios sin detecciones no tienen porcentaje y se excluyen de
      las métricas; ``n_sin_detecciones`` dice cuántos son. Las detecciones no
      dependen del retraso ni del modo, así que se excluyen las mismas
      semillas en todos los grupos de una densidad.
    - ``media_detecciones_por_foto`` se calcula con **todos** los escenarios
      del grupo, también los que no tienen detecciones.

    El orden de salida es el de primera aparición en ``filas``.
    """
    grupos: dict[tuple[int, float, str], list[dict]] = {}
    for fila in filas:
        clave = (fila["n_vessels"], fila["retraso_s"], fila["modo"])
        grupos.setdefault(clave, []).append(fila)

    resumen = []
    for (n_vessels, retraso_s, modo), filas_grupo in grupos.items():
        con_detecciones = [fila for fila in filas_grupo if fila["n_detecciones"] > 0]
        n = len(con_detecciones)
        linea = {
            "n_vessels": n_vessels,
            "retraso_s": retraso_s,
            "modo": modo,
            "n_escenarios": n,
            "n_sin_detecciones": len(filas_grupo) - n,
            "media_detecciones_por_foto":
                float(np.mean([fila["n_detecciones"] for fila in filas_grupo])),
        }
        for metrica in COMPONENTES:
            valores = [percentage(fila, metrica) for fila in con_detecciones]
            desviacion = float(np.std(valores, ddof=1))
            linea[f"{metrica}_media_pct"] = float(np.mean(valores))
            linea[f"{metrica}_dt_pct"] = desviacion
            linea[f"{metrica}_ic95_pct"] = Z_95 * desviacion / math.sqrt(n)
        resumen.append(linea)
    return resumen


def paired_differences(filas: list[dict]) -> list[dict]:
    """Diferencia normalizado − fijo, escenario a escenario, por (densidad, retraso).

    Los dos modos se aplican al **mismo** escenario (misma densidad, retraso y
    semilla), así que se pueden restar sus porcentajes escenario a escenario
    (comparación pareada). Al restar, la variabilidad propia de cada escenario
    (cuántos barcos hay, lo cerca que están) se cancela en buena parte, y el
    intervalo de la diferencia suele ser más estrecho que si se comparasen las
    dos medias por separado.

    Para cada (densidad, retraso) y cada métrica de ``METRICAS_PAREADAS``
    devuelve una fila con:

    - ``diferencia_media_pp``: media de las diferencias, en puntos de % (pp);
      positiva = el modo normalizado da un porcentaje mayor;
    - ``ic95_pp``: semiancho del IC 95 % de esa media, ``Z_95 · s / √n``, y
      sus extremos ``ic95_inferior_pp`` e ``ic95_superior_pp``;
    - ``significativa``: True si el intervalo no incluye el 0.

    Los escenarios sin detecciones se excluyen (no tienen porcentaje).
    Lanza ValueError si un escenario no tiene exactamente los dos modos.
    """
    # 1. Emparejar: (densidad, retraso, semilla) → {modo: fila}.
    parejas: dict[tuple[int, float, int], dict[str, dict]] = {}
    for fila in filas:
        clave = (fila["n_vessels"], fila["retraso_s"], fila["semilla"])
        parejas.setdefault(clave, {})[fila["modo"]] = fila

    # 2. Agrupar los pares por (densidad, retraso), sin escenarios vacíos.
    grupos: dict[tuple[int, float], list[dict[str, dict]]] = {}
    for (n_vessels, retraso_s, semilla), por_modo in parejas.items():
        if set(por_modo) != {"normalizado", "fijo"}:
            raise ValueError(f"el escenario (n_vessels={n_vessels}, retraso_s={retraso_s}, "
                             f"semilla={semilla}) no tiene los dos modos: {sorted(por_modo)}")
        if por_modo["normalizado"]["n_detecciones"] > 0:
            grupos.setdefault((n_vessels, retraso_s), []).append(por_modo)

    # 3. Diferencias escenario a escenario, su media y su IC 95 %.
    diferencias = []
    for (n_vessels, retraso_s), pares in grupos.items():
        n = len(pares)
        for metrica in METRICAS_PAREADAS:
            valores = [percentage(par["normalizado"], metrica) - percentage(par["fijo"], metrica)
                       for par in pares]
            media = float(np.mean(valores))
            semiancho = Z_95 * float(np.std(valores, ddof=1)) / math.sqrt(n)
            diferencias.append({
                "n_vessels": n_vessels,
                "retraso_s": retraso_s,
                "metrica": metrica,
                "n_escenarios": n,
                "diferencia_media_pp": media,
                "ic95_pp": semiancho,
                "ic95_inferior_pp": media - semiancho,
                "ic95_superior_pp": media + semiancho,
                # El IC no incluye el 0 si está entero por encima o por debajo.
                "significativa": media - semiancho > 0 or media + semiancho < 0,
            })
    return diferencias


# --- Salida ------------------------------------------------------------------------


def write_csv(ruta: Path, filas: list[dict]) -> None:
    """Escribe las filas en un CSV; las columnas son las claves de la primera fila."""
    with open(ruta, "w", newline="", encoding="utf-8") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def decimal_es(valor: float, decimales: int = 1) -> str:
    """Formatea un número con coma decimal, como se escribe en español."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def draw_figure(resumen: list[dict], ruta_sin_extension: Path) -> None:
    """Dibuja los cuatro paneles de **una** densidad y los guarda en PNG y PDF.

    ``resumen`` contiene solo las líneas de esa densidad. Eje horizontal:
    retraso (s); vertical: % de detecciones. Una línea por modo con barras del
    intervalo de confianza del 95 % de la media y una línea vertical en
    ``max_age_s``, a partir de donde los mensajes son obsoletos. El título
    indica la densidad y la media de detecciones por foto.
    """
    n_vessels = resumen[0]["n_vessels"]
    media_detecciones = resumen[0]["media_detecciones_por_foto"]
    n_escenarios = resumen[0]["n_escenarios"]

    barrera_fija_m = CONFIG_CORRELACION.max_pair_cost * fixed_scale_m(CONFIG_ESCENARIO, CONFIG_AIS)
    etiqueta_modo = {
        "normalizado": "Barrera normalizada (crece con la edad)",
        "fijo": f"Barrera fija ({barrera_fija_m:.0f} m)",
    }
    etiqueta_max_edad = (f"Edad máxima ({CONFIG_AIS.stale_after_s:.0f} s): "
                         "AIS obsoleto a partir de aquí")
    retrasos = sorted({linea["retraso_s"] for linea in resumen})
    # Elementos de la leyenda: se guardan al dibujar (son iguales en todos los
    # paneles) para fijar su orden: primero los modos, después la línea.
    elementos_modo = {}
    linea_max_edad = None

    figura = Figure(figsize=(9.0, 7.0))  # pulgadas
    ejes = figura.subplots(2, 2, sharex=True)
    for eje, (metrica, titulo) in zip(ejes.flat, PANELES):
        for modo in MODOS:
            lineas = [linea for linea in resumen if linea["modo"] == modo]
            elementos_modo[modo] = eje.errorbar(
                [linea["retraso_s"] + DESPLAZAMIENTO_S[modo] for linea in lineas],
                [linea[f"{metrica}_media_pct"] for linea in lineas],
                yerr=[linea[f"{metrica}_ic95_pct"] for linea in lineas],
                color=ESTILO_MODO[modo]["color"],
                marker=ESTILO_MODO[modo]["marker"],
                markersize=5, linewidth=2, elinewidth=1, capsize=3,
            )
        linea_max_edad = eje.axvline(CONFIG_AIS.stale_after_s, color=COLOR_LINEA_MAX_EDAD,
                                     linestyle="--", linewidth=1)

        eje.set_title(titulo, fontsize=10, color=COLOR_TEXTO, loc="left")
        eje.set_xticks(retrasos)
        eje.set_ylim(bottom=0)
        eje.grid(axis="y", color=COLOR_REJILLA, linewidth=0.8)
        eje.set_axisbelow(True)  # la rejilla, por detrás de los datos
        for lado in ("top", "right"):
            eje.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            eje.spines[lado].set_color(COLOR_EJES)
        eje.tick_params(colors=COLOR_TEXTO_SECUNDARIO, labelsize=9)

    for eje in ejes[1]:
        eje.set_xlabel("Retraso de los mensajes AIS (s)", color=COLOR_TEXTO_SECUNDARIO)
    for eje in ejes[:, 0]:
        eje.set_ylabel("% de detecciones", color=COLOR_TEXTO_SECUNDARIO)

    # Título con la densidad, leyenda común debajo y nota de las barras al pie.
    figura.suptitle(
        f"Densidad «{ETIQUETA_DENSIDAD.get(n_vessels, '')}»: {n_vessels} barcos en la zona "
        f"(media de {decimal_es(media_detecciones)} detecciones por foto)",
        fontsize=12, color=COLOR_TEXTO, y=0.985,
    )
    figura.legend(
        [elementos_modo[modo] for modo in MODOS] + [linea_max_edad],
        [etiqueta_modo[modo] for modo in MODOS] + [etiqueta_max_edad],
        loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=False,
        fontsize=9, labelcolor=COLOR_TEXTO,
    )
    figura.text(
        0.01, 0.01,
        f"Barras de error: intervalo de confianza del 95 % de la media "
        f"({decimal_es(Z_95, 2)} · s / √n, n = {n_escenarios} escenarios con detecciones).\n"
        f"Las series se desplazan ±{DESPLAZAMIENTO_S['fijo']:.0f} s en horizontal "
        f"para que no se solapen.",
        fontsize=8, color=COLOR_TEXTO_SECUNDARIO,
    )
    # rect = (izquierda, abajo, derecha, arriba): deja sitio para título,
    # leyenda y nota al pie (dos líneas).
    figura.tight_layout(rect=(0, 0.045, 1, 0.935))

    figura.savefig(ruta_sin_extension.with_suffix(".png"), dpi=PPP_PNG)
    figura.savefig(ruta_sin_extension.with_suffix(".pdf"))


def run_experiment(n_barcos, retrasos_s, semillas, carpeta: Path) -> dict[str, Path]:
    """Ejecuta el experimento completo y escribe CSV y figuras en ``carpeta``.

    Recorre densidades × retrasos × semillas (en ese orden) y evalúa cada
    escenario en los dos modos. Dibuja una figura por densidad. Devuelve las
    rutas de los ficheros creados.
    """
    filas = []
    for n_vessels in n_barcos:
        for retraso_s in retrasos_s:
            config = replace(CONFIG_ESCENARIO, n_vessels=n_vessels, ais_delay_s=retraso_s)
            for semilla in semillas:
                filas.extend(run_scenario(config, CONFIG_AIS, semilla))
    resumen = summarize(filas)

    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = {
        "resultados": carpeta / "resultados.csv",
        "resumen": carpeta / "resumen.csv",
        "diferencias": carpeta / "diferencias_pareadas.csv",
    }
    write_csv(rutas["resultados"], filas)
    write_csv(rutas["resumen"], resumen)
    write_csv(rutas["diferencias"], paired_differences(filas))

    for n_vessels in n_barcos:
        base = carpeta / f"figura_edad_ais_n{n_vessels}"
        draw_figure([linea for linea in resumen if linea["n_vessels"] == n_vessels], base)
        rutas[f"figura_n{n_vessels}_png"] = base.with_suffix(".png")
        rutas[f"figura_n{n_vessels}_pdf"] = base.with_suffix(".pdf")
    return rutas


def main() -> None:
    """Ejecuta el experimento con los parámetros del principio del fichero."""
    rutas = run_experiment(N_BARCOS, RETRASOS_S, SEMILLAS, CARPETA_SALIDA)
    for ruta in rutas.values():
        print(f"Escrito: {ruta}")


if __name__ == "__main__":
    main()
