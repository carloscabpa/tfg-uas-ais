# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Diagnóstico de las ambiguas del experimento 1: ¿por qué salen ambiguas?

Reproduce la cadena de ``experimento1_edad_ais.run_scenario`` (mismas
configuraciones y semillas) con retrasos de 0, 30 y 60 s, pero conserva los
``CorrelationResult`` para analizar cada ambigua: motivos (A = alternativa
cercana, B = cerca de la barrera, O = AIS obsoleto), tipo de alternativa,
si es correcta, si el barco lleva AIS, y clase y edad del AIS propuesto.

Antes de las tablas comprueba que los totales coinciden con
``runs/experimento1/resultados.csv`` y ``resumen.csv`` (hay que haber
ejecutado antes el experimento 1). Los porcentajes de las tablas son sobre el
total de ambiguas de todas las semillas.

Salidas en ``runs/experimento1_diagnostico/`` (carpeta no versionada).
Uso (desde la raíz del repo): uv run --no-sync python scripts/diagnostico_ambiguas.py
"""

import csv
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path

# Script hermano en scripts/: Python añade la carpeta del script ejecutado a
# las rutas de búsqueda, así que se importa directamente.
import experimento1_edad_ais as exp1

from tfg_uas_ais.ais.estimation import estimate_positions
from tfg_uas_ais.correlation.correlate import (
    NOTE_CLOSE_ALTERNATIVE, NOTE_NEAR_GATE, NOTE_SEPARATOR, NOTE_STALE_AIS, correlate)
from tfg_uas_ais.evaluation.outcomes import (
    build_true_mmsi_by_detection, count_detection_outcomes)
from tfg_uas_ais.scenarios.generator import generate_scenario

RETRASOS = (0.0, 30.0, 60.0)
SALIDA = Path("runs/experimento1_diagnostico")
CORTO = {NOTE_CLOSE_ALTERNATIVE: "A", NOTE_NEAR_GATE: "B", NOTE_STALE_AIS: "O"}
COMBINACIONES = ("A", "B", "O", "A+B", "A+O", "B+O", "A+B+O")
DELTA = exp1.CONFIG_CORRELACION.ambiguity_margin


def pct(k, n):
    """Porcentaje de ``k`` sobre ``n``, redondeado a 1 decimal; NaN si ``n`` es 0."""
    return round(100.0 * k / n, 1) if n else float("nan")


def leer(ruta):
    """Lee un CSV y devuelve sus filas como diccionarios (columna → texto)."""
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def imprimir(titulo, filas):
    """Imprime una tabla con columnas separadas por tabuladores y la cabecera primero."""
    print(f"\n=== {titulo} ===")
    columnas = list(filas[0])
    print("\t".join(columnas))
    for f in filas:
        print("\t".join(str(f[c]) for c in columnas))


# --- 1. Ejecución y detalle por ambigua -------------------------------------------
def run_ambiguous_details(n_barcos, retrasos, semillas):
    """Repite el experimento 1 y devuelve el detalle de cada ambigua y los recuentos por escenario.

    Para cada densidad, retraso y semilla genera el escenario, estima las
    posiciones AIS y correlaciona en los dos modos, con las mismas
    configuraciones que ``experimento1_edad_ais.run_scenario``.

    Devuelve dos listas de filas:
    - ``detalle``: una fila por cada resultado «ambigua» (motivos, tipo de
      alternativa, si es correcta, clase y edad del AIS…);
    - ``por_escenario``: el número de detecciones y los seis casos de cada
      (densidad, retraso, semilla, modo), para comprobarlos con el experimento 1.
    """
    detalle = []          # una fila por ambigua
    por_escenario = []    # recuentos por (n, retraso, semilla, modo) para verificar
    for n_vessels in n_barcos:
        for retraso in retrasos:
            config = replace(exp1.CONFIG_ESCENARIO, n_vessels=n_vessels, ais_delay_s=retraso)
            for semilla in semillas:
                esc = generate_scenario(config, semilla)
                posiciones = estimate_positions(esc.ais_messages, config.image_timestamp_utc,
                                                exp1.CONFIG_AIS)
                verdad = build_true_mmsi_by_detection(esc)
                for modo, cfg in exp1.correlation_configs(config, exp1.CONFIG_AIS).items():
                    resultados = correlate(esc.detections, posiciones, esc.footprint, cfg)
                    recuentos, n_det = count_detection_outcomes(resultados, verdad)
                    por_escenario.append({"n_vessels": n_vessels, "retraso_s": retraso,
                                          "semilla": semilla, "modo": modo,
                                          "n_detecciones": n_det, **recuentos})
                    for r in resultados:
                        if r.category != "ambigua":
                            continue
                        notas = r.note.split(NOTE_SEPARATOR)
                        motivos = "+".join(sorted(CORTO[x] for x in notas))
                        c1 = r.normalized_cost
                        # Alternativas cercanas a partir de candidates (ya filtrados por k_gate).
                        alt_ais = [c for c in r.candidates
                                   if c.ais is not None and c.normalized_cost - c1 < DELTA]
                        alt_det = [c for c in r.candidates
                                   if c.detection is not None and c.normalized_cost - c1 < DELTA]
                        tiene_alt = bool(alt_ais or alt_det)
                        assert tiene_alt == (NOTE_CLOSE_ALTERNATIVE in notas), (
                            "alternativa no cuadra")
                        if alt_ais and alt_det:
                            tipo_alt = "ambas"
                        elif alt_ais:
                            tipo_alt = "otro_AIS"
                        elif alt_det:
                            tipo_alt = "otra_deteccion"
                        else:
                            tipo_alt = ""
                        c2_min = min((c.normalized_cost for c in alt_ais + alt_det), default=None)
                        mmsi_real = verdad[r.detection.detection_id]
                        detalle.append({
                            "n_vessels": n_vessels, "retraso_s": retraso, "semilla": semilla,
                            "modo": modo, "det_id": r.detection.detection_id, "mmsi_propuesto": r.ais.mmsi,
                            "motivos": motivos, "tipo_alternativa": tipo_alt,
                            "c1": round(c1, 4),
                            "c2_min_alternativa": None if c2_min is None else round(c2_min, 4),
                            "alternativa_mas_barata": c2_min is not None and c2_min < c1,
                            "correcta": r.ais.mmsi == mmsi_real,
                            "barco_con_ais": mmsi_real is not None,
                            "mmsi_real_entre_alternativas":
                                mmsi_real is not None and any(c.ais.mmsi == mmsi_real for c in alt_ais),
                            "clase_ais": r.ais.ais_class, "edad_s": round(r.ais.age_s, 3),
                            "stale": r.ais.is_stale,
                        })
    return detalle, por_escenario


# --- 2. Verificación frente a resultados.csv y resumen.csv --------------------------
def verify_against_experiment1(detalle, por_escenario, claves):
    """Comprueba que el diagnóstico cuenta lo mismo que el experimento 1.

    Lee ``runs/experimento1/resultados.csv`` y ``resumen.csv`` (hay que haber
    ejecutado antes el experimento 1) y, para cada (densidad, modo, retraso),
    compara el total de ambiguas, los seis casos semilla a semilla y la media
    por escenario. Devuelve una fila por grupo; la columna ``coincide`` resume
    si todo cuadra.
    """
    ref_res = leer("runs/experimento1/resultados.csv")
    ref_sum = leer("runs/experimento1/resumen.csv")
    verif = []
    for n, d, m in claves:
        mias = [f for f in por_escenario if (f["n_vessels"], f["retraso_s"], f["modo"]) == (n, d, m)]
        suyas = [f for f in ref_res
                 if (int(f["n_vessels"]), float(f["retraso_s"]), f["modo"]) == (n, d, m)]
        tot_mio = sum(f["ambigua_correcta"] + f["ambigua_incorrecta"] for f in mias)
        tot_ref = sum(int(f["ambigua_correcta"]) + int(f["ambigua_incorrecta"]) for f in suyas)
        # Coincidencia semilla a semilla de los seis casos.
        ref_por_semilla = {int(f["semilla"]): f for f in suyas}
        iguales = all(
            all(f[c] == int(ref_por_semilla[f["semilla"]][c])
                for c in exp1.OUTCOMES + ("n_detecciones",))
            for f in mias)
        tot_detalle = sum(1 for x in detalle if (x["n_vessels"], x["retraso_s"], x["modo"]) == (n, d, m))
        # Media por escenario (como resumen.csv): ambigua = correcta + incorrecta.
        con_det = [f for f in mias if f["n_detecciones"] > 0]
        media_mia = statistics.mean(
            100 * (f["ambigua_correcta"] + f["ambigua_incorrecta"]) / f["n_detecciones"]
            for f in con_det)
        linea = next(f for f in ref_sum
                     if (int(f["n_vessels"]), float(f["retraso_s"]), f["modo"]) == (n, d, m))
        media_ref = (float(linea["ambigua_correcta_media_pct"])
                     + float(linea["ambigua_incorrecta_media_pct"]))
        verif.append({"n_vessels": n, "modo": m, "retraso_s": d,
                      "ambiguas_rerun": tot_mio, "ambiguas_resultados_csv": tot_ref,
                      "ambiguas_en_detalle": tot_detalle,
                      "seis_casos_iguales_por_semilla": iguales,
                      "media_pct_rerun": round(media_mia, 4),
                      "media_pct_resumen_csv": round(media_ref, 4),
                      "coincide": tot_mio == tot_ref == tot_detalle and iguales
                                  and abs(media_mia - media_ref) < 1e-9})
    return verif


# --- 3. Tablas ----------------------------------------------------------------------
def build_tables(detalle, por_escenario, claves):
    """Construye las tres tablas del diagnóstico a partir del detalle de las ambiguas.

    Devuelve ``(motivos_tab, desglose_tab, cruce_tab)``: el porcentaje de cada
    combinación de motivos, el desglose por tipo de alternativa, acierto, AIS,
    clase y edad, y el cruce por combinación de motivos.
    """
    motivos_tab, desglose_tab, cruce_tab = [], [], []
    for n, d, m in claves:
        filas = [f for f in por_escenario if (f["n_vessels"], f["retraso_s"], f["modo"]) == (n, d, m)]
        amb = [x for x in detalle if (x["n_vessels"], x["retraso_s"], x["modo"]) == (n, d, m)]
        n_det = sum(f["n_detecciones"] for f in filas)
        k = len(amb)
        cuenta = Counter(x["motivos"] for x in amb)
        base = {"n_vessels": n, "modo": m, "retraso_s": d, "detecciones": n_det,
                "ambiguas": k, "pct_ambiguas_sobre_det": pct(k, n_det)}

        fila_m = dict(base)
        for comb in COMBINACIONES:
            fila_m[f"solo_{comb}_pct"] = pct(cuenta[comb], k)
        for letra in "ABO":
            fila_m[f"al_menos_{letra}_pct"] = pct(sum(1 for x in amb if letra in x["motivos"]), k)
        motivos_tab.append(fila_m)

        con_alt = [x for x in amb if x["tipo_alternativa"]]
        edades = [x["edad_s"] for x in amb]
        fila_d = dict(base)
        fila_d.update({
            "con_alternativa": len(con_alt),
            "alt_otro_AIS_pct": pct(sum(x["tipo_alternativa"] == "otro_AIS" for x in con_alt), len(con_alt)),
            "alt_otra_det_pct": pct(sum(x["tipo_alternativa"] == "otra_deteccion" for x in con_alt), len(con_alt)),
            "alt_ambas_pct": pct(sum(x["tipo_alternativa"] == "ambas" for x in con_alt), len(con_alt)),
            "alt_mas_barata_pct": pct(sum(x["alternativa_mas_barata"] for x in con_alt), len(con_alt)),
            "correctas_pct": pct(sum(x["correcta"] for x in amb), k),
            "incorrectas_pct": pct(sum(not x["correcta"] for x in amb), k),
            "barco_con_ais_pct": pct(sum(x["barco_con_ais"] for x in amb), k),
            "barco_sin_ais_pct": pct(sum(not x["barco_con_ais"] for x in amb), k),
            "clase_A_pct": pct(sum(x["clase_ais"] == "A" for x in amb), k),
            "clase_B_pct": pct(sum(x["clase_ais"] == "B" for x in amb), k),
            "edad_mediana_s": round(statistics.median(edades), 1) if edades else None,
            "edad_min_s": round(min(edades), 1) if edades else None,
            "edad_max_s": round(max(edades), 1) if edades else None,
        })
        desglose_tab.append(fila_d)

        # Cruce: por combinación de motivos, cuántas, % correctas, % barco sin AIS,
        # % con clase B y edad mediana.
        for comb in COMBINACIONES:
            g = [x for x in amb if x["motivos"] == comb]
            if not g:
                continue
            cruce_tab.append({
                "n_vessels": n, "modo": m, "retraso_s": d, "motivos": comb, "ambiguas": len(g),
                "pct_de_ambiguas": pct(len(g), k),
                "correctas_pct": pct(sum(x["correcta"] for x in g), len(g)),
                "barco_sin_ais_pct": pct(sum(not x["barco_con_ais"] for x in g), len(g)),
                "mmsi_real_entre_alternativas_pct_de_incorrectas_con_ais": pct(
                    sum(x["mmsi_real_entre_alternativas"] for x in g
                        if not x["correcta"] and x["barco_con_ais"]),
                    sum(1 for x in g if not x["correcta"] and x["barco_con_ais"])),
                "clase_B_pct": pct(sum(x["clase_ais"] == "B" for x in g), len(g)),
                "edad_mediana_s": round(statistics.median(x["edad_s"] for x in g), 1),
            })
    return motivos_tab, desglose_tab, cruce_tab


def write_outputs(verif, motivos_tab, desglose_tab, cruce_tab, detalle):
    """Escribe los cinco CSV en ``SALIDA`` y avisa de cada uno."""
    SALIDA.mkdir(parents=True, exist_ok=True)
    for nombre, filas in {"verificacion_totales.csv": verif, "tabla_motivos.csv": motivos_tab,
                          "tabla_desglose.csv": desglose_tab,
                          "tabla_motivo_cruzado.csv": cruce_tab,
                          "detalle_ambiguas.csv": detalle}.items():
        exp1.write_csv(SALIDA / nombre, filas)
        print(f"Escrito: {SALIDA / nombre}")


def main():
    """Ejecuta el diagnóstico completo: detalle, verificación, tablas, ficheros e impresión."""
    detalle, por_escenario = run_ambiguous_details(exp1.N_BARCOS, RETRASOS, exp1.SEMILLAS)
    claves = [(n, d, m) for n in exp1.N_BARCOS for m in exp1.MODOS for d in RETRASOS]
    verif = verify_against_experiment1(detalle, por_escenario, claves)
    motivos_tab, desglose_tab, cruce_tab = build_tables(detalle, por_escenario, claves)
    write_outputs(verif, motivos_tab, desglose_tab, cruce_tab, detalle)
    imprimir("verificación", verif)
    imprimir("motivos (% de las ambiguas)", motivos_tab)
    imprimir("desglose", desglose_tab)
    imprimir("cruce por motivo", cruce_tab)


if __name__ == "__main__":
    main()
