# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script del experimento 1 (edad del AIS, barrera fija frente a normalizada)."""

import csv
import math

import pytest

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import experimento1_edad_ais as experimento1
from tfg_uas_ais.evaluation.outcomes import CASOS


def leer_csv(ruta):
    """Lee un CSV como lista de diccionarios (todos los valores son texto)."""
    with open(ruta, newline="", encoding="utf-8") as fichero:
        return list(csv.DictReader(fichero))


def test_escala_fija_por_defecto():
    """Con los valores por defecto, la escala fija es √(10² + 10²) ≈ 14,14 m."""
    escala = experimento1.fixed_scale_m(experimento1.CONFIG_ESCENARIO, experimento1.CONFIG_AIS)
    assert escala == pytest.approx(math.sqrt(200.0))


def test_decimal_es():
    """Los números de la figura se escriben con coma decimal."""
    assert experimento1.decimal_es(1.84) == "1,8"
    assert experimento1.decimal_es(1.96, 2) == "1,96"


def test_summarize_media_dt_ic_y_exclusion():
    """Media, desviación típica e IC 95 % en %, excluyendo escenarios sin detecciones."""
    vacios = {caso: 0 for caso in CASOS}
    comun = {"n_vessels": 5, "retraso_s": 0.0, "modo": "fijo"}
    filas = [
        {**comun, "semilla": 0, "n_detecciones": 2,
         **vacios, "acierto": 1, "ambigua_correcta": 1},  # acierto 50 %, pareja correcta 100 %
        {**comun, "semilla": 1, "n_detecciones": 4,
         **vacios, "acierto": 3, "falsa_alarma": 1},  # acierto 75 %, pareja correcta 75 %
        {**comun, "semilla": 2, "n_detecciones": 0,
         **vacios},  # sin detecciones: se excluye de los porcentajes
    ]
    (linea,) = experimento1.summarize(filas)
    assert linea["n_escenarios"] == 2
    assert linea["n_sin_detecciones"] == 1
    # La media de detecciones por foto cuenta también la foto sin detecciones.
    assert linea["media_detecciones_por_foto"] == pytest.approx((2 + 4 + 0) / 3)
    dt = math.sqrt(2 * 12.5**2)  # ddof=1: (12,5² + 12,5²) / (2 − 1)
    assert linea["acierto_media_pct"] == pytest.approx(62.5)
    assert linea["acierto_dt_pct"] == pytest.approx(dt)
    assert linea["acierto_ic95_pct"] == pytest.approx(1.96 * dt / math.sqrt(2))
    assert linea["pareja_correcta_media_pct"] == pytest.approx(87.5)
    assert linea["falsa_alarma_media_pct"] == pytest.approx(12.5)


def test_summarize_separa_densidades():
    """Filas de distinta densidad con el mismo retraso y modo van a grupos distintos."""
    vacios = {caso: 0 for caso in CASOS}
    filas = [
        {"n_vessels": n, "retraso_s": 0.0, "modo": "fijo", "semilla": s,
         "n_detecciones": 1, **vacios, "acierto": 1}
        for n in (5, 20) for s in (0, 1)
    ]
    resumen = experimento1.summarize(filas)
    assert [linea["n_vessels"] for linea in resumen] == [5, 20]
    assert all(linea["n_escenarios"] == 2 for linea in resumen)


def test_run_experiment_pequeno(tmp_path):
    """Con 2 densidades, 2 retrasos y 2 semillas se crean los ficheros y los recuentos cuadran."""
    n_barcos, retrasos, semillas = (5, 20), (0.0, 60.0), (0, 1)
    rutas = experimento1.run_experiment(n_barcos, retrasos, semillas, tmp_path)

    # CSV y una figura (PNG y PDF) por densidad.
    assert len(rutas) == 2 + 2 * len(n_barcos)
    assert rutas["figura_n5_png"].name == "figura_edad_ais_n5.png"
    assert rutas["figura_n20_pdf"].name == "figura_edad_ais_n20.pdf"
    for ruta in rutas.values():
        assert ruta.is_file() and ruta.stat().st_size > 0

    filas = leer_csv(rutas["resultados"])
    assert len(filas) == len(n_barcos) * len(retrasos) * len(semillas) * len(experimento1.MODOS)
    assert {int(fila["n_vessels"]) for fila in filas} == set(n_barcos)
    for fila in filas:
        assert sum(int(fila[caso]) for caso in CASOS) == int(fila["n_detecciones"])

    # Números aleatorios comunes: misma densidad y semilla → mismas detecciones
    # en todos los retrasos y modos.
    for n_vessels in n_barcos:
        for semilla in semillas:
            n = {fila["n_detecciones"] for fila in filas
                 if int(fila["n_vessels"]) == n_vessels and int(fila["semilla"]) == semilla}
            assert len(n) == 1

    resumen = leer_csv(rutas["resumen"])
    assert len(resumen) == len(n_barcos) * len(retrasos) * len(experimento1.MODOS)
    for columna in ("n_vessels", "n_escenarios", "media_detecciones_por_foto",
                    "discrepancia_correcta_media_pct", "acierto_ic95_pct"):
        assert columna in resumen[0]
