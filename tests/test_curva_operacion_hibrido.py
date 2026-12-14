# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script de la curva de operación en el híbrido (A9, comprobación).

Usan el JSON pequeño y las predicciones inventadas de los tests del experimento 2
(no el dataset ni YOLO): las mismas predicciones hacen de YOLO, SAHI y
SAHI-GREEDYNMM.
"""

import csv
import dataclasses
import json
import re
from datetime import datetime, timezone

import pytest

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py; tests/ lo
# añade pytest (el JSON pequeño es el de los tests del experimento 2).
import curva_operacion as operating_curve
import curva_operacion_hibrido as hybrid_curve
import experimento2_hibrido as experiment2
from test_experimento2_hibrido import make_predictions_by_image_id, make_small_coco
from tfg_uas_ais.datamodel import AISPosition, CorrelationResult, GeoDetection
from tfg_uas_ais.evaluation.hybrid_outcomes import OUTCOME_GROUPS
from tfg_uas_ais.scenarios.generator import assign_ais_identities

N_RESAMPLES = 200  # pocos remuestreos: los tests no miran la anchura de los intervalos
TEST_SEEDS = (0, 1)
REFERENCE_KEY = ("ambiguity_margin", 1.0)


def read_csv_rows(path):
    """Lee un CSV como lista de diccionarios (todos los valores son texto)."""
    with open(path, newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def make_three_detector_predictions():
    """Las mismas predicciones inventadas para los tres detectores reales, en el
    orden del experimento 2."""
    return {detector_name: make_predictions_by_image_id()
            for detector_name in experiment2.PREDICTIONS_PATH_BY_DETECTOR}


@pytest.fixture(scope="module")
def prepared_images():
    return hybrid_curve.prepare_images(make_small_coco(), make_three_detector_predictions())


def make_identities(prepared_images, seed):
    """Primer barco de cada foto, total de barcos e identidades de la semilla."""
    first_vessel_id_by_image_id, n_observed_total = (
        experiment2.compute_first_vessel_id_by_image_id(prepared_images))
    ais_class_by_vessel_id, mmsi_by_vessel_id = assign_ais_identities(
        n_observed_total, experiment2.SCENARIO_CONFIG,
        experiment2.make_rng(experiment2.IDENTITY_STREAM, seed))
    return first_vessel_id_by_image_id, n_observed_total, ais_class_by_vessel_id, mmsi_by_vessel_id


def run_sweep_for_image(prepared_images, prepared, seed, sweep_points):
    first_vessel_id_by_image_id, n_observed_total, ais_class_by_vessel_id, mmsi_by_vessel_id = (
        make_identities(prepared_images, seed))
    return hybrid_curve.run_image_seed_sweep(
        prepared, seed=seed, first_vessel_id=first_vessel_id_by_image_id[prepared.image["id"]],
        out_of_photo_first_vessel_id=n_observed_total,
        ais_class_by_vessel_id=ais_class_by_vessel_id, mmsi_by_vessel_id=mmsi_by_vessel_id,
        sweep_points=sweep_points)


# --- Parámetros ------------------------------------------------------------------------


def test_semillas_nuevas_y_distintas_de_las_del_experimento2():
    assert hybrid_curve.SEEDS == tuple(range(200_000, 200_050))
    assert not set(hybrid_curve.SEEDS) & set(experiment2.SEEDS)


def test_detectores_retrasos_y_configuracion_de_referencia():
    assert hybrid_curve.DETECTORS == ("perfecto", "sahi_greedynmm")
    assert hybrid_curve.AIS_DELAYS_S == (0.0, 30.0)
    # La referencia del barrido es la configuración que usó el experimento 2.
    assert operating_curve.CORRELATION_CONFIG == experiment2.CORRELATION_CONFIG


# --- Sin ambigüedad ---------------------------------------------------------------------


def make_results():
    detection = GeoDetection(detection_id="d1", x_m=0.0, y_m=0.0, sigma_m=5.0)
    ais = AISPosition(mmsi=225000001, x_m=1.0, y_m=0.0, sigma_m=5.0, sog_mps=0.0,
                      cog_deg=0.0, ais_class="A", length_m=None,
                      message_timestamp_utc=datetime(2020, 8, 25, 12, 0, tzinfo=timezone.utc),
                      age_s=0.0, is_stale=False, is_extrapolated=False)
    lonely_detection = GeoDetection(detection_id="d2", x_m=50.0, y_m=0.0, sigma_m=5.0)
    return [CorrelationResult("ambigua", detection, ais, 1.0, 0.14, note="alternativa cercana"),
            CorrelationResult("deteccion_sin_ais", lonely_detection, None, None, None)]


def test_relabel_ambiguous_as_compatible_solo_cambia_la_categoria():
    ambiguous_result, lonely_result = make_results()
    relabeled = hybrid_curve.relabel_ambiguous_as_compatible([ambiguous_result, lonely_result])
    assert relabeled[0] == dataclasses.replace(ambiguous_result, category="compatible")
    assert relabeled[1] == lonely_result


# --- Preparación -------------------------------------------------------------------------


def test_prepare_images_exige_los_tres_detectores_en_su_orden():
    """Cada detector conserva su flujo aleatorio de georef (su posición en la lista
    del experimento 2): sin los tres, o en otro orden, SAHI-GREEDYNMM cambiaría de σ."""
    predictions = make_three_detector_predictions()
    with pytest.raises(ValueError, match="orden"):
        hybrid_curve.prepare_images(make_small_coco(),
                                    {"sahi_greedynmm": predictions["sahi_greedynmm"]})
    with pytest.raises(ValueError, match="orden"):
        hybrid_curve.prepare_images(make_small_coco(), dict(reversed(predictions.items())))


# --- Una imagen y una semilla --------------------------------------------------------------


def test_run_image_seed_sweep_reproduce_el_experimento2(prepared_images):
    """Con δ = 1 (la configuración por defecto), los recuentos de los dos detectores
    son exactamente los de ``experimento2_hibrido.run_image_seed``, variante con
    barcos de fuera."""
    sweep_points = operating_curve.build_sweep_points(operating_curve.CORRELATION_CONFIG)
    n_compared_detections = 0
    for seed in TEST_SEEDS:
        for prepared in prepared_images:
            first_vessel_id_by_image_id, n_observed_total, ais_class_by_vessel_id, \
                mmsi_by_vessel_id = make_identities(prepared_images, seed)
            experiment2_runs = experiment2.run_image_seed(
                prepared, seed=seed,
                first_vessel_id=first_vessel_id_by_image_id[prepared.image["id"]],
                out_of_photo_first_vessel_id=n_observed_total,
                ais_class_by_vessel_id=ais_class_by_vessel_id,
                mmsi_by_vessel_id=mmsi_by_vessel_id, variants=(experiment2.MAIN_VARIANT,))
            sweep_rows = run_sweep_for_image(prepared_images, prepared, seed, sweep_points)
            for run in experiment2_runs:
                if run.detector not in hybrid_curve.DETECTORS:
                    continue
                [row] = [row for row in sweep_rows
                         if row["detector"] == run.detector
                         and row["ais_delay_s"] == run.ais_delay_s
                         and (row["parameter"], row["value"]) == REFERENCE_KEY]
                assert {column: row[column] for column in hybrid_curve.COUNT_COLUMNS} == \
                    {column: run.counts[column] for column in hybrid_curve.COUNT_COLUMNS}
                n_compared_detections += row["n_detections"]
    assert n_compared_detections > 0  # la comparación no es vacía


def test_run_image_seed_sweep_una_fila_por_detector_retraso_y_punto(prepared_images):
    sweep_points = operating_curve.build_sweep_points(operating_curve.CORRELATION_CONFIG)
    rows = run_sweep_for_image(prepared_images, prepared_images[0], 0, sweep_points)
    assert len(rows) == 2 * 2 * (13 + 3 + 3 + 1)
    assert {row["detector"] for row in rows} == set(hybrid_curve.DETECTORS)


def test_run_image_seed_sweep_sin_ambiguedad(prepared_images):
    """Sin ambigüedad: nada a revisión; cada ambigua pasa a compatible (las de un
    barco, a acierto o error peligroso; las de un falso positivo, a error sin aviso).

    Ocho semillas: en la 5, la 6 y la 7 hay parejas con coste entre 3 y 3,5, así que
    calcular este punto con otra barrera (k_gate) cambiaría los recuentos y el test
    fallaría."""
    sweep_points = operating_curve.build_sweep_points(operating_curve.CORRELATION_CONFIG)
    n_reference_reviews = 0
    for seed in range(8):
        for prepared in prepared_images:
            rows = run_sweep_for_image(prepared_images, prepared, seed, sweep_points)
            for detector in hybrid_curve.DETECTORS:
                for ais_delay_s in hybrid_curve.AIS_DELAYS_S:
                    row_by_point = {(row["parameter"], row["value"]): row for row in rows
                                    if row["detector"] == detector
                                    and row["ais_delay_s"] == ais_delay_s}
                    reference = row_by_point[REFERENCE_KEY]
                    merged = row_by_point[(operating_curve.NO_AMBIGUITY, None)]
                    assert merged["review"] == 0
                    # Ambigua correcta → resuelto; ambigua incorrecta y falso positivo
                    # ambiguo → error sin aviso.
                    assert merged["resolved"] == (reference["resolved"]
                                                  + reference["ambiguous_right"])
                    assert merged["silent_error"] == (reference["silent_error"]
                                                      + reference["ambiguous_wrong"]
                                                      + reference["false_positive_ambiguous"])
                    assert merged["compatible_right"] == (reference["compatible_right"]
                                                          + reference["ambiguous_right"])
                    assert merged["compatible_wrong"] == (reference["compatible_wrong"]
                                                          + reference["ambiguous_wrong"])
                    assert merged["false_positive_compatible"] == (
                        reference["false_positive_compatible"]
                        + reference["false_positive_ambiguous"])
                    n_reference_reviews += reference["review"]
    assert n_reference_reviews > 0  # hay ambiguas que fundir: el test puede fallar


# --- Todas las semillas e imágenes -----------------------------------------------------------


def test_run_sweep_suma_las_semillas_con_las_identidades_de_cada_una(prepared_images):
    """Los recuentos sumados son la suma, semilla a semilla, de lo que da
    ``run_image_seed_sweep`` con las identidades de esa semilla."""
    sweep_points = operating_curve.build_sweep_points(operating_curve.CORRELATION_CONFIG)
    summed_counts_by_key = hybrid_curve.run_sweep(prepared_images, TEST_SEEDS, sweep_points)
    expected_counts_by_key = {}
    for seed in TEST_SEEDS:
        for prepared in prepared_images:
            for row in run_sweep_for_image(prepared_images, prepared, seed, sweep_points):
                key = (row["detector"], row["ais_delay_s"], row["parameter"], row["value"],
                       prepared.image["id"])
                expected_counts = expected_counts_by_key.setdefault(
                    key, {column: 0 for column in hybrid_curve.COUNT_COLUMNS})
                for column in hybrid_curve.COUNT_COLUMNS:
                    expected_counts[column] += row[column]
    assert summed_counts_by_key == expected_counts_by_key
    # Las dos semillas no dan lo mismo: si solo se guardara una, el test fallaría.
    first_seed_counts = hybrid_curve.run_sweep(prepared_images, TEST_SEEDS[:1], sweep_points)
    assert summed_counts_by_key != {key: {column: 2 * value for column, value in counts.items()}
                                    for key, counts in first_seed_counts.items()}


# --- Resúmenes -----------------------------------------------------------------------------


def make_counts(n_detections, review=0, compatible_wrong=0, no_ais_wrong=0,
                false_positive_compatible=0, false_positive_no_ais=0):
    """Recuentos de una imagen (sumados entre semillas) con lo que importa al resumen."""
    counts = {column: 0 for column in hybrid_curve.COUNT_COLUMNS}
    counts.update({"n_detections": n_detections, "review": review,
                   "compatible_wrong": compatible_wrong, "no_ais_wrong": no_ais_wrong,
                   "false_positive_compatible": false_positive_compatible,
                   "false_positive_no_ais": false_positive_no_ais,
                   "silent_error": (compatible_wrong + no_ais_wrong + false_positive_compatible
                                    + false_positive_no_ais)})
    counts["resolved"] = n_detections - counts["review"] - counts["silent_error"]
    return counts


SITE_BY_IMAGE_ID = {1: experiment2.NORTH_SEA_SITE, 2: experiment2.NORTH_SEA_SITE,
                    3: experiment2.LAKE_CONSTANCE_SITE, 4: experiment2.LAKE_CONSTANCE_SITE}


def make_summed_counts(counts_by_image_id_by_point):
    """``summed_counts_by_key`` de un detector (perfecto) y un retraso (0 s)."""
    return {("perfecto", 0.0, *point_key, image_id): counts
            for point_key, counts_by_image_id in counts_by_image_id_by_point.items()
            for image_id, counts in counts_by_image_id.items()}


def test_summarize_por_sitio_con_cociente_de_sumas():
    summed_counts_by_key = make_summed_counts({REFERENCE_KEY: {
        1: make_counts(10, review=2, compatible_wrong=1, false_positive_no_ais=1),
        2: make_counts(30, review=6, no_ais_wrong=1, false_positive_compatible=1),
        3: make_counts(5, review=5),
        4: make_counts(15, review=0)}})
    summary_rows = hybrid_curve.summarize(
        summed_counts_by_key, SITE_BY_IMAGE_ID, [1, 2, 3, 4], detectors=("perfecto",),
        ais_delays_s=(0.0,), point_keys=[REFERENCE_KEY], n_resamples=N_RESAMPLES)
    row_by_site = {row["site"]: row for row in summary_rows}
    assert set(row_by_site) == set(experiment2.SITE_LABELS)
    north_sea_row = row_by_site[experiment2.NORTH_SEA_SITE]
    assert north_sea_row["n_detections"] == 40
    assert north_sea_row["review_pct"] == pytest.approx(100 * 8 / 40)
    assert north_sea_row["silent_error_pct"] == pytest.approx(100 * 4 / 40)
    assert north_sea_row["dangerous_error_pct"] == pytest.approx(100 * 1 / 40)
    assert north_sea_row["false_alarm_pct"] == pytest.approx(100 * 1 / 40)
    # Los dos falsos positivos que el operador da por buenos: el «compatible» y el
    # «detección sin AIS».
    assert north_sea_row["false_positive_silent_pct"] == pytest.approx(100 * 2 / 40)
    assert row_by_site[experiment2.LAKE_CONSTANCE_SITE]["review_pct"] == pytest.approx(25.0)
    assert row_by_site[experiment2.TOTAL_LABEL]["review_pct"] == pytest.approx(100 * 13 / 60)
    for row in summary_rows:
        assert row["review_ci_low_pct"] <= row["review_pct"] <= row["review_ci_high_pct"]


def test_summarize_puntos_iguales_dan_intervalos_iguales():
    """Los remuestreos de imágenes son los mismos en todos los puntos.

    40 imágenes con recuentos distintos: con muy pocas, el bootstrap solo da unos
    pocos valores y los extremos del intervalo coincidirían con cualquier
    remuestreo, así que el test no podría fallar."""
    image_ids = list(range(1, 41))
    site_by_image_id = {image_id: experiment2.NORTH_SEA_SITE if image_id % 2
                        else experiment2.LAKE_CONSTANCE_SITE for image_id in image_ids}
    counts_by_image_id = {image_id: make_counts(10 + image_id % 7, review=image_id % 5)
                          for image_id in image_ids}
    other_key = ("borderline_pair_cost", 2.5)
    summary_rows = hybrid_curve.summarize(
        make_summed_counts({REFERENCE_KEY: counts_by_image_id, other_key: counts_by_image_id}),
        site_by_image_id, image_ids, detectors=("perfecto",), ais_delays_s=(0.0,),
        point_keys=[REFERENCE_KEY, other_key], n_resamples=N_RESAMPLES)
    total_rows = [row for row in summary_rows if row["site"] == experiment2.TOTAL_LABEL]
    assert total_rows[0]["review_ci_low_pct"] == total_rows[1]["review_ci_low_pct"]
    assert total_rows[0]["review_ci_high_pct"] == total_rows[1]["review_ci_high_pct"]


def test_compute_marginal_costs_por_sitio_a_mano():
    """Mar del Norte, tramo 0 → 0,5: la revisión sube de 10 a 40 % y el error baja de
    20 a 10 %: 3 revisiones por punto de error quitado."""
    counts_by_image_id_by_point = {
        ("ambiguity_margin", 0.0): {image_id: make_counts(10, review=1, compatible_wrong=2)
                                    for image_id in SITE_BY_IMAGE_ID},
        ("ambiguity_margin", 0.5): {image_id: make_counts(10, review=4, compatible_wrong=1)
                                    for image_id in SITE_BY_IMAGE_ID},
    }
    cost_rows = hybrid_curve.compute_marginal_costs(
        make_summed_counts(counts_by_image_id_by_point), SITE_BY_IMAGE_ID, [1, 2, 3, 4],
        detectors=("perfecto",), ais_delays_s=(0.0,), segments=((0.0, 0.5),),
        n_resamples=N_RESAMPLES)
    [north_sea_row] = [row for row in cost_rows if row["site"] == experiment2.NORTH_SEA_SITE]
    assert north_sea_row["review_from_pct"] == pytest.approx(10.0)
    assert north_sea_row["review_to_pct"] == pytest.approx(40.0)
    assert north_sea_row["review_increase_pp"] == pytest.approx(30.0)
    assert north_sea_row["silent_error_from_pct"] == pytest.approx(20.0)
    assert north_sea_row["silent_error_to_pct"] == pytest.approx(10.0)
    assert north_sea_row["silent_error_decrease_pp"] == pytest.approx(10.0)
    assert north_sea_row["reviews_per_error_point"] == pytest.approx(3.0)
    assert len(cost_rows) == len(experiment2.SITE_LABELS)


def test_compute_paired_differences_k_border_por_sitio_a_mano():
    """Mar del Norte: con k_border = 2 va a revisión el 30 % y con 2,5 el 20 % (+10
    puntos); el error sin aviso baja del 20 % al 10 % (−10 puntos). En el lago, con
    k_border = 2 va a revisión el 90 %: si se mezclaran los sitios, el mar no daría 30 %."""
    counts_by_image_id_by_point = {
        ("borderline_pair_cost", 2.0): {
            image_id: (make_counts(10, review=3, compatible_wrong=1)
                       if SITE_BY_IMAGE_ID[image_id] == experiment2.NORTH_SEA_SITE
                       else make_counts(10, review=9, compatible_wrong=1))
            for image_id in SITE_BY_IMAGE_ID},
        ("borderline_pair_cost", 2.5): {image_id: make_counts(10, review=2, compatible_wrong=2)
                                        for image_id in SITE_BY_IMAGE_ID},
    }
    difference_rows = hybrid_curve.compute_paired_differences(
        make_summed_counts(counts_by_image_id_by_point), SITE_BY_IMAGE_ID, [1, 2, 3, 4],
        detectors=("perfecto",), ais_delays_s=(0.0,), n_resamples=N_RESAMPLES)
    # 3 sitios × 1 comparación × 2 métricas (revisión y error sin aviso).
    assert len(difference_rows) == 3 * 1 * 2
    row_by_site_and_metric = {(row["site"], row["metric"]): row for row in difference_rows}
    review_row = row_by_site_and_metric[(experiment2.NORTH_SEA_SITE, "review")]
    assert (review_row["point_a"], review_row["point_b"]) == ("k_border=2", "k_border=2,5")
    assert review_row["value_a_pct"] == pytest.approx(30.0)
    assert review_row["value_b_pct"] == pytest.approx(20.0)
    assert review_row["difference_pp"] == pytest.approx(10.0)
    silent_error_row = row_by_site_and_metric[(experiment2.NORTH_SEA_SITE, "silent_error")]
    assert silent_error_row["difference_pp"] == pytest.approx(-10.0)
    lake_review_row = row_by_site_and_metric[(experiment2.LAKE_CONSTANCE_SITE, "review")]
    assert lake_review_row["value_a_pct"] == pytest.approx(90.0)
    assert review_row["detector"] == "perfecto"
    assert review_row["ais_delay_s"] == 0.0


def test_read_counts_csv_devuelve_lo_que_escribe_write_counts_csv(tmp_path):
    """Ida y vuelta: mismos recuentos, mismos sitios y las imágenes en el orden en que
    se escribieron (el bootstrap remuestrea por posición, así que el orden importa)."""
    summed_counts_by_key = make_summed_counts({
        ("borderline_pair_cost", 2.0): {3: make_counts(4, review=1), 1: make_counts(7)},
        (operating_curve.NO_AMBIGUITY, None): {3: make_counts(4), 1: make_counts(7, review=2)},
    })
    site_by_image_id = {3: experiment2.LAKE_CONSTANCE_SITE, 1: experiment2.NORTH_SEA_SITE}
    counts_path = tmp_path / "recuentos_por_imagen.csv"
    hybrid_curve.write_counts_csv(counts_path, summed_counts_by_key, site_by_image_id)
    read_counts_by_key, read_site_by_image_id, read_image_ids = hybrid_curve.read_counts_csv(
        counts_path)
    assert read_counts_by_key == summed_counts_by_key
    assert read_site_by_image_id == site_by_image_id
    assert read_image_ids == [3, 1]


def test_read_counts_csv_se_para_con_filas_repetidas(tmp_path):
    """Una fila repetida (p. ej., dos ficheros pegados) sumaría mal: se para."""
    summed_counts_by_key = make_summed_counts(
        {("borderline_pair_cost", 2.0): {1: make_counts(4, review=1)}})
    counts_path = tmp_path / "recuentos_por_imagen.csv"
    hybrid_curve.write_counts_csv(counts_path, summed_counts_by_key, SITE_BY_IMAGE_ID)
    lines = counts_path.read_text(encoding="utf-8").splitlines()
    counts_path.write_text("\n".join(lines + lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fila repetida"):
        hybrid_curve.read_counts_csv(counts_path)


# --- Ejecución completa, pequeña ------------------------------------------------------------


def write_chosen_margin(tmp_path):
    path = tmp_path / "delta_elegido.json"
    decision = {"chosen_margin": 1.0, "reference_kept": True, "improving_candidates": [],
                "reference_intervals": []}
    calibration_seeds = tuple(range(100_000, 100_003))
    operating_curve.write_chosen_margin(path, decision, calibration_seeds)
    return path, calibration_seeds


def test_run_hybrid_curve_pequena(tmp_path):
    chosen_margin_path, calibration_seeds = write_chosen_margin(tmp_path)
    result = hybrid_curve.run_hybrid_curve(
        make_small_coco(), make_three_detector_predictions(), tmp_path / "hibrido",
        (200_000, 200_001), chosen_margin_path, calibration_seeds=calibration_seeds,
        n_resamples=N_RESAMPLES)
    assert result["chosen_margin"] == 1.0
    for path in result["path_by_output"].values():
        assert path.exists()
    # 3 imágenes × 2 detectores × 2 retrasos × 20 puntos, sumadas entre semillas.
    assert len(read_csv_rows(result["path_by_output"]["recuentos"])) == 3 * 2 * 2 * 20
    # 3 sitios (mar, lago y total) × 2 detectores × 2 retrasos × 20 puntos y × 6 tramos.
    assert len(read_csv_rows(result["path_by_output"]["resumen"])) == 3 * 2 * 2 * 20
    assert len(read_csv_rows(result["path_by_output"]["coste_marginal"])) == 3 * 2 * 2 * 6
    # 3 sitios × 2 detectores × 2 retrasos × 1 comparación × 2 métricas.
    assert len(read_csv_rows(result["path_by_output"]["diferencias_pareadas"])) == 3 * 2 * 2 * 2
    # La tabla que sale de los recuentos guardados es la misma que la de la ejecución.
    from_counts_path = tmp_path / "diferencias_desde_recuentos.csv"
    hybrid_curve.write_paired_differences_from_counts(
        result["path_by_output"]["recuentos"], from_counts_path, n_resamples=N_RESAMPLES)
    assert from_counts_path.read_text(encoding="utf-8") == (
        result["path_by_output"]["diferencias_pareadas"].read_text(encoding="utf-8"))
    assert set(OUTCOME_GROUPS) <= set(read_csv_rows(result["path_by_output"]["recuentos"])[0])
    # Etiquetas con los símbolos de la memoria (k_border, no k_borde).
    for path in result["path_by_output"].values():
        assert re.search(r"k_borde(?!r)", path.read_text(encoding="utf-8")) is None, path
    notes = {row["note"] for row in read_csv_rows(result["path_by_output"]["resumen"])}
    assert "criterio del borde apagado (k_border = k_gate = 3)" in notes
    parameters = json.loads(result["path_by_output"]["parametros"].read_text(encoding="utf-8"))
    assert parameters["symbol_by_parameter"] == operating_curve.SYMBOL_BY_PARAMETER


def test_run_hybrid_curve_sin_delta_elegido_da_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        hybrid_curve.run_hybrid_curve(
            make_small_coco(), make_three_detector_predictions(), tmp_path / "hibrido",
            (200_000, 200_001), tmp_path / "no_existe.json", calibration_seeds=(100_000,),
            n_resamples=N_RESAMPLES)


def test_run_hybrid_curve_rechaza_semillas_del_experimento2(tmp_path):
    chosen_margin_path, calibration_seeds = write_chosen_margin(tmp_path)
    with pytest.raises(ValueError, match="experimento 2"):
        hybrid_curve.run_hybrid_curve(
            make_small_coco(), make_three_detector_predictions(), tmp_path / "hibrido",
            (99, 200_000), chosen_margin_path, calibration_seeds=calibration_seeds,
            n_resamples=N_RESAMPLES)
