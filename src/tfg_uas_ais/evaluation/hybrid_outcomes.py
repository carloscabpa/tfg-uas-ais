# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Evaluación del experimento híbrido (fotos reales de SeaDronesSee y AIS simulado).

Amplía la de ``outcomes.py`` con lo que trae un detector real:

- **Un séptimo caso por detección, «falso positivo del detector»**
  (``DETECTOR_FALSE_POSITIVE``): una caja de YOLO que no se empareja con ninguna
  caja anotada no es de ningún barco, así que no tiene MMSI verdadero. Se cuenta
  aparte, con la categoría que le dio la correlación, porque no es lo mismo que
  el operador lo vea como «ambigua» (lo revisa) que como «compatible» (lo da por
  bueno). Ponerle MMSI None lo contaría como «discrepancia correcta» cuando sale
  «detección sin AIS», y eso sería un acierto falso.
- **AIS sin detección**: precisión y exhaustividad (``evaluate_ais_without_detection``).
- **Tres grupos para el operador** (tabla del cap. 5 de la memoria; los falsos
  positivos, por decisión del autor del 13/12):

  ======================  ====================================================
  Grupo                   Casos
  ======================  ====================================================
  ``resolved``            acierto, discrepancia correcta
  ``review``              ambigua correcta, ambigua incorrecta, FP «ambigua»
  ``silent_error``        error peligroso, falsa alarma, FP «compatible»,
                          FP «detección sin AIS»
  ======================  ====================================================

- **Métricas por barco anotado** (``count_vessel_outcomes``), la comparación
  principal entre detectores: de los barcos con AIS, cuántos acaban en acierto
  y cuántos en pareja correcta (en total y por clase A y B); de los barcos sin
  AIS, cuántos salen como discrepancia correcta. Un barco que el detector no ve cuenta como fallo.
- **Intervalo de una diferencia pareada por imagen**
  (``compute_paired_frame_bootstrap_difference``): para comparar dos brazos
  (dos detectores, o clase B frente a A) sobre las mismas imágenes.
"""

from collections.abc import Sequence

import numpy as np
from scipy import stats

from tfg_uas_ais.datamodel import CorrelationResult
from tfg_uas_ais.evaluation.outcomes import OUTCOMES, count_detection_outcomes
from tfg_uas_ais.scenarios.generator import Vessel

# Séptimo caso: una caja del detector que no es de ningún barco anotado.
DETECTOR_FALSE_POSITIVE = "detector_false_positive"

# Los siete casos por detección, en orden fijo (columnas de los CSV).
HYBRID_OUTCOMES = OUTCOMES + (DETECTOR_FALSE_POSITIVE,)

# Categorías que puede recibir un falso positivo del detector (todas las de la
# correlación que llevan detección; los textos de las categorías siguen en español).
FALSE_POSITIVE_CATEGORIES = ("compatible", "ambigua", "deteccion_sin_ais")

# Tres grupos para el operador, en orden fijo (columnas de los CSV).
OUTCOME_GROUPS = ("resolved", "review", "silent_error")

GROUP_BY_OUTCOME = {
    "compatible_right": "resolved",   # acierto
    "no_ais_right": "resolved",       # discrepancia correcta
    "ambiguous_right": "review",      # ambigua correcta
    "ambiguous_wrong": "review",      # ambigua incorrecta
    "compatible_wrong": "silent_error",  # error peligroso
    "no_ais_wrong": "silent_error",      # falsa alarma
}

GROUP_BY_FALSE_POSITIVE_CATEGORY = {
    "ambigua": "review",                 # el operador lo revisa
    "compatible": "silent_error",        # el operador lo da por bueno
    "deteccion_sin_ais": "silent_error",  # alarma por un barco que no existe
}


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


def compute_ratio(numerator: int, denominator: int) -> float | None:
    """``numerator / denominator``, o None si el denominador es 0 (no hay casos)."""
    return numerator / denominator if denominator > 0 else None


def count_hybrid_detection_outcomes(
    results: Sequence[CorrelationResult], true_mmsi_by_detection: dict[str, int | None],
    false_positive_ids: set[str],
) -> tuple[dict[str, int], dict[str, int], int]:
    """Cuenta los siete casos por detección.

    ``true_mmsi_by_detection`` da el MMSI verdadero (o None) de las detecciones
    que son de un barco anotado; ``false_positive_ids``, las que no son de
    ninguno. Cada detección debe estar en uno de los dos, y solo en uno.

    Los resultados que no son falsos positivos se cuentan con
    ``count_detection_outcomes``, que comprueba que no sobra, falta ni se repite
    ninguna detección. Aquí se comprueba lo mismo para los falsos positivos.

    Devuelve ``(outcome_counts, false_positive_counts, n_detections)``:
    ``outcome_counts`` con los siete ``HYBRID_OUTCOMES``; ``false_positive_counts``
    con la categoría de cada falso positivo (``FALSE_POSITIVE_CATEGORIES``);
    ``n_detections``, el total, que es la suma de ``outcome_counts``.
    """
    overlapping_ids = sorted(set(true_mmsi_by_detection) & false_positive_ids)
    _require(not overlapping_ids,
             f"detecciones con identidad y a la vez falso positivo: {overlapping_ids}")

    false_positive_counts = {category: 0 for category in FALSE_POSITIVE_CATEGORIES}
    seen_false_positive_ids = set()
    vessel_results = []
    for result in results:
        if result.detection is None or result.detection.detection_id not in false_positive_ids:
            vessel_results.append(result)
            continue
        detection_id = result.detection.detection_id
        _require(detection_id not in seen_false_positive_ids,
                 f"la detección {detection_id!r} aparece más de una vez en los resultados")
        seen_false_positive_ids.add(detection_id)
        false_positive_counts[result.category] += 1

    missing_false_positive_ids = sorted(false_positive_ids - seen_false_positive_ids)
    _require(not missing_false_positive_ids,
             f"faltan falsos positivos en los resultados: {missing_false_positive_ids}")

    vessel_outcome_counts, n_vessel_detections = count_detection_outcomes(
        vessel_results, true_mmsi_by_detection)
    outcome_counts = vessel_outcome_counts | {DETECTOR_FALSE_POSITIVE: len(false_positive_ids)}
    return outcome_counts, false_positive_counts, n_vessel_detections + len(false_positive_ids)


def count_outcome_groups(outcome_counts: dict[str, int],
                         false_positive_counts: dict[str, int]) -> dict[str, int]:
    """Reparte los siete casos en los tres grupos del operador (tabla del módulo).

    Los falsos positivos van al grupo de su categoría. Lanza ValueError si su
    desglose no suma el recuento de ``DETECTOR_FALSE_POSITIVE``.
    """
    _require(sum(false_positive_counts.values()) == outcome_counts[DETECTOR_FALSE_POSITIVE],
             f"el desglose de los falsos positivos ({false_positive_counts}) no suma "
             f"{outcome_counts[DETECTOR_FALSE_POSITIVE]}")
    group_counts = {group: 0 for group in OUTCOME_GROUPS}
    for outcome, group in GROUP_BY_OUTCOME.items():
        group_counts[group] += outcome_counts[outcome]
    for category, group in GROUP_BY_FALSE_POSITIVE_CATEGORY.items():
        group_counts[group] += false_positive_counts[category]
    return group_counts


def evaluate_ais_without_detection(
    results: Sequence[CorrelationResult], *, inside_footprint_mmsis: set[int],
    detected_mmsis: set[int],
) -> dict[str, int | float | None]:
    """Precisión y exhaustividad de la categoría «AIS sin detección».

    Debe informarse un MMSI si su barco está de verdad dentro de la huella
    (``inside_footprint_mmsis``) y ninguna detección situada es suya
    (``detected_mmsis``: los MMSI de los barcos con una detección situada). Cada
    MMSI informado es un acierto o un falso positivo de uno de estos dos tipos:

    - ``false_positives_outside_footprint``: el barco está fuera de la huella y
      su AIS, por el error de posición o la edad, cae dentro;
    - ``false_positives_detected``: el barco está dentro y sí tiene detección,
      pero la correlación la emparejó con otro AIS (o la dejó sin AIS).

    Devuelve los recuentos, la precisión (aciertos / informados) y la
    exhaustividad (aciertos / los que debían informarse); None si no hay casos.
    """
    reported_mmsis = [result.ais.mmsi for result in results
                      if result.category == "ais_sin_deteccion"]
    _require(len(reported_mmsis) == len(set(reported_mmsis)),
             "un MMSI aparece más de una vez como «ais_sin_deteccion»")
    reported = set(reported_mmsis)
    should_be_reported = inside_footprint_mmsis - detected_mmsis
    true_positives = len(reported & should_be_reported)
    return {
        "n_reported": len(reported),
        "n_should_be_reported": len(should_be_reported),
        "true_positives": true_positives,
        "false_positives_outside_footprint": len(reported - inside_footprint_mmsis),
        "false_positives_detected": len(reported & inside_footprint_mmsis & detected_mmsis),
        "false_negatives": len(should_be_reported - reported),
        "precision": compute_ratio(true_positives, len(reported)),
        "recall": compute_ratio(true_positives, len(should_be_reported)),
    }


def count_vessel_outcomes(
    results: Sequence[CorrelationResult], true_vessel_id_by_detection: dict[str, int],
    vessels: Sequence[Vessel],
) -> dict[str, int]:
    """Recuentos por barco anotado: con AIS, cuántos en acierto y cuántos en pareja
    correcta (acierto + ambigua correcta, para comparar con el experimento 1);
    sin AIS, cuántos como discrepancia correcta.

    ``vessels`` son los barcos que cuentan (en el experimento, los observables:
    situados o no fiables). ``true_vessel_id_by_detection`` da el barco de cada
    detección que es de un barco; las demás (falsos positivos del detector) no
    cuentan. Un barco sin detección cuenta en su denominador y no en el
    numerador. El acierto se exige ``compatible`` con su MMSI: una ambigua con
    el MMSI correcto no lo es, porque el operador aún tiene que revisarla.

    Lanza ValueError si una detección es de un barco que no está en ``vessels`` o
    si un barco tiene dos detecciones (el emparejamiento por IoU es uno a uno).
    """
    vessel_by_id = {vessel.vessel_id: vessel for vessel in vessels}
    result_by_vessel_id = {}
    for result in results:
        if result.detection is None:
            continue
        vessel_id = true_vessel_id_by_detection.get(result.detection.detection_id)
        if vessel_id is None:
            continue  # falso positivo del detector: no es de ningún barco
        _require(vessel_id in vessel_by_id, f"la detección {result.detection.detection_id!r} "
                                            f"es del barco {vessel_id}, que no está en la lista")
        _require(vessel_id not in result_by_vessel_id,
                 f"el barco {vessel_id} tiene más de una detección")
        result_by_vessel_id[vessel_id] = result

    counts = {"n_with_ais": 0, "n_compatible_right": 0, "n_pair_right": 0,
              "n_with_ais_class_a": 0, "n_compatible_right_class_a": 0, "n_pair_right_class_a": 0,
              "n_with_ais_class_b": 0, "n_compatible_right_class_b": 0, "n_pair_right_class_b": 0,
              "n_without_ais": 0, "n_no_ais_right": 0}
    for vessel in vessels:
        result = result_by_vessel_id.get(vessel.vessel_id)
        if not vessel.has_ais:
            counts["n_without_ais"] += 1
            counts["n_no_ais_right"] += int(result is not None
                                            and result.category == "deteccion_sin_ais")
            continue
        # Pareja con su propio MMSI: «compatible» es acierto; «compatible» o
        # «ambigua» es pareja correcta (la métrica del experimento 1).
        is_paired_with_own_mmsi = (result is not None and result.ais is not None
                                   and result.ais.mmsi == vessel.mmsi)
        is_right = is_paired_with_own_mmsi and result.category == "compatible"
        class_suffix = "_class_a" if vessel.ais_class == "A" else "_class_b"
        for suffix in ("", class_suffix):
            counts["n_with_ais" + suffix] += 1
            counts["n_compatible_right" + suffix] += int(is_right)
            counts["n_pair_right" + suffix] += int(is_paired_with_own_mmsi)
    return counts


def _compute_ratio_difference(numerators_a, totals_a, numerators_b, totals_b, axis=-1):
    """Diferencia de proporciones agregadas, A − B (suma de recuentos / suma de totales)."""
    return (np.sum(numerators_a, axis=axis) / np.sum(totals_a, axis=axis)
            - np.sum(numerators_b, axis=axis) / np.sum(totals_b, axis=axis))


def compute_paired_frame_bootstrap_difference(
    numerators_a, totals_a, numerators_b, totals_b, *, rng: np.random.Generator,
    n_resamples: int, confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Intervalo bootstrap de la diferencia de proporciones A − B, remuestreando imágenes.

    Cada posición de las cuatro listas es una imagen: en ella, el brazo A tiene
    ``numerators_a`` aciertos de ``totals_a`` casos, y el brazo B, lo mismo. Cada
    remuestreo elige imágenes con reemplazo y se las lleva **con sus dos
    brazos** (``paired=True``): así la variación entre imágenes, que afecta a
    los dos por igual, no se cuenta como diferencia. La proporción de cada brazo
    es la agregada (suma de aciertos / suma de casos), como en la validación de
    la georreferenciación. Intervalo de percentiles (SciPy, ``stats.bootstrap``).

    Lanza ValueError si las listas no tienen la misma longitud (al menos 2
    imágenes), si algún recuento no está entre 0 y su total o si un brazo no
    tiene ningún caso.
    """
    arrays = [np.asarray(values, dtype=float)
              for values in (numerators_a, totals_a, numerators_b, totals_b)]
    _require(all(array.ndim == 1 and len(array) == len(arrays[0]) for array in arrays),
             "las cuatro listas deben ser de una dimensión y de la misma longitud")
    _require(len(arrays[0]) >= 2, "hacen falta al menos 2 imágenes para el bootstrap")
    numerator_a, total_a, numerator_b, total_b = arrays
    _require(bool(np.all((0 <= numerator_a) & (numerator_a <= total_a))
                  and np.all((0 <= numerator_b) & (numerator_b <= total_b))),
             "cada recuento debe estar entre 0 y su total")
    _require(total_a.sum() > 0 and total_b.sum() > 0, "cada brazo debe tener algún caso")
    bootstrap_result = stats.bootstrap(
        tuple(arrays), _compute_ratio_difference, paired=True, vectorized=True,
        n_resamples=n_resamples, confidence_level=confidence_level, method="percentile", rng=rng)
    interval = bootstrap_result.confidence_interval
    return float(interval.low), float(interval.high)
