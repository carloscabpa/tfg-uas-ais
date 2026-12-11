# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Evaluación de la correlación frente a la verdad de identidades (D15).

La verdad de un escenario dice qué barco real originó cada detección; no dice
qué categoría «debería» salir. Por eso se compara la decisión del sistema
(categoría y MMSI elegido) con el MMSI real del barco, y cada detección cae en
uno de estos seis casos:

======================  ======================  ===================================
Caso                    Barco de la detección   Qué dijo el sistema
======================  ======================  ===================================
compatible_right        lleva AIS               ``compatible`` con **su** MMSI
ambiguous_right         lleva AIS               ``ambigua`` con **su** MMSI
ambiguous_wrong         cualquiera              ``ambigua`` con un MMSI que no es el suyo
compatible_wrong        cualquiera              ``compatible`` con un MMSI que no es el suyo
no_ais_wrong            lleva AIS               ``deteccion_sin_ais``
no_ais_right            no lleva AIS            ``deteccion_sin_ais``
======================  ======================  ===================================

Cada nombre tiene la forma respuesta_veredicto: qué respondió el sistema
(``compatible``; ``ambiguous``, por ``ambigua``; ``no_ais``, por
``deteccion_sin_ais``) y si acertó (``right``) o no (``wrong``). Nombre de cada
caso en la memoria:

- ``compatible_right``: acierto.
- ``ambiguous_right``: ambigua correcta.
- ``ambiguous_wrong``: ambigua incorrecta.
- ``compatible_wrong``: error peligroso.
- ``no_ais_wrong``: falsa alarma.
- ``no_ais_right``: discrepancia correcta.

Los seis casos forman una partición: cada detección cae en uno y solo uno.
Un barco sin AIS emparejado con cualquier MMSI es siempre «no es el suyo».

Hay dos funciones para separar responsabilidades:

- ``build_true_mmsi_by_detection`` traduce la verdad de un ``Scenario`` simulado
  a ``detection_id → MMSI real`` (o None). Es la única que conoce el simulador.
- ``count_detection_outcomes`` solo necesita los resultados de ``correlate`` y
  ese diccionario, así que serviría igual con datos reales etiquetados.
"""

from collections.abc import Sequence

from tfg_uas_ais.datamodel import CorrelationResult
from tfg_uas_ais.scenarios.generator import Scenario

# Los seis casos, en un orden fijo (el de la tabla). Lo usan la función de
# recuento, los tests y el script del experimento (columnas del CSV).
OUTCOMES = (
    "compatible_right",
    "ambiguous_right",
    "ambiguous_wrong",
    "compatible_wrong",
    "no_ais_wrong",
    "no_ais_right",
)


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


def build_true_mmsi_by_detection(scenario: Scenario) -> dict[str, int | None]:
    """Devuelve, para cada detección del escenario, el MMSI de su barco real.

    La verdad del escenario (``true_vessel_id_by_detection``) guarda
    ``detection_id → vessel_id``; el MMSI está en el ``Vessel``. El resultado
    es ``detection_id → mmsi``, con None si el barco real no lleva AIS.
    """
    mmsi_by_vessel_id = {vessel.vessel_id: vessel.mmsi for vessel in scenario.vessels}
    return {detection_id: mmsi_by_vessel_id[vessel_id]
            for detection_id, vessel_id in scenario.true_vessel_id_by_detection.items()}


def _classify_outcome(category: str, chosen_mmsi: int | None, true_mmsi: int | None) -> str:
    """Caso de una detección según la tabla del módulo.

    ``chosen_mmsi`` es el MMSI que el sistema emparejó con la detección (None
    si la dejó sin AIS) y ``true_mmsi`` el de su barco (None si no lleva AIS).
    Como el MMSI elegido nunca es None en una pareja, ``chosen_mmsi ==
    true_mmsi`` es falso siempre que el barco real no lleva AIS.
    """
    if category == "deteccion_sin_ais":
        return "no_ais_wrong" if true_mmsi is not None else "no_ais_right"

    is_own_mmsi = chosen_mmsi == true_mmsi
    if category == "compatible":
        return "compatible_right" if is_own_mmsi else "compatible_wrong"
    # Solo queda "ambigua": "ais_sin_deteccion" no tiene detección y no llega aquí.
    return "ambiguous_right" if is_own_mmsi else "ambiguous_wrong"


def count_detection_outcomes(
    results: Sequence[CorrelationResult],
    true_mmsi_by_detection: dict[str, int | None],
) -> tuple[dict[str, int], int]:
    """Cuenta en qué caso ha caído cada detección.

    ``results`` es la salida de ``correlate`` y ``true_mmsi_by_detection`` la
    verdad: ``detection_id → MMSI`` del barco real, o None si no lleva AIS.

    Devuelve ``(outcome_counts, n_detections)``:

    - ``outcome_counts``: un diccionario con los seis ``OUTCOMES`` como claves,
      en ese orden y siempre presentes (aunque valgan 0).
    - ``n_detections``: el número de detecciones de la verdad, para poder
      calcular porcentajes. La suma de los recuentos siempre es igual.

    Los resultados ``ais_sin_deteccion`` (sin detección) **no se evalúan** en
    este recuento, que es por detección: el experimento 1 no mide ese caso.

    Lanza ValueError si un ``detection_id`` de los resultados no está en la
    verdad, si una detección aparece dos veces o si falta alguna detección de
    la verdad. Así la suma igual a ``n_detections`` está comprobada, no supuesta.
    """
    outcome_counts = {outcome: 0 for outcome in OUTCOMES}
    seen_detection_ids = set()

    for result in results:
        if result.detection is None:
            continue  # ais_sin_deteccion: no se evalúa en este recuento

        detection_id = result.detection.detection_id
        _require(detection_id in true_mmsi_by_detection,
                 f"la detección {detection_id!r} no está en la verdad")
        _require(detection_id not in seen_detection_ids,
                 f"la detección {detection_id!r} aparece más de una vez en los resultados")
        seen_detection_ids.add(detection_id)

        chosen_mmsi = result.ais.mmsi if result.ais is not None else None
        outcome = _classify_outcome(result.category, chosen_mmsi,
                                    true_mmsi_by_detection[detection_id])
        outcome_counts[outcome] += 1

    missing_detection_ids = sorted(set(true_mmsi_by_detection) - seen_detection_ids)
    _require(not missing_detection_ids,
             f"faltan detecciones de la verdad en los resultados: {missing_detection_ids}")

    return outcome_counts, len(true_mmsi_by_detection)
