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
acierto                 lleva AIS               ``compatible`` con **su** MMSI
ambigua_correcta        lleva AIS               ``ambigua`` con **su** MMSI
ambigua_incorrecta      cualquiera              ``ambigua`` con un MMSI que no es el suyo
error_peligroso         cualquiera              ``compatible`` con un MMSI que no es el suyo
falsa_alarma            lleva AIS               ``deteccion_sin_ais``
discrepancia_correcta   no lleva AIS            ``deteccion_sin_ais``
======================  ======================  ===================================

Los seis casos forman una partición: cada detección cae en uno y solo uno.
Un barco sin AIS emparejado con cualquier MMSI es siempre «no es el suyo».

Hay dos funciones para separar responsabilidades:

- ``true_mmsi_by_detection`` traduce la verdad de un ``Scenario`` simulado a
  ``det_id → MMSI real`` (o None). Es la única que conoce el simulador.
- ``count_detection_outcomes`` solo necesita los resultados de ``correlate`` y
  ese diccionario, así que serviría igual con datos reales etiquetados.
"""

from collections.abc import Sequence

from tfg_uas_ais.datamodel import CorrelationResult
from tfg_uas_ais.scenarios.generator import Scenario

# Los seis casos, en un orden fijo (el de la tabla). Lo usan la función de
# recuento, los tests y el script del experimento (columnas del CSV).
CASOS = (
    "acierto",
    "ambigua_correcta",
    "ambigua_incorrecta",
    "error_peligroso",
    "falsa_alarma",
    "discrepancia_correcta",
)


def _exigir(condicion: bool, mensaje: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condicion:
        raise ValueError(mensaje)


def true_mmsi_by_detection(scenario: Scenario) -> dict[str, int | None]:
    """Devuelve, para cada detección del escenario, el MMSI de su barco real.

    La verdad del escenario guarda ``det_id → vessel_id``; el MMSI está en el
    ``Vessel``. El resultado es ``det_id → mmsi``, con None si el barco real
    no lleva AIS.
    """
    mmsi_por_barco = {barco.vessel_id: barco.mmsi for barco in scenario.vessels}
    return {det_id: mmsi_por_barco[vessel_id]
            for det_id, vessel_id in scenario.true_vessel_id_by_detection.items()}


def _caso(categoria: str, mmsi_elegido: int | None, mmsi_real: int | None) -> str:
    """Caso de una detección según la tabla del módulo.

    ``mmsi_elegido`` es el MMSI que el sistema emparejó con la detección (None
    si la dejó sin AIS) y ``mmsi_real`` el de su barco (None si no lleva AIS).
    Como el MMSI elegido nunca es None en una pareja, ``mmsi_elegido ==
    mmsi_real`` es falso siempre que el barco real no lleva AIS.
    """
    if categoria == "deteccion_sin_ais":
        return "falsa_alarma" if mmsi_real is not None else "discrepancia_correcta"

    es_el_suyo = mmsi_elegido == mmsi_real
    if categoria == "compatible":
        return "acierto" if es_el_suyo else "error_peligroso"
    # Solo queda "ambigua": "ais_sin_deteccion" no tiene detección y no llega aquí.
    return "ambigua_correcta" if es_el_suyo else "ambigua_incorrecta"


def count_detection_outcomes(
    results: Sequence[CorrelationResult],
    true_mmsi: dict[str, int | None],
) -> tuple[dict[str, int], int]:
    """Cuenta en qué caso ha caído cada detección.

    ``results`` es la salida de ``correlate`` y ``true_mmsi`` la verdad:
    ``det_id → MMSI`` del barco real, o None si no lleva AIS.

    Devuelve ``(recuentos, n_detecciones)``:

    - ``recuentos``: un diccionario con los seis ``CASOS`` como claves, en ese
      orden y siempre presentes (aunque valgan 0).
    - ``n_detecciones``: el número de detecciones de la verdad, para poder
      calcular porcentajes. La suma de los recuentos siempre es igual.

    Los resultados ``ais_sin_deteccion`` (sin detección) **no se evalúan** en
    este recuento, que es por detección: el experimento 1 no mide ese caso.

    Lanza ValueError si un ``det_id`` de los resultados no está en la verdad,
    si una detección aparece dos veces o si falta alguna detección de la
    verdad. Así la suma igual a ``n_detecciones`` está comprobada, no supuesta.
    """
    recuentos = {caso: 0 for caso in CASOS}
    vistas = set()

    for resultado in results:
        if resultado.detection is None:
            continue  # ais_sin_deteccion: no se evalúa en este recuento

        det_id = resultado.detection.detection_id
        _exigir(det_id in true_mmsi,
                f"la detección {det_id!r} no está en la verdad")
        _exigir(det_id not in vistas,
                f"la detección {det_id!r} aparece más de una vez en los resultados")
        vistas.add(det_id)

        mmsi_elegido = resultado.ais.mmsi if resultado.ais is not None else None
        recuentos[_caso(resultado.category, mmsi_elegido, true_mmsi[det_id])] += 1

    faltan = sorted(set(true_mmsi) - vistas)
    _exigir(not faltan, f"faltan detecciones de la verdad en los resultados: {faltan}")

    return recuentos, len(true_mmsi)
