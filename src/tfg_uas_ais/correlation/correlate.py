# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Correlación entre detecciones y posiciones AIS (sección 4.6 de ARQUITECTURA).

La función principal es ``correlate``, que encadena los pasos:

1. ``compute_cost_matrix``: coste normalizado de cada par detección–AIS.
2. ``assign_pairs``: reparto óptimo uno a uno con barrera (``max_pair_cost``).
3. ``build_pair_notes``: motivos de ambigüedad de cada pareja.
4. ``build_unpaired_ais_notes``: notas de los AIS sin pareja dentro de la huella.

Este módulo solo depende de ``datamodel``: no debe importar nada del simulador
(``scenarios``), porque con datos reales no lo hay.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from tfg_uas_ais.datamodel import (
    AISPosition,
    Candidate,
    CorrelationResult,
    FootprintLike,
    GeoDetection,
)

# --- Notas de los resultados -----------------------------------------------------
# Textos fijos que el código y los tests comparten (nadie los escribe a mano).
# Si un resultado tiene varias, se unen con NOTE_SEPARATOR. Las notas no
# llevan detalles: las alternativas, con su coste, ya están en ``candidates``.
NOTE_CLOSE_ALTERNATIVE = "alternativa cercana"
NOTE_NEAR_GATE = "cerca de la barrera"
NOTE_STALE_AIS = "AIS obsoleto"
NOTE_STALE_UNPAIRED_AIS = "AIS obsoleto; el barco puede haber salido de la foto"
NOTE_NEAR_IMAGE_EDGE = "cerca del borde de la foto"
NOTE_SEPARATOR = " | "

# Coste que recibe en el reparto un par fuera de la barrera. Un millón: para
# que compensara elegir un par prohibido haría falta juntar más de 300.000
# parejas válidas (con la barrera por defecto, cada una cuesta 3 como mucho),
# así que el reparto siempre prefiere una pareja válida más (decisión nuestra).
# Es grande pero finito: con «inf», linear_sum_assignment lanza ValueError si
# no existe una asignación completa con pares válidos. Ver assign_pairs().
FORBIDDEN_PAIR_COST = 1e6


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


def _compute_distance_m(detection: GeoDetection, ais_position: AISPosition) -> float:
    """Distancia euclídea (m) entre una detección y una posición AIS."""
    return math.hypot(detection.x_m - ais_position.x_m, detection.y_m - ais_position.y_m)


@dataclass(frozen=True)
class CorrelationConfig:
    """Parámetros de la correlación.

    Valores de partida elegidos antes de los experimentos, con el criterio que
    explica cada comentario. La curva de operación (A9,
    ``scripts/curva_operacion.py``) los varía de uno en uno, con semillas de
    calibración distintas de las de evaluación; δ se mantuvo en 1
    (``configs/delta_elegido.json``).

    Los tres umbrales se comparan con el coste de una pareja: en el modo normal
    se mide en «dudas» (coste normalizado); en el de umbral fijo, en múltiplos
    de ``fixed_scale_m``. Entre paréntesis, su símbolo en la memoria:

    - ``max_pair_cost`` (k_gate): barrera. Un par detección–AIS es válido si
      ``c <= max_pair_cost``.
    - ``ambiguity_margin`` (δ): una pareja es ambigua si alguna alternativa
      cuesta menos de ``c₁ + ambiguity_margin``. Con 0 solo cuentan las
      alternativas estrictamente más baratas que la pareja: ese caso (CP-18) es
      el error peligroso y se marca siempre. La comparativa «sin ambigüedad» se
      hace en la evaluación, contando «ambigua» como «compatible».
    - ``borderline_pair_cost`` (k_border): una pareja con
      ``c₁ > borderline_pair_cost`` está cerca de la barrera y es ambigua. Con
      ``borderline_pair_cost = max_pair_cost`` este criterio queda desactivado.
    - ``fixed_scale_m``: modo de **umbral fijo**, para la comparativa del
      experimento 1. Con None (por defecto) el coste es el normalizado,
      ``d / √(σ_det² + σ_ais²)``. Con un valor en metros, el coste es
      ``d / fixed_scale_m``: equivale a una barrera fija de
      ``max_pair_cost · fixed_scale_m`` metros, igual para todos los AIS sin
      importar su edad ni su σ. Los demás criterios (alternativa, borde de la
      barrera, AIS obsoleto) se aplican igual sobre ese coste.
    """

    # Una pareja solo es posible si las dos posiciones están a 3 «dudas» o
    # menos (la duda de las dos juntas). Si el error de posición es el normal,
    # solo 1 de cada 100 parejas correctas queda más lejos y se pierde. Es la
    # barrera habitual en asociación de datos (Bar-Shalom).
    max_pair_cost: float = 3.0
    # Una alternativa cuenta como claramente peor si está al menos 1 duda más
    # lejos que la pareja. Diferencias menores pueden deberse al error normal
    # de las posiciones, así que no permiten saber cuál es la buena. Valor de
    # partida elegido por nosotros. La curva de operación (A9) estudia qué
    # pasa al cambiarlo: subirlo manda más parejas a revisión y deja menos
    # errores sin aviso; bajarlo, al revés.
    ambiguity_margin: float = 1.0
    # Por encima de 2,5 dudas (y hasta 3) la pareja se acepta, pero se marca
    # como dudosa para el operador: ahí caen unas 3 de cada 100 parejas
    # correctas, las que han quedado más lejos de lo normal.
    borderline_pair_cost: float = 2.5
    fixed_scale_m: float | None = None  # m; None = coste normalizado por σ

    def __post_init__(self) -> None:
        """Comprueba que los valores son finitos y están en su rango, y que
        borderline_pair_cost no supera a max_pair_cost."""
        # Las condiciones incluyen math.isfinite para rechazar NaN e infinitos.
        _require(math.isfinite(self.max_pair_cost) and self.max_pair_cost > 0,
                 f"max_pair_cost debe ser finito y > 0 (recibido: {self.max_pair_cost})")
        _require(math.isfinite(self.ambiguity_margin) and self.ambiguity_margin >= 0,
                 f"ambiguity_margin debe ser finito y >= 0 "
                 f"(recibido: {self.ambiguity_margin})")
        _require(math.isfinite(self.borderline_pair_cost)
                 and 0 < self.borderline_pair_cost <= self.max_pair_cost,
                 f"borderline_pair_cost debe ser finito y cumplir "
                 f"0 < borderline_pair_cost <= max_pair_cost "
                 f"(recibido: borderline_pair_cost={self.borderline_pair_cost}, "
                 f"max_pair_cost={self.max_pair_cost})")
        if self.fixed_scale_m is not None:
            _require(math.isfinite(self.fixed_scale_m) and self.fixed_scale_m > 0,
                     f"fixed_scale_m debe ser None o finito y > 0 m "
                     f"(recibido: {self.fixed_scale_m})")


def compute_cost_matrix(
    detections: Sequence[GeoDetection],
    ais_positions: Sequence[AISPosition],
    fixed_scale_m: float | None = None,
) -> np.ndarray:
    """Matriz de costes normalizados entre cada detección y cada AIS.

    El elemento ``[i, j]`` es el coste entre ``detections[i]`` y
    ``ais_positions[j]``:

        c = d / √(σ_det² + σ_ais²)

    con ``d`` la distancia euclídea en metros. El coste mide la distancia en
    «dudas»: cuántas veces cabe la incertidumbre combinada en la separación.
    Para combinar las dos incertidumbres se suman sus cuadrados y se saca la
    raíz, porque un error no depende del otro.

    Con ``fixed_scale_m`` (modo de umbral fijo, ver ``CorrelationConfig``) el
    coste es ``d / fixed_scale_m`` y las σ no se usan.

    Devuelve una matriz de forma (n, m), con n detecciones y m AIS. Si alguna
    lista está vacía, la matriz tiene 0 filas o 0 columnas (pero conserva la
    forma, que es lo que necesita el reparto). Como los tipos ya garantizan
    posiciones finitas y σ > 0, todos los costes son finitos y >= 0.
    """
    costs = np.zeros((len(detections), len(ais_positions)))
    for detection_index, detection in enumerate(detections):
        for ais_index, ais_position in enumerate(ais_positions):
            if fixed_scale_m is None:
                # Duda combinada.
                scale_m = math.sqrt(detection.sigma_m**2 + ais_position.sigma_m**2)
            else:
                scale_m = fixed_scale_m  # la misma escala para todos los pares
            costs[detection_index, ais_index] = (
                _compute_distance_m(detection, ais_position) / scale_m)
    return costs


def assign_pairs(costs: np.ndarray, max_pair_cost: float) -> list[tuple[int, int]]:
    """Reparto óptimo uno a uno entre detecciones (filas) y AIS (columnas).

    Pasos:

    1. Los pares fuera de la barrera (``c > max_pair_cost``) reciben
       ``FORBIDDEN_PAIR_COST``. Un par con ``c = max_pair_cost`` es válido.
    2. ``linear_sum_assignment`` (SciPy, equivalente al algoritmo húngaro)
       busca el reparto de menor coste total entre todos los posibles. Admite
       matrices no cuadradas (empareja min(n, m) filas) y vacías.
    3. SciPy empareja todo lo que puede, aunque sea con coste prohibido. Esas
       parejas forzadas (``c > max_pair_cost``) se deshacen: sus dos miembros
       quedan sin pareja.

    Por qué ``FORBIDDEN_PAIR_COST`` hace que se maximice primero el número de
    parejas válidas: SciPy siempre forma min(n, m) parejas, así que cada pareja
    válida de más es una prohibida de menos y ahorra 1e6. La suma de todas
    las parejas válidas no puede pasar de min(n, m) · max_pair_cost: con la
    barrera por defecto (3) harían falta más de 300.000 parejas para llegar a
    1e6; por tanto, nunca compensa cambiar una pareja válida por otra
    prohibida para bajar el coste del resto. Entre repartos con el mismo
    número de parejas válidas, gana el de menor coste.

    Devuelve las parejas ``(i, j)`` válidas, ordenadas por fila ``i``.
    """
    gated_costs = np.where(costs <= max_pair_cost, costs, FORBIDDEN_PAIR_COST)
    detection_indices, ais_indices = linear_sum_assignment(gated_costs)
    pairs = []
    for detection_index, ais_index in zip(detection_indices, ais_indices):
        # Se deshacen las parejas forzadas.
        if costs[detection_index, ais_index] <= max_pair_cost:
            # int() convierte el entero de NumPy en un int normal de Python.
            pairs.append((int(detection_index), int(ais_index)))
    return pairs


def build_pair_notes(
    detection_index: int,
    ais_index: int,
    costs: np.ndarray,
    ais_positions: Sequence[AISPosition],
    config: CorrelationConfig,
) -> list[str]:
    """Motivos de ambigüedad de una pareja (detección, AIS). Vacía = compatible.

    Se aplica después del reparto a cada pareja válida, con coste ``c₁``.
    Comprueba, en este orden:

    1. **Alternativa cercana** (``NOTE_CLOSE_ALTERNATIVE``): otro AIS para la
       detección (resto de su fila) u otra detección para el AIS (resto de su
       columna), dentro de la barrera, con ``c₂ − c₁ < ambiguity_margin``.
       La resta es con signo: una alternativa más barata que la pareja (el
       reparto global le dio a la detección su segunda opción) también cuenta.
    2. **Cerca de la barrera** (``NOTE_NEAR_GATE``): ``c₁ > borderline_pair_cost``.
    3. **AIS obsoleto** (``NOTE_STALE_AIS``): el AIS de la pareja tiene ``is_stale``.

    Aunque haya varias alternativas, la nota de alternativa aparece una vez.
    """
    pair_cost = costs[detection_index, ais_index]  # c₁ de la memoria
    n_detections, n_ais = costs.shape
    # Costes de las otras opciones: la propia pareja no es alternativa.
    alternative_costs = [costs[detection_index, other_ais_index]
                         for other_ais_index in range(n_ais) if other_ais_index != ais_index]
    alternative_costs += [costs[other_detection_index, ais_index]
                          for other_detection_index in range(n_detections)
                          if other_detection_index != detection_index]

    notes = []
    # alternative_cost es c₂ de la memoria.
    if any(alternative_cost <= config.max_pair_cost
           and alternative_cost - pair_cost < config.ambiguity_margin
           for alternative_cost in alternative_costs):
        notes.append(NOTE_CLOSE_ALTERNATIVE)
    if pair_cost > config.borderline_pair_cost:
        notes.append(NOTE_NEAR_GATE)
    if ais_positions[ais_index].is_stale:
        notes.append(NOTE_STALE_AIS)
    return notes


def build_unpaired_ais_notes(ais_position: AISPosition, footprint: FootprintLike) -> list[str]:
    """Notas de un AIS sin pareja con el centro dentro de la huella.

    Comprueba, en este orden:

    1. **Obsoleto** (``NOTE_STALE_UNPAIRED_AIS``): el AIS tiene ``is_stale``;
       el barco puede haberse movido y estar ya fuera de la foto.
    2. **Cerca del borde** (``NOTE_NEAR_IMAGE_EDGE``): el círculo de radio
       ``σ_ais`` cruza el borde, es decir, ``σ_ais > distancia al borde``. Si el
       círculo solo toca el borde (σ igual a la distancia) no hay nota.

    Solo admite AIS con el centro dentro de la huella (de los de fuera sin
    pareja no se informa): con uno de fuera, ``distance_to_edge_m`` lanza
    ValueError.
    """
    notes = []
    if ais_position.is_stale:
        notes.append(NOTE_STALE_UNPAIRED_AIS)
    if ais_position.sigma_m > footprint.distance_to_edge_m(ais_position.x_m, ais_position.y_m):
        notes.append(NOTE_NEAR_IMAGE_EDGE)
    return notes


def correlate(
    detections: Sequence[GeoDetection],
    ais_positions: Sequence[AISPosition],
    footprint: FootprintLike,
    config: CorrelationConfig,
) -> list[CorrelationResult]:
    """Compara las detecciones con las posiciones AIS y clasifica cada caso.

    - Para emparejar se usan **todos** los AIS, dentro o fuera de la huella.
    - Cada pareja es ``compatible`` o ``ambigua`` (con su motivo en ``note``).
    - Toda detección sin pareja es ``deteccion_sin_ais``.
    - Un AIS sin pareja es ``ais_sin_deteccion`` si su centro está en la
      huella (borde incluido); si está fuera, no se informa.
    - ``candidates``: las otras opciones dentro de la barrera, por coste.

    Orden de salida (determinista): parejas por ``detection_id``, luego
    detecciones sin AIS por ``detection_id`` y luego AIS sin detección por MMSI.

    Lanza ValueError si hay ``detection_id`` o MMSI repetidos.
    """
    _require_unique("detection_id", [detection.detection_id for detection in detections])
    _require_unique("mmsi", [ais_position.mmsi for ais_position in ais_positions])

    # Se ordena la entrada para que el resultado no dependa del orden en que
    # llegan los datos, ni siquiera en un empate de costes (SciPy desempata
    # por posición en la matriz). Además, así las parejas salen por detection_id.
    detections = sorted(detections, key=lambda detection: detection.detection_id)
    ais_positions = sorted(ais_positions, key=lambda ais_position: ais_position.mmsi)

    costs = compute_cost_matrix(detections, ais_positions, config.fixed_scale_m)
    pairs = assign_pairs(costs, config.max_pair_cost)

    results = []

    # 1. Parejas (ordenadas por detection_id): compatibles o ambiguas.
    for detection_index, ais_index in pairs:
        detection, ais_position = detections[detection_index], ais_positions[ais_index]
        notes = build_pair_notes(detection_index, ais_index, costs, ais_positions, config)
        results.append(CorrelationResult(
            category="ambigua" if notes else "compatible",
            detection=detection,
            ais=ais_position,
            distance_m=_compute_distance_m(detection, ais_position),
            normalized_cost=float(costs[detection_index, ais_index]),
            candidates=_find_candidates(detection_index, ais_index, costs, detections,
                                        ais_positions, config.max_pair_cost),
            note=NOTE_SEPARATOR.join(notes),
        ))

    paired_detection_indices = {detection_index for detection_index, _ in pairs}
    paired_ais_indices = {ais_index for _, ais_index in pairs}

    # 2. Detecciones sin pareja (por detection_id): siempre se informan.
    for detection_index, detection in enumerate(detections):
        if detection_index not in paired_detection_indices:
            results.append(CorrelationResult(
                category="deteccion_sin_ais",
                detection=detection,
                ais=None,
                distance_m=None,
                normalized_cost=None,
                candidates=_find_candidates(detection_index, None, costs, detections,
                                            ais_positions, config.max_pair_cost),
            ))

    # 3. AIS sin pareja (por MMSI): solo los que tienen el centro en la huella.
    for ais_index, ais_position in enumerate(ais_positions):
        if (ais_index not in paired_ais_indices
                and footprint.contains(ais_position.x_m, ais_position.y_m)):
            results.append(CorrelationResult(
                category="ais_sin_deteccion",
                detection=None,
                ais=ais_position,
                distance_m=None,
                normalized_cost=None,
                candidates=_find_candidates(None, ais_index, costs, detections,
                                            ais_positions, config.max_pair_cost),
                note=NOTE_SEPARATOR.join(build_unpaired_ais_notes(ais_position, footprint)),
            ))

    return results


def _require_unique(field_name: str, values: list) -> None:
    """Lanza ValueError si algún valor aparece más de una vez, y dice cuáles.

    Un MMSI repetido es un caso límite conocido: dos barcos con el mismo MMSI
    se funden al agrupar por MMSI. Aquí no se intenta adivinar cuál es cuál.
    """
    duplicates = sorted({value for value in values if values.count(value) > 1})
    _require(not duplicates, f"{field_name} repetido en la entrada: {duplicates}")


def _find_candidates(
    detection_index: int | None,
    ais_index: int | None,
    costs: np.ndarray,
    detections: Sequence[GeoDetection],
    ais_positions: Sequence[AISPosition],
    max_pair_cost: float,
) -> tuple[Candidate, ...]:
    """Otras opciones dentro de la barrera (c <= max_pair_cost), ordenadas por coste.

    - Si ``detection_index`` tiene valor (hay detección): los AIS de su fila,
      salvo la columna ``ais_index`` (su pareja, si la tiene).
    - Si ``ais_index`` tiene valor (hay AIS): las detecciones de su columna,
      salvo la fila ``detection_index``.

    Para una pareja se pasan los dos índices; para una detección sin pareja,
    ``ais_index = None``; para un AIS sin pareja, ``detection_index = None``.
    Como ``other_ais_index != None`` es siempre cierto, con None no se excluye
    nada. ``sorted`` es estable: en un empate de coste se mantiene el orden de
    inserción (AIS por MMSI y luego detecciones por detection_id), así que el
    resultado es determinista.
    """
    candidates = []
    if detection_index is not None:
        for other_ais_index, ais_position in enumerate(ais_positions):
            if (other_ais_index != ais_index
                    and costs[detection_index, other_ais_index] <= max_pair_cost):
                candidates.append(Candidate(
                    detection=None, ais=ais_position,
                    normalized_cost=float(costs[detection_index, other_ais_index])))
    if ais_index is not None:
        for other_detection_index, detection in enumerate(detections):
            if (other_detection_index != detection_index
                    and costs[other_detection_index, ais_index] <= max_pair_cost):
                candidates.append(Candidate(
                    detection=detection, ais=None,
                    normalized_cost=float(costs[other_detection_index, ais_index])))
    return tuple(sorted(candidates, key=lambda candidate: candidate.normalized_cost))
