# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Correlación entre detecciones y posiciones AIS (sección 4.6 de ARQUITECTURA).

La función principal es ``correlate``, que encadena los pasos:

1. ``cost_matrix``: coste normalizado de cada par detección–AIS.
2. ``assign``: reparto óptimo uno a uno con barrera (``k_gate``).
3. ``pair_notes``: motivos de ambigüedad de cada pareja.
4. ``unpaired_ais_notes``: notas de los AIS sin pareja dentro de la huella.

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
    Footprint,
    GeoDetection,
)

# --- Notas de los resultados -----------------------------------------------------
# Textos fijos que el código y los tests comparten (nadie los escribe a mano).
# Si un resultado tiene varias, se unen con SEPARADOR_NOTAS. Las notas no
# llevan detalles: las alternativas, con su coste, ya están en ``candidates``.
NOTA_ALTERNATIVA = "alternativa cercana"
NOTA_BARRERA = "cerca de la barrera"
NOTA_OBSOLETO = "AIS obsoleto"
NOTA_OBSOLETO_SIN_PAREJA = "AIS obsoleto; el barco puede haber salido de la foto"
NOTA_BORDE = "cerca del borde de la foto"
SEPARADOR_NOTAS = " | "

# Coste que recibe en el reparto un par fuera de la barrera. Es grande pero
# finito: con «inf», linear_sum_assignment lanza ValueError si no existe una
# asignación completa con pares válidos. Ver la explicación en assign().
COSTE_PROHIBIDO = 1e6


def _exigir(condicion: bool, mensaje: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condicion:
        raise ValueError(mensaje)


def _distancia_m(d: GeoDetection, a: AISPosition) -> float:
    """Distancia euclídea (m) entre una detección y una posición AIS."""
    return math.hypot(d.x_m - a.x_m, d.y_m - a.y_m)


@dataclass(frozen=True)
class CorrelationConfig:
    """Parámetros de la correlación. Todos se miden en «dudas» (coste normalizado).

    - ``k_gate``: barrera. Un par detección–AIS es válido si ``c <= k_gate``.
    - ``delta_ambiguedad``: una pareja es ambigua si alguna alternativa cuesta
      menos de ``c₁ + delta_ambiguedad``. Con 0 solo cuentan las alternativas
      estrictamente más baratas que la pareja: ese caso (CP-18) es el error
      peligroso y se marca siempre. La comparativa «sin ambigüedad» se hace en
      la evaluación, contando «ambigua» como «compatible».
    - ``k_borde``: una pareja con ``c₁ > k_borde`` está cerca de la barrera y es
      ambigua. Con ``k_borde = k_gate`` este criterio queda desactivado.
    - ``fixed_scale_m``: modo de **umbral fijo**, para la comparativa del
      experimento 1. Con None (por defecto) el coste es el normalizado,
      ``d / √(σ_det² + σ_ais²)``. Con un valor en metros, el coste es
      ``d / fixed_scale_m``: equivale a una barrera fija de
      ``k_gate · fixed_scale_m`` metros, igual para todos los AIS sin importar
      su edad ni su σ. Los demás criterios (alternativa, borde de la barrera,
      AIS obsoleto) se aplican igual sobre ese coste.
    """

    k_gate: float = 3.0
    delta_ambiguedad: float = 1.0
    k_borde: float = 2.5
    fixed_scale_m: float | None = None  # m; None = coste normalizado por σ

    def __post_init__(self) -> None:
        # Las condiciones incluyen math.isfinite para rechazar NaN e infinitos.
        _exigir(math.isfinite(self.k_gate) and self.k_gate > 0,
                f"k_gate debe ser finito y > 0 (recibido: {self.k_gate})")
        _exigir(math.isfinite(self.delta_ambiguedad) and self.delta_ambiguedad >= 0,
                f"delta_ambiguedad debe ser finito y >= 0 (recibido: {self.delta_ambiguedad})")
        _exigir(math.isfinite(self.k_borde) and 0 < self.k_borde <= self.k_gate,
                f"k_borde debe ser finito y cumplir 0 < k_borde <= k_gate "
                f"(recibido: k_borde={self.k_borde}, k_gate={self.k_gate})")
        if self.fixed_scale_m is not None:
            _exigir(math.isfinite(self.fixed_scale_m) and self.fixed_scale_m > 0,
                    f"fixed_scale_m debe ser None o finito y > 0 m "
                    f"(recibido: {self.fixed_scale_m})")


def cost_matrix(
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
    Los dos errores son independientes, por eso se combinan en cuadratura.

    Con ``fixed_scale_m`` (modo de umbral fijo, ver ``CorrelationConfig``) el
    coste es ``d / fixed_scale_m`` y las σ no se usan.

    Devuelve una matriz de forma (n, m), con n detecciones y m AIS. Si alguna
    lista está vacía, la matriz tiene 0 filas o 0 columnas (pero conserva la
    forma, que es lo que necesita el reparto). Como los tipos ya garantizan
    posiciones finitas y σ > 0, todos los costes son finitos y >= 0.
    """
    costes = np.zeros((len(detections), len(ais_positions)))
    for i, d in enumerate(detections):
        for j, a in enumerate(ais_positions):
            if fixed_scale_m is None:
                escala_m = math.sqrt(d.sigma_m**2 + a.sigma_m**2)  # duda combinada
            else:
                escala_m = fixed_scale_m  # la misma escala para todos los pares
            costes[i, j] = _distancia_m(d, a) / escala_m
    return costes


def assign(costs: np.ndarray, k_gate: float) -> list[tuple[int, int]]:
    """Reparto óptimo uno a uno entre detecciones (filas) y AIS (columnas).

    Pasos:

    1. Los pares fuera de la barrera (``c > k_gate``) reciben ``COSTE_PROHIBIDO``.
       Un par con ``c = k_gate`` es válido.
    2. ``linear_sum_assignment`` (SciPy, equivalente al algoritmo húngaro)
       busca el reparto de coste total mínimo. Admite matrices no cuadradas
       (empareja min(n, m) filas) y vacías.
    3. SciPy empareja todo lo que puede, aunque sea con coste prohibido. Esas
       parejas forzadas (``c > k_gate``) se deshacen: sus dos miembros quedan
       sin pareja.

    Por qué ``COSTE_PROHIBIDO`` hace que se maximice primero el número de
    parejas válidas: SciPy siempre forma min(n, m) parejas, así que cada pareja
    válida de más es una prohibida de menos y ahorra 1e6. La suma de todas
    las parejas válidas no puede pasar de min(n, m) · k_gate (p. ej. 30 con 10
    barcos), muy por debajo de 1e6; por tanto, nunca compensa cambiar una
    pareja válida por otra prohibida para bajar el coste del resto. Entre
    repartos con el mismo número de parejas válidas, gana el de menor coste.

    Devuelve las parejas ``(i, j)`` válidas, ordenadas por fila ``i``.
    """
    matriz = np.where(costs <= k_gate, costs, COSTE_PROHIBIDO)
    filas, columnas = linear_sum_assignment(matriz)
    parejas = []
    for i, j in zip(filas, columnas):
        if costs[i, j] <= k_gate:  # se deshacen las parejas forzadas
            # int() convierte el entero de NumPy en un int normal de Python.
            parejas.append((int(i), int(j)))
    return parejas


def pair_notes(
    i: int,
    j: int,
    costs: np.ndarray,
    ais_positions: Sequence[AISPosition],
    config: CorrelationConfig,
) -> list[str]:
    """Motivos de ambigüedad de la pareja (detección i, AIS j). Vacía = compatible.

    Se aplica después del reparto a cada pareja válida, con coste ``c₁``.
    Comprueba, en este orden:

    1. **Alternativa cercana** (``NOTA_ALTERNATIVA``): otro AIS para la
       detección (resto de la fila i) u otra detección para el AIS (resto de
       la columna j), dentro de la barrera, con ``c₂ − c₁ < delta_ambiguedad``.
       La resta es con signo: una alternativa más barata que la pareja (el
       reparto global le dio a la detección su segunda opción) también cuenta.
    2. **Cerca de la barrera** (``NOTA_BARRERA``): ``c₁ > k_borde``.
    3. **AIS obsoleto** (``NOTA_OBSOLETO``): el AIS j es ``stale``.

    Aunque haya varias alternativas, la nota de alternativa aparece una vez.
    """
    c1 = costs[i, j]
    n_detecciones, n_ais = costs.shape
    # Costes de las otras opciones: la propia pareja (i, j) no es alternativa.
    alternativas = [costs[i, k] for k in range(n_ais) if k != j]
    alternativas += [costs[l, j] for l in range(n_detecciones) if l != i]

    notas = []
    if any(c2 <= config.k_gate and c2 - c1 < config.delta_ambiguedad
           for c2 in alternativas):
        notas.append(NOTA_ALTERNATIVA)
    if c1 > config.k_borde:
        notas.append(NOTA_BARRERA)
    if ais_positions[j].is_stale:
        notas.append(NOTA_OBSOLETO)
    return notas


def unpaired_ais_notes(ais: AISPosition, footprint: Footprint) -> list[str]:
    """Notas de un AIS sin pareja con el centro dentro de la huella.

    Comprueba, en este orden:

    1. **Obsoleto** (``NOTA_OBSOLETO_SIN_PAREJA``): el AIS es ``stale``; el
       barco puede haberse movido y estar ya fuera de la foto.
    2. **Cerca del borde** (``NOTA_BORDE``): el círculo de radio ``σ_ais``
       cruza el borde, es decir, ``σ_ais > distancia al borde``. Si el círculo
       solo toca el borde (σ igual a la distancia) no hay nota.

    Solo admite AIS con el centro dentro de la huella (de los de fuera sin
    pareja no se informa): con uno de fuera, ``distance_to_edge_m`` lanza
    ValueError.
    """
    notas = []
    if ais.is_stale:
        notas.append(NOTA_OBSOLETO_SIN_PAREJA)
    if ais.sigma_m > footprint.distance_to_edge_m(ais.x_m, ais.y_m):
        notas.append(NOTA_BORDE)
    return notas


def correlate(
    detections: Sequence[GeoDetection],
    ais_positions: Sequence[AISPosition],
    footprint: Footprint,
    config: CorrelationConfig,
) -> list[CorrelationResult]:
    """Compara las detecciones con las posiciones AIS y clasifica cada caso.

    - Para emparejar se usan **todos** los AIS, dentro o fuera de la huella.
    - Cada pareja es ``compatible`` o ``ambigua`` (con su motivo en ``note``).
    - Toda detección sin pareja es ``deteccion_sin_ais``.
    - Un AIS sin pareja es ``ais_sin_deteccion`` si su centro está en la
      huella (borde incluido); si está fuera, no se informa.
    - ``candidates``: las otras opciones dentro de la barrera, por coste.

    Orden de salida (determinista): parejas por ``det_id``, luego detecciones
    sin AIS por ``det_id`` y luego AIS sin detección por MMSI.

    Lanza ValueError si hay ``det_id`` o MMSI repetidos.
    """
    _exigir_unicos("det_id", [d.detection_id for d in detections])
    _exigir_unicos("mmsi", [a.mmsi for a in ais_positions])

    # Se ordena la entrada para que el resultado no dependa del orden en que
    # llegan los datos, ni siquiera en un empate de costes (SciPy desempata
    # por posición en la matriz). Además, así las parejas salen por det_id.
    detections = sorted(detections, key=lambda d: d.detection_id)
    ais_positions = sorted(ais_positions, key=lambda a: a.mmsi)

    costs = cost_matrix(detections, ais_positions, config.fixed_scale_m)
    parejas = assign(costs, config.k_gate)

    resultados = []

    # 1. Parejas (ordenadas por det_id): compatibles o ambiguas.
    for i, j in parejas:
        d, a = detections[i], ais_positions[j]
        notas = pair_notes(i, j, costs, ais_positions, config)
        resultados.append(CorrelationResult(
            category="ambigua" if notas else "compatible",
            detection=d,
            ais=a,
            distance_m=_distancia_m(d, a),
            normalized_cost=float(costs[i, j]),
            candidates=_candidatos(i, j, costs, detections, ais_positions, config.k_gate),
            note=SEPARADOR_NOTAS.join(notas),
        ))

    filas_emparejadas = {i for i, _ in parejas}
    columnas_emparejadas = {j for _, j in parejas}

    # 2. Detecciones sin pareja (por det_id): siempre se informan.
    for i, d in enumerate(detections):
        if i not in filas_emparejadas:
            resultados.append(CorrelationResult(
                category="deteccion_sin_ais",
                detection=d,
                ais=None,
                distance_m=None,
                normalized_cost=None,
                candidates=_candidatos(i, None, costs, detections, ais_positions, config.k_gate),
            ))

    # 3. AIS sin pareja (por MMSI): solo los que tienen el centro en la huella.
    for j, a in enumerate(ais_positions):
        if j not in columnas_emparejadas and footprint.contains(a.x_m, a.y_m):
            resultados.append(CorrelationResult(
                category="ais_sin_deteccion",
                detection=None,
                ais=a,
                distance_m=None,
                normalized_cost=None,
                candidates=_candidatos(None, j, costs, detections, ais_positions, config.k_gate),
                note=SEPARADOR_NOTAS.join(unpaired_ais_notes(a, footprint)),
            ))

    return resultados


def _exigir_unicos(nombre: str, valores: list) -> None:
    """Lanza ValueError si algún valor aparece más de una vez, y dice cuáles.

    Un MMSI repetido es un caso límite conocido: dos barcos con el mismo MMSI
    se funden al agrupar por MMSI. Aquí no se intenta adivinar cuál es cuál.
    """
    repetidos = sorted({v for v in valores if valores.count(v) > 1})
    _exigir(not repetidos, f"{nombre} repetido en la entrada: {repetidos}")


def _candidatos(
    i: int | None,
    j: int | None,
    costs: np.ndarray,
    detections: Sequence[GeoDetection],
    ais_positions: Sequence[AISPosition],
    k_gate: float,
) -> tuple[Candidate, ...]:
    """Otras opciones dentro de la barrera (c <= k_gate), ordenadas por coste.

    - Si ``i`` tiene valor (hay detección): los AIS de la fila i, salvo la
      columna j (su pareja, si la tiene).
    - Si ``j`` tiene valor (hay AIS): las detecciones de la columna j, salvo
      la fila i.

    Para una pareja se pasan los dos índices; para una detección sin pareja,
    ``j = None``; para un AIS sin pareja, ``i = None``. Como ``k != None`` es
    siempre cierto, con None no se excluye nada. ``sorted`` es estable: en un
    empate de coste se mantiene el orden de inserción (AIS por MMSI y luego
    detecciones por det_id), así que el resultado es determinista.
    """
    candidatos = []
    if i is not None:
        for k, a in enumerate(ais_positions):
            if k != j and costs[i, k] <= k_gate:
                candidatos.append(
                    Candidate(detection=None, ais=a, normalized_cost=float(costs[i, k])))
    if j is not None:
        for l, d in enumerate(detections):
            if l != i and costs[l, j] <= k_gate:
                candidatos.append(
                    Candidate(detection=d, ais=None, normalized_cost=float(costs[l, j])))
    return tuple(sorted(candidatos, key=lambda c: c.normalized_cost))
