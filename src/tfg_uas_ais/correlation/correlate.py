# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Correlación entre detecciones y posiciones AIS (sección 4.6 de ARQUITECTURA).

Este módulo solo depende de ``datamodel``: no debe importar nada del simulador
(``scenarios``), porque con datos reales no lo hay.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from tfg_uas_ais.datamodel import AISPosition, CorrelationResult, Footprint, GeoDetection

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
    """

    k_gate: float = 3.0
    delta_ambiguedad: float = 1.0
    k_borde: float = 2.5

    def __post_init__(self) -> None:
        # Las condiciones incluyen math.isfinite para rechazar NaN e infinitos.
        _exigir(math.isfinite(self.k_gate) and self.k_gate > 0,
                f"k_gate debe ser finito y > 0 (recibido: {self.k_gate})")
        _exigir(math.isfinite(self.delta_ambiguedad) and self.delta_ambiguedad >= 0,
                f"delta_ambiguedad debe ser finito y >= 0 (recibido: {self.delta_ambiguedad})")
        _exigir(math.isfinite(self.k_borde) and 0 < self.k_borde <= self.k_gate,
                f"k_borde debe ser finito y cumplir 0 < k_borde <= k_gate "
                f"(recibido: k_borde={self.k_borde}, k_gate={self.k_gate})")


def cost_matrix(
    detections: Sequence[GeoDetection], ais_positions: Sequence[AISPosition]
) -> np.ndarray:
    """Matriz de costes normalizados entre cada detección y cada AIS.

    El elemento ``[i, j]`` es el coste entre ``detections[i]`` y
    ``ais_positions[j]``:

        c = d / √(σ_det² + σ_ais²)

    con ``d`` la distancia euclídea en metros. El coste mide la distancia en
    «dudas»: cuántas veces cabe la incertidumbre combinada en la separación.
    Los dos errores son independientes, por eso se combinan en cuadratura.

    Devuelve una matriz de forma (n, m), con n detecciones y m AIS. Si alguna
    lista está vacía, la matriz tiene 0 filas o 0 columnas (pero conserva la
    forma, que es lo que necesita el reparto). Como los tipos ya garantizan
    posiciones finitas y σ > 0, todos los costes son finitos y >= 0.
    """
    costes = np.zeros((len(detections), len(ais_positions)))
    for i, d in enumerate(detections):
        for j, a in enumerate(ais_positions):
            distancia_m = math.hypot(d.x_m - a.x_m, d.y_m - a.y_m)
            duda_m = math.sqrt(d.sigma_m**2 + a.sigma_m**2)
            costes[i, j] = distancia_m / duda_m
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
    if ais_positions[j].stale:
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
    if ais.stale:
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

    Pendiente de implementar (subpaso d). Lanza NotImplementedError para que
    los tests CP-01 a CP-18 fallen por la razón correcta.
    """
    raise NotImplementedError("correlate() todavía no está implementada")
