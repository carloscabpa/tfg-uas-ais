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

from tfg_uas_ais.datamodel import AISPosition, CorrelationResult, Footprint, GeoDetection

# --- Notas de los resultados -----------------------------------------------------
# Textos fijos que el código y los tests comparten (nadie los escribe a mano).
# Si un resultado tiene varias, se unen con SEPARADOR_NOTAS. Una nota puede
# llevar detalles tras «: » (p. ej. «alternativa cercana: AIS 224000002 a 0,6
# dudas»); el texto anterior a los dos puntos es siempre la constante.
NOTA_ALTERNATIVA = "alternativa cercana"
NOTA_BARRERA = "cerca de la barrera"
NOTA_OBSOLETO = "AIS obsoleto"
NOTA_OBSOLETO_SIN_PAREJA = "AIS obsoleto; el barco puede haber salido de la foto"
NOTA_BORDE = "cerca del borde de la foto"
SEPARADOR_NOTAS = " | "


def _exigir(condicion: bool, mensaje: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condicion:
        raise ValueError(mensaje)


@dataclass(frozen=True)
class CorrelationConfig:
    """Parámetros de la correlación. Todos se miden en «dudas» (coste normalizado).

    - ``k_gate``: barrera. Un par detección–AIS es válido si ``c <= k_gate``.
    - ``delta_ambiguedad``: una pareja es ambigua si alguna alternativa cuesta
      menos de ``c₁ + delta_ambiguedad``. Con 0 este criterio queda desactivado
      (útil para comparar «con y sin ambigüedad»).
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
