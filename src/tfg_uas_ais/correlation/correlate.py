# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Correlación entre detecciones y posiciones AIS (sección 4.6 de ARQUITECTURA).

Este módulo solo depende de ``datamodel``: no debe importar nada del simulador
(``scenarios``), porque con datos reales no lo hay.
"""

import math
from dataclasses import dataclass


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
