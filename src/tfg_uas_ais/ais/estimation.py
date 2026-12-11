# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Estimación del estado de cada barco AIS en el instante de la imagen.

A partir de los mensajes AIS recibidos se estima, para cada mmsi, dónde está
el barco en ``t_image_utc``, con qué incertidumbre y con qué antigüedad de la
información. El resultado (``AISPosition``) es lo que la correlación compara
con las detecciones.

Este módulo solo depende de ``datamodel`` y ``kinematics``: no debe importar
nada del simulador (``scenarios``), porque con datos reales no lo hay.

Simplificaciones:

- Se usa el último mensaje anterior (o igual) a la imagen y se extrapola con
  movimiento rectilíneo y uniforme. Los mensajes posteriores a la imagen se
  ignoran: la interpolación entre el mensaje anterior y el posterior queda
  para más adelante.
- La incertidumbre crece linealmente con la edad:
  ``sigma_m = sigma_gps_m + drift_k · sog_mps · age_s``.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from tfg_uas_ais.datamodel import AISMessage, AISPosition
from tfg_uas_ais.kinematics import compute_velocity_components


def _exigir(condicion: bool, mensaje: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condicion:
        raise ValueError(mensaje)


@dataclass(frozen=True)
class AISConfig:
    """Parámetros de la estimación del estado AIS.

    Los valores por defecto son provisionales: calibrarlos (en especial
    ``drift_k``) forma parte de la evaluación del sistema.
    """

    sigma_gps_m: float = 10.0  # m, incertidumbre de la posición GPS del mensaje
    drift_k: float = 0.1  # adimensional, crecimiento de σ por metro recorrido
    max_age_s: float = 60.0  # s, por encima de esta edad la información es "stale"
    window_s: float = 300.0  # s, los mensajes más antiguos se ignoran

    def __post_init__(self) -> None:
        # Las condiciones incluyen math.isfinite para rechazar NaN e infinitos.
        _exigir(math.isfinite(self.sigma_gps_m) and self.sigma_gps_m > 0,
                f"sigma_gps_m debe ser finita y > 0 m (recibido: {self.sigma_gps_m})")
        _exigir(math.isfinite(self.drift_k) and self.drift_k >= 0,
                f"drift_k debe ser finito y >= 0 (recibido: {self.drift_k})")
        _exigir(math.isfinite(self.max_age_s) and self.max_age_s >= 0,
                f"max_age_s debe ser finita y >= 0 s (recibido: {self.max_age_s})")
        _exigir(math.isfinite(self.window_s) and self.window_s > 0,
                f"window_s debe ser finita y > 0 s (recibido: {self.window_s})")
        # Si la ventana fuese menor que max_age_s, ningún mensaje llegaría a
        # marcarse como stale: se descartaría antes.
        _exigir(self.max_age_s <= self.window_s,
                f"max_age_s debe ser <= window_s "
                f"(recibido: max_age_s={self.max_age_s}, window_s={self.window_s})")


def estimate_positions(
    messages: Iterable[AISMessage], t_image_utc: datetime, config: AISConfig
) -> tuple[AISPosition, ...]:
    """Estima la posición de cada barco AIS en el instante de la imagen.

    Pasos:

    1. Para cada mmsi se toma el último mensaje con instante <= ``t_image_utc``.
       Los posteriores a la imagen se ignoran. Si hay empate (dos mensajes del
       mismo mmsi con el mismo instante), se conserva el primero recibido.
    2. Se descarta el barco si la edad de ese mensaje supera ``window_s``.
    3. ``age_s`` = ``t_image_utc`` − instante del mensaje, en segundos.
    4. Posición extrapolada con el sog y el cog del mensaje (movimiento
       rectilíneo y uniforme).
    5. ``sigma_m = sigma_gps_m + drift_k · sog_mps · age_s``.
    6. ``stale = age_s > max_age_s`` y ``extrapolated = age_s > 0``.

    Devuelve las posiciones ordenadas por mmsi. Lanza ValueError si
    ``t_image_utc`` no está en UTC.
    """
    _exigir(t_image_utc.utcoffset() == timedelta(0),
            f"t_image_utc debe tener zona horaria UTC (recibido: {t_image_utc!r})")

    # 1. Último mensaje anterior o igual a la imagen, por mmsi.
    ultimo: dict[int, AISMessage] = {}
    for mensaje in messages:
        if mensaje.timestamp_utc > t_image_utc:
            continue  # posterior a la imagen: se ignora
        guardado = ultimo.get(mensaje.mmsi)
        # «>» estricto: ante un empate se queda el mensaje guardado (el primero).
        if guardado is None or mensaje.timestamp_utc > guardado.timestamp_utc:
            ultimo[mensaje.mmsi] = mensaje

    posiciones = []
    for mmsi in sorted(ultimo):  # claves ordenadas: resultado ordenado por mmsi
        mensaje = ultimo[mmsi]

        # 2-3. Edad del mensaje y ventana.
        edad = (t_image_utc - mensaje.timestamp_utc).total_seconds()
        if edad > config.window_s:
            continue  # demasiado antiguo: se ignora

        # 4. Extrapolación desde la posición del mensaje.
        east_velocity_mps, north_velocity_mps = compute_velocity_components(
            mensaje.sog_mps, mensaje.cog_deg)

        posiciones.append(AISPosition(
            mmsi=mmsi,
            x_m=mensaje.x_m + east_velocity_mps * edad,
            y_m=mensaje.y_m + north_velocity_mps * edad,
            # 5. Incertidumbre que crece con la distancia que pudo recorrer.
            sigma_m=config.sigma_gps_m + config.drift_k * mensaje.sog_mps * edad,
            sog_mps=mensaje.sog_mps,
            cog_deg=mensaje.cog_deg,
            ais_class=mensaje.ais_class,
            length_m=mensaje.length_m,
            message_timestamp_utc=mensaje.timestamp_utc,
            age_s=edad,
            # 6. Indicadores de calidad de la información.
            is_stale=edad > config.max_age_s,
            is_extrapolated=edad > 0,
        ))
    return tuple(posiciones)
