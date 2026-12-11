# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Estimación del estado de cada barco AIS en el instante de la imagen.

A partir de los mensajes AIS recibidos se estima, para cada mmsi, dónde está
el barco en ``image_timestamp_utc``, con qué incertidumbre y con qué antigüedad de la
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
  ``sigma_m = sigma_gps_m + drift_factor · sog_mps · age_s``.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from tfg_uas_ais.datamodel import AISMessage, AISPosition
from tfg_uas_ais.kinematics import compute_velocity_components


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


@dataclass(frozen=True)
class AISConfig:
    """Parámetros de la estimación del estado AIS.

    Valores elegidos antes de hacer los experimentos, con el criterio que
    explica cada comentario. No se han retocado después para que los
    resultados salieran mejor.
    """

    # m, error típico de la posición GPS que envía el barco. 10 m es la frontera
    # que usa la norma AIS (ITU-R M.1371) para llamar «de alta precisión» a una
    # posición: indicador de precisión 1 = alta (≤ 10 m), 0 = baja (> 10 m).
    sigma_gps_m: float = 10.0
    # Sin unidad: cuánto crece la duda (en metros) por cada metro que el barco
    # ha podido avanzar desde el último mensaje. Es la k de la ecuación de σAIS
    # de la memoria: σAIS = σGPS + k · SOG · edad. Un error de 3° en el rumbo
    # (supuesto nuestro; es el mismo que simula el generador,
    # ScenarioConfig.cog_noise_sigma_deg) desvía unos 5 cm por cada metro
    # avanzado (0,05); se usa el doble para quedarse del lado prudente.
    drift_factor: float = 0.1
    # s, si la edad del mensaje supera este valor, el mensaje es obsoleto y su
    # pareja solo puede salir «ambigua». Un barco de clase A navegando emite cada
    # 2 a 10 s (norma AIS, tabla de la USCG NAVCEN), así que 60 s sin noticias
    # son varios mensajes perdidos.
    stale_after_s: float = 60.0
    # s, los mensajes más antiguos que esto se descartan. Es más que el
    # intervalo normal más largo (3 min, un barco fondeado), así que no deja
    # fuera a un barco que emite con normalidad.
    discard_after_s: float = 300.0

    def __post_init__(self) -> None:
        """Comprueba que los cuatro valores son finitos y están en su rango, y
        que el umbral de obsoleto no supera al de descarte."""
        # Las condiciones incluyen math.isfinite para rechazar NaN e infinitos.
        _require(math.isfinite(self.sigma_gps_m) and self.sigma_gps_m > 0,
                 f"sigma_gps_m debe ser finita y > 0 m (recibido: {self.sigma_gps_m})")
        _require(math.isfinite(self.drift_factor) and self.drift_factor >= 0,
                 f"drift_factor debe ser finito y >= 0 (recibido: {self.drift_factor})")
        _require(math.isfinite(self.stale_after_s) and self.stale_after_s >= 0,
                 f"stale_after_s debe ser finita y >= 0 s (recibido: {self.stale_after_s})")
        _require(math.isfinite(self.discard_after_s) and self.discard_after_s > 0,
                 f"discard_after_s debe ser finita y > 0 s (recibido: {self.discard_after_s})")
        # Si discard_after_s fuese menor que stale_after_s, ningún mensaje
        # llegaría a marcarse como obsoleto: se descartaría antes.
        _require(self.stale_after_s <= self.discard_after_s,
                 f"stale_after_s debe ser <= discard_after_s "
                 f"(recibido: stale_after_s={self.stale_after_s}, "
                 f"discard_after_s={self.discard_after_s})")


def estimate_positions(
    messages: Iterable[AISMessage], image_timestamp_utc: datetime, config: AISConfig
) -> tuple[AISPosition, ...]:
    """Estima la posición de cada barco AIS en el instante de la imagen.

    Pasos:

    1. Para cada mmsi se toma el último mensaje con instante <= ``image_timestamp_utc``.
       Los posteriores a la imagen se ignoran. Si hay empate (dos mensajes del
       mismo mmsi con el mismo instante), se conserva el primero recibido.
    2. Se descarta el barco si la edad de ese mensaje supera ``discard_after_s``.
    3. ``age_s`` = ``image_timestamp_utc`` − instante del mensaje, en segundos.
    4. Posición extrapolada con el sog y el cog del mensaje (movimiento
       rectilíneo y uniforme).
    5. ``sigma_m = sigma_gps_m + drift_factor · sog_mps · age_s``.
    6. ``is_stale = age_s > stale_after_s`` e ``is_extrapolated = age_s > 0``.

    Caso límite conocido (MMSI duplicado): los mensajes se agrupan por mmsi,
    así que si dos barcos distintos emiten con el mismo MMSI (por ejemplo, un
    equipo mal configurado), se funden en uno: solo queda el mensaje más
    reciente de los dos y el otro barco desaparece del resultado, sin aviso.

    Devuelve las posiciones ordenadas por mmsi. Lanza ValueError si
    ``image_timestamp_utc`` no está en UTC.
    """
    _require(image_timestamp_utc.utcoffset() == timedelta(0),
             f"image_timestamp_utc debe tener zona horaria UTC "
             f"(recibido: {image_timestamp_utc!r})")

    # 1. Último mensaje anterior o igual a la imagen, por mmsi.
    latest_message_by_mmsi: dict[int, AISMessage] = {}
    for message in messages:
        if message.timestamp_utc > image_timestamp_utc:
            continue  # posterior a la imagen: se ignora
        stored_message = latest_message_by_mmsi.get(message.mmsi)
        # «>» estricto: ante un empate se queda el mensaje guardado (el primero).
        if stored_message is None or message.timestamp_utc > stored_message.timestamp_utc:
            latest_message_by_mmsi[message.mmsi] = message

    positions = []
    for mmsi in sorted(latest_message_by_mmsi):  # claves ordenadas: resultado ordenado por mmsi
        message = latest_message_by_mmsi[mmsi]

        # 2-3. Edad del mensaje; si es demasiado antiguo, se descarta.
        age_s = (image_timestamp_utc - message.timestamp_utc).total_seconds()
        if age_s > config.discard_after_s:
            continue  # demasiado antiguo: se ignora

        # 4. Extrapolación desde la posición del mensaje.
        east_velocity_mps, north_velocity_mps = compute_velocity_components(
            message.sog_mps, message.cog_deg)

        positions.append(AISPosition(
            mmsi=mmsi,
            x_m=message.x_m + east_velocity_mps * age_s,
            y_m=message.y_m + north_velocity_mps * age_s,
            # 5. Incertidumbre que crece con la distancia que pudo recorrer.
            sigma_m=config.sigma_gps_m + config.drift_factor * message.sog_mps * age_s,
            sog_mps=message.sog_mps,
            cog_deg=message.cog_deg,
            ais_class=message.ais_class,
            length_m=message.length_m,
            message_timestamp_utc=message.timestamp_utc,
            age_s=age_s,
            # 6. Indicadores de calidad de la información.
            is_stale=age_s > config.stale_after_s,
            is_extrapolated=age_s > 0,
        ))
    return tuple(positions)
