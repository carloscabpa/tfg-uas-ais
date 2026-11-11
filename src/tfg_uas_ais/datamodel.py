# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Modelo de datos del núcleo: detecciones situadas en el plano y registros AIS.

Convenciones comunes a todas las clases:

- Posiciones en un plano local en metros: ``x_m`` hacia el este, ``y_m`` hacia
  el norte.
- Velocidades en m/s.
- Rumbos en grados: 0 = norte, sentido horario, en el intervalo [0, 360).
- Instantes como ``datetime`` con zona horaria UTC.
- Edades en segundos.

Todas las clases son inmutables (``frozen=True``) y validan sus valores al
crearse (``__post_init__``): si un objeto existe, sus datos son válidos.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

# Clases AIS admitidas: A (buques obligados, SOLAS) y B (embarcaciones menores).
CLASES_AIS = {"A", "B"}


# --- Validaciones auxiliares -------------------------------------------------
# Se comparten entre las tres clases para no repetir código. Las comparaciones
# se escriben como «not (condición válida)»: cualquier comparación con NaN da
# False, así que «not (NaN > 0)» es True y el valor se rechaza.
# Además, las magnitudes físicas se pasan antes por _validar_finito para
# rechazar infinitos (p. ej. una sigma infinita anularía el coste normalizado).


def _validar_finito(nombre: str, valor: float) -> None:
    """Comprueba que un valor sea un número finito (ni NaN ni ±infinito)."""
    if not math.isfinite(valor):
        raise ValueError(f"{nombre} debe ser un número finito (recibido: {valor})")


def _validar_sigma(sigma_m: float) -> None:
    """Comprueba que la incertidumbre de posición sea finita y positiva."""
    _validar_finito("sigma_m", sigma_m)
    if not sigma_m > 0:
        raise ValueError(f"sigma_m debe ser mayor que 0 m (recibido: {sigma_m})")


def _validar_edad(age_s: float) -> None:
    """Comprueba que la antigüedad del mensaje sea finita y no negativa."""
    _validar_finito("age_s", age_s)
    if not age_s >= 0:
        raise ValueError(f"age_s debe ser mayor o igual que 0 s (recibido: {age_s})")


def _validar_sog(sog_mps: float) -> None:
    """Comprueba que la velocidad sobre el fondo sea finita y no negativa."""
    _validar_finito("sog_mps", sog_mps)
    if not sog_mps >= 0:
        raise ValueError(
            f"sog_mps debe ser mayor o igual que 0 m/s (recibido: {sog_mps})"
        )


def _validar_cog(cog_deg: float) -> None:
    """Comprueba que el rumbo sobre el fondo esté en el intervalo [0, 360).

    No necesita _validar_finito: el intervalo acotado ya excluye NaN e infinitos.
    """
    if not 0 <= cog_deg < 360:
        raise ValueError(
            f"cog_deg debe estar en el intervalo [0, 360) grados (recibido: {cog_deg})"
        )


def _validar_clase_ais(ais_class: str) -> None:
    """Comprueba que la clase AIS sea "A" o "B"."""
    if ais_class not in CLASES_AIS:
        raise ValueError(f'ais_class debe ser "A" o "B" (recibido: {ais_class!r})')


def _validar_eslora(length_m: float | None) -> None:
    """Comprueba que la eslora, si se conoce, sea finita y positiva."""
    if length_m is None:
        return
    _validar_finito("length_m", length_m)
    if not length_m > 0:
        raise ValueError(
            f"length_m debe ser mayor que 0 m o None (recibido: {length_m})"
        )


def _validar_utc(nombre: str, instante: datetime) -> None:
    """Comprueba que un instante tenga zona horaria y desfase UTC 0.

    Un ``datetime`` sin zona («naive») tiene ``utcoffset()`` igual a None; uno
    con otra zona (p. ej. UTC+1) tiene un desfase distinto de cero. Ambos se
    rechazan para que no se mezclen horas locales con UTC al calcular edades.
    """
    if instante.utcoffset() != timedelta(0):
        raise ValueError(
            f"{nombre} debe tener zona horaria UTC (desfase 0); "
            f"recibido: {instante!r}"
        )


# --- Clases del modelo de datos -----------------------------------------------


@dataclass(frozen=True)
class GeoDetection:
    """Embarcación detectada en la imagen y ya situada en el plano local."""

    det_id: str  # identificador de la detección
    x_m: float  # m, coordenada este en el plano local
    y_m: float  # m, coordenada norte en el plano local
    sigma_m: float  # m, incertidumbre (desviación típica) de la posición

    def __post_init__(self) -> None:
        _validar_finito("x_m", self.x_m)
        _validar_finito("y_m", self.y_m)
        _validar_sigma(self.sigma_m)


@dataclass(frozen=True)
class AISMessage:
    """Mensaje AIS tal como lo emitió el barco, sin procesar."""

    mmsi: int  # identificador del barco (Maritime Mobile Service Identity)
    timestamp_utc: datetime  # instante de emisión, en UTC
    x_m: float  # m, coordenada este en el plano local
    y_m: float  # m, coordenada norte en el plano local
    sog_mps: float  # m/s, velocidad sobre el fondo (SOG)
    cog_deg: float  # grados, rumbo sobre el fondo (COG), 0 = norte, horario
    ais_class: str  # "A" o "B"
    length_m: float | None  # m, eslora; None si no se conoce

    def __post_init__(self) -> None:
        _validar_utc("timestamp_utc", self.timestamp_utc)
        _validar_finito("x_m", self.x_m)
        _validar_finito("y_m", self.y_m)
        _validar_sog(self.sog_mps)
        _validar_cog(self.cog_deg)
        _validar_clase_ais(self.ais_class)
        _validar_eslora(self.length_m)


@dataclass(frozen=True)
class AISPosition:
    """Posición estimada de un barco AIS en el instante de la imagen."""

    mmsi: int  # identificador del barco (Maritime Mobile Service Identity)
    x_m: float  # m, coordenada este estimada en el plano local
    y_m: float  # m, coordenada norte estimada en el plano local
    sigma_m: float  # m, incertidumbre (desviación típica) de la posición
    sog_mps: float  # m/s, velocidad sobre el fondo (SOG)
    cog_deg: float  # grados, rumbo sobre el fondo (COG), 0 = norte, horario
    ais_class: str  # "A" o "B"
    length_m: float | None  # m, eslora; None si no se conoce
    msg_timestamp: datetime  # instante (UTC) del mensaje AIS usado
    age_s: float  # s, antigüedad del mensaje respecto a la imagen
    stale: bool  # True si el mensaje es demasiado antiguo
    extrapolated: bool  # True si la posición la calculamos nosotros

    def __post_init__(self) -> None:
        _validar_finito("x_m", self.x_m)
        _validar_finito("y_m", self.y_m)
        _validar_sigma(self.sigma_m)
        _validar_sog(self.sog_mps)
        _validar_cog(self.cog_deg)
        _validar_clase_ais(self.ais_class)
        _validar_eslora(self.length_m)
        _validar_utc("msg_timestamp", self.msg_timestamp)
        _validar_edad(self.age_s)
