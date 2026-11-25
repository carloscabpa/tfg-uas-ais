# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Modelo de datos del núcleo: detecciones, registros AIS, huella y resultados.

Contiene los tipos que comparten varios módulos: las detecciones situadas en
el plano, los mensajes y posiciones AIS, la huella de la cámara y los
resultados de la correlación (que leerán la evaluación y la interfaz).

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
from typing import Literal

# Clases AIS admitidas: A (buques obligados, SOLAS) y B (embarcaciones menores).
CLASES_AIS = {"A", "B"}

# Categorías posibles de un resultado de la correlación (ver 4.6 de ARQUITECTURA).
Categoria = Literal["compatible", "ambigua", "deteccion_sin_ais", "ais_sin_deteccion"]
CATEGORIAS = {"compatible", "ambigua", "deteccion_sin_ais", "ais_sin_deteccion"}
# Las dos categorías que corresponden a una pareja (detección + AIS).
CATEGORIAS_PAREJA = {"compatible", "ambigua"}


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


def _validar_positivo(nombre: str, valor: float) -> None:
    """Comprueba que un valor sea finito y estrictamente mayor que 0."""
    _validar_finito(nombre, valor)
    if not valor > 0:
        raise ValueError(f"{nombre} debe ser mayor que 0 (recibido: {valor})")


def _validar_no_negativo(nombre: str, valor: float) -> None:
    """Comprueba que un valor sea finito y mayor o igual que 0."""
    _validar_finito(nombre, valor)
    if not valor >= 0:
        raise ValueError(f"{nombre} debe ser mayor o igual que 0 (recibido: {valor})")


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


@dataclass(frozen=True)
class Footprint:
    """Huella de la cámara: zona del agua que se ve en la imagen.

    Por ahora es un rectángulo centrado en el origen del plano local, como si
    la cámara mirase en vertical (simplificación cenital). En una vista
    oblicua la huella real es un trapecio; cuando lo calcule ``georef`` solo
    cambiará la implementación de ``contains`` y ``distance_to_edge_m``, no
    el código que los usa (la correlación).
    """

    width_m: float  # m, ancho (eje este)
    height_m: float  # m, alto (eje norte)

    def __post_init__(self) -> None:
        _validar_positivo("width_m", self.width_m)
        _validar_positivo("height_m", self.height_m)

    def contains(self, x_m: float, y_m: float) -> bool:
        """Devuelve True si el punto (x_m, y_m) está dentro de la huella o en su borde."""
        return abs(x_m) <= self.width_m / 2 and abs(y_m) <= self.height_m / 2

    def distance_to_edge_m(self, x_m: float, y_m: float) -> float:
        """Distancia (m) de un punto de dentro de la huella a su lado más cercano.

        En el rectángulo, la distancia a los lados verticales es
        ``width_m/2 − |x_m|`` y a los horizontales ``height_m/2 − |y_m|``; se
        toma la menor. En el borde vale 0. Solo tiene sentido para puntos de
        dentro: con un punto de fuera (o NaN) lanza ValueError en lugar de
        devolver un número engañoso.
        """
        if not self.contains(x_m, y_m):
            raise ValueError(
                f"distance_to_edge_m solo admite puntos dentro de la huella "
                f"(recibido: x_m={x_m}, y_m={y_m})"
            )
        return min(self.width_m / 2 - abs(x_m), self.height_m / 2 - abs(y_m))


@dataclass(frozen=True)
class Candidate:
    """Otra opción dentro de la barrera para un elemento de un resultado.

    Para una detección, el candidato es un AIS; para un AIS, una detección.
    Por eso exactamente uno de los dos campos tiene valor.
    """

    detection: GeoDetection | None  # la detección candidata, o None
    ais: AISPosition | None  # el AIS candidato, o None
    normalized_cost: float  # coste normalizado (en «dudas») de esa opción

    def __post_init__(self) -> None:
        # «!=» entre dos booleanos es un «o exclusivo»: cierto solo si uno es
        # None y el otro no.
        if not ((self.detection is None) != (self.ais is None)):
            raise ValueError(
                "un Candidate necesita exactamente uno de detection o ais "
                f"(recibido: detection={self.detection!r}, ais={self.ais!r})"
            )
        _validar_no_negativo("normalized_cost", self.normalized_cost)


@dataclass(frozen=True)
class CorrelationResult:
    """Resultado de la correlación para una pareja o un elemento sin pareja.

    Qué campos deben tener valor depende de la categoría:

    - ``compatible`` y ``ambigua`` (pareja): ``detection`` y ``ais``, con
      ``distance_m`` y ``normalized_cost`` finitos y >= 0. En ``ambigua`` la
      nota (el motivo) es obligatoria.
    - ``deteccion_sin_ais``: solo ``detection``; distancia y coste en None.
    - ``ais_sin_deteccion``: solo ``ais``; distancia y coste en None.

    En todas las categorías, ``note`` es ``""`` (sin nota) o un texto con
    contenido: nunca en blanco (solo espacios, tabuladores o saltos de línea).

    Que el coste de una pareja no supere ``k_gate`` depende de la
    configuración: lo garantiza el módulo de correlación, no este tipo.
    """

    category: Categoria
    detection: GeoDetection | None
    ais: AISPosition | None
    distance_m: float | None  # m, distancia entre detección y AIS (solo parejas)
    normalized_cost: float | None  # coste normalizado de la pareja (solo parejas)
    candidates: tuple[Candidate, ...] = ()  # otras opciones dentro de la barrera
    note: str = ""  # motivo o aviso (ambigüedad, AIS obsoleto, borde…)

    def __post_init__(self) -> None:
        if self.category not in CATEGORIAS:
            raise ValueError(
                f"category debe ser una de {sorted(CATEGORIAS)} "
                f"(recibido: {self.category!r})"
            )
        # Una tupla (y no una lista) mantiene el resultado inmutable.
        if not isinstance(self.candidates, tuple) or not all(
            isinstance(c, Candidate) for c in self.candidates
        ):
            raise ValueError("candidates debe ser una tupla de Candidate")

        # Una nota, si la hay, debe decir algo. strip() quita los espacios,
        # tabuladores y saltos de línea de los extremos: si la nota no está
        # vacía pero no queda nada tras recortarla, está en blanco.
        if self.note and not self.note.strip():
            raise ValueError(
                'note no puede estar en blanco; usa "" si no hay nota '
                f"(recibido: {self.note!r})"
            )

        medidas = (("distance_m", self.distance_m), ("normalized_cost", self.normalized_cost))

        if self.category in CATEGORIAS_PAREJA:
            if self.detection is None or self.ais is None:
                raise ValueError(
                    f"detection y ais son obligatorios en la categoría {self.category!r}"
                )
            for nombre, valor in medidas:
                if valor is None:
                    raise ValueError(
                        f"{nombre} es obligatorio en la categoría {self.category!r}"
                    )
                _validar_no_negativo(nombre, valor)
            # Una nota en blanco ya se ha rechazado arriba; aquí solo falta
            # exigir que la nota exista.
            if self.category == "ambigua" and not self.note:
                raise ValueError("note (el motivo) es obligatoria en la categoría 'ambigua'")
        else:
            # Sin pareja: debe estar solo el elemento que da nombre a la categoría.
            if self.category == "deteccion_sin_ais":
                if self.detection is None or self.ais is not None:
                    raise ValueError(
                        "en 'deteccion_sin_ais', detection es obligatoria y ais debe ser None"
                    )
            else:  # "ais_sin_deteccion"
                if self.ais is None or self.detection is not None:
                    raise ValueError(
                        "en 'ais_sin_deteccion', ais es obligatorio y detection debe ser None"
                    )
            for nombre, valor in medidas:
                if valor is not None:
                    raise ValueError(
                        f"{nombre} debe ser None en la categoría {self.category!r} "
                        f"(recibido: {valor})"
                    )
