# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Modelo de datos del núcleo: imágenes, detecciones, registros AIS, huella y resultados.

Contiene los tipos que comparten varios módulos: la telemetría de cada imagen,
las cajas detectadas y las detecciones situadas en el plano, los mensajes y
posiciones AIS, la huella de la cámara y los resultados de la correlación (que
leerán la evaluación y la interfaz).

Convenciones comunes a todas las clases:

- Posiciones en un plano local en metros: ``x_m`` hacia el este, ``y_m`` hacia
  el norte.
- Velocidades en m/s.
- Rumbos en grados: 0 = norte, sentido horario, en el intervalo [0, 360).
- Instantes como ``datetime`` con zona horaria UTC.
- Edades en segundos.
- Cuando un valor tiene unidad, su nombre termina con ella: ``_m`` metros,
  ``_s`` segundos, ``_mps`` metros por segundo, ``_deg`` grados, ``_utc``
  instante en UTC, ``_px`` píxeles y ``_px2`` píxeles cuadrados (áreas). No son
  abreviaturas sueltas: dicen en qué unidad está el número.

Todas las clases son inmutables (``frozen=True``) y validan sus valores al
crearse (``__post_init__``): si un objeto existe, sus datos son válidos.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

# Clases AIS admitidas: A (buques obligados, SOLAS) y B (embarcaciones menores).
AIS_CLASSES = {"A", "B"}

# Categorías posibles de un resultado de la correlación (ver 4.6 de ARQUITECTURA).
CATEGORIES = {"compatible", "ambigua", "deteccion_sin_ais", "ais_sin_deteccion"}
# Las dos categorías que corresponden a una pareja (detección + AIS).
PAIRED_CATEGORIES = {"compatible", "ambigua"}


# --- Validaciones auxiliares -------------------------------------------------
# Se comparten entre las tres clases para no repetir código. Las comparaciones
# se escriben como «not (condición válida)»: cualquier comparación con NaN da
# False, así que «not (NaN > 0)» es True y el valor se rechaza.
# Además, las magnitudes físicas se pasan antes por _validate_finite para
# rechazar infinitos (p. ej. una sigma infinita anularía el coste normalizado).


def _validate_finite(name: str, value: float) -> None:
    """Comprueba que un valor sea un número finito (ni NaN ni ±infinito)."""
    if not math.isfinite(value):
        raise ValueError(f"{name} debe ser un número finito (recibido: {value})")


def _validate_sigma(sigma_m: float) -> None:
    """Comprueba que la incertidumbre de posición sea finita y positiva."""
    _validate_finite("sigma_m", sigma_m)
    if not sigma_m > 0:
        raise ValueError(f"sigma_m debe ser mayor que 0 m (recibido: {sigma_m})")


def _validate_age(age_s: float) -> None:
    """Comprueba que la antigüedad del mensaje sea finita y no negativa."""
    _validate_finite("age_s", age_s)
    if not age_s >= 0:
        raise ValueError(f"age_s debe ser mayor o igual que 0 s (recibido: {age_s})")


def _validate_sog(sog_mps: float) -> None:
    """Comprueba que la velocidad sobre el fondo sea finita y no negativa."""
    _validate_finite("sog_mps", sog_mps)
    if not sog_mps >= 0:
        raise ValueError(
            f"sog_mps debe ser mayor o igual que 0 m/s (recibido: {sog_mps})"
        )


def _validate_cog(cog_deg: float) -> None:
    """Comprueba que el rumbo sobre el fondo esté en el intervalo [0, 360).

    No necesita _validate_finite: el intervalo acotado ya excluye NaN e infinitos.
    """
    if not 0 <= cog_deg < 360:
        raise ValueError(
            f"cog_deg debe estar en el intervalo [0, 360) grados (recibido: {cog_deg})"
        )


def _validate_ais_class(ais_class: str) -> None:
    """Comprueba que la clase AIS sea "A" o "B"."""
    if ais_class not in AIS_CLASSES:
        raise ValueError(f'ais_class debe ser "A" o "B" (recibido: {ais_class!r})')


def _validate_length(length_m: float | None) -> None:
    """Comprueba que la eslora, si se conoce, sea finita y positiva."""
    if length_m is None:
        return
    _validate_finite("length_m", length_m)
    if not length_m > 0:
        raise ValueError(
            f"length_m debe ser mayor que 0 m o None (recibido: {length_m})"
        )


def _validate_positive(name: str, value: float) -> None:
    """Comprueba que un valor sea finito y estrictamente mayor que 0."""
    _validate_finite(name, value)
    if not value > 0:
        raise ValueError(f"{name} debe ser mayor que 0 (recibido: {value})")


def _validate_non_negative(name: str, value: float) -> None:
    """Comprueba que un valor sea finito y mayor o igual que 0."""
    _validate_finite(name, value)
    if not value >= 0:
        raise ValueError(f"{name} debe ser mayor o igual que 0 (recibido: {value})")


def _validate_in_range(name: str, value: float, minimum: float, maximum: float) -> None:
    """Comprueba que un valor esté entre ``minimum`` y ``maximum``, extremos incluidos.

    Con NaN la comparación da False y el valor se rechaza.
    """
    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name} debe estar entre {minimum} y {maximum} (recibido: {value})"
        )


def _validate_not_empty(name: str, text: str) -> None:
    """Comprueba que un identificador sea un texto con contenido (no vacío ni en blanco)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{name} debe ser un texto no vacío (recibido: {text!r})")


def _validate_utc(name: str, instant: datetime) -> None:
    """Comprueba que un instante tenga zona horaria y desfase UTC 0.

    Un ``datetime`` sin zona («naive») tiene ``utcoffset()`` igual a None; uno
    con otra zona (p. ej. UTC+1) tiene un desfase distinto de cero. Ambos se
    rechazan para que no se mezclen horas locales con UTC al calcular edades.
    """
    if instant.utcoffset() != timedelta(0):
        raise ValueError(
            f"{name} debe tener zona horaria UTC (desfase 0); "
            f"recibido: {instant!r}"
        )


# --- Clases del modelo de datos -----------------------------------------------


@dataclass(frozen=True)
class FrameMeta:
    """Telemetría de una imagen del UAS: cuándo, dónde y hacia dónde miraba la cámara.

    La crea el adaptador de cada dataset (``ingest/``). La latitud y la longitud
    solo se guardan para la frontera con el exterior: el núcleo trabaja en un
    plano local con origen en el punto del agua bajo el UAS.
    """

    frame_id: str  # identificador de la imagen (en SeaDronesSee, el nombre del fichero)
    timestamp_utc: datetime  # instante de la imagen, en UTC
    latitude_deg: float  # grados, latitud del UAS según su GPS, en [−90, 90]
    longitude_deg: float  # grados, longitud del UAS según su GPS, en [−180, 180]
    camera_height_m: float  # m, altura de la cámara sobre el agua (> 0)
    # m, incertidumbre de esa altura (σ de una normal, ≥ 0). La pone el adaptador
    # según lo que sepa de la fuente (en SeaDronesSee, según el lugar de despegue).
    height_sigma_m: float
    pitch_below_horizon_deg: float  # grados por debajo del horizonte, en [−90, 90]
    heading_deg: float  # grados, rumbo de la cámara, 0 = norte, horario, en [0, 360)
    roll_deg: float  # grados, giro de la imagen; positivo: el lado derecho baja
    drone: str  # modelo del dron, tal como lo da la fuente
    site: str | None = None  # lugar de la imagen, si la fuente lo permite saber
    video_id: str | None = None  # vídeo del que sale la imagen, si es un fotograma
    frame_index: int | None = None  # número de fotograma dentro del vídeo (≥ 0)

    def __post_init__(self) -> None:
        """Comprueba los rangos: identificador no vacío, hora en UTC, latitud y
        longitud válidas, altura > 0, σ ≥ 0, pitch en [−90, 90], rumbo en [0, 360),
        roll finito y número de fotograma ≥ 0."""
        _validate_not_empty("frame_id", self.frame_id)
        _validate_utc("timestamp_utc", self.timestamp_utc)
        # Rangos geográficos: latitud de polo a polo, longitud media vuelta a cada lado.
        _validate_in_range("latitude_deg", self.latitude_deg, -90, 90)
        _validate_in_range("longitude_deg", self.longitude_deg, -180, 180)
        _validate_positive("camera_height_m", self.camera_height_m)
        _validate_non_negative("height_sigma_m", self.height_sigma_m)
        # De mirar recto hacia arriba (−90°) a recto hacia abajo (90°).
        _validate_in_range("pitch_below_horizon_deg", self.pitch_below_horizon_deg, -90, 90)
        if not 0 <= self.heading_deg < 360:
            raise ValueError(
                f"heading_deg debe estar en el intervalo [0, 360) grados "
                f"(recibido: {self.heading_deg})"
            )
        _validate_finite("roll_deg", self.roll_deg)
        if self.frame_index is not None and not self.frame_index >= 0:
            raise ValueError(f"frame_index debe ser ≥ 0 o None (recibido: {self.frame_index})")


@dataclass(frozen=True)
class Detection:
    """Caja de una embarcación en la imagen, en píxeles (antes de georreferenciarla).

    Sirve igual para las cajas de un detector (YOLO) y para las anotaciones de
    un dataset. Píxeles en coordenadas continuas: (0, 0) es la esquina superior
    izquierda de la imagen.
    """

    detection_id: str  # identificador único de la caja (se conserva en GeoDetection)
    frame_id: str  # imagen a la que pertenece
    left_px: float  # px, borde izquierdo
    top_px: float  # px, borde superior
    right_px: float  # px, borde derecho (> left_px)
    bottom_px: float  # px, borde inferior (> top_px)
    confidence: float | None  # confianza del detector, en [0, 1]; None en una anotación
    track_id: int | None = None  # reserva para el seguimiento (trabajo futuro, D11)

    def __post_init__(self) -> None:
        """Comprueba que los identificadores no están vacíos, que la caja es finita y
        tiene ancho y alto mayores que 0 y que la confianza, si la hay, está en [0, 1]."""
        _validate_not_empty("detection_id", self.detection_id)
        _validate_not_empty("frame_id", self.frame_id)
        for name, value in (("left_px", self.left_px), ("top_px", self.top_px),
                            ("right_px", self.right_px), ("bottom_px", self.bottom_px)):
            _validate_finite(name, value)
        if not (self.right_px > self.left_px and self.bottom_px > self.top_px):
            raise ValueError(
                "la caja debe tener ancho y alto mayores que 0 (recibido: "
                f"left_px={self.left_px}, top_px={self.top_px}, "
                f"right_px={self.right_px}, bottom_px={self.bottom_px})"
            )
        if self.confidence is not None:
            _validate_in_range("confidence", self.confidence, 0, 1)


@dataclass(frozen=True)
class GeoDetection:
    """Embarcación detectada en la imagen y ya situada en el plano local."""

    detection_id: str  # identificador de la detección
    x_m: float  # m, coordenada este en el plano local
    y_m: float  # m, coordenada norte en el plano local
    sigma_m: float  # m, incertidumbre de la posición: desviación típica en cada eje (este y norte)

    def __post_init__(self) -> None:
        _validate_finite("x_m", self.x_m)
        _validate_finite("y_m", self.y_m)
        _validate_sigma(self.sigma_m)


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
        _validate_utc("timestamp_utc", self.timestamp_utc)
        _validate_finite("x_m", self.x_m)
        _validate_finite("y_m", self.y_m)
        _validate_sog(self.sog_mps)
        _validate_cog(self.cog_deg)
        _validate_ais_class(self.ais_class)
        _validate_length(self.length_m)


@dataclass(frozen=True)
class AISPosition:
    """Posición estimada de un barco AIS en el instante de la imagen."""

    mmsi: int  # identificador del barco (Maritime Mobile Service Identity)
    x_m: float  # m, coordenada este estimada en el plano local
    y_m: float  # m, coordenada norte estimada en el plano local
    # m, incertidumbre de la posición: desviación típica en cada eje (este y
    # norte). Se supone igual en los dos ejes, aunque el error al extrapolar no
    # lo es (el error de velocidad desplaza a lo largo de la trayectoria y el de
    # rumbo hacia un lado): simplificación nuestra.
    sigma_m: float
    sog_mps: float  # m/s, velocidad sobre el fondo (SOG)
    cog_deg: float  # grados, rumbo sobre el fondo (COG), 0 = norte, horario
    ais_class: str  # "A" o "B"
    length_m: float | None  # m, eslora; None si no se conoce
    message_timestamp_utc: datetime  # instante (UTC) del mensaje AIS usado
    age_s: float  # s, antigüedad del mensaje respecto a la imagen
    is_stale: bool  # True si la edad es mayor que el umbral de obsoleto de AISConfig
    is_extrapolated: bool  # True si la posición se extrapoló desde el mensaje (edad > 0)

    def __post_init__(self) -> None:
        _validate_finite("x_m", self.x_m)
        _validate_finite("y_m", self.y_m)
        _validate_sigma(self.sigma_m)
        _validate_sog(self.sog_mps)
        _validate_cog(self.cog_deg)
        _validate_ais_class(self.ais_class)
        _validate_length(self.length_m)
        _validate_utc("message_timestamp_utc", self.message_timestamp_utc)
        _validate_age(self.age_s)


class FootprintLike(Protocol):
    """Cualquier huella de la cámara: lo único que necesita la correlación.

    Un ``Protocol`` dice qué métodos debe tener un objeto, sin obligarle a
    heredar de nada. Lo cumplen la huella rectangular (``Footprint``, abajo) y
    la proyectada sobre el agua (``ProjectedFootprint``, en ``georef``). Python
    no lo comprueba al ejecutar: el contrato lo garantizan los tests, que
    prueban las dos clases con los mismos casos.

    Contrato de las dos:

    - ``contains``: True si el punto está dentro o en el borde; False fuera o
      si alguna coordenada es NaN.
    - ``distance_to_edge_m``: distancia (m) al borde más cercano de un punto de
      dentro (0 en el borde); ValueError si el punto está fuera o es NaN.
    """

    def contains(self, x_m: float, y_m: float) -> bool: ...

    def distance_to_edge_m(self, x_m: float, y_m: float) -> float: ...


@dataclass(frozen=True)
class Footprint:
    """Huella de la cámara: zona del agua que se ve en la imagen.

    Por ahora es un rectángulo centrado en el origen del plano local, como si
    la cámara mirase en vertical (simplificación cenital). En una vista
    oblicua la huella real es un trapecio; cuando lo calcule ``georef`` solo
    cambiará la implementación de ``contains`` y ``distance_to_edge_m``, no
    el código que los usa (la correlación).
    """

    east_extent_m: float  # m, extensión de la huella de oeste a este (el ancho)
    north_extent_m: float  # m, extensión de la huella de sur a norte (el alto)

    def __post_init__(self) -> None:
        _validate_positive("east_extent_m", self.east_extent_m)
        _validate_positive("north_extent_m", self.north_extent_m)

    def contains(self, x_m: float, y_m: float) -> bool:
        """Devuelve True si el punto (x_m, y_m) está dentro de la huella o en su borde."""
        return abs(x_m) <= self.east_extent_m / 2 and abs(y_m) <= self.north_extent_m / 2

    def distance_to_edge_m(self, x_m: float, y_m: float) -> float:
        """Distancia (m) de un punto de dentro de la huella a su lado más cercano.

        En el rectángulo, la distancia a los lados verticales es
        ``east_extent_m/2 − |x_m|`` y a los horizontales ``north_extent_m/2 − |y_m|``; se
        toma la menor. En el borde vale 0. Solo tiene sentido para puntos de
        dentro: con un punto de fuera (o NaN) lanza ValueError en lugar de
        devolver un número engañoso.
        """
        if not self.contains(x_m, y_m):
            raise ValueError(
                f"distance_to_edge_m solo admite puntos dentro de la huella "
                f"(recibido: x_m={x_m}, y_m={y_m})"
            )
        return min(self.east_extent_m / 2 - abs(x_m), self.north_extent_m / 2 - abs(y_m))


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
        _validate_non_negative("normalized_cost", self.normalized_cost)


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

    Que el coste de una pareja no supere ``max_pair_cost`` (``CorrelationConfig``)
    depende de la configuración: lo garantiza el módulo de correlación, no este tipo.
    """

    category: str  # una de CATEGORIES (los textos se quedan en español)
    detection: GeoDetection | None
    ais: AISPosition | None
    distance_m: float | None  # m, distancia entre detección y AIS (solo parejas)
    # Coste normalizado de la pareja (solo parejas). Adimensional: distancia /
    # √(σ_geo² + σ_ais²), es decir, la distancia medida en «dudas».
    normalized_cost: float | None
    candidates: tuple[Candidate, ...] = ()  # otras opciones dentro de la barrera
    note: str = ""  # motivo o aviso (ambigüedad, AIS obsoleto, borde…)

    def __post_init__(self) -> None:
        """Comprueba que los campos cuadran con la categoría, en este orden.

        1. La categoría es una de ``CATEGORIES``.
        2. ``candidates`` es una tupla de ``Candidate``.
        3. La nota no está en blanco.
        4. En una pareja (``compatible`` o ``ambigua``): detección y AIS
           presentes; después, distancia y coste (en ese orden) presentes,
           finitos y >= 0; por último, en ``ambigua``, nota obligatoria.
        5. Sin pareja: primero, solo el elemento que da nombre a la categoría;
           después, distancia y coste en None.

        En cuanto falla una regla lanza ``ValueError``, con un mensaje que dice
        qué regla no se cumple.
        """
        if self.category not in CATEGORIES:
            raise ValueError(
                f"category debe ser una de {sorted(CATEGORIES)} "
                f"(recibido: {self.category!r})"
            )
        # Una tupla (y no una lista) mantiene el resultado inmutable.
        if not isinstance(self.candidates, tuple) or not all(
            isinstance(candidate, Candidate) for candidate in self.candidates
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

        measurements = (("distance_m", self.distance_m), ("normalized_cost", self.normalized_cost))

        if self.category in PAIRED_CATEGORIES:
            if self.detection is None or self.ais is None:
                raise ValueError(
                    f"detection y ais son obligatorios en la categoría {self.category!r}"
                )
            for name, value in measurements:
                if value is None:
                    raise ValueError(
                        f"{name} es obligatorio en la categoría {self.category!r}"
                    )
                _validate_non_negative(name, value)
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
            for name, value in measurements:
                if value is not None:
                    raise ValueError(
                        f"{name} debe ser None en la categoría {self.category!r} "
                        f"(recibido: {value})"
                    )
