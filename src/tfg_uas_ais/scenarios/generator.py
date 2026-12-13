# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Generador de escenarios controlados con verdad de referencia.

A partir de una configuración (``ScenarioConfig``) y un generador aleatorio
(``np.random.Generator``) se crean barcos con posición y movimiento conocidos.
Como todo procede de una semilla, cada escenario es reproducible.

Convenciones (las mismas que ``datamodel``): plano local en metros con ``x_m``
hacia el este e ``y_m`` hacia el norte; velocidades en m/s; rumbos en grados,
0 = norte y sentido horario.

Simplificaciones del modelo, a tener en cuenta al interpretar resultados:

- **Huella cenital.** La huella de la cámara es un rectángulo centrado en el
  origen, como si la cámara mirase en vertical. El dataset SeaDronesSee es
  mayoritariamente oblicuo (mediana de ``gimbal_pitch`` en validación: 36°), y
  en una vista oblicua la huella real es un trapecio; la calculará ``georef``.
- **Movimiento rectilíneo y uniforme.** Cada barco mantiene velocidad y rumbo
  constantes; no se simulan maniobras ni cambios de velocidad.
- **Error de georreferenciación constante.** Todas las detecciones tienen el
  mismo ``sigma_geo_m``. Es optimista: en vistas oblicuas el error crece con la
  distancia a la cámara. La σ de cada detección la dará ``georef``.

El escenario completo se genera con ``generate_scenario(config, seed)``, que
extrae los números aleatorios siempre en el mismo orden: barcos → mensajes
AIS → detecciones.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

# Footprint se define en datamodel (la usa también la correlación); al
# importarla aquí sigue disponible como tfg_uas_ais.scenarios.generator.Footprint.
from tfg_uas_ais.datamodel import AISMessage, Footprint, GeoDetection
from tfg_uas_ais.kinematics import compute_velocity_components, wrap_cog_deg

# Prefijo MID de España en los MMSI (Maritime Identification Digits).
MMSI_PREFIX = 224_000_000
# Cantidad de MMSI distintos disponibles con ese prefijo (6 cifras libres).
MMSI_POOL = 1_000_000


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple.

    Las condiciones se escriben en positivo (lo que es válido) e incluyen
    ``math.isfinite`` cuando procede, de modo que NaN e infinitos se rechazan.
    """
    if not condition:
        raise ValueError(error_message)


def _is_finite_and_greater_than(value: float, minimum: float) -> bool:
    """Devuelve True si el valor es finito y estrictamente mayor que el mínimo."""
    return math.isfinite(value) and value > minimum


def _is_finite_and_at_least(value: float, minimum: float) -> bool:
    """Devuelve True si el valor es finito y mayor o igual que el mínimo."""
    return math.isfinite(value) and value >= minimum


def _is_fraction(value: float) -> bool:
    """Devuelve True si el valor está en el intervalo [0, 1] (NaN no lo está)."""
    return 0 <= value <= 1


@dataclass(frozen=True)
class ScenarioConfig:
    """Parámetros de un escenario simulado.

    Valores elegidos antes de los experimentos. Salvo donde el comentario cite
    una norma, son supuestos nuestros con el motivo indicado. La probabilidad
    de detección se sustituirá por la calibración con SeaDronesSee y σgeo por
    la de Monte Carlo. Más adelante se leerán desde ``configs/*.yaml``.
    """

    # --- Barcos ---
    # 20 barcos en la zona: el caso difícil (D18). El caso normal, 5 barcos, lo
    # fija cada experimento.
    n_vessels: int = 20
    # Proporción en [0, 1]. Supuesto nuestro: 1 de cada 5 barcos sin AIS. Las
    # embarcaciones pequeñas de recreo o pesca no están obligadas a llevarlo; la
    # proporción real cambia en cada puerto y no la hemos medido. Se elige para
    # que haya bastantes barcos sin AIS que detectar.
    fraction_without_ais: float = 0.2
    # Proporción en [0, 1]. Supuesto nuestro: de los barcos con AIS, mitad
    # clase A y mitad clase B, para que las dos clases tengan el mismo peso en
    # los experimentos. No es una proporción medida.
    fraction_class_b: float = 0.5
    sog_min_mps: float = 0.0  # m/s, velocidad mínima (0 = parado)
    # m/s, velocidad máxima. Supuesto nuestro: hasta unos 15 nudos, una
    # velocidad alta para entrar o salir de puerto. Un máximo alto hace el
    # problema más difícil: cuanto más rápido va un barco, más se aleja desde
    # su último mensaje.
    sog_max_mps: float = 8.0

    # --- AIS ---
    # Simplificación de ITU-R M.1371: la clase A emite cada 2–10 s navegando y
    # la clase B (CS) cada 30 s por encima de 2 nudos; se toma el caso más lento.
    # La emisión según la velocidad (que pide el director) aún no se simula
    # (por debajo de 2 nudos, la norma da 3 min para la clase B).
    report_interval_class_a_s: float = 10.0  # s, intervalo de emisión de la clase A
    report_interval_class_b_s: float = 30.0  # s, intervalo de emisión de la clase B
    # m por eje, ruido del GPS que se suma a la posición de cada mensaje (0 = sin
    # ruido). 10 m es la frontera de «alta precisión» de la norma AIS (ITU-R
    # M.1371), la misma de la que sale la duda que supone la estimación
    # (AISConfig.sigma_gps_m); aplicarla a cada eje es supuesto nuestro. Los dos
    # valores salen de la norma, no uno del otro, pero al coincidir el sistema
    # conoce exactamente el tamaño típico del ruido simulado (caso favorable).
    gps_noise_sigma_m: float = 10.0
    # m/s, error típico de la velocidad que calcula el GPS del barco y envía en
    # cada mensaje (0 = sin ruido); 0,2 m/s son unos 0,4 nudos. Supuesto
    # nuestro: no sale de una norma.
    sog_noise_sigma_mps: float = 0.2
    # grados, error típico del rumbo que calcula el GPS del barco y envía en
    # cada mensaje (0 = sin ruido). Supuesto nuestro: no sale de una norma. La
    # estimación AIS usa estos mismos 3° para decidir cuánto crece la duda por
    # metro recorrido (AISConfig.drift_factor).
    cog_noise_sigma_deg: float = 3.0
    # Retraso fijo que se suma a la edad de todos los mensajes. Representa el
    # retardo de recepción o un AIS que lleva un rato sin emitir. Es la variable
    # que barre el experimento 1 (sensibilidad a la edad del AIS).
    ais_delay_s: float = 0.0  # s, retraso fijo de los mensajes AIS (0 = sin retraso)

    # --- Detección ---
    # m por eje, error al situar en el plano cada barco detectado; el mismo en
    # toda la imagen (simplificación optimista; ver el docstring del módulo).
    # Supuesto provisional del orden del error al situar un barco desde un dron
    # (unos metros por cada grado de error en la inclinación de la cámara). Es
    # a la vez el ruido simulado y la duda que lleva cada detección, así que el
    # sistema conoce exactamente el tamaño típico del error (caso favorable). Se
    # sustituirá por la duda calculada por simulación de Monte Carlo (D21). Debe
    # ser > 0 porque GeoDetection lo exige.
    sigma_geo_m: float = 10.0
    # Probabilidad en [0, 1] de detectar un barco visible. Valor provisional
    # puesto a mano; lo sustituirá la calibración con SeaDronesSee (tarea
    # pendiente).
    detection_probability: float = 0.9

    # --- Geometría ---
    # m, extensión de la huella hacia el este y hacia el norte. Supuesto
    # nuestro: foto tomada en vertical desde unos 100 m de altura con una
    # cámara de 84° de campo en diagonal, habitual en drones de consumo (por
    # debajo del límite de 120 m de la normativa europea). Proporción 16:9 del
    # sensor.
    footprint_east_extent_m: float = 160.0
    footprint_north_extent_m: float = 90.0
    # Zona algo mayor que la huella para que algunos barcos queden fuera de la
    # imagen; con estos valores, en torno al 40 % de los barcos cae dentro.
    zone_east_extent_m: float = 240.0  # m, extensión este de la zona de reparto
    zone_north_extent_m: float = 150.0  # m, extensión norte de esa zona

    # --- Tiempo ---
    # Instante de la imagen. Instante arbitrario; solo importa que esté en UTC.
    image_timestamp_utc: datetime = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    def __post_init__(self) -> None:
        """Rechaza valores no finitos o fuera de rango (la velocidad máxima no
        puede ser menor que la mínima ni la zona más pequeña que la huella) y
        exige que el instante de la imagen esté en UTC."""
        _require(self.n_vessels >= 1, f"n_vessels debe ser >= 1 (recibido: {self.n_vessels})")
        _require(_is_fraction(self.fraction_without_ais),
                 f"fraction_without_ais debe estar en [0, 1] "
                 f"(recibido: {self.fraction_without_ais})")
        _require(_is_fraction(self.fraction_class_b),
                 f"fraction_class_b debe estar en [0, 1] (recibido: {self.fraction_class_b})")
        _require(_is_finite_and_at_least(self.sog_min_mps, 0),
                 f"sog_min_mps debe ser finita y >= 0 m/s (recibido: {self.sog_min_mps})")
        _require(_is_finite_and_at_least(self.sog_max_mps, self.sog_min_mps),
                 f"sog_max_mps debe ser finita y >= sog_min_mps (recibido: {self.sog_max_mps})")
        _require(_is_finite_and_greater_than(self.report_interval_class_a_s, 0),
                 f"report_interval_class_a_s debe ser finito y > 0 s "
                 f"(recibido: {self.report_interval_class_a_s})")
        _require(_is_finite_and_greater_than(self.report_interval_class_b_s, 0),
                 f"report_interval_class_b_s debe ser finito y > 0 s "
                 f"(recibido: {self.report_interval_class_b_s})")
        _require(_is_finite_and_at_least(self.gps_noise_sigma_m, 0),
                 f"gps_noise_sigma_m debe ser finita y >= 0 m "
                 f"(recibido: {self.gps_noise_sigma_m})")
        _require(_is_finite_and_at_least(self.sog_noise_sigma_mps, 0),
                 f"sog_noise_sigma_mps debe ser finita y >= 0 m/s "
                 f"(recibido: {self.sog_noise_sigma_mps})")
        _require(_is_finite_and_at_least(self.cog_noise_sigma_deg, 0),
                 f"cog_noise_sigma_deg debe ser finita y >= 0 grados "
                 f"(recibido: {self.cog_noise_sigma_deg})")
        _require(_is_finite_and_at_least(self.ais_delay_s, 0),
                 f"ais_delay_s debe ser finito y >= 0 s (recibido: {self.ais_delay_s})")
        _require(_is_finite_and_greater_than(self.sigma_geo_m, 0),
                 f"sigma_geo_m debe ser finita y > 0 m (recibido: {self.sigma_geo_m})")
        _require(_is_fraction(self.detection_probability),
                 f"detection_probability debe estar en [0, 1] "
                 f"(recibido: {self.detection_probability})")
        _require(_is_finite_and_greater_than(self.footprint_east_extent_m, 0),
                 f"footprint_east_extent_m debe ser finito y > 0 m "
                 f"(recibido: {self.footprint_east_extent_m})")
        _require(_is_finite_and_greater_than(self.footprint_north_extent_m, 0),
                 f"footprint_north_extent_m debe ser finito y > 0 m "
                 f"(recibido: {self.footprint_north_extent_m})")
        _require(_is_finite_and_at_least(self.zone_east_extent_m, self.footprint_east_extent_m),
                 f"zone_east_extent_m debe ser finito y >= footprint_east_extent_m "
                 f"(recibido: {self.zone_east_extent_m})")
        _require(_is_finite_and_at_least(self.zone_north_extent_m, self.footprint_north_extent_m),
                 f"zone_north_extent_m debe ser finito y >= footprint_north_extent_m "
                 f"(recibido: {self.zone_north_extent_m})")
        _require(self.image_timestamp_utc.utcoffset() == timedelta(0),
                 f"image_timestamp_utc debe tener zona horaria UTC "
                 f"(recibido: {self.image_timestamp_utc!r})")


@dataclass(frozen=True)
class Vessel:
    """Barco simulado: su estado real (la verdad) en el instante de la imagen."""

    vessel_id: int  # identificador del barco en el escenario (0 … N-1)
    x_m: float  # m, posición real, coordenada este
    y_m: float  # m, posición real, coordenada norte
    sog_mps: float  # m/s, velocidad real sobre el fondo
    cog_deg: float  # grados, rumbo real sobre el fondo, [0, 360)
    has_ais: bool  # True si el barco lleva transpondedor AIS
    mmsi: int | None  # identificador AIS; None si no lleva AIS
    ais_class: str | None  # "A" o "B"; None si no lleva AIS

    def __post_init__(self) -> None:
        # Coherencia entre campos: un barco con AIS tiene mmsi y clase, y uno
        # sin AIS no tiene ninguno de los dos.
        if self.has_ais:
            _require(self.mmsi is not None and self.ais_class in {"A", "B"},
                     f"un barco con AIS necesita mmsi y ais_class 'A' o 'B' "
                     f"(vessel_id={self.vessel_id})")
        else:
            _require(self.mmsi is None and self.ais_class is None,
                     f"un barco sin AIS no puede tener mmsi ni ais_class "
                     f"(vessel_id={self.vessel_id})")


def build_footprint_from_config(config: ScenarioConfig) -> Footprint:
    """Construye la huella a partir de su extensión este y norte en la configuración."""
    return Footprint(east_extent_m=config.footprint_east_extent_m,
                     north_extent_m=config.footprint_north_extent_m)


def assign_ais_identities(
    n_vessels: int, config: ScenarioConfig, rng: np.random.Generator, *,
    mmsi_prefix: int = MMSI_PREFIX,
) -> tuple[dict[int, str], dict[int, int]]:
    """Decide qué barcos llevan AIS, de qué clase y con qué MMSI.

    - El número de barcos sin AIS y de clase B es exacto: se redondea
      N × proporción con ``round`` (redondeo bancario: los empates .5 van al par).
      Las proporciones son las de ``config``.
    - Quiénes no llevan AIS y quiénes son de clase B se decide barajando los
      índices, para que no sean siempre los primeros.
    - MMSI distintos de 9 cifras: ``mmsi_prefix`` más 6 cifras sorteadas. Por
      defecto, el prefijo español 224; el experimento híbrido usa 225 (otro
      prefijo de España) para los barcos de fuera de la foto, de modo que nunca
      coincidan con los de dentro.

    Devuelve ``(ais_class_by_vessel, mmsi_by_vessel)``: clase ("A" o "B") y
    MMSI de cada barco con AIS, por su índice (0 … n_vessels − 1). Los barcos
    sin AIS no aparecen. Extrae dos sorteos, siempre en este orden: una
    permutación de los índices y los sufijos de los MMSI.
    """
    # Un MMSI tiene 9 cifras; el prefijo deja libres las 6 últimas (MMSI_POOL).
    _require(100_000_000 <= mmsi_prefix <= 999_000_000 and mmsi_prefix % MMSI_POOL == 0,
             f"mmsi_prefix debe tener 9 cifras y acabar en 6 ceros (recibido: {mmsi_prefix})")
    n_without_ais = round(n_vessels * config.fraction_without_ais)
    n_with_ais = n_vessels - n_without_ais
    n_class_b = round(n_with_ais * config.fraction_class_b)

    # Reparto de AIS y clases: los n_without_ais primeros índices barajados no
    # llevan AIS; de los restantes, los n_class_b primeros son de clase B.
    shuffled_indices = rng.permutation(n_vessels)
    indices_with_ais = shuffled_indices[n_without_ais:]
    ais_class_by_vessel = {int(vessel_index): ("B" if position_in_list < n_class_b else "A")
                           for position_in_list, vessel_index in enumerate(indices_with_ais)}

    # Un MMSI distinto para cada barco con AIS, en el mismo orden que indices_with_ais.
    mmsi_suffixes = rng.choice(MMSI_POOL, size=n_with_ais, replace=False)
    mmsi_by_vessel = {int(vessel_index): mmsi_prefix + int(suffix)
                      for vessel_index, suffix in zip(indices_with_ais, mmsi_suffixes)}
    return ais_class_by_vessel, mmsi_by_vessel


def generate_vessels(config: ScenarioConfig, rng: np.random.Generator) -> tuple[Vessel, ...]:
    """Genera los barcos del escenario con su estado real.

    - Posiciones uniformes en la zona, centrada en el origen.
    - Velocidad uniforme en [sog_min_mps, sog_max_mps) y rumbo uniforme en [0, 360).
    - AIS, clase y MMSI con ``assign_ais_identities`` (número exacto de barcos
      sin AIS y de clase B, MMSI españoles distintos).

    El orden en que se extraen los números aleatorios es fijo: cambiarlo
    cambiaría los escenarios generados con una misma semilla.
    """
    vessel_count = config.n_vessels

    # Estado real de los barcos.
    east_positions_m = rng.uniform(-config.zone_east_extent_m / 2,
                                   config.zone_east_extent_m / 2, size=vessel_count)
    north_positions_m = rng.uniform(-config.zone_north_extent_m / 2,
                                    config.zone_north_extent_m / 2, size=vessel_count)
    sog_values_mps = rng.uniform(config.sog_min_mps, config.sog_max_mps, size=vessel_count)
    cog_values_deg = rng.uniform(0.0, 360.0, size=vessel_count)

    # AIS, clase y MMSI (después del estado real, como antes de extraer la función).
    ais_class_by_vessel, mmsi_by_vessel = assign_ais_identities(vessel_count, config, rng)

    vessels = []
    for vessel_index in range(vessel_count):
        has_ais = vessel_index in ais_class_by_vessel
        vessels.append(Vessel(
            vessel_id=vessel_index,
            x_m=float(east_positions_m[vessel_index]),
            y_m=float(north_positions_m[vessel_index]),
            sog_mps=float(sog_values_mps[vessel_index]),
            cog_deg=float(cog_values_deg[vessel_index]),
            has_ais=has_ais,
            mmsi=mmsi_by_vessel.get(vessel_index),  # None si no lleva AIS
            ais_class=ais_class_by_vessel.get(vessel_index),  # None si no lleva AIS
        ))
    return tuple(vessels)


def generate_ais_messages(
    vessels: tuple[Vessel, ...], config: ScenarioConfig, rng: np.random.Generator
) -> tuple[AISMessage, ...]:
    """Genera el último mensaje AIS recibido de cada barco con AIS.

    El mensaje se construye "hacia atrás" desde el estado real en
    ``image_timestamp_utc``:

    1. Edad = ``ais_delay_s`` + uniforme en [0, intervalo de emisión de su
       clase]. El retraso no extrae números aleatorios: con la misma semilla,
       cambiarlo solo envejece los mensajes (barcos, ruido y detecciones son
       idénticos).
    2. Instante del mensaje = instante de la imagen − edad.
    3. Posición = posición real − velocidad × edad (movimiento rectilíneo y
       uniforme) + ruido gaussiano del GPS (``gps_noise_sigma_m`` por eje).
    4. sog y cog enviados = reales + ruido gaussiano (``sog_noise_sigma_mps``,
       ``cog_noise_sigma_deg``). Sin ese ruido, extrapolar el mensaje
       recuperaría la posición real exactamente y la edad no influiría en el
       resultado. El cog ruidoso se lleva a [0, 360) y el sog ruidoso se
       recorta a >= 0; a velocidades muy bajas, ese recorte sesga ligeramente
       el sog al alza.

    La edad que se usa en la posición es la que queda guardada en el instante
    (``datetime`` redondea a microsegundos), para que posición e instante sean
    coherentes entre sí. La verdad (``Vessel``) no se modifica. La eslora se
    deja en None de momento. Los mensajes se devuelven ordenados por mmsi.
    """
    image_timestamp_utc = config.image_timestamp_utc
    report_interval_by_class = {"A": config.report_interval_class_a_s,
                                "B": config.report_interval_class_b_s}

    messages = []
    for vessel in vessels:  # en orden de vessel_id
        if not vessel.has_ais:
            continue

        # 1-2. Edad e instante del mensaje. El retraso y la parte sorteada se
        # restan por separado para que el retraso quede exacto: datetime redondea
        # a microsegundos y así el redondeo solo afecta a la parte sorteada.
        random_age_s = rng.uniform(0.0, report_interval_by_class[vessel.ais_class])
        message_timestamp_utc = (image_timestamp_utc - timedelta(seconds=config.ais_delay_s)
                                 - timedelta(seconds=float(random_age_s)))
        # Edad tras redondear a µs.
        age_s = (image_timestamp_utc - message_timestamp_utc).total_seconds()

        # 3. Posición en el instante del mensaje, más ruido del GPS.
        east_velocity_mps, north_velocity_mps = compute_velocity_components(
            vessel.sog_mps, vessel.cog_deg)
        gps_noise_east_m, gps_noise_north_m = rng.normal(0.0, config.gps_noise_sigma_m, size=2)
        x_m = vessel.x_m - east_velocity_mps * age_s + float(gps_noise_east_m)
        y_m = vessel.y_m - north_velocity_mps * age_s + float(gps_noise_north_m)

        # 4. Velocidad y rumbo enviados, con ruido.
        noisy_sog_mps = max(
            0.0, vessel.sog_mps + float(rng.normal(0.0, config.sog_noise_sigma_mps)))
        noisy_cog_deg = wrap_cog_deg(
            vessel.cog_deg + float(rng.normal(0.0, config.cog_noise_sigma_deg)))

        messages.append(AISMessage(
            mmsi=vessel.mmsi,
            timestamp_utc=message_timestamp_utc,
            x_m=x_m,
            y_m=y_m,
            sog_mps=noisy_sog_mps,
            cog_deg=noisy_cog_deg,
            ais_class=vessel.ais_class,
            length_m=None,
        ))

    return tuple(sorted(messages, key=lambda message: message.mmsi))


def generate_detections(
    vessels: tuple[Vessel, ...], config: ScenarioConfig, rng: np.random.Generator
) -> tuple[tuple[GeoDetection, ...], dict[str, int]]:
    """Genera las detecciones de la imagen y su verdad de referencia.

    - Solo pueden detectarse los barcos dentro de la huella; cada uno se
      detecta con probabilidad ``detection_probability``, de forma independiente.
    - Posición detectada = posición real + ruido gaussiano (``sigma_geo_m``
      por eje). Todas las detecciones llevan ``sigma_m = sigma_geo_m``:
      simplificación optimista, porque en vistas oblicuas el error crece con la
      distancia; la σ de cada detección la dará ``georef``.
    - Números aleatorios comunes: el sorteo de detección y el ruido se extraen
      para *todos* los barcos de la zona, en orden de ``vessel_id``, y después
      se filtran los que están dentro de la huella. Así el sorteo de cada barco
      no depende de la huella: con la misma semilla, reducir la huella solo
      quita detecciones, sin cambiar las demás.
    - El orden de las detecciones se baraja y los ``detection_id`` se asignan
      después, para que ni el orden ni el identificador revelen a qué barco
      corresponden.

    Devuelve las detecciones y la verdad: ``detection_id → vessel_id`` del
    barco real. Se guarda el ``vessel_id`` y no el mmsi para no perder la
    identidad de los barcos sin AIS; el mmsi se obtiene del ``Vessel``.
    """
    footprint = build_footprint_from_config(config)
    vessel_count = len(vessels)

    # Sorteos para todos los barcos de la zona, sea cual sea la huella:
    # detection_draws[i] decide si se detecta el barco i y geo_noise_m[i] es
    # su error (este, norte).
    detection_draws = rng.random(size=vessel_count)
    geo_noise_m = rng.normal(0.0, config.sigma_geo_m, size=(vessel_count, 2))

    # Filtrado: visibles y detectados, en orden de vessel_id.
    detected = []
    for vessel_index, vessel in enumerate(vessels):
        if (footprint.contains(vessel.x_m, vessel.y_m)
                and detection_draws[vessel_index] < config.detection_probability):
            detected.append((vessel.vessel_id,
                             vessel.x_m + float(geo_noise_m[vessel_index, 0]),
                             vessel.y_m + float(geo_noise_m[vessel_index, 1])))

    # Barajar y numerar: detection_id según la posición tras barajar.
    detections = []
    true_vessel_id_by_detection = {}
    for detection_number, shuffled_index in enumerate(rng.permutation(len(detected))):
        vessel_id, x_m, y_m = detected[int(shuffled_index)]
        detection_id = f"d{detection_number}"
        detections.append(GeoDetection(detection_id=detection_id, x_m=x_m, y_m=y_m,
                                       sigma_m=config.sigma_geo_m))
        true_vessel_id_by_detection[detection_id] = vessel_id

    return tuple(detections), true_vessel_id_by_detection


@dataclass(frozen=True)
class Scenario:
    """Escenario simulado completo: verdad, AIS recibido y detecciones de la imagen.

    ``true_vessel_id_by_detection`` guarda identidades (qué barco real originó
    cada detección), no categorías: decidir si un caso es "compatible" o
    "ambigua" es tarea del sistema, no un hecho del escenario. Los barcos con
    AIS sin detección se deducen comparando ``vessels`` con los valores de
    ``true_vessel_id_by_detection``.

    Atención: ``frozen=True`` es superficial. Impide reasignar campos, pero el
    ``dict`` de ``true_vessel_id_by_detection`` podría modificarse por dentro;
    no debe hacerse.
    """

    config: ScenarioConfig  # parámetros con los que se generó
    seed: int  # semilla del generador aleatorio
    footprint: Footprint  # huella de la cámara
    vessels: tuple[Vessel, ...]  # verdad: todos los barcos de la zona
    ais_messages: tuple[AISMessage, ...]  # último mensaje de cada barco con AIS
    detections: tuple[GeoDetection, ...]  # detecciones ya situadas en el plano
    true_vessel_id_by_detection: dict[str, int]  # detection_id → vessel_id del barco real


def generate_scenario(config: ScenarioConfig, seed: int) -> Scenario:
    """Genera un escenario completo y reproducible a partir de una semilla.

    Crea un único ``np.random.Generator`` con la semilla y lo pasa, en este
    orden fijo, a la generación de barcos, de mensajes AIS y de detecciones.
    """
    rng = np.random.default_rng(seed)
    vessels = generate_vessels(config, rng)
    ais_messages = generate_ais_messages(vessels, config, rng)
    detections, true_vessel_id_by_detection = generate_detections(vessels, config, rng)
    return Scenario(
        config=config,
        seed=seed,
        footprint=build_footprint_from_config(config),
        vessels=vessels,
        ais_messages=ais_messages,
        detections=detections,
        true_vessel_id_by_detection=true_vessel_id_by_detection,
    )
