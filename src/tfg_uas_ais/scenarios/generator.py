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


def _exigir(condicion: bool, mensaje: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple.

    Las condiciones se escriben en positivo (lo que es válido) e incluyen
    ``math.isfinite`` cuando procede, de modo que NaN e infinitos se rechazan.
    """
    if not condicion:
        raise ValueError(mensaje)


def _finito_y_mayor_que(valor: float, minimo: float) -> bool:
    """Devuelve True si el valor es finito y estrictamente mayor que el mínimo."""
    return math.isfinite(valor) and valor > minimo


def _finito_y_al_menos(valor: float, minimo: float) -> bool:
    """Devuelve True si el valor es finito y mayor o igual que el mínimo."""
    return math.isfinite(valor) and valor >= minimo


def _es_proporcion(valor: float) -> bool:
    """Devuelve True si el valor está en el intervalo [0, 1] (NaN no lo está)."""
    return 0 <= valor <= 1


@dataclass(frozen=True)
class ScenarioConfig:
    """Parámetros de un escenario simulado.

    Los valores por defecto son razonables para un puerto pequeño; no están
    calibrados con datos reales. Más adelante se leerán desde ``configs/*.yaml``.
    """

    # --- Barcos ---
    n_vessels: int = 20  # número total de barcos en la zona
    frac_without_ais: float = 0.2  # proporción de barcos sin AIS, [0, 1]
    frac_class_b: float = 0.5  # proporción de clase B entre los que llevan AIS
    sog_min_mps: float = 0.0  # m/s, velocidad mínima (0 = parado)
    sog_max_mps: float = 8.0  # m/s, velocidad máxima (≈ 15 nudos)

    # --- AIS ---
    # Simplificación de ITU-R M.1371: la clase A emite cada 2–10 s navegando y
    # la clase B (CS) cada 30 s por encima de 2 nudos; se toma el caso más lento.
    report_interval_a_s: float = 10.0  # s, intervalo de emisión de la clase A
    report_interval_b_s: float = 30.0  # s, intervalo de emisión de la clase B
    sigma_gps_m: float = 10.0  # m, ruido del GPS por eje (0 = sin ruido)
    sigma_sog_mps: float = 0.2  # m/s, ruido de la velocidad enviada (0 = sin ruido)
    sigma_cog_deg: float = 3.0  # grados, ruido del rumbo enviado (0 = sin ruido)
    # Retraso fijo que se suma a la edad de todos los mensajes. Representa el
    # retardo de recepción o un AIS que lleva un rato sin emitir. Es la variable
    # que barre el experimento 1 (sensibilidad a la edad del AIS).
    ais_delay_s: float = 0.0  # s, retraso fijo de los mensajes AIS (0 = sin retraso)

    # --- Detección ---
    # σ constante en toda la imagen: simplificación optimista, véase el
    # generador de detecciones. Debe ser > 0 porque GeoDetection lo exige.
    sigma_geo_m: float = 10.0  # m, error de georreferenciación por eje
    p_detection: float = 0.9  # probabilidad de detectar un barco visible, [0, 1]

    # --- Geometría ---
    # Huella con la proporción 16:9 del sensor (3840×2160); valor supuesto.
    footprint_width_m: float = 160.0  # m, ancho de la huella (eje este)
    footprint_height_m: float = 90.0  # m, alto de la huella (eje norte)
    # Zona algo mayor que la huella para que algunos barcos queden fuera de la
    # imagen; con estos valores, en torno al 40 % de los barcos cae dentro.
    zone_width_m: float = 240.0  # m, ancho de la zona donde se reparten barcos
    zone_height_m: float = 150.0  # m, alto de esa zona

    # --- Tiempo ---
    t_image_utc: datetime = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    def __post_init__(self) -> None:
        _exigir(self.n_vessels >= 1, f"n_vessels debe ser >= 1 (recibido: {self.n_vessels})")
        _exigir(_es_proporcion(self.frac_without_ais),
                f"frac_without_ais debe estar en [0, 1] (recibido: {self.frac_without_ais})")
        _exigir(_es_proporcion(self.frac_class_b),
                f"frac_class_b debe estar en [0, 1] (recibido: {self.frac_class_b})")
        _exigir(_finito_y_al_menos(self.sog_min_mps, 0),
                f"sog_min_mps debe ser finita y >= 0 m/s (recibido: {self.sog_min_mps})")
        _exigir(_finito_y_al_menos(self.sog_max_mps, self.sog_min_mps),
                f"sog_max_mps debe ser finita y >= sog_min_mps (recibido: {self.sog_max_mps})")
        _exigir(_finito_y_mayor_que(self.report_interval_a_s, 0),
                f"report_interval_a_s debe ser finito y > 0 s (recibido: {self.report_interval_a_s})")
        _exigir(_finito_y_mayor_que(self.report_interval_b_s, 0),
                f"report_interval_b_s debe ser finito y > 0 s (recibido: {self.report_interval_b_s})")
        _exigir(_finito_y_al_menos(self.sigma_gps_m, 0),
                f"sigma_gps_m debe ser finita y >= 0 m (recibido: {self.sigma_gps_m})")
        _exigir(_finito_y_al_menos(self.sigma_sog_mps, 0),
                f"sigma_sog_mps debe ser finita y >= 0 m/s (recibido: {self.sigma_sog_mps})")
        _exigir(_finito_y_al_menos(self.sigma_cog_deg, 0),
                f"sigma_cog_deg debe ser finita y >= 0 grados (recibido: {self.sigma_cog_deg})")
        _exigir(_finito_y_al_menos(self.ais_delay_s, 0),
                f"ais_delay_s debe ser finito y >= 0 s (recibido: {self.ais_delay_s})")
        _exigir(_finito_y_mayor_que(self.sigma_geo_m, 0),
                f"sigma_geo_m debe ser finita y > 0 m (recibido: {self.sigma_geo_m})")
        _exigir(_es_proporcion(self.p_detection),
                f"p_detection debe estar en [0, 1] (recibido: {self.p_detection})")
        _exigir(_finito_y_mayor_que(self.footprint_width_m, 0),
                f"footprint_width_m debe ser finito y > 0 m (recibido: {self.footprint_width_m})")
        _exigir(_finito_y_mayor_que(self.footprint_height_m, 0),
                f"footprint_height_m debe ser finito y > 0 m (recibido: {self.footprint_height_m})")
        _exigir(_finito_y_al_menos(self.zone_width_m, self.footprint_width_m),
                f"zone_width_m debe ser finito y >= footprint_width_m (recibido: {self.zone_width_m})")
        _exigir(_finito_y_al_menos(self.zone_height_m, self.footprint_height_m),
                f"zone_height_m debe ser finito y >= footprint_height_m (recibido: {self.zone_height_m})")
        _exigir(self.t_image_utc.utcoffset() == timedelta(0),
                f"t_image_utc debe tener zona horaria UTC (recibido: {self.t_image_utc!r})")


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
            _exigir(self.mmsi is not None and self.ais_class in {"A", "B"},
                    f"un barco con AIS necesita mmsi y ais_class 'A' o 'B' "
                    f"(vessel_id={self.vessel_id})")
        else:
            _exigir(self.mmsi is None and self.ais_class is None,
                    f"un barco sin AIS no puede tener mmsi ni ais_class "
                    f"(vessel_id={self.vessel_id})")


def footprint_from_config(config: ScenarioConfig) -> Footprint:
    """Construye la huella a partir del ancho y alto de la configuración."""
    return Footprint(east_extent_m=config.footprint_width_m,
                     north_extent_m=config.footprint_height_m)


def generate_vessels(config: ScenarioConfig, rng: np.random.Generator) -> tuple[Vessel, ...]:
    """Genera los barcos del escenario con su estado real.

    - Posiciones uniformes en la zona, centrada en el origen.
    - Velocidad uniforme en [sog_min_mps, sog_max_mps) y rumbo uniforme en [0, 360).
    - El número de barcos sin AIS y de clase B es exacto: se redondea
      N × proporción con ``round`` (redondeo bancario: los empates .5 van al par).
    - Quiénes no llevan AIS y quiénes son de clase B se decide barajando los
      índices, para que no sean siempre los primeros.
    - MMSI distintos de 9 cifras con prefijo español 224.

    El orden en que se extraen los números aleatorios es fijo: cambiarlo
    cambiaría los escenarios generados con una misma semilla.
    """
    n = config.n_vessels
    n_without_ais = round(n * config.frac_without_ais)
    n_with_ais = n - n_without_ais
    n_class_b = round(n_with_ais * config.frac_class_b)

    # Estado real de los barcos.
    xs = rng.uniform(-config.zone_width_m / 2, config.zone_width_m / 2, size=n)
    ys = rng.uniform(-config.zone_height_m / 2, config.zone_height_m / 2, size=n)
    sogs = rng.uniform(config.sog_min_mps, config.sog_max_mps, size=n)
    cogs = rng.uniform(0.0, 360.0, size=n)

    # Reparto de AIS y clases: los n_without_ais primeros índices barajados no
    # llevan AIS; de los restantes, los n_class_b primeros son de clase B.
    orden = rng.permutation(n)
    con_ais = orden[n_without_ais:]
    clase_por_barco = {int(i): ("B" if k < n_class_b else "A") for k, i in enumerate(con_ais)}

    # Un MMSI distinto para cada barco con AIS, en el mismo orden que con_ais.
    sufijos = rng.choice(MMSI_POOL, size=n_with_ais, replace=False)
    mmsi_por_barco = {int(i): MMSI_PREFIX + int(s) for i, s in zip(con_ais, sufijos)}

    barcos = []
    for i in range(n):
        lleva_ais = i in clase_por_barco
        barcos.append(Vessel(
            vessel_id=i,
            x_m=float(xs[i]),
            y_m=float(ys[i]),
            sog_mps=float(sogs[i]),
            cog_deg=float(cogs[i]),
            has_ais=lleva_ais,
            mmsi=mmsi_por_barco.get(i),  # None si no lleva AIS
            ais_class=clase_por_barco.get(i),  # None si no lleva AIS
        ))
    return tuple(barcos)


def generate_ais_messages(
    vessels: tuple[Vessel, ...], config: ScenarioConfig, rng: np.random.Generator
) -> tuple[AISMessage, ...]:
    """Genera el último mensaje AIS recibido de cada barco con AIS.

    El mensaje se construye "hacia atrás" desde el estado real en ``t_image_utc``:

    1. Edad = ``ais_delay_s`` + uniforme en [0, intervalo de emisión de su
       clase]. El retraso no extrae números aleatorios: con la misma semilla,
       cambiarlo solo envejece los mensajes (barcos, ruido y detecciones son
       idénticos).
    2. Instante del mensaje = t − edad.
    3. Posición = posición real − velocidad × edad (movimiento rectilíneo y
       uniforme) + ruido gaussiano del GPS (``sigma_gps_m`` por eje).
    4. sog y cog enviados = reales + ruido gaussiano (``sigma_sog_mps``,
       ``sigma_cog_deg``). Sin ese ruido, extrapolar el mensaje recuperaría la
       posición real exactamente y la edad no influiría en el resultado.
       El cog ruidoso se lleva a [0, 360) y el sog ruidoso se recorta a >= 0;
       a velocidades muy bajas, ese recorte sesga ligeramente el sog al alza.

    La edad que se usa en la posición es la que queda guardada en el instante
    (``datetime`` redondea a microsegundos), para que posición e instante sean
    coherentes entre sí. La verdad (``Vessel``) no se modifica. La eslora se
    deja en None de momento. Los mensajes se devuelven ordenados por mmsi.
    """
    t = config.t_image_utc
    intervalos = {"A": config.report_interval_a_s, "B": config.report_interval_b_s}

    mensajes = []
    for barco in vessels:  # en orden de vessel_id
        if not barco.has_ais:
            continue

        # 1-2. Edad e instante del mensaje. El retraso y la parte sorteada se
        # restan por separado para que el retraso quede exacto: datetime redondea
        # a microsegundos y así el redondeo solo afecta a la parte sorteada.
        edad_sorteada = rng.uniform(0.0, intervalos[barco.ais_class])
        instante = (t - timedelta(seconds=config.ais_delay_s)
                    - timedelta(seconds=float(edad_sorteada)))
        edad = (t - instante).total_seconds()  # edad tras redondear a µs

        # 3. Posición en el instante del mensaje, más ruido del GPS.
        east_velocity_mps, north_velocity_mps = compute_velocity_components(
            barco.sog_mps, barco.cog_deg)
        ruido_x, ruido_y = rng.normal(0.0, config.sigma_gps_m, size=2)
        x = barco.x_m - east_velocity_mps * edad + float(ruido_x)
        y = barco.y_m - north_velocity_mps * edad + float(ruido_y)

        # 4. Velocidad y rumbo enviados, con ruido.
        sog = max(0.0, barco.sog_mps + float(rng.normal(0.0, config.sigma_sog_mps)))
        cog = wrap_cog_deg(barco.cog_deg + float(rng.normal(0.0, config.sigma_cog_deg)))

        mensajes.append(AISMessage(
            mmsi=barco.mmsi,
            timestamp_utc=instante,
            x_m=x,
            y_m=y,
            sog_mps=sog,
            cog_deg=cog,
            ais_class=barco.ais_class,
            length_m=None,
        ))

    return tuple(sorted(mensajes, key=lambda m: m.mmsi))


def generate_detections(
    vessels: tuple[Vessel, ...], config: ScenarioConfig, rng: np.random.Generator
) -> tuple[tuple[GeoDetection, ...], dict[str, int]]:
    """Genera las detecciones de la imagen y su verdad de referencia.

    - Solo pueden detectarse los barcos dentro de la huella; cada uno se
      detecta con probabilidad ``p_detection``, de forma independiente.
    - Posición detectada = posición real + ruido gaussiano (``sigma_geo_m``
      por eje). Todas las detecciones llevan ``sigma_m = sigma_geo_m``:
      simplificación optimista, porque en vistas oblicuas el error crece con la
      distancia; la σ de cada detección la dará ``georef``.
    - Números aleatorios comunes: el sorteo de detección y el ruido se extraen
      para *todos* los barcos de la zona, en orden de ``vessel_id``, y después
      se filtran los que están dentro de la huella. Así el sorteo de cada barco
      no depende de la huella: con la misma semilla, reducir la huella solo
      quita detecciones, sin cambiar las demás.
    - El orden de las detecciones se baraja y los ``det_id`` se asignan después,
      para que ni el orden ni el identificador revelen a qué barco corresponden.

    Devuelve las detecciones y la verdad: ``det_id → vessel_id`` del barco real.
    Se guarda el ``vessel_id`` y no el mmsi para no perder la identidad de los
    barcos sin AIS; el mmsi se obtiene del ``Vessel``.
    """
    huella = footprint_from_config(config)
    n = len(vessels)

    # Sorteos para todos los barcos de la zona, sea cual sea la huella:
    # sorteo[i] decide si se detecta el barco i y ruido[i] es su error (x, y).
    sorteo = rng.random(size=n)
    ruido = rng.normal(0.0, config.sigma_geo_m, size=(n, 2))

    # Filtrado: visibles y detectados, en orden de vessel_id.
    detectados = []
    for i, barco in enumerate(vessels):
        if huella.contains(barco.x_m, barco.y_m) and sorteo[i] < config.p_detection:
            detectados.append(
                (barco.vessel_id, barco.x_m + float(ruido[i, 0]), barco.y_m + float(ruido[i, 1]))
            )

    # Barajar y numerar: det_id según la posición tras barajar.
    detecciones = []
    verdad = {}
    for k, indice in enumerate(rng.permutation(len(detectados))):
        vessel_id, x, y = detectados[int(indice)]
        det_id = f"d{k}"
        detecciones.append(GeoDetection(detection_id=det_id, x_m=x, y_m=y, sigma_m=config.sigma_geo_m))
        verdad[det_id] = vessel_id

    return tuple(detecciones), verdad


@dataclass(frozen=True)
class Scenario:
    """Escenario simulado completo: verdad, AIS recibido y detecciones de la imagen.

    ``truth`` guarda identidades (qué barco real originó cada detección), no
    categorías: decidir si un caso es "compatible" o "ambigua" es tarea del
    sistema, no un hecho del escenario. Los barcos con AIS sin detección se
    deducen comparando ``vessels`` con los valores de ``truth``.

    Atención: ``frozen=True`` es superficial. Impide reasignar campos, pero el
    ``dict`` de ``truth`` podría modificarse por dentro; no debe hacerse.
    """

    config: ScenarioConfig  # parámetros con los que se generó
    seed: int  # semilla del generador aleatorio
    footprint: Footprint  # huella de la cámara
    vessels: tuple[Vessel, ...]  # verdad: todos los barcos de la zona
    ais_messages: tuple[AISMessage, ...]  # último mensaje de cada barco con AIS
    detections: tuple[GeoDetection, ...]  # detecciones ya situadas en el plano
    truth: dict[str, int]  # det_id → vessel_id del barco real


def generate_scenario(config: ScenarioConfig, seed: int) -> Scenario:
    """Genera un escenario completo y reproducible a partir de una semilla.

    Crea un único ``np.random.Generator`` con la semilla y lo pasa, en este
    orden fijo, a la generación de barcos, de mensajes AIS y de detecciones.
    """
    rng = np.random.default_rng(seed)
    vessels = generate_vessels(config, rng)
    ais_messages = generate_ais_messages(vessels, config, rng)
    detections, truth = generate_detections(vessels, config, rng)
    return Scenario(
        config=config,
        seed=seed,
        footprint=footprint_from_config(config),
        vessels=vessels,
        ais_messages=ais_messages,
        detections=detections,
        truth=truth,
    )
