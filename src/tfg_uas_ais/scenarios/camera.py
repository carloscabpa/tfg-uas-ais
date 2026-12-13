# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Modelo de dron y cámara del simulador (capa «dron y cámara» del generador, D17).

Sirve para saber, en una simulación, dónde aparece en la imagen un barco cuya
posición se conoce, y qué telemetría (con errores) daría el dron. Lo usa la
validación de la georreferenciación (A7): barco en un punto conocido → píxel
con la telemetría verdadera → georreferenciar con la telemetría con error →
comparar con la verdad.

**Escrito sin usar georef/** (decisión del autor, 13/12). Si el simulador y
georef/ compartieran código, un error de convenio (el signo del rumbo, el
sentido del roll) se cancelaría en la ida y vuelta y la validación no lo
vería. Por eso:

- mundo → píxel usa OpenCV (``cv2.projectPoints``), una librería externa;
- píxel → agua usa NumPy con la matriz de la cámara invertida;
- la orientación se construye con los tres vectores de la cámara (derecha,
  abajo y delante) a partir del rumbo, el pitch y el roll, sin
  ``scipy.spatial.transform.Rotation``, que es lo que usa georef/.

Convenios (los mismos que georef/, comprobados por el test CAM-12):

- Plano del escenario ENU en metros: x hacia el este, y hacia el norte, z
  hacia arriba; el agua es z = 0.
- Píxel (columna, fila) en coordenadas continuas: (0, 0) es la esquina superior
  izquierda; el centro de la imagen es el punto principal; sin distorsión.
- Pitch: grados por debajo del horizonte (90° = mirando hacia abajo). Rumbo:
  grados desde el norte en sentido horario. Roll positivo: el lado derecho de
  la imagen baja.
"""

import math
from dataclasses import dataclass, fields

import cv2
import numpy as np

from tfg_uas_ais.kinematics import wrap_cog_deg

# Orden fijo de los números aleatorios de draw_reported_pose: uno por cada
# error de la telemetría (7 en total), el mismo orden que el Monte Carlo de
# georef/. No se debe cambiar: cada error recibiría otros números aleatorios y
# los resultados guardados dejarían de reproducirse.
(PITCH_COLUMN, ROLL_COLUMN, HEADING_COLUMN, HORIZONTAL_FOV_COLUMN, HEIGHT_COLUMN,
 GPS_EAST_COLUMN, GPS_NORTH_COLUMN) = range(7)
N_POSE_RANDOM_NUMBERS = 7
# Números aleatorios del error de píxel: uno por eje (columna y fila).
N_PIXEL_RANDOM_NUMBERS = 2
# grados, pitch máximo de la telemetría: mirando hacia abajo. SeaDronesSee solo
# admite valores de 0 a 90° (comprobado en sus metadatos el 12/12), así que un
# pitch con error que pase de 90° se recorta a 90° (decisión del autor, 13/12).
MAX_REPORTED_PITCH_DEG = 90.0


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


@dataclass(frozen=True)
class CameraPose:
    """Posición y orientación de la cámara, y su campo de visión.

    Sirve igual para la verdadera (dónde estaba y hacia dónde miraba de verdad)
    y para la telemetría con error (lo que dice el dron).
    """

    east_m: float  # m, posición este de la cámara en el plano del escenario
    north_m: float  # m, posición norte de la cámara en el plano del escenario
    height_m: float  # m, altura de la cámara sobre el agua (> 0)
    pitch_below_horizon_deg: float  # grados por debajo del horizonte (90 = hacia abajo)
    heading_deg: float  # grados, rumbo de la cámara, 0 = norte, sentido horario
    roll_deg: float  # grados; positivo: el lado derecho de la imagen baja
    horizontal_fov_deg: float  # grados, ángulo que abarca la imagen de lado a lado

    def __post_init__(self) -> None:
        """Comprueba que todos los valores son finitos, que la altura es > 0 y que el
        campo de visión está estrictamente entre 0 y 180°."""
        for field in fields(self):
            value = getattr(self, field.name)
            _require(math.isfinite(value), f"{field.name} debe ser finito (recibido: {value})")
        _require(self.height_m > 0, f"height_m debe ser > 0 m (recibido: {self.height_m})")
        # Una cámara pinhole no puede abarcar 180° o más: la focal saldría 0 o negativa.
        _require(0 < self.horizontal_fov_deg < 180,
                 f"horizontal_fov_deg debe estar entre 0 y 180° sin incluirlos "
                 f"(recibido: {self.horizontal_fov_deg})")


def build_camera_matrix(horizontal_fov_deg: float, image_width_px: int,
                        image_height_px: int) -> np.ndarray:
    """Matriz de la cámara K (3 × 3): la focal en la diagonal y el centro de la imagen.

    La focal sale del campo de visión: (ancho/2) / tan(campo de visión/2). Es la
    forma que espera OpenCV.
    """
    focal_px = (image_width_px / 2) / math.tan(math.radians(horizontal_fov_deg / 2))
    return np.array([[focal_px, 0.0, image_width_px / 2],
                     [0.0, focal_px, image_height_px / 2],
                     [0.0, 0.0, 1.0]])


def build_world_to_camera_rotation(pose: CameraPose) -> np.ndarray:
    """Matriz de giro (3 × 3) que pasa un vector del plano del escenario (ENU) a los
    ejes de la cámara (x a la derecha de la imagen, y hacia abajo, z hacia delante).

    Sus filas son los tres ejes de la cámara escritos en ENU:

    - delante (por donde mira): rumbo ψ y pitch θ →
      (sen ψ · cos θ, cos ψ · cos θ, −sen θ);
    - derecha, horizontal antes del roll: (cos ψ, −sen ψ, 0);
    - abajo de la imagen: delante × derecha (producto vectorial), que completa
      los ejes (con ψ = θ = 0 sale (0, 0, −1): hacia abajo).

    El roll φ gira derecha y abajo alrededor de «delante»: con φ positivo la
    derecha gana componente hacia abajo, es decir, el lado derecho baja.
    """
    heading_rad = math.radians(pose.heading_deg)
    pitch_rad = math.radians(pose.pitch_below_horizon_deg)
    roll_rad = math.radians(pose.roll_deg)
    forward_axis = np.array([math.sin(heading_rad) * math.cos(pitch_rad),
                             math.cos(heading_rad) * math.cos(pitch_rad),
                             -math.sin(pitch_rad)])
    level_right_axis = np.array([math.cos(heading_rad), -math.sin(heading_rad), 0.0])
    level_down_axis = np.cross(forward_axis, level_right_axis)
    right_axis = math.cos(roll_rad) * level_right_axis + math.sin(roll_rad) * level_down_axis
    down_axis = -math.sin(roll_rad) * level_right_axis + math.cos(roll_rad) * level_down_axis
    return np.array([right_axis, down_axis, forward_axis])


def is_inside_image(column_px: float, row_px: float, image_width_px: int,
                    image_height_px: int) -> bool:
    """True si el píxel está dentro de la imagen; el borde cuenta como dentro."""
    return 0 <= column_px <= image_width_px and 0 <= row_px <= image_height_px


def project_water_point_to_pixel(
    east_m: float, north_m: float, pose: CameraPose, *, image_width_px: int, image_height_px: int
) -> tuple[float, float] | None:
    """Píxel (columna, fila) en que se ve un punto del agua, o None si no se ve.

    None si el punto queda detrás de la cámara o fuera de la imagen. Lo de
    «detrás» se comprueba aparte porque ``cv2.projectPoints`` no lo detecta:
    proyecta igual el punto reflejado y daría un píxel falso.
    """
    world_to_camera = build_world_to_camera_rotation(pose)
    camera_position_m = np.array([pose.east_m, pose.north_m, pose.height_m])
    water_point_m = np.array([east_m, north_m, 0.0])

    # Paso 1: ¿está delante? Su coordenada «hacia delante» en los ejes de la
    # cámara tiene que ser positiva.
    point_in_camera_axes_m = world_to_camera @ (water_point_m - camera_position_m)
    if point_in_camera_axes_m[2] <= 0:
        return None

    # Paso 2: proyección con OpenCV. OpenCV describe el giro con un vector
    # (cv2.Rodrigues lo saca de la matriz) y la posición con t = −R · C, que es
    # dónde queda el origen del escenario visto desde la cámara. Sin distorsión.
    rotation_vector, _ = cv2.Rodrigues(world_to_camera)
    translation_vector = -world_to_camera @ camera_position_m
    camera_matrix = build_camera_matrix(pose.horizontal_fov_deg, image_width_px, image_height_px)
    projected_pixels, _ = cv2.projectPoints(water_point_m.reshape(1, 1, 3), rotation_vector,
                                            translation_vector, camera_matrix, None)
    column_px, row_px = (float(value) for value in projected_pixels[0, 0])

    # Paso 3: ¿cae dentro de la imagen?
    if not is_inside_image(column_px, row_px, image_width_px, image_height_px):
        return None
    return column_px, row_px


def backproject_pixel_to_water(
    column_px: float, row_px: float, pose: CameraPose, *, image_width_px: int,
    image_height_px: int
) -> tuple[float, float] | None:
    """Punto del agua (este, norte) en el plano del escenario que se ve en ese píxel,
    o None si el rayo no baja (horizontal o por encima del horizonte).

    No aplica ángulo mínimo: es la verdad del simulador, no una medida. Lanza
    ValueError si el píxel está fuera de la imagen.
    """
    _require(is_inside_image(column_px, row_px, image_width_px, image_height_px),
             f"el píxel ({column_px}, {row_px}) está fuera de la imagen de "
             f"{image_width_px} × {image_height_px} px")
    # Paso 1: el rayo en los ejes de la cámara: la matriz K invertida lleva el
    # píxel a un punto a distancia 1 delante de la cámara.
    camera_matrix = build_camera_matrix(pose.horizontal_fov_deg, image_width_px, image_height_px)
    ray_in_camera_axes = np.linalg.solve(camera_matrix, np.array([column_px, row_px, 1.0]))
    # Paso 2: el mismo rayo en el plano del escenario. La matriz de giro es
    # ortogonal: su inversa es su traspuesta.
    ray_enu = build_world_to_camera_rotation(pose).T @ ray_in_camera_axes
    if ray_enu[2] >= 0:
        return None  # horizontal o hacia arriba: nunca llega al agua
    # Paso 3: corte con el agua (z = 0) desde la cámara, a la altura de la pose:
    # altura + t · arriba = 0, es decir, t = −altura / arriba (positivo).
    distance_along_ray = -pose.height_m / ray_enu[2]
    return (float(pose.east_m + distance_along_ray * ray_enu[0]),
            float(pose.north_m + distance_along_ray * ray_enu[1]))


def compute_angle_below_horizon_deg(east_m: float, north_m: float, pose: CameraPose) -> float:
    """Ángulo (grados) con que la cámara ve un punto del agua por debajo del horizonte.

    Es atan(altura / distancia horizontal): 90° justo debajo del dron.
    """
    horizontal_distance_m = math.hypot(east_m - pose.east_m, north_m - pose.north_m)
    return math.degrees(math.atan2(pose.height_m, horizontal_distance_m))


@dataclass(frozen=True)
class SimulatedTelemetryErrorConfig:
    """Errores que se simulan en la telemetría del dron y en el píxel de la caja.

    Cada σ es la de una normal centrada en 0 que se suma al valor verdadero;
    los sesgos se suman siempre igual. Por defecto todo vale 0 (sin error):
    quien simula fija los valores de cada escenario (en la validación A7, el
    script los toma de los errores del Monte Carlo de georef/ para que no
    puedan desincronizarse).
    """

    pitch_sigma_deg: float = 0.0  # grados, error del pitch
    roll_sigma_deg: float = 0.0  # grados, error del roll
    heading_sigma_deg: float = 0.0  # grados, error del rumbo
    horizontal_fov_sigma_deg: float = 0.0  # grados, error del campo de visión
    height_sigma_m: float = 0.0  # m, error de la altura
    gps_sigma_per_axis_m: float = 0.0  # m, error del GPS en cada eje (este y norte)
    pixel_sigma_px: float = 0.0  # px, error del píxel de la caja en cada eje
    pitch_bias_deg: float = 0.0  # grados, sesgo fijo del pitch (positivo: dice que mira más abajo)
    height_bias_m: float = 0.0  # m, sesgo fijo de la altura (positivo: dice que está más alto)

    def __post_init__(self) -> None:
        """Comprueba que cada σ es finita y ≥ 0 y que los sesgos son finitos."""
        for field in fields(self):
            value = getattr(self, field.name)
            _require(math.isfinite(value), f"{field.name} debe ser finito (recibido: {value})")
            if field.name.endswith(("_sigma_deg", "_sigma_m", "_sigma_per_axis_m", "_sigma_px")):
                _require(value >= 0, f"{field.name} debe ser ≥ 0 (recibido: {value})")


def draw_reported_pose(true_pose: CameraPose, error_config: SimulatedTelemetryErrorConfig,
                       rng: np.random.Generator) -> CameraPose | None:
    """Telemetría con error: la pose que diría el dron a partir de la verdadera.

    Valor con error = verdadero + sesgo + σ · número aleatorio. El pitch se
    recorta a 90° y el rumbo se lleva a [0, 360). Devuelve None si la altura con
    error es 0 o negativa (telemetría imposible: quien llama la cuenta aparte).

    Consume siempre 7 números aleatorios (``rng.standard_normal(7)``, en el
    orden de las constantes ``*_COLUMN``), aunque una σ valga 0 o la telemetría
    sea imposible: así lo que se sortea después no se desplaza (números
    aleatorios comunes entre escenarios).
    """
    standard_normals = rng.standard_normal(N_POSE_RANDOM_NUMBERS)
    reported_height_m = (true_pose.height_m + error_config.height_bias_m
                         + error_config.height_sigma_m * standard_normals[HEIGHT_COLUMN])
    if reported_height_m <= 0:
        return None
    reported_pitch_deg = min(MAX_REPORTED_PITCH_DEG,
                             true_pose.pitch_below_horizon_deg + error_config.pitch_bias_deg
                             + error_config.pitch_sigma_deg * standard_normals[PITCH_COLUMN])
    # wrap_cog_deg lleva cualquier rumbo a [0, 360) (sirve para el de la cámara
    # igual que para el de un barco).
    reported_heading_deg = wrap_cog_deg(
        true_pose.heading_deg + error_config.heading_sigma_deg * standard_normals[HEADING_COLUMN])
    return CameraPose(
        east_m=float(true_pose.east_m
                     + error_config.gps_sigma_per_axis_m * standard_normals[GPS_EAST_COLUMN]),
        north_m=float(true_pose.north_m
                      + error_config.gps_sigma_per_axis_m * standard_normals[GPS_NORTH_COLUMN]),
        height_m=float(reported_height_m),
        pitch_below_horizon_deg=float(reported_pitch_deg),
        heading_deg=float(reported_heading_deg),
        roll_deg=float(true_pose.roll_deg
                       + error_config.roll_sigma_deg * standard_normals[ROLL_COLUMN]),
        horizontal_fov_deg=float(true_pose.horizontal_fov_deg + error_config.horizontal_fov_sigma_deg
                                 * standard_normals[HORIZONTAL_FOV_COLUMN]),
    )


def draw_reported_pixel(column_px: float, row_px: float,
                        error_config: SimulatedTelemetryErrorConfig,
                        rng: np.random.Generator) -> tuple[float, float]:
    """Píxel con error: el verdadero más σ · número aleatorio en cada eje.

    Consume siempre 2 números aleatorios, aunque la σ valga 0.
    """
    column_error_px, row_error_px = (error_config.pixel_sigma_px
                                     * rng.standard_normal(N_PIXEL_RANDOM_NUMBERS))
    return float(column_px + column_error_px), float(row_px + row_error_px)
