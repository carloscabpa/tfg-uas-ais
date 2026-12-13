# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Validación de la georreferenciación en el simulador (tarea A7).

Idea: un barco en un punto conocido del agua → píxel con la telemetría
verdadera → telemetría con error → georreferenciar con la cadena real
(``georef/frame.py``, la misma entrada que usará el híbrido) → comparar con la
verdad. Se mide el error de posición y si la σ de Monte Carlo lo cubre.

- **Parte A (rejilla):** alturas × pitch, rumbo fijo y una rejilla de píxeles
  (sin los que quedan a menos del ángulo mínimo). La verdad es el punto del
  agua que se ve en cada píxel con la telemetría verdadera, calculado con el
  modelo de cámara del simulador (``scenarios/camera.py``), escrito sin usar
  georef/. σ de altura del mar del Norte.
- **Parte B (geometrías reales):** las cajas de SeaDronesSee que georef/ sitúa
  con su telemetría tal cual (las mismas que ``georreferenciar_seadronessee``);
  esa telemetría hace de verdadera y la σ de altura es la de su sitio.

Escenarios de error simulado (decisión del autor, 13/12): S0 sin error (ida y
vuelta), S1 con las mismas σ que el Monte Carlo, S2 con el doble y 3 px de
error de píxel, S3a con un sesgo de pitch de +1,5° y S3b con uno de altura de
+4 m (los dos sobre el ruido de S1).

Las cajas de un mismo fotograma simulado comparten el error de la telemetría,
como en la realidad; por eso las coberturas llevan, además del intervalo de
Wilson, un intervalo bootstrap por fotograma, y el criterio de aprobado
(círculo, fuera de 3 σ ≤ 1,1 %) se da con ese intervalo al lado.

**La A7 es evaluación:** ningún parámetro se ajusta con estos resultados. Si
algún día se reajustan el ángulo mínimo o el umbral del 5 %, se hará con otra
semilla (decisión del autor, 13/12). Lo dice también ``parametros.json``.

Salidas (en ``runs/validacion_georef/``, carpeta no versionada): CSV de
pruebas de cada parte, resúmenes por escenario, celda, ángulo y sitio,
parámetros y tres figuras.

Uso (desde la raíz del repo): uv run --no-sync python scripts/validacion_georef.py
"""

import dataclasses
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
# Figure (y no pyplot): crea la figura sin ventana ni sistema gráfico; solo
# se guarda en ficheros.
from matplotlib.figure import Figure

import georreferenciar_seadronessee as georef_script
from tfg_uas_ais.datamodel import Detection, FrameMeta
from tfg_uas_ais.evaluation.georef_validation import (
    SIGMA_MULTIPLES,
    STATUS_IMPOSSIBLE_TELEMETRY,
    STATUS_REJECTED_MIN_ANGLE,
    STATUS_SITUATED,
    STATUS_UNRELIABLE,
    compute_expected_coverage,
    compute_mahalanobis_distance,
    decompose_error_along_ray,
    summarize_trials,
)
from tfg_uas_ais.georef.frame import GeoreferencedFrame, georeference_frame
from tfg_uas_ais.georef.projection import CameraConfig, GeorefConfig, compute_reference_pixel
from tfg_uas_ais.georef.uncertainty import GeorefErrorConfig
from tfg_uas_ais.ingest.seadronessee import (
    HEIGHT_SIGMA_BY_SITE,
    LAKE_CONSTANCE_SITE,
    NORTH_SEA_SITE,
    parse_frame_meta,
    read_vessel_boxes,
    select_usable_images,
)
from tfg_uas_ais.kinematics import wrap_cog_deg
from tfg_uas_ais.scenarios.camera import (
    CameraPose,
    SimulatedTelemetryErrorConfig,
    backproject_pixel_to_water,
    compute_angle_below_horizon_deg,
    draw_reported_pixel,
    draw_reported_pose,
    project_water_point_to_pixel,
)

# --- Parámetros ----------------------------------------------------------------------

# Semilla de la validación. Cualquier valor fijo vale: es la que da los números
# de la memoria. Es de evaluación: no se usa para ajustar nada (ver EVALUATION_NOTE).
SEED = 20261307
EVALUATION_NOTE = (
    "La validación A7 es evaluación: ningún parámetro se ha ajustado con esta semilla. Si "
    "algún día se reajustan el ángulo mínimo o el umbral del 5 % de muestras rechazadas, se "
    "hará con otra semilla (de calibración) y esta se reservará para evaluar (decisión del "
    "autor, 13/12).")
OUTPUT_DIR = Path("runs/validacion_georef")

# Flujos de números aleatorios: cada uso tiene el suyo, para que no se mezclen.
ERROR_STREAM = 0  # error simulado de la telemetría y del píxel
MONTE_CARLO_STREAM = 1  # Monte Carlo de georef/
BOOTSTRAP_STREAM = 2  # remuestreos de los intervalos bootstrap
# Código de cada parte en la semilla de un fotograma.
GRID_PART_CODE = 0
REAL_PART_CODE = 1

# Posición geográfica ficticia de los fotogramas simulados: georef/ no usa la
# latitud ni la longitud (trabaja en el plano local), pero FrameMeta las pide.
# Se pone la de la zona del mar del Norte de SeaDronesSee.
SIMULATED_LATITUDE_DEG = 53.72
SIMULATED_LONGITUDE_DEG = 7.16
# Instante ficticio de los fotogramas simulados (FrameMeta lo pide; aquí no importa).
SIMULATED_TIMESTAMP_UTC = datetime(2026, 12, 13, tzinfo=timezone.utc)
# Modelo de dron que se escribe en los fotogramas simulados.
SIMULATED_DRONE = "simulado"
# Campo de visión verdadero de la cámara: el calibrado (D22), el mismo que
# CameraConfig por defecto. La telemetría con error lo perturba.
TRUE_HORIZONTAL_FOV_DEG = CameraConfig().horizontal_fov_deg
# px, tolerancia de la comprobación con OpenCV: la ida píxel → agua y la vuelta
# agua → píxel del simulador deben devolver el mismo píxel salvo redondeos.
PIXEL_CHECK_TOLERANCE_PX = 1e-6


@dataclass(frozen=True)
class ErrorScenario:
    """Un escenario de error simulado: factor de las σ del Monte Carlo y sesgos."""

    name: str  # nombre corto (S0, S1…), el que sale en los CSV
    sigma_factor: float  # multiplica las σ del Monte Carlo (0 = sin ruido)
    pixel_sigma_px: float  # px, σ del error del píxel en cada eje
    pitch_bias_deg: float = 0.0  # grados, sesgo fijo del pitch
    height_bias_m: float = 0.0  # m, sesgo fijo de la altura

    @property
    def is_deterministic(self) -> bool:
        """True si no hay nada aleatorio en el error simulado: basta 1 repetición."""
        return self.sigma_factor == 0 and self.pixel_sigma_px == 0


# Escenarios (decisión del autor, 13/12).
ERROR_SCENARIOS = (
    ErrorScenario("S0", sigma_factor=0.0, pixel_sigma_px=0.0),  # sin error: ida y vuelta
    ErrorScenario("S1", sigma_factor=1.0, pixel_sigma_px=0.0),  # las σ del Monte Carlo
    # El doble de las σ y 3 px de error de píxel por eje (supuesto nuestro hasta
    # calibrar el detector con SeaDronesSee).
    ErrorScenario("S2", sigma_factor=2.0, pixel_sigma_px=3.0),
    # Sesgo de pitch de +1,5° (una σ del pitch) sobre el ruido de S1.
    ErrorScenario("S3a", sigma_factor=1.0, pixel_sigma_px=0.0, pitch_bias_deg=1.5),
    # Sesgo de altura de +4 m (una σ de la altura en el mar del Norte) sobre el ruido de S1.
    ErrorScenario("S3b", sigma_factor=1.0, pixel_sigma_px=0.0, height_bias_m=4.0),
)


@dataclass(frozen=True)
class ValidationConfig:
    """Parámetros de la validación A7 (los valores son decisiones del autor del 13/12
    salvo donde se dice otra cosa)."""

    heights_m: tuple[float, ...] = (10.0, 20.0, 40.0, 60.0, 100.0)  # m, alturas de la rejilla
    pitches_deg: tuple[float, ...] = (10.0, 20.0, 36.0, 50.0, 70.0, 90.0)  # grados bajo el horizonte
    # grados, rumbo fijo de la rejilla. Supuesto nuestro: cualquiera vale; 30° evita
    # que la vista quede alineada con los ejes este y norte.
    heading_deg: float = 30.0
    grid_columns: int = 9  # columnas de la rejilla de píxeles (supuesto nuestro)
    grid_rows: int = 7  # filas de la rejilla de píxeles (supuesto nuestro)
    # px, distancia mínima de la rejilla al borde: 20 px son más de 6 veces los
    # 3 px de error de píxel de S2, para que el píxel con error no salga de la imagen.
    grid_margin_px: float = 20.0
    grid_repetitions: int = 100  # repeticiones por celda y escenario (parte A)
    real_repetitions: int = 20  # repeticiones por imagen y escenario (parte B)
    # grados, límites de los intervalos de ángulo bajo el horizonte de los resúmenes.
    # Supuesto nuestro: más estrechos cerca del horizonte, donde el error crece deprisa.
    angle_bin_edges_deg: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0)
    # m, si la verdad está a menos de esto del punto bajo el dron no hay dirección
    # del rayo y se usa el rumbo de la cámara. Supuesto nuestro (decisión del autor).
    nadir_radius_m: float = 1.0
    # Remuestreos de cada intervalo bootstrap: con 2.000, los percentiles 2,5 y
    # 97,5 se estiman con 50 valores en cada cola (supuesto nuestro, suficiente).
    n_bootstrap_resamples: int = 2000
    seed: int = SEED


@dataclass(frozen=True)
class Trial:
    """Una caja que se va a georreferenciar: su píxel verdadero y su verdad."""

    detection_id: str
    column_px: float  # px, píxel verdadero (centro del borde inferior de la caja)
    row_px: float
    true_east_m: float  # m, posición verdadera en el plano del escenario
    true_north_m: float
    angle_below_horizon_deg: float  # grados, ángulo verdadero del rayo


@dataclass(frozen=True)
class RealFrame:
    """Una imagen de SeaDronesSee para la parte B, con su telemetría como verdadera."""

    image_id: int
    frame: FrameMeta  # telemetría tal cual (con el sitio y su σ de altura)
    true_pose: CameraPose
    trials: tuple[Trial, ...]


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


# --- Preparación --------------------------------------------------------------------------


def make_rng(seed: int, stream: int, *keys: int) -> np.random.Generator:
    """Generador propio de un fotograma o de un resumen: semilla, flujo y claves.

    Las claves (parte, celda, repetición…) identifican el fotograma, no su
    posición en el bucle: el resultado de uno no cambia si se quitan o reordenan
    otros. Los escenarios no forman parte de la clave: S1, S2, S3a y S3b reciben
    los mismos números aleatorios (números aleatorios comunes).
    """
    return np.random.default_rng([seed, stream, *keys])


def make_selection_rng(image_id: int) -> np.random.Generator:
    """El rng con que georreferenciar_seadronessee sitúa cada imagen (para elegir las
    mismas cajas en la parte B)."""
    return georef_script.make_frame_rng(georef_script.SEED, image_id)


def build_simulated_error_config(error_config: GeorefErrorConfig, height_sigma_m: float,
                                 scenario: ErrorScenario) -> SimulatedTelemetryErrorConfig:
    """Errores simulados de un escenario: las σ del Monte Carlo × el factor, más sus sesgos.

    Se toman de GeorefErrorConfig para que S1 no pueda desincronizarse del
    Monte Carlo. La σ de la altura es la del sitio (``height_sigma_m``).
    """
    factor = scenario.sigma_factor
    return SimulatedTelemetryErrorConfig(
        pitch_sigma_deg=factor * error_config.pitch_sigma_deg,
        roll_sigma_deg=factor * error_config.roll_sigma_deg,
        heading_sigma_deg=factor * error_config.heading_sigma_deg,
        horizontal_fov_sigma_deg=factor * error_config.horizontal_fov_sigma_deg,
        height_sigma_m=factor * height_sigma_m,
        gps_sigma_per_axis_m=factor * error_config.gps_sigma_per_axis_m,
        pixel_sigma_px=scenario.pixel_sigma_px,
        pitch_bias_deg=scenario.pitch_bias_deg,
        height_bias_m=scenario.height_bias_m,
    )


def build_pixel_grid(n_columns: int, n_rows: int, margin_px: float, *, image_width_px: int,
                     image_height_px: int) -> list[tuple[float, float]]:
    """Rejilla regular de píxeles, a ``margin_px`` o más de los bordes, fila a fila."""
    columns_px = np.linspace(margin_px, image_width_px - margin_px, n_columns)
    rows_px = np.linspace(margin_px, image_height_px - margin_px, n_rows)
    return [(float(column_px), float(row_px)) for row_px in rows_px for column_px in columns_px]


def build_trial(detection_id: str, column_px: float, row_px: float, true_pose: CameraPose, *,
                image_width_px: int, image_height_px: int) -> Trial | None:
    """La verdad de un píxel con la telemetría verdadera (None si mira por encima del horizonte).

    Comprueba además con OpenCV que el punto vuelve al mismo píxel: así las dos
    direcciones del simulador se vigilan entre sí también durante la ejecución.
    """
    image_size = dict(image_width_px=image_width_px, image_height_px=image_height_px)
    true_point_m = backproject_pixel_to_water(column_px, row_px, true_pose, **image_size)
    if true_point_m is None:
        return None
    reprojected_px = project_water_point_to_pixel(*true_point_m, true_pose, **image_size)
    if reprojected_px is None:
        # Solo se admite en el borde: una caja con el borde inferior justo en la
        # última fila (2160) vuelve, por redondeo, a 2160,000…1 y la proyección la
        # da por fuera. Ahí no se puede comparar el píxel.
        is_on_border = (min(column_px, image_width_px - column_px, row_px,
                            image_height_px - row_px) <= PIXEL_CHECK_TOLERANCE_PX)
        _require(is_on_border, f"la vuelta del píxel ({column_px}, {row_px}) cae fuera de la "
                               "imagen y el píxel no está en el borde")
    else:
        _require(math.hypot(reprojected_px[0] - column_px, reprojected_px[1] - row_px)
                 <= PIXEL_CHECK_TOLERANCE_PX,
                 f"la ida y vuelta del simulador no devuelve el píxel ({column_px}, {row_px}): "
                 f"{reprojected_px}")
    return Trial(detection_id=detection_id, column_px=column_px, row_px=row_px,
                 true_east_m=true_point_m[0], true_north_m=true_point_m[1],
                 angle_below_horizon_deg=compute_angle_below_horizon_deg(*true_point_m, true_pose))


def build_grid_trials(true_pose: CameraPose, pixels: list[tuple[float, float]],
                      min_angle_deg: float, *, image_width_px: int,
                      image_height_px: int) -> list[Trial]:
    """Pruebas de una celda: los píxeles cuyo rayo verdadero baja al menos el ángulo mínimo.

    El identificador de cada prueba es el número del píxel en la rejilla, que no
    cambia aunque se quiten otros.
    """
    trials = []
    for pixel_index, (column_px, row_px) in enumerate(pixels):
        trial = build_trial(f"px{pixel_index:02d}", column_px, row_px, true_pose,
                            image_width_px=image_width_px, image_height_px=image_height_px)
        if trial is not None and trial.angle_below_horizon_deg >= min_angle_deg:
            trials.append(trial)
    return trials


def compute_ray_azimuth_deg(true_east_m: float, true_north_m: float, true_pose: CameraPose, *,
                            nadir_radius_m: float) -> float:
    """Rumbo (grados, 0 = norte, horario) de la línea dron → punto verdadero.

    Junto al punto bajo el dron (a menos de ``nadir_radius_m``) esa línea no
    tiene dirección y se usa el rumbo de la cámara.
    """
    east_offset_m = true_east_m - true_pose.east_m
    north_offset_m = true_north_m - true_pose.north_m
    if math.hypot(east_offset_m, north_offset_m) < nadir_radius_m:
        return true_pose.heading_deg
    # Rumbo náutico: atan2(este, norte), llevado a [0, 360).
    return wrap_cog_deg(math.degrees(math.atan2(east_offset_m, north_offset_m)))


def assign_angle_bin(angle_deg: float, bin_edges_deg: tuple[float, ...]) -> str:
    """Etiqueta del intervalo de ángulo («5-10»…): incluye su límite inferior y el
    último incluye también el superior. ValueError si queda fuera de todos."""
    _require(bin_edges_deg[0] <= angle_deg <= bin_edges_deg[-1],
             f"el ángulo {angle_deg}° queda fuera de los intervalos {bin_edges_deg}")
    for lower_deg, upper_deg in zip(bin_edges_deg[:-1], bin_edges_deg[1:]):
        if angle_deg < upper_deg or upper_deg == bin_edges_deg[-1]:
            return f"{lower_deg:g}-{upper_deg:g}"
    raise AssertionError("inalcanzable")  # el _require de arriba lo impide


def list_angle_bins(bin_edges_deg: tuple[float, ...]) -> list[str]:
    """Etiquetas de todos los intervalos de ángulo, en orden."""
    return [f"{lower_deg:g}-{upper_deg:g}"
            for lower_deg, upper_deg in zip(bin_edges_deg[:-1], bin_edges_deg[1:])]


# --- Un fotograma simulado ----------------------------------------------------------------


def decide_status(georeferenced_frame: GeoreferencedFrame, detection_id: str) -> str:
    """Estado de una caja según el grupo en que la dejó ``georeference_frame``."""
    if detection_id in georeferenced_frame.rejected_by_min_angle_ids:
        return STATUS_REJECTED_MIN_ANGLE
    if detection_id in georeferenced_frame.unreliable_ids:
        return STATUS_UNRELIABLE
    return STATUS_SITUATED


def build_trial_row(trial: Trial, *, status: str, true_pose: CameraPose,
                    reported_pose: CameraPose | None, estimate, nadir_radius_m: float,
                    angle_bin_edges_deg: tuple[float, ...], base_columns: dict) -> dict:
    """Fila de una prueba: su verdad, su estado y, si tiene estimación, su error."""
    row = {**base_columns,
           "detection_id": trial.detection_id,
           "angle_below_horizon_deg": trial.angle_below_horizon_deg,
           "angle_bin": assign_angle_bin(trial.angle_below_horizon_deg, angle_bin_edges_deg),
           "true_east_m": trial.true_east_m, "true_north_m": trial.true_north_m,
           "reported_height_m": None if reported_pose is None else reported_pose.height_m,
           "reported_pitch_deg": (None if reported_pose is None
                                  else reported_pose.pitch_below_horizon_deg),
           "status": status}
    error_columns = ("error_east_m", "error_north_m", "error_m", "along_ray_error_m",
                     "across_ray_error_m", "sigma_m", "minor_sigma_m", "normalized_error",
                     "mahalanobis_distance", "rejected_fraction")
    if estimate is None:
        row.update(dict.fromkeys(error_columns))
        return row
    # georef/ da el punto respecto a donde el GPS dice que está el dron; en el
    # plano del escenario es esa posición más el punto.
    error_east_m = reported_pose.east_m + estimate.x_m - trial.true_east_m
    error_north_m = reported_pose.north_m + estimate.y_m - trial.true_north_m
    error_m = math.hypot(error_east_m, error_north_m)
    along_ray_error_m, across_ray_error_m = decompose_error_along_ray(
        error_east_m, error_north_m,
        compute_ray_azimuth_deg(trial.true_east_m, trial.true_north_m, true_pose,
                                nadir_radius_m=nadir_radius_m))
    has_sigma = math.isfinite(estimate.sigma_m) and estimate.sigma_m > 0
    row.update({
        "error_east_m": error_east_m, "error_north_m": error_north_m, "error_m": error_m,
        "along_ray_error_m": along_ray_error_m, "across_ray_error_m": across_ray_error_m,
        "sigma_m": estimate.sigma_m, "minor_sigma_m": estimate.minor_sigma_m,
        # Error en número de σ con el círculo de la correlación (σ = √λ_max).
        "normalized_error": error_m / estimate.sigma_m if has_sigma else math.nan,
        "mahalanobis_distance": compute_mahalanobis_distance(
            error_east_m, error_north_m, estimate.east_variance_m2, estimate.north_variance_m2,
            estimate.east_north_covariance_m2),
        "rejected_fraction": estimate.rejected_fraction,
    })
    return row


def run_synthetic_frame(*, true_pose: CameraPose, trials: list[Trial],
                        simulated_errors: SimulatedTelemetryErrorConfig, height_sigma_m: float,
                        site: str, frame_key: str, georef_config: GeorefConfig,
                        error_config: GeorefErrorConfig, error_rng: np.random.Generator,
                        monte_carlo_rng: np.random.Generator, nadir_radius_m: float,
                        angle_bin_edges_deg: tuple[float, ...], extra_columns: dict) -> list[dict]:
    """Georreferencia las cajas de un fotograma simulado y devuelve una fila por caja.

    1. Telemetría con error (una para todo el fotograma; si es imposible, todas
       las cajas quedan como telemetría imposible).
    2. Píxel con error de cada caja (recortado a la imagen: con el margen de la
       rejilla, en la práctica nunca hace falta).
    3. ``georeference_frame`` con la telemetría con error, como con datos reales.
    4. Error de cada caja frente a su verdad.
    """
    camera_size = CameraConfig()
    base_columns = {**extra_columns, "site": site, "frame_key": frame_key}
    row_arguments = dict(true_pose=true_pose, nadir_radius_m=nadir_radius_m,
                         angle_bin_edges_deg=angle_bin_edges_deg, base_columns=base_columns)

    # Paso 1: lo que diría el dron.
    reported_pose = draw_reported_pose(true_pose, simulated_errors, error_rng)
    if reported_pose is None:
        return [build_trial_row(trial, status=STATUS_IMPOSSIBLE_TELEMETRY, reported_pose=None,
                                estimate=None, **row_arguments) for trial in trials]

    # Paso 2: cajas con el píxel con error (solo importa el centro del borde inferior).
    detections = []
    for trial in trials:
        column_px, row_px = draw_reported_pixel(trial.column_px, trial.row_px, simulated_errors,
                                                error_rng)
        column_px = float(np.clip(column_px, 0, camera_size.image_width_px))
        row_px = float(np.clip(row_px, 0, camera_size.image_height_px))
        # Caja de 20 × 10 px con ese centro del borde inferior (el tamaño no importa:
        # georef/ solo usa ese punto).
        detections.append(Detection(detection_id=trial.detection_id, frame_id=frame_key,
                                    left_px=column_px - 10.0, top_px=row_px - 10.0,
                                    right_px=column_px + 10.0, bottom_px=row_px,
                                    confidence=None))

    # Paso 3: georreferenciar con la telemetría con error.
    frame = FrameMeta(frame_id=frame_key, timestamp_utc=SIMULATED_TIMESTAMP_UTC,
                      latitude_deg=SIMULATED_LATITUDE_DEG, longitude_deg=SIMULATED_LONGITUDE_DEG,
                      camera_height_m=reported_pose.height_m, height_sigma_m=height_sigma_m,
                      pitch_below_horizon_deg=reported_pose.pitch_below_horizon_deg,
                      heading_deg=reported_pose.heading_deg, roll_deg=reported_pose.roll_deg,
                      drone=SIMULATED_DRONE, site=site)
    georeferenced_frame = georeference_frame(
        frame, detections,
        camera=dataclasses.replace(camera_size,
                                   horizontal_fov_deg=reported_pose.horizontal_fov_deg),
        georef_config=georef_config, error_config=error_config, rng=monte_carlo_rng)

    # Paso 4: una fila por caja.
    return [build_trial_row(
        trial, status=decide_status(georeferenced_frame, trial.detection_id),
        reported_pose=reported_pose,
        estimate=georeferenced_frame.estimate_by_detection_id.get(trial.detection_id),
        **row_arguments) for trial in trials]


# --- Partes A y B ---------------------------------------------------------------------------


def run_grid_part(config: ValidationConfig, scenarios=ERROR_SCENARIOS,
                  error_config: GeorefErrorConfig = GeorefErrorConfig(),
                  georef_config: GeorefConfig = GeorefConfig()) -> list[dict]:
    """Parte A: cada celda (altura, pitch) × escenario × repetición es un fotograma."""
    camera_size = CameraConfig()
    image_size = dict(image_width_px=camera_size.image_width_px,
                      image_height_px=camera_size.image_height_px)
    pixels = build_pixel_grid(config.grid_columns, config.grid_rows, config.grid_margin_px,
                              **image_size)
    height_sigma_m = HEIGHT_SIGMA_BY_SITE[NORTH_SEA_SITE]
    rows = []
    for height_m in config.heights_m:
        for pitch_deg in config.pitches_deg:
            true_pose = CameraPose(east_m=0.0, north_m=0.0, height_m=height_m,
                                   pitch_below_horizon_deg=pitch_deg,
                                   heading_deg=config.heading_deg, roll_deg=0.0,
                                   horizontal_fov_deg=TRUE_HORIZONTAL_FOV_DEG)
            trials = build_grid_trials(true_pose, pixels,
                                       georef_config.min_angle_below_horizon_deg, **image_size)
            # Claves enteras de la celda para la semilla (centímetros y centésimas de grado).
            cell_keys = (round(height_m * 100), round(pitch_deg * 100))
            for scenario in scenarios:
                simulated_errors = build_simulated_error_config(error_config, height_sigma_m,
                                                                scenario)
                n_repetitions = 1 if scenario.is_deterministic else config.grid_repetitions
                for repetition in range(n_repetitions):
                    rows.extend(run_synthetic_frame(
                        true_pose=true_pose, trials=trials, simulated_errors=simulated_errors,
                        height_sigma_m=height_sigma_m, site=NORTH_SEA_SITE,
                        frame_key=f"A-h{height_m:g}-p{pitch_deg:g}-{scenario.name}-r{repetition}",
                        georef_config=georef_config, error_config=error_config,
                        error_rng=make_rng(config.seed, ERROR_STREAM, GRID_PART_CODE,
                                           *cell_keys, repetition),
                        monte_carlo_rng=make_rng(config.seed, MONTE_CARLO_STREAM,
                                                 GRID_PART_CODE, *cell_keys, repetition),
                        nadir_radius_m=config.nadir_radius_m,
                        angle_bin_edges_deg=config.angle_bin_edges_deg,
                        extra_columns={"part": "A", "scenario": scenario.name,
                                       "cell_height_m": height_m, "cell_pitch_deg": pitch_deg,
                                       "repetition": repetition}))
    return rows


def select_real_frames(coco: dict, config: ValidationConfig,
                       georef_config: GeorefConfig = GeorefConfig()) -> list[RealFrame]:
    """Imágenes de la parte B: las cajas que georef/ sitúa con la telemetría tal cual.

    Se georreferencia cada imagen con el mismo rng que georreferenciar_seadronessee,
    así que son las mismas cajas situadas (1.510 en la validación completa). La
    verdad de cada caja sale de la vuelta del simulador, no de georef/.
    """
    camera_size = CameraConfig()
    image_size = dict(image_width_px=camera_size.image_width_px,
                      image_height_px=camera_size.image_height_px)
    usable_images, _ = select_usable_images(coco["images"])
    real_frames = []
    for image in usable_images:
        frame = parse_frame_meta(image)
        boxes = read_vessel_boxes(coco, image)
        georeferenced_frame = georeference_frame(
            frame, boxes, camera=camera_size, georef_config=georef_config,
            error_config=GeorefErrorConfig(), rng=make_selection_rng(image["id"]))
        situated_ids = {detection.detection_id for detection in georeferenced_frame.detections}
        true_pose = CameraPose(east_m=0.0, north_m=0.0, height_m=frame.camera_height_m,
                               pitch_below_horizon_deg=frame.pitch_below_horizon_deg,
                               heading_deg=frame.heading_deg, roll_deg=frame.roll_deg,
                               horizontal_fov_deg=TRUE_HORIZONTAL_FOV_DEG)
        trials = []
        for box in boxes:
            if box.detection_id not in situated_ids:
                continue
            column_px, row_px = compute_reference_pixel(box.left_px, box.top_px, box.right_px,
                                                        box.bottom_px)
            trial = build_trial(box.detection_id, column_px, row_px, true_pose, **image_size)
            _require(trial is not None,
                     f"la caja {box.detection_id} está situada por georef/ pero el simulador "
                     "dice que mira por encima del horizonte")
            trials.append(trial)
        if trials:
            real_frames.append(RealFrame(image_id=image["id"], frame=frame, true_pose=true_pose,
                                         trials=tuple(trials)))
    return real_frames


def run_real_geometry_part(real_frames: list[RealFrame], config: ValidationConfig,
                           scenarios=ERROR_SCENARIOS,
                           error_config: GeorefErrorConfig = GeorefErrorConfig(),
                           georef_config: GeorefConfig = GeorefConfig()) -> list[dict]:
    """Parte B: cada imagen × escenario × repetición es un fotograma simulado."""
    rows = []
    for real_frame in real_frames:
        frame = real_frame.frame
        for scenario in scenarios:
            simulated_errors = build_simulated_error_config(error_config, frame.height_sigma_m,
                                                            scenario)
            n_repetitions = 1 if scenario.is_deterministic else config.real_repetitions
            for repetition in range(n_repetitions):
                rows.extend(run_synthetic_frame(
                    true_pose=real_frame.true_pose, trials=list(real_frame.trials),
                    simulated_errors=simulated_errors, height_sigma_m=frame.height_sigma_m,
                    site=frame.site,
                    frame_key=f"B-{frame.frame_id}-{scenario.name}-r{repetition}",
                    georef_config=georef_config, error_config=error_config,
                    error_rng=make_rng(config.seed, ERROR_STREAM, REAL_PART_CODE,
                                       real_frame.image_id, repetition),
                    monte_carlo_rng=make_rng(config.seed, MONTE_CARLO_STREAM, REAL_PART_CODE,
                                             real_frame.image_id, repetition),
                    nadir_radius_m=config.nadir_radius_m,
                    angle_bin_edges_deg=config.angle_bin_edges_deg,
                    extra_columns={"part": "B", "scenario": scenario.name,
                                   "cell_height_m": frame.camera_height_m,
                                   "cell_pitch_deg": frame.pitch_below_horizon_deg,
                                   "repetition": repetition}))
    return rows


# --- Resúmenes ------------------------------------------------------------------------------


def summarize_groups(rows: list[dict], group_columns: tuple[str, ...], group_keys: list[tuple],
                     config: ValidationConfig, table_code: int) -> list[dict]:
    """Una fila de resumen por grupo (en el orden de ``group_keys``).

    Cada grupo son las filas cuyos valores en ``group_columns`` coinciden con su
    clave. El bootstrap de cada grupo tiene su propio rng (tabla y número de grupo).
    """
    rows_by_group_key = {}
    for row in rows:
        rows_by_group_key.setdefault(tuple(row[column] for column in group_columns),
                                     []).append(row)
    summary_rows = []
    for group_index, group_key in enumerate(group_keys):
        summary = dict(zip(group_columns, group_key))
        summary.update(summarize_trials(
            rows_by_group_key.get(group_key, []),
            rng=make_rng(config.seed, BOOTSTRAP_STREAM, table_code, group_index),
            n_resamples=config.n_bootstrap_resamples))
        summary_rows.append(summary)
    return summary_rows


# --- Figuras --------------------------------------------------------------------------------

# Colores de la paleta Okabe-Ito (Okabe e Ito, 2008), que distinguen también las
# personas con daltonismo: uno por altura de la rejilla y uno por múltiplo de σ.
HEIGHT_COLORS = ("#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00")
SIGMA_MULTIPLE_COLORS = {1: "#56B4E9", 2: "#0072B2", 3: "#D55E00"}
# Puntos que se dibujan como mucho en la figura de σ frente al error, por parte
# (con más, la nube se vuelve una mancha y el PDF pesa mucho). Supuesto nuestro.
MAX_SCATTER_POINTS = 20_000


def style_panel(panel) -> None:
    """Estilo común de los paneles (el de las figuras de georreferenciar_seadronessee)."""
    panel.grid(color=georef_script.GRID_COLOR, linewidth=0.8)
    panel.set_axisbelow(True)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_color(georef_script.AXIS_COLOR)
    panel.tick_params(colors=georef_script.SECONDARY_TEXT_COLOR, labelsize=9)


def save_figure(figure: Figure, path_without_suffix: Path) -> None:
    """Guarda la figura en PNG y PDF."""
    figure.savefig(path_without_suffix.with_suffix(".png"), dpi=georef_script.PNG_DPI)
    figure.savefig(path_without_suffix.with_suffix(".pdf"))


def draw_error_vs_angle(grid_rows: list[dict], config: ValidationConfig,
                        path_without_suffix: Path) -> None:
    """Error mediano (S1, parte A, cajas situadas) frente al ángulo del rayo, por altura."""
    # Tamaños, grosores, tamaños de letra y posiciones elegidos a ojo (decisión
    # nuestra) para que la figura se lea bien en la memoria; no afectan a los datos.
    figure = Figure(figsize=(7.5, 5.0))
    panel = figure.subplots()
    bin_labels = list_angle_bins(config.angle_bin_edges_deg)
    bin_middles_deg = [(lower + upper) / 2 for lower, upper in
                       zip(config.angle_bin_edges_deg[:-1], config.angle_bin_edges_deg[1:])]
    for height_m, color in zip(config.heights_m, HEIGHT_COLORS):
        middles_deg, medians_m = [], []
        for bin_label, middle_deg in zip(bin_labels, bin_middles_deg):
            errors_m = [row["error_m"] for row in grid_rows
                        if row["scenario"] == "S1" and row["status"] == STATUS_SITUATED
                        and row["cell_height_m"] == height_m and row["angle_bin"] == bin_label]
            if errors_m:
                middles_deg.append(middle_deg)
                medians_m.append(float(np.median(errors_m)))
        panel.plot(middles_deg, medians_m, color=color, marker="o", markersize=4,
                   linewidth=1.5, label=f"{height_m:g} m")
    panel.set_yscale("log")
    panel.set_xlabel("Ángulo del rayo bajo el horizonte (°, centro del intervalo)",
                     color=georef_script.SECONDARY_TEXT_COLOR)
    panel.set_ylabel("Error mediano de posición (m)", color=georef_script.SECONDARY_TEXT_COLOR)
    style_panel(panel)
    panel.legend(frameon=False, fontsize=9, title="Altura", title_fontsize=9)
    figure.suptitle("Error de la georreferenciación frente al ángulo (simulador, S1)",
                    fontsize=11, color=georef_script.TEXT_COLOR)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(figure, path_without_suffix)


def draw_coverage(scenario_summaries: list[dict], path_without_suffix: Path) -> None:
    """Cobertura dentro de 1, 2 y 3 σ por escenario (círculo y Mahalanobis, partes A y B),
    con su intervalo bootstrap y la referencia de la normal en dos ejes."""
    # Tamaños, desplazamientos y posiciones elegidos a ojo (decisión nuestra); no
    # afectan a los datos.
    figure = Figure(figsize=(9.0, 6.5))
    panels = figure.subplots(2, 2, sharey=True)
    scenario_names = [scenario.name for scenario in ERROR_SCENARIOS]
    for row_index, part in enumerate(("A", "B")):
        for column_index, (method, method_label) in enumerate(
                (("circle", "Círculo (σ = √λ_max)"), ("mahalanobis", "Mahalanobis"))):
            panel = panels[row_index][column_index]
            part_summaries = [summary for summary in scenario_summaries if summary["part"] == part]
            for sigma_multiple in SIGMA_MULTIPLES:
                offset = (sigma_multiple - 2) * 0.2
                prefix = f"{method}_within_{sigma_multiple}sigma"
                for scenario_index, summary in enumerate(part_summaries):
                    if summary[prefix] is None:
                        continue
                    low = summary[prefix + "_bootstrap_low"]
                    high = summary[prefix + "_bootstrap_high"]
                    error_bar = (None if low is None else
                                 [[100 * (summary[prefix] - low)], [100 * (high - summary[prefix])]])
                    panel.errorbar(scenario_index + offset, 100 * summary[prefix], yerr=error_bar,
                                   color=SIGMA_MULTIPLE_COLORS[sigma_multiple], marker="o",
                                   markersize=4, capsize=2, linewidth=1,
                                   label=f"{sigma_multiple} σ" if scenario_index == 0 else None)
                panel.axhline(100 * compute_expected_coverage(sigma_multiple),
                              color=SIGMA_MULTIPLE_COLORS[sigma_multiple], linestyle="--",
                              linewidth=0.8)
            panel.set_xticks(range(len(scenario_names)), scenario_names)
            panel.set_title(f"Parte {part} · {method_label}", fontsize=10,
                            color=georef_script.TEXT_COLOR)
            style_panel(panel)
            if column_index == 0:
                panel.set_ylabel("Errores dentro de k σ (%)",
                                 color=georef_script.SECONDARY_TEXT_COLOR)
    panels[0][0].legend(frameon=False, fontsize=9, loc="lower left")
    figure.suptitle("Cobertura de la σ de Monte Carlo (líneas discontinuas: normal en dos ejes)",
                    fontsize=11, color=georef_script.TEXT_COLOR)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(figure, path_without_suffix)


def draw_sigma_vs_error(rows_by_part: dict[str, list[dict]], seed: int,
                        path_without_suffix: Path) -> None:
    """σ de Monte Carlo frente al error real (S1, cajas situadas), en escala logarítmica,
    con las rectas error = 1, 2 y 3 σ."""
    # Tamaños, transparencia y posiciones elegidos a ojo (decisión nuestra); no
    # afectan a los datos.
    figure = Figure(figsize=(9.0, 4.5))
    panels = figure.subplots(1, 2, sharex=True, sharey=True)
    for panel, (part, rows) in zip(panels, rows_by_part.items()):
        situated_rows = [row for row in rows
                         if row["scenario"] == "S1" and row["status"] == STATUS_SITUATED
                         and row["error_m"] > 0]
        # Muestra al azar (fija) si hay demasiados puntos.
        if len(situated_rows) > MAX_SCATTER_POINTS:
            chosen_indices = make_rng(seed, BOOTSTRAP_STREAM, 99).choice(
                len(situated_rows), MAX_SCATTER_POINTS, replace=False)
            situated_rows = [situated_rows[index] for index in sorted(chosen_indices)]
        sigmas_m = [row["sigma_m"] for row in situated_rows]
        panel.scatter(sigmas_m, [row["error_m"] for row in situated_rows], s=3, alpha=0.25,
                      linewidths=0, color="#0072B2")
        if sigmas_m:
            line_sigmas_m = np.geomspace(min(sigmas_m), max(sigmas_m), 50)
            for sigma_multiple in SIGMA_MULTIPLES:
                panel.plot(line_sigmas_m, sigma_multiple * line_sigmas_m,
                           color=SIGMA_MULTIPLE_COLORS[sigma_multiple], linewidth=1.2,
                           label=f"error = {sigma_multiple} σ")
        panel.set_xscale("log")
        panel.set_yscale("log")
        panel.set_title(f"Parte {part}", fontsize=10, color=georef_script.TEXT_COLOR)
        panel.set_xlabel("σ de Monte Carlo (m)", color=georef_script.SECONDARY_TEXT_COLOR)
        style_panel(panel)
    panels[0].set_ylabel("Error real (m)", color=georef_script.SECONDARY_TEXT_COLOR)
    panels[0].legend(frameon=False, fontsize=9, loc="upper left")
    figure.suptitle("σ de Monte Carlo frente al error real (S1, cajas situadas)", fontsize=11,
                    color=georef_script.TEXT_COLOR)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(figure, path_without_suffix)


# --- Ejecución ------------------------------------------------------------------------------


def run_validation(coco: dict, output_dir: Path, config: ValidationConfig) -> dict:
    """Ejecuta las partes A y B, escribe las salidas y devuelve rutas, resúmenes y tiempos."""
    scenario_names = [scenario.name for scenario in ERROR_SCENARIOS]
    elapsed_s_by_stage = {}

    start_s = time.perf_counter()
    grid_rows = run_grid_part(config)
    elapsed_s_by_stage["parte_A"] = time.perf_counter() - start_s

    start_s = time.perf_counter()
    real_frames = select_real_frames(coco, config)
    real_rows = run_real_geometry_part(real_frames, config)
    elapsed_s_by_stage["parte_B"] = time.perf_counter() - start_s

    start_s = time.perf_counter()
    all_rows = grid_rows + real_rows
    angle_bins = list_angle_bins(config.angle_bin_edges_deg)
    scenario_summaries = summarize_groups(
        all_rows, ("part", "scenario"),
        [(part, name) for part in ("A", "B") for name in scenario_names], config, table_code=0)
    cell_summaries = summarize_groups(
        grid_rows, ("scenario", "cell_height_m", "cell_pitch_deg"),
        [(name, height_m, pitch_deg) for name in scenario_names for height_m in config.heights_m
         for pitch_deg in config.pitches_deg], config, table_code=1)
    angle_summaries = summarize_groups(
        all_rows, ("part", "scenario", "angle_bin"),
        [(part, name, angle_bin) for part in ("A", "B") for name in scenario_names
         for angle_bin in angle_bins], config, table_code=2)
    site_summaries = summarize_groups(
        real_rows, ("scenario", "site"),
        [(name, site) for name in scenario_names for site in (NORTH_SEA_SITE, LAKE_CONSTANCE_SITE)],
        config, table_code=3)
    elapsed_s_by_stage["resumenes"] = time.perf_counter() - start_s

    output_dir.mkdir(parents=True, exist_ok=True)
    path_by_output = {
        "pruebas_rejilla": output_dir / "pruebas_rejilla.csv",
        "pruebas_geometria_real": output_dir / "pruebas_geometria_real.csv",
        "resumen_escenarios": output_dir / "resumen_escenarios.csv",
        "resumen_celdas": output_dir / "resumen_celdas.csv",
        "resumen_angulos": output_dir / "resumen_angulos.csv",
        "resumen_sitios": output_dir / "resumen_sitios.csv",
        "parametros": output_dir / "parametros.json",
    }
    for name, rows in (("pruebas_rejilla", grid_rows), ("pruebas_geometria_real", real_rows),
                       ("resumen_escenarios", scenario_summaries),
                       ("resumen_celdas", cell_summaries), ("resumen_angulos", angle_summaries),
                       ("resumen_sitios", site_summaries)):
        georef_script.write_csv(path_by_output[name], rows)

    for stem, draw in (
            ("figura_error_angulo", lambda path: draw_error_vs_angle(grid_rows, config, path)),
            ("figura_cobertura", lambda path: draw_coverage(scenario_summaries, path)),
            ("figura_sigma_error", lambda path: draw_sigma_vs_error(
                {"A": grid_rows, "B": real_rows}, config.seed, path))):
        draw(output_dir / stem)
        path_by_output[f"{stem}_png"] = (output_dir / stem).with_suffix(".png")
        path_by_output[f"{stem}_pdf"] = (output_dir / stem).with_suffix(".pdf")

    parameters = {
        "note": EVALUATION_NOTE,
        "config": dataclasses.asdict(config),
        "scenarios": [dataclasses.asdict(scenario) for scenario in ERROR_SCENARIOS],
        "monte_carlo_errors": dataclasses.asdict(GeorefErrorConfig()),
        "part_b_selection_seed": georef_script.SEED,
        "n_grid_rows": len(grid_rows), "n_real_rows": len(real_rows),
        "n_real_images": len(real_frames),
        "n_real_boxes": sum(len(real_frame.trials) for real_frame in real_frames),
        "elapsed_s_by_stage": elapsed_s_by_stage,
    }
    path_by_output["parametros"].write_text(json.dumps(parameters, indent=2, ensure_ascii=False),
                                            encoding="utf-8")
    return {"path_by_output": path_by_output, "scenario_summaries": scenario_summaries,
            "site_summaries": site_summaries, "parameters": parameters}


def main() -> None:
    """Ejecuta la validación completa con los parámetros por defecto."""
    start_s = time.perf_counter()
    print(EVALUATION_NOTE)
    coco = georef_script.load_annotations(georef_script.ANNOTATIONS_PATH)
    result = run_validation(coco, OUTPUT_DIR, ValidationConfig())
    parameters = result["parameters"]
    print(f"Parte B: {parameters['n_real_boxes']} cajas en {parameters['n_real_images']} imágenes")
    print(f"Tiempos por etapa (s): {parameters['elapsed_s_by_stage']}")
    for summary in result["scenario_summaries"]:
        print(summary["part"], summary["scenario"], "situadas:", summary["n_situated"],
              "error mediano (m):", summary["error_median_m"],
              "dentro de 3σ (círculo):", summary["circle_within_3sigma"])
    for path in result["path_by_output"].values():
        print(f"Escrito: {path}")
    print(f"Tiempo total del script: {time.perf_counter() - start_s:.1f} s")


if __name__ == "__main__":
    main()
