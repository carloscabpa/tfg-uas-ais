# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Incertidumbre de la posición georreferenciada (σgeo) por Monte Carlo (D21).

Para cada detección se repite la proyección muchas veces (``n_samples``)
cambiando un poco los datos del vuelo, como si cada uno tuviera un error:
pitch, roll, rumbo, campo de visión, altura y GPS del UAS. La nube de puntos
que sale dice cuánto puede equivocarse la posición. Se hace así y no con
fórmulas de propagación de errores porque la proyección no es lineal: con
vistas casi horizontales el error hacia el fondo de la imagen es mayor que
hacia el UAS, y una fórmula lineal lo trataría como simétrico.

- La posición informada es la proyección sin perturbar (nominal), no la media
  de la nube: con vistas rasantes la media queda más lejos que el punto visto.
- La σ resumen es la raíz del autovalor mayor de la covarianza de la nube: la
  dirección en la que más se alarga (conservadora). La covarianza completa
  también se guarda, para describir la forma de la nube (validación A7).
- Una muestra se rechaza con la misma regla que ``project_pixel_to_water``
  (rayo a menos del ángulo mínimo bajo el horizonte) y también si su altura
  perturbada es 0 o negativa. Cerca del ángulo mínimo la nube queda recortada
  (faltan justo las muestras más lejanas) y la σ puede salir más pequeña de lo
  que es; el umbral de muestras rechazadas (``max_rejected_fraction``) es lo
  que vigila ese caso: por encima, la detección no es fiable.

Este módulo no importa nada del simulador (``scenarios``): con datos reales
no lo hay.
"""

import math
from dataclasses import dataclass

import numpy as np

from tfg_uas_ais.georef.projection import (
    CameraConfig,
    GeorefConfig,
    compute_ray_directions_enu,
    intersect_rays_with_water,
    project_pixel_to_water,
)

# Columnas del sorteo: una por cada error que se perturba (7 en total), siempre
# en este orden. No se debe cambiar el orden: cada error recibiría otros
# números aleatorios y los resultados guardados dejarían de reproducirse.
(PITCH_COLUMN, ROLL_COLUMN, HEADING_COLUMN, HORIZONTAL_FOV_COLUMN, HEIGHT_COLUMN,
 GPS_EAST_COLUMN, GPS_NORTH_COLUMN) = range(7)
N_RANDOM_COLUMNS = 7


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


@dataclass(frozen=True)
class GeorefErrorConfig:
    """Errores de los datos del vuelo para el Monte Carlo (σ de una normal centrada en 0).

    La σ de la altura depende de desde dónde despegó el UAS: la elige quien
    llama (por ejemplo, con ``dataclasses.replace``), porque este módulo no
    sabe en qué lugar se tomó la imagen.
    """

    # grados. Supuesto nuestro, apoyado en las imágenes 7172 y 7173 de
    # SeaDronesSee: muestran la misma escena con 2,3° de diferencia de pitch.
    pitch_sigma_deg: float = 1.5
    # grados. Supuesto nuestro: en la imagen 12592.jpg de SeaDronesSee el
    # horizonte sale torcido ≈ 1°.
    roll_sigma_deg: float = 1.0
    # grados. Supuesto nuestro, generoso: no hemos podido confirmar que
    # gimbal_heading sea el rumbo real de la cámara.
    heading_sigma_deg: float = 3.0
    # grados. Dispersión de nuestra calibración con el horizonte: salió entre
    # 64 y 65° (D22).
    horizontal_fov_sigma_deg: float = 1.0
    # m. Supuesto nuestro para el mar del Norte: la altura de la telemetría se
    # mide desde el punto de despegue, y en el mar no se sabe desde dónde
    # despegó. En el lago de Constanza quien llama usa 1,5 m (supuesto nuestro:
    # despegue desde la orilla o un muelle, a poca altura sobre el agua).
    height_sigma_m: float = 4.0
    # m, en cada eje (este y norte). Supuesto nuestro, algo más prudente que los
    # ±1,5 m que DJI indica para el Mavic 2 en vuelo estacionario con GPS
    # (https://www.dji.com/mavic-2/specs). Esa cifra mide cuánto se mueve el UAS
    # al mantenerse quieto, no el error absoluto de su posición.
    gps_sigma_per_axis_m: float = 2.0
    # Número de muestras por detección (decisión del autor). El coste por
    # detección se mide con un script de scripts/ para documentarlo (§4.4).
    n_samples: int = 1000
    # Fracción máxima de muestras rechazadas para que la detección sea fiable.
    # Supuesto nuestro: con más del 5 % la nube está demasiado recortada.
    max_rejected_fraction: float = 0.05

    def __post_init__(self) -> None:
        """Comprueba que cada σ es finita y ≥ 0, que hay al menos 2 muestras (un entero)
        y que la fracción máxima está entre 0 y 1."""
        # σ = 0 se admite: ese error no se perturba (útil para estudiar cada error por separado).
        for field_name in ("pitch_sigma_deg", "roll_sigma_deg", "heading_sigma_deg",
                           "horizontal_fov_sigma_deg", "height_sigma_m", "gps_sigma_per_axis_m"):
            sigma = getattr(self, field_name)
            _require(math.isfinite(sigma) and sigma >= 0,
                     f"{field_name} debe ser finita y ≥ 0 (recibido: {sigma})")
        # Al menos 2 muestras: con una sola no se puede calcular la covarianza.
        _require(isinstance(self.n_samples, int) and self.n_samples >= 2,
                 f"n_samples debe ser un entero ≥ 2 (recibido: {self.n_samples})")
        _require(math.isfinite(self.max_rejected_fraction)
                 and 0 <= self.max_rejected_fraction <= 1,
                 f"max_rejected_fraction debe estar entre 0 y 1 "
                 f"(recibido: {self.max_rejected_fraction})")


@dataclass(frozen=True)
class GeorefEstimate:
    """Posición de una detección en el plano local y su incertidumbre."""

    x_m: float  # m, este: proyección nominal (sin perturbar)
    y_m: float  # m, norte: proyección nominal (sin perturbar)
    sigma_m: float  # m, σ mayor de la nube (raíz del autovalor mayor de la covarianza)
    minor_sigma_m: float  # m, σ menor de la nube (raíz del autovalor menor)
    # Covarianza completa de la nube (la correlación no la usa: usa sigma_m). Hace
    # falta para describir la forma y la orientación de la nube, por ejemplo para
    # la distancia de Mahalanobis de la validación A7.
    east_variance_m2: float  # m², varianza de la nube en el eje este
    north_variance_m2: float  # m², varianza de la nube en el eje norte
    # m², covarianza este-norte: positiva si la nube se alarga de suroeste a
    # noreste, negativa si se alarga de noroeste a sureste.
    east_north_covariance_m2: float
    rejected_fraction: float  # fracción de muestras rechazadas, entre 0 y 1
    is_reliable: bool  # False si rejected_fraction supera max_rejected_fraction

    def __post_init__(self) -> None:
        """Comprueba que la posición es finita, que la fracción está entre 0 y 1, que
        0 ≤ σ menor ≤ σ mayor y que las varianzas son finitas y ≥ 0 (la covarianza,
        finita y de cualquier signo). Las σ y la covarianza solo pueden ser NaN si la
        detección no es fiable (con menos de 2 muestras válidas no hay nube que medir),
        y entonces lo son todas."""
        _require(math.isfinite(self.x_m) and math.isfinite(self.y_m),
                 f"la posición debe ser finita (recibido: x_m={self.x_m}, y_m={self.y_m})")
        _require(math.isfinite(self.rejected_fraction) and 0 <= self.rejected_fraction <= 1,
                 f"rejected_fraction debe estar entre 0 y 1 (recibido: {self.rejected_fraction})")
        covariance_values = (self.east_variance_m2, self.north_variance_m2,
                             self.east_north_covariance_m2)
        if math.isnan(self.sigma_m) or math.isnan(self.minor_sigma_m):
            # Sin nube: las dos σ y la covarianza son NaN y la detección no puede ser fiable.
            _require(math.isnan(self.sigma_m) and math.isnan(self.minor_sigma_m),
                     "si una σ es NaN, las dos deben serlo")
            _require(all(math.isnan(value) for value in covariance_values),
                     f"sin σ (sin nube) la covarianza también debe ser NaN "
                     f"(recibido: {covariance_values})")
            _require(not self.is_reliable, "una detección fiable debe tener σ (no NaN)")
        else:
            _require(math.isfinite(self.sigma_m) and math.isfinite(self.minor_sigma_m)
                     and 0 <= self.minor_sigma_m <= self.sigma_m,
                     f"debe cumplirse 0 ≤ σ menor ≤ σ mayor (recibido: σ mayor={self.sigma_m}, "
                     f"σ menor={self.minor_sigma_m})")
            # Una varianza es una media de cuadrados: nunca negativa.
            _require(math.isfinite(self.east_variance_m2) and self.east_variance_m2 >= 0
                     and math.isfinite(self.north_variance_m2) and self.north_variance_m2 >= 0,
                     f"las varianzas deben ser finitas y ≥ 0 (recibido: este="
                     f"{self.east_variance_m2}, norte={self.north_variance_m2})")
            _require(math.isfinite(self.east_north_covariance_m2),
                     f"la covarianza debe ser finita (recibido: {self.east_north_covariance_m2})")


def decide_reliable(n_rejected: int, n_samples: int, max_rejected_fraction: float) -> bool:
    """True si la fracción de muestras rechazadas no supera ``max_rejected_fraction``.

    Exactamente en el límite (p. ej., 50 de 1.000 con 0,05) es fiable.
    """
    _require(n_samples > 0 and 0 <= n_rejected <= n_samples,
             f"recuento imposible: {n_rejected} rechazadas de {n_samples} muestras")
    return n_rejected / n_samples <= max_rejected_fraction


def compute_cloud_covariance(points_m: np.ndarray) -> tuple[float, float, float]:
    """Varianza este, varianza norte y covarianza este-norte (m²) de una nube (N × 2).

    Usa ``np.cov``, que divide entre N − 1 (la estimación habitual a partir de
    una muestra). Con menos de 2 puntos no hay nube: devuelve (NaN, NaN, NaN).
    """
    if len(points_m) < 2:
        return math.nan, math.nan, math.nan
    # Matriz 2 × 2 (rowvar=False: cada fila es un punto y cada columna un eje):
    # en la diagonal, la varianza este y la norte; fuera, lo que varían juntas.
    covariance_matrix_m2 = np.cov(points_m, rowvar=False)
    return (float(covariance_matrix_m2[0, 0]), float(covariance_matrix_m2[1, 1]),
            float(covariance_matrix_m2[0, 1]))


def summarize_sample_cloud(points_m: np.ndarray) -> tuple[float, float]:
    """σ mayor y σ menor (m) de una nube de puntos (N × 2).

    Son las raíces de los dos autovalores de su covarianza
    (``compute_cloud_covariance``). Con menos de 2 puntos no hay nube: devuelve
    (NaN, NaN).
    """
    if len(points_m) < 2:
        return math.nan, math.nan
    # Covarianza 2 × 2: varianza este, varianza norte y lo que varían juntas.
    east_variance_m2, north_variance_m2, east_north_covariance_m2 = compute_cloud_covariance(
        points_m)
    covariance_m2 = np.array([[east_variance_m2, east_north_covariance_m2],
                              [east_north_covariance_m2, north_variance_m2]])
    # Autovalores: las varianzas en la dirección en que más se alarga la nube y
    # en la perpendicular. eigvalsh es la función de NumPy para matrices
    # simétricas y los devuelve de menor a mayor.
    minor_variance_m2, major_variance_m2 = np.linalg.eigvalsh(covariance_m2)
    # Con una nube sin anchura el redondeo puede dar −1e-30: se recorta a 0 para
    # que la raíz no dé NaN.
    return (math.sqrt(max(float(major_variance_m2), 0.0)),
            math.sqrt(max(float(minor_variance_m2), 0.0)))


def project_perturbed_samples(
    column_px: float,
    row_px: float,
    *,
    camera_height_m: float,
    pitch_below_horizon_deg: float,
    heading_deg: float,
    roll_deg: float,
    camera: CameraConfig,
    georef_config: GeorefConfig,
    error_config: GeorefErrorConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Proyecta el píxel ``n_samples`` veces con los datos del vuelo perturbados.

    Devuelve los puntos de las muestras válidas (array N × 2, en metros, con el
    error de GPS ya sumado, en el orden del sorteo) y el número de muestras
    rechazadas.

    Sorteo: una sola llamada a ``rng.standard_normal((n_samples, 7))``, con las
    columnas siempre en este orden: pitch, roll, rumbo, campo de visión,
    altura, GPS este y GPS norte. Cada columna se multiplica por su σ. Aunque
    una σ valga 0 se sortea igual: así, al cambiar un error, los demás reciben
    los mismos números aleatorios (números aleatorios comunes).

    Las muestras se proyectan todas a la vez (vectorizado, ≈ 1 ms en lugar de
    ≈ 23 ms con un bucle por muestra); el resultado es el mismo, muestra a
    muestra (tests V-03).
    """
    # Paso 1: los datos nominales tienen que ser válidos; si no, todas las
    # muestras se rechazarían en silencio en lugar de avisar del error. Antes de
    # vectorizar lo comprobaba project_pixel_to_water en cada muestra.
    _require(math.isfinite(camera_height_m) and camera_height_m > 0,
             f"camera_height_m debe ser finita y > 0 m (recibido: {camera_height_m})")
    for argument_name, value in (("column_px", column_px), ("row_px", row_px),
                                 ("pitch_below_horizon_deg", pitch_below_horizon_deg),
                                 ("heading_deg", heading_deg), ("roll_deg", roll_deg)):
        _require(math.isfinite(value), f"{argument_name} debe ser finito (recibido: {value})")
    # El borde cuenta como dentro, como en project_pixel_to_water.
    _require(0 <= column_px <= camera.image_width_px and 0 <= row_px <= camera.image_height_px,
             f"el píxel ({column_px}, {row_px}) está fuera de la imagen de "
             f"{camera.image_width_px} × {camera.image_height_px} px")

    # Paso 2: sorteo único y valores perturbados de cada muestra (valor nominal
    # + σ · número aleatorio de su columna).
    n_samples = error_config.n_samples
    standard_normals = rng.standard_normal((n_samples, N_RANDOM_COLUMNS))
    pitch_samples_deg = (pitch_below_horizon_deg
                         + error_config.pitch_sigma_deg * standard_normals[:, PITCH_COLUMN])
    roll_samples_deg = roll_deg + error_config.roll_sigma_deg * standard_normals[:, ROLL_COLUMN]
    heading_samples_deg = (heading_deg
                           + error_config.heading_sigma_deg * standard_normals[:, HEADING_COLUMN])
    fov_samples_deg = (camera.horizontal_fov_deg + error_config.horizontal_fov_sigma_deg
                       * standard_normals[:, HORIZONTAL_FOV_COLUMN])
    height_samples_m = (camera_height_m
                        + error_config.height_sigma_m * standard_normals[:, HEIGHT_COLUMN])
    # Error del GPS del UAS: el origen del plano local es la posición que da la
    # telemetría, así que un error en ella desplaza el punto proyectado entero.
    # El punto verdadero estaría en (proyección − error); como el error es una
    # normal centrada en 0, sumarlo o restarlo da la misma nube.
    gps_east_errors_m = error_config.gps_sigma_per_axis_m * standard_normals[:, GPS_EAST_COLUMN]
    gps_north_errors_m = error_config.gps_sigma_per_axis_m * standard_normals[:, GPS_NORTH_COLUMN]

    # Paso 3: los rayos de todas las muestras a la vez, cada una con su
    # orientación y su campo de visión.
    ray_directions_enu = compute_ray_directions_enu(
        column_px, row_px, pitch_below_horizon_deg=pitch_samples_deg,
        heading_deg=heading_samples_deg, roll_deg=roll_samples_deg,
        horizontal_fov_deg=fov_samples_deg, image_width_px=camera.image_width_px,
        image_height_px=camera.image_height_px)

    # Paso 4: corte con el agua, cada rayo desde su altura. Se rechazan las
    # muestras con el rayo a menos del ángulo mínimo y las de altura ≤ 0 (la
    # cámara quedaría bajo el agua).
    points_m, accepted = intersect_rays_with_water(
        ray_directions_enu, height_samples_m, georef_config.min_angle_below_horizon_deg)

    # Paso 5: el error de GPS se suma a las aceptadas; las rechazadas se quitan
    # (conservando el orden del sorteo). Con ninguna aceptada queda un array
    # vacío de 2 columnas.
    gps_errors_m = np.column_stack([gps_east_errors_m, gps_north_errors_m])
    valid_points_m = points_m[accepted] + gps_errors_m[accepted]
    n_rejected = int(n_samples - np.count_nonzero(accepted))
    return valid_points_m, n_rejected


def estimate_georef_uncertainty(
    column_px: float,
    row_px: float,
    *,
    camera_height_m: float,
    pitch_below_horizon_deg: float,
    heading_deg: float,
    roll_deg: float,
    camera: CameraConfig,
    georef_config: GeorefConfig,
    error_config: GeorefErrorConfig,
    rng: np.random.Generator,
) -> GeorefEstimate | None:
    """Posición nominal del píxel en el agua y su incertidumbre por Monte Carlo.

    Si la proyección nominal (sin perturbar) se rechaza, devuelve None sin
    sortear nada. Una detección no fiable (``is_reliable`` False) no debe entrar
    en la correlación: quien llama la cuenta aparte como descartada por
    georreferenciación poco fiable.
    """
    flight_arguments = dict(
        camera_height_m=camera_height_m, pitch_below_horizon_deg=pitch_below_horizon_deg,
        heading_deg=heading_deg, roll_deg=roll_deg, camera=camera)

    # Paso 1: proyección nominal (sin perturbar). Si se rechaza, no hay
    # detección que situar y no se sortea nada.
    nominal_point_m = project_pixel_to_water(
        column_px, row_px, **flight_arguments,
        min_angle_below_horizon_deg=georef_config.min_angle_below_horizon_deg)
    if nominal_point_m is None:
        return None

    # Paso 2: la nube de muestras perturbadas.
    valid_points_m, n_rejected = project_perturbed_samples(
        column_px, row_px, **flight_arguments, georef_config=georef_config,
        error_config=error_config, rng=rng)

    # Paso 3: resumir la nube (σ y covarianza completa) y decidir si la
    # detección es fiable.
    major_sigma_m, minor_sigma_m = summarize_sample_cloud(valid_points_m)
    east_variance_m2, north_variance_m2, east_north_covariance_m2 = compute_cloud_covariance(
        valid_points_m)
    n_samples = error_config.n_samples
    return GeorefEstimate(
        x_m=nominal_point_m[0], y_m=nominal_point_m[1],
        sigma_m=major_sigma_m, minor_sigma_m=minor_sigma_m,
        east_variance_m2=east_variance_m2, north_variance_m2=north_variance_m2,
        east_north_covariance_m2=east_north_covariance_m2,
        rejected_fraction=n_rejected / n_samples,
        is_reliable=decide_reliable(n_rejected, n_samples, error_config.max_rejected_fraction))
