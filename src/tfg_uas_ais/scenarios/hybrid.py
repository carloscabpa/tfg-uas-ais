# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Barcos del experimento híbrido: fotos reales de SeaDronesSee con AIS simulado.

Cada caja anotada (boat + jetski) es un barco con identidad. Su posición sale de
la georreferenciación con la telemetría tal cual. Para que el híbrido no sea
circular (detección y AIS en el mismo punto), antes de generar el AIS se le
suma a esa posición un error sorteado con la covarianza de Monte Carlo de la
caja: la A7 mostró que esa σ describe bien el error real (escenario S1). El AIS
sale de la posición desplazada, con la emisión del generador (capa 2,
``generate_ais_messages``) sin cambios.

Tres clases de barco (decisión del autor, 13/12):

- **Situados y no fiables:** posición estimada + error sorteado. Limitación: la
  covarianza de una caja no fiable sale solo de las muestras aceptadas del
  Monte Carlo, así que probablemente se queda corta.
- **Descartados por el ángulo mínimo:** georef no da posición; se usa la vuelta
  del simulador (``backproject_pixel_to_water``) sin error añadido. Quedan más
  allá del arco del ángulo mínimo, fuera de la huella: su AIS llega, pero la
  cámara no puede situarlos. Los que miran por encima del horizonte se quitan y
  se cuentan.
- **De fuera de la foto:** en una banda alrededor de la huella, con la densidad
  de barcos de la propia foto (``build_out_of_photo_vessels``).

Velocidad y rumbo no se ven en una foto: se sortean como en el experimento 1
(supuesto nuestro, campos de ``ScenarioConfig``).

Los números aleatorios de cada parte (movimiento, error, barcos de fuera) los
da quien llama, cada uno con su generador, para que añadir o quitar una parte
no cambie las demás.
"""

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

from tfg_uas_ais.datamodel import Detection
from tfg_uas_ais.georef.projection import compute_reference_pixel
from tfg_uas_ais.scenarios.camera import CameraPose, backproject_pixel_to_water
from tfg_uas_ais.scenarios.generator import ScenarioConfig, Vessel, assign_ais_identities

# Prefijo de los MMSI de los barcos de fuera de la foto. 225 es otro de los
# prefijos (MID) de España; los barcos de la foto usan 224. Así un MMSI de fuera
# nunca coincide con uno de dentro (la correlación no admite MMSI repetidos).
OUT_OF_PHOTO_MMSI_PREFIX = 225_000_000


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


def _is_valid_covariance(east_variance_m2: float, north_variance_m2: float,
                         east_north_covariance_m2: float) -> bool:
    """True si los tres valores son finitos y forman una covarianza definida positiva
    (varianza este > 0 y determinante > 0; entonces la varianza norte también es > 0)."""
    values = (east_variance_m2, north_variance_m2, east_north_covariance_m2)
    return (all(math.isfinite(value) for value in values) and east_variance_m2 > 0
            and east_variance_m2 * north_variance_m2 - east_north_covariance_m2 ** 2 > 0)


@dataclass(frozen=True)
class ObservedVessel:
    """Un barco anotado de una foto, situado en el plano local de esa foto."""

    vessel_key: str  # id de la caja anotada (p. ej. «3464_gt_14810»)
    x_m: float  # m, posición este respecto al punto bajo el UAS
    y_m: float  # m, posición norte
    # m², (varianza este, varianza norte, covarianza) de Monte Carlo; None = sin
    # error añadido (descartados por el ángulo mínimo o sin covarianza válida).
    covariance_m2: tuple[float, float, float] | None

    def __post_init__(self) -> None:
        """Exige posición finita y, si hay covarianza, tres valores finitos."""
        _require(math.isfinite(self.x_m) and math.isfinite(self.y_m),
                 f"la posición de {self.vessel_key} debe ser finita")
        if self.covariance_m2 is not None:
            _require(len(self.covariance_m2) == 3
                     and all(math.isfinite(value) for value in self.covariance_m2),
                     f"la covarianza de {self.vessel_key} debe tener tres valores finitos")


def build_observed_vessels(
    boxes: list[Detection], estimate_by_box_id: dict, true_pose: CameraPose, *,
    image_width_px: int, image_height_px: int,
) -> tuple[list[ObservedVessel], list[str], list[str]]:
    """Barcos observados de una foto a partir de sus cajas anotadas.

    ``estimate_by_box_id`` es el de ``georeference_frame``: situadas y no
    fiables. Cada caja, en el orden recibido:

    - con estimación: su posición y su covarianza. Si la covarianza no es válida
      (p. ej. NaN porque casi todas las muestras se rechazaron), el barco queda
      sin covarianza y su id se apunta en ``without_covariance_ids``;
    - sin estimación (descartada por el ángulo mínimo): la vuelta del simulador
      del centro del borde inferior con la telemetría tal cual (``true_pose``,
      con el UAS en el origen), sin covarianza. Si mira por encima del
      horizonte, se quita y su id va a ``above_horizon_ids``.

    Devuelve ``(observed_vessels, above_horizon_ids, without_covariance_ids)``.
    """
    observed_vessels = []
    above_horizon_ids = []
    without_covariance_ids = []
    for box in boxes:
        estimate = estimate_by_box_id.get(box.detection_id)
        if estimate is not None:
            covariance_m2 = (estimate.east_variance_m2, estimate.north_variance_m2,
                             estimate.east_north_covariance_m2)
            if not _is_valid_covariance(*covariance_m2):
                covariance_m2 = None
                without_covariance_ids.append(box.detection_id)
            observed_vessels.append(ObservedVessel(box.detection_id, estimate.x_m, estimate.y_m,
                                                   covariance_m2))
            continue
        column_px, row_px = compute_reference_pixel(box.left_px, box.top_px, box.right_px,
                                                    box.bottom_px)
        point_m = backproject_pixel_to_water(column_px, row_px, true_pose,
                                             image_width_px=image_width_px,
                                             image_height_px=image_height_px)
        if point_m is None:
            above_horizon_ids.append(box.detection_id)
            continue
        observed_vessels.append(ObservedVessel(box.detection_id, point_m[0], point_m[1], None))
    return observed_vessels, above_horizon_ids, without_covariance_ids


def draw_georef_error(east_variance_m2: float, north_variance_m2: float,
                      east_north_covariance_m2: float,
                      rng: np.random.Generator) -> tuple[float, float]:
    """Error (este, norte) en m sorteado de una normal con esa covarianza.

    Error = L · z, con L la matriz de Cholesky de la covarianza (L · Lᵀ = Σ) y z
    dos números de una normal estándar: así el error tiene exactamente la
    covarianza Σ. Siempre extrae dos números del ``rng``. Lanza ValueError si la
    covarianza no es finita y definida positiva.
    """
    _require(_is_valid_covariance(east_variance_m2, north_variance_m2, east_north_covariance_m2),
             f"la covarianza debe ser finita y definida positiva (recibido: "
             f"{east_variance_m2}, {north_variance_m2}, {east_north_covariance_m2})")
    lower_triangle = np.linalg.cholesky([[east_variance_m2, east_north_covariance_m2],
                                         [east_north_covariance_m2, north_variance_m2]])
    east_error_m, north_error_m = lower_triangle @ rng.standard_normal(2)
    return float(east_error_m), float(north_error_m)


def build_hybrid_vessels(
    observed_vessels: list[ObservedVessel], *, first_vessel_id: int,
    ais_class_by_vessel_id: dict[int, str], mmsi_by_vessel_id: dict[int, int],
    config: ScenarioConfig, motion_rng: np.random.Generator, error_rng: np.random.Generator,
    add_georef_error: bool,
) -> tuple[Vessel, ...]:
    """Barcos (``Vessel``) de una foto a partir de sus barcos observados.

    - ``vessel_id`` = ``first_vessel_id`` + posición en la foto: quien llama
      numera seguidos los barcos de todas las fotos, porque las identidades (AIS,
      clase, MMSI) se sortean una vez para todas (número exacto global).
    - Velocidad uniforme en [sog_min_mps, sog_max_mps) y rumbo uniforme en
      [0, 360) con ``motion_rng`` (supuesto nuestro, como el experimento 1).
    - Posición = observada + ``draw_georef_error`` si ``add_georef_error`` y el
      barco tiene covarianza. ``error_rng`` da siempre dos números por barco,
      se usen o no, para que activar o quitar el error no desplace los demás.
    """
    vessel_count = len(observed_vessels)
    sog_values_mps = motion_rng.uniform(config.sog_min_mps, config.sog_max_mps, size=vessel_count)
    cog_values_deg = motion_rng.uniform(0.0, 360.0, size=vessel_count)

    vessels = []
    for position_in_image, observed_vessel in enumerate(observed_vessels):
        if add_georef_error and observed_vessel.covariance_m2 is not None:
            east_error_m, north_error_m = draw_georef_error(*observed_vessel.covariance_m2,
                                                            error_rng)
        else:
            error_rng.standard_normal(2)  # se extraen igual, para no desplazar los siguientes
            east_error_m, north_error_m = 0.0, 0.0
        vessel_id = first_vessel_id + position_in_image
        vessels.append(Vessel(
            vessel_id=vessel_id,
            x_m=observed_vessel.x_m + east_error_m,
            y_m=observed_vessel.y_m + north_error_m,
            sog_mps=float(sog_values_mps[position_in_image]),
            cog_deg=float(cog_values_deg[position_in_image]),
            has_ais=vessel_id in ais_class_by_vessel_id,
            mmsi=mmsi_by_vessel_id.get(vessel_id),  # None si no lleva AIS
            ais_class=ais_class_by_vessel_id.get(vessel_id),  # None si no lleva AIS
        ))
    return tuple(vessels)


def compute_expected_out_of_photo_count(n_inside: int, footprint_vertices_m,
                                        band_width_m: float) -> float:
    """Barcos que cabe esperar en la banda alrededor de la huella con la densidad de la foto.

    Densidad = ``n_inside`` / área de la huella; número esperado = densidad ×
    área de la banda (huella ensanchada ``band_width_m`` menos la huella).
    """
    _require(n_inside >= 0, f"n_inside debe ser >= 0 (recibido: {n_inside})")
    _require(math.isfinite(band_width_m) and band_width_m > 0,
             f"band_width_m debe ser finito y > 0 m (recibido: {band_width_m})")
    footprint_polygon = Polygon(footprint_vertices_m)
    band_area_m2 = footprint_polygon.buffer(band_width_m).area - footprint_polygon.area
    return n_inside / footprint_polygon.area * band_area_m2


def sample_out_of_photo_positions(footprint_vertices_m, n_vessels: int, band_width_m: float,
                                  rng: np.random.Generator) -> list[tuple[float, float]]:
    """``n_vessels`` posiciones uniformes en la banda alrededor de la huella.

    Banda = huella ensanchada ``band_width_m`` (Shapely, ``buffer``) menos la
    huella. Se sortean puntos uniformes en el rectángulo que la contiene y se
    quedan los que caen dentro de la banda (sin su borde), hasta tener los
    pedidos. Por eso el número de extracciones del ``rng`` varía: quien llama le
    da un generador propio.
    """
    footprint_polygon = Polygon(footprint_vertices_m)
    band = footprint_polygon.buffer(band_width_m).difference(footprint_polygon)
    prepared_band = prep(band)  # versión de Shapely más rápida para muchas preguntas
    min_east_m, min_north_m, max_east_m, max_north_m = band.bounds
    positions_m = []
    while len(positions_m) < n_vessels:
        east_m = float(rng.uniform(min_east_m, max_east_m))
        north_m = float(rng.uniform(min_north_m, max_north_m))
        if prepared_band.contains(Point(east_m, north_m)):
            positions_m.append((east_m, north_m))
    return positions_m


def build_out_of_photo_vessels(
    footprint_vertices_m, n_inside: int, band_width_m: float, *, first_vessel_id: int,
    config: ScenarioConfig, rng: np.random.Generator,
) -> tuple[Vessel, ...]:
    """Barcos de fuera de la foto, en una banda alrededor de la huella.

    En este orden, con el mismo ``rng``: número de barcos de Poisson con la media
    de ``compute_expected_out_of_photo_count`` (densidad de la foto); posiciones
    en la banda; velocidad y rumbo como los de dentro; AIS, clase y MMSI con
    ``assign_ais_identities`` (número exacto en esta foto) y prefijo 225.
    ``vessel_id`` = ``first_vessel_id`` + posición.
    """
    expected_count = compute_expected_out_of_photo_count(n_inside, footprint_vertices_m,
                                                         band_width_m)
    vessel_count = int(rng.poisson(expected_count))
    positions_m = sample_out_of_photo_positions(footprint_vertices_m, vessel_count, band_width_m,
                                                rng)
    sog_values_mps = rng.uniform(config.sog_min_mps, config.sog_max_mps, size=vessel_count)
    cog_values_deg = rng.uniform(0.0, 360.0, size=vessel_count)
    ais_class_by_index, mmsi_by_index = assign_ais_identities(
        vessel_count, config, rng, mmsi_prefix=OUT_OF_PHOTO_MMSI_PREFIX)
    return tuple(
        Vessel(vessel_id=first_vessel_id + index, x_m=east_m, y_m=north_m,
               sog_mps=float(sog_values_mps[index]), cog_deg=float(cog_values_deg[index]),
               has_ais=index in ais_class_by_index, mmsi=mmsi_by_index.get(index),
               ais_class=ais_class_by_index.get(index))
        for index, (east_m, north_m) in enumerate(positions_m))
