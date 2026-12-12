# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Georreferenciación de una imagen completa: sus cajas y su huella.

Reúne las piezas de ``georef/`` para una imagen: para cada caja, el píxel de
referencia (centro del borde inferior), la posición nominal y su σ por Monte
Carlo; y la huella de la cámara. Cada caja acaba en uno de tres grupos:
situada (``GeoDetection``), descartada por el ángulo mínimo o no fiable. Las
dos últimas no entran en la correlación; quien llama las cuenta aparte.

No es propio de ningún dataset: sirve con cualquier fuente que dé
``FrameMeta`` y ``Detection``. Este módulo no importa nada del simulador
(``scenarios``).
"""

import dataclasses
from dataclasses import dataclass

import numpy as np

from tfg_uas_ais.datamodel import Detection, FrameMeta, GeoDetection
from tfg_uas_ais.georef.footprint import ProjectedFootprint, compute_camera_footprint
from tfg_uas_ais.georef.projection import CameraConfig, GeorefConfig, compute_reference_pixel
from tfg_uas_ais.georef.uncertainty import (
    GeorefErrorConfig,
    GeorefEstimate,
    estimate_georef_uncertainty,
)


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


@dataclass(frozen=True)
class GeoreferencedFrame:
    """Resultado de georreferenciar una imagen.

    El lugar de la imagen (``frame.site``) queda disponible para separar los
    resultados por sitio. ``estimate_by_detection_id`` guarda la estimación
    completa del Monte Carlo (con la σ menor y la fracción de muestras
    rechazadas) de cada caja situada o no fiable; las descartadas por el ángulo
    mínimo no tienen estimación. Sirve para describir los resultados (p. ej.,
    en los CSV de los scripts); la correlación solo usa ``detections``.
    """

    frame: FrameMeta  # la telemetría de la imagen
    footprint: ProjectedFootprint | None  # la huella, o None si no hay huella útil
    detections: tuple[GeoDetection, ...]  # cajas situadas en el plano, en el orden recibido
    rejected_by_min_angle_ids: tuple[str, ...]  # cajas cuyo píxel queda a menos del ángulo mínimo
    unreliable_ids: tuple[str, ...]  # cajas con demasiadas muestras rechazadas en el Monte Carlo
    # Estimación completa de cada caja situada o no fiable, por identificador.
    # Es un diccionario para buscarla por identificador: «frozen» impide
    # sustituirlo por otro, aunque no cambiar su contenido (nadie lo hace).
    estimate_by_detection_id: dict[str, GeorefEstimate]

    def __post_init__(self) -> None:
        """Comprueba que los tres grupos son tuplas, que ningún identificador se repite y
        que hay una estimación para cada caja situada o no fiable, y solo para ellas."""
        # Tuplas y no listas: una lista se podría cambiar después y el resultado
        # dejaría de ser inmutable.
        _require(isinstance(self.detections, tuple)
                 and all(isinstance(detection, GeoDetection) for detection in self.detections),
                 "detections debe ser una tupla de GeoDetection")
        _require(isinstance(self.rejected_by_min_angle_ids, tuple)
                 and isinstance(self.unreliable_ids, tuple),
                 "rejected_by_min_angle_ids y unreliable_ids deben ser tuplas")
        # Cada caja está en un solo grupo: ningún identificador puede salir dos veces.
        all_ids = ([detection.detection_id for detection in self.detections]
                   + list(self.rejected_by_min_angle_ids) + list(self.unreliable_ids))
        _require(len(all_ids) == len(set(all_ids)),
                 f"hay identificadores repetidos entre los grupos: {sorted(all_ids)}")
        # Una estimación por cada caja situada o no fiable, y ninguna más.
        _require(isinstance(self.estimate_by_detection_id, dict)
                 and all(isinstance(estimate, GeorefEstimate)
                         for estimate in self.estimate_by_detection_id.values()),
                 "estimate_by_detection_id debe ser un diccionario de GeorefEstimate")
        estimated_ids = ({detection.detection_id for detection in self.detections}
                         | set(self.unreliable_ids))
        _require(set(self.estimate_by_detection_id) == estimated_ids,
                 "estimate_by_detection_id debe tener exactamente las cajas situadas y "
                 "las no fiables")


def georeference_frame(
    frame: FrameMeta,
    detections: list[Detection],
    *,
    camera: CameraConfig,
    georef_config: GeorefConfig,
    error_config: GeorefErrorConfig,
    rng: np.random.Generator,
) -> GeoreferencedFrame:
    """Sitúa en el plano local las cajas de una imagen y calcula su huella.

    Las cajas se procesan en el orden recibido con el mismo ``rng``. La σ de la
    altura es la de la imagen (``frame.height_sigma_m``), no la de
    ``error_config``. Lanza ValueError si dos cajas tienen el mismo
    identificador o si una caja es de otra imagen.
    """
    # Paso 1: comprobar las cajas antes de calcular nada.
    seen_ids = set()
    for detection in detections:
        _require(detection.frame_id == frame.frame_id,
                 f"la caja {detection.detection_id} es de la imagen {detection.frame_id}, "
                 f"no de {frame.frame_id}")
        _require(detection.detection_id not in seen_ids,
                 f"identificador de caja repetido: {detection.detection_id}")
        seen_ids.add(detection.detection_id)

    # Paso 2: los errores del Monte Carlo con la σ de altura de esta imagen
    # (depende de desde dónde despegó el UAS: la pone el adaptador).
    frame_error_config = dataclasses.replace(error_config, height_sigma_m=frame.height_sigma_m)
    flight_arguments = dict(
        camera_height_m=frame.camera_height_m,
        pitch_below_horizon_deg=frame.pitch_below_horizon_deg,
        heading_deg=frame.heading_deg, roll_deg=frame.roll_deg, camera=camera)

    # Paso 3: cada caja, en el orden recibido, a uno de los tres grupos.
    situated_detections = []
    rejected_by_min_angle_ids = []
    unreliable_ids = []
    estimate_by_detection_id = {}
    for detection in detections:
        column_px, row_px = compute_reference_pixel(
            detection.left_px, detection.top_px, detection.right_px, detection.bottom_px)
        estimate = estimate_georef_uncertainty(
            column_px, row_px, **flight_arguments, georef_config=georef_config,
            error_config=frame_error_config, rng=rng)
        if estimate is None:
            rejected_by_min_angle_ids.append(detection.detection_id)
            continue  # sin estimación: no hay nada más que guardar
        estimate_by_detection_id[detection.detection_id] = estimate
        if not estimate.is_reliable:
            unreliable_ids.append(detection.detection_id)
        else:
            situated_detections.append(GeoDetection(
                detection_id=detection.detection_id, x_m=estimate.x_m, y_m=estimate.y_m,
                sigma_m=estimate.sigma_m))

    # Paso 4: la huella de la imagen (no usa el rng).
    footprint = compute_camera_footprint(**flight_arguments, config=georef_config)
    return GeoreferencedFrame(
        frame=frame, footprint=footprint, detections=tuple(situated_detections),
        rejected_by_min_angle_ids=tuple(rejected_by_min_angle_ids),
        unreliable_ids=tuple(unreliable_ids), estimate_by_detection_id=estimate_by_detection_id)
