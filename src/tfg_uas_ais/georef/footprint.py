# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Huella de la cámara: la zona del agua que se ve en la imagen.

Se obtiene proyectando sobre el agua (``project_pixel_to_water``) puntos a lo
largo de los cuatro lados de la imagen, en orden. Sin horizonte sale el
trapecio de las cuatro esquinas. Si una parte del borde de la imagen queda a
menos del ángulo mínimo bajo el horizonte (o por encima de él), ese tramo se
sustituye por un arco de radio R = altura / tan(ángulo mínimo), centrado en el
punto del agua bajo el UAS: todos los rayos con ese ángulo cortan el agua a
esa distancia. Así la huella es exactamente la zona en la que se aceptan
detecciones.

Cumple el mismo contrato que la huella rectangular de ``datamodel.py``
(``FootprintLike``), así que la correlación la usa sin cambios.

Este módulo no importa nada del simulador (``scenarios``): con datos reales
no lo hay.
"""

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point, Polygon

from tfg_uas_ais.georef.projection import CameraConfig, GeorefConfig, project_pixel_to_water

# Número de veces que se parte por la mitad el tramo entre el último píxel
# aceptado y el primero rechazado para encontrar el límite. El tramo mide como
# mucho edge_step_px (40 px); tras 30 mitades queda 40 / 2³⁰ ≈ 4 · 10⁻⁸ px,
# muy por debajo de un píxel. Supuesto nuestro.
BISECTION_ITERATIONS = 30


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


def _compute_azimuth_deg(point_m: tuple[float, float]) -> float:
    """Dirección de un punto visto desde el origen: grados desde el norte, en sentido
    horario, en [0, 360). atan2(este, norte) da el ángulo medido desde el norte."""
    return math.degrees(math.atan2(point_m[0], point_m[1])) % 360


@dataclass(frozen=True)
class ProjectedFootprint:
    """Huella como polígono sobre el agua, en el plano local (metros).

    Mismo contrato que ``Footprint`` de ``datamodel.py`` (ver ``FootprintLike``):
    ``contains`` incluye el borde y devuelve False con NaN;
    ``distance_to_edge_m`` lanza ValueError con un punto de fuera o NaN.
    """

    # (x_m, y_m) de cada vértice, en orden, sin repetir el primero al final.
    vertices_m: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        """Comprueba que hay al menos 3 vértices finitos y que forman un polígono
        válido (que no se cruza consigo mismo) con área mayor que 0."""
        # Tupla obligatoria: una lista se podría cambiar después y la huella
        # dejaría de ser inmutable.
        _require(isinstance(self.vertices_m, tuple),
                 f"vertices_m debe ser una tupla (recibido: {type(self.vertices_m).__name__})")
        _require(len(self.vertices_m) >= 3,
                 f"la huella necesita al menos 3 vértices (recibidos: {len(self.vertices_m)})")
        _require(all(len(vertex) == 2 and math.isfinite(vertex[0]) and math.isfinite(vertex[1])
                     for vertex in self.vertices_m),
                 "cada vértice debe ser un par (x_m, y_m) de números finitos")
        polygon = self._build_polygon()
        _require(polygon.is_valid and polygon.area > 0,
                 "los vértices deben formar un polígono que no se cruce consigo mismo y "
                 "tenga área mayor que 0")

    def _build_polygon(self) -> Polygon:
        """Polígono de Shapely con los vértices de la huella (Shapely lo cierra solo).

        Se construye en cada llamada en lugar de guardarlo: cuesta microsegundos y
        así la huella solo guarda sus vértices.
        """
        return Polygon(self.vertices_m)

    def contains(self, x_m: float, y_m: float) -> bool:
        """Devuelve True si el punto (x_m, y_m) está dentro de la huella o en su borde."""
        # Con NaN, False sin preguntar a Shapely (igual que la huella rectangular).
        if not (math.isfinite(x_m) and math.isfinite(y_m)):
            return False
        # covers y no contains: contains de Shapely da False en el borde.
        return self._build_polygon().covers(Point(x_m, y_m))

    def distance_to_edge_m(self, x_m: float, y_m: float) -> float:
        """Distancia (m) de un punto de dentro de la huella a su borde más cercano.

        En el borde vale 0. Con un punto de fuera (o NaN) lanza ValueError.
        """
        if not self.contains(x_m, y_m):
            raise ValueError(
                f"distance_to_edge_m solo admite puntos dentro de la huella "
                f"(recibido: x_m={x_m}, y_m={y_m})"
            )
        # exterior es el contorno del polígono: la distancia a él es la distancia al borde.
        return self._build_polygon().exterior.distance(Point(x_m, y_m))


def build_perimeter_pixels(camera: CameraConfig, edge_step_px: float) -> list[tuple[float, float]]:
    """Píxeles del borde de la imagen, en orden y sin repetir el primero.

    Orden: lado de arriba de izquierda a derecha, lado derecho de arriba abajo,
    lado de abajo de derecha a izquierda y lado izquierdo de abajo arriba. Las
    cuatro esquinas están siempre incluidas y dos puntos seguidos están como
    mucho a ``edge_step_px``.
    """
    width_px = float(camera.image_width_px)
    height_px = float(camera.image_height_px)
    # Número de tramos de cada lado: se redondea hacia arriba para que ningún
    # tramo supere edge_step_px aunque el paso no divida el lado.
    n_horizontal_segments = math.ceil(width_px / edge_step_px)
    n_vertical_segments = math.ceil(height_px / edge_step_px)
    # linspace reparte puntos iguales entre los dos extremos, incluidos. Se quita
    # el último de cada lado ([:-1]) porque es el primero del lado siguiente.
    top_side = [(float(column_px), 0.0)
                for column_px in np.linspace(0.0, width_px, n_horizontal_segments + 1)[:-1]]
    right_side = [(width_px, float(row_px))
                  for row_px in np.linspace(0.0, height_px, n_vertical_segments + 1)[:-1]]
    bottom_side = [(float(column_px), height_px)
                   for column_px in np.linspace(width_px, 0.0, n_horizontal_segments + 1)[:-1]]
    left_side = [(0.0, float(row_px))
                 for row_px in np.linspace(height_px, 0.0, n_vertical_segments + 1)[:-1]]
    return top_side + right_side + bottom_side + left_side


def find_limit_pixel(
    accepted_pixel: tuple[float, float],
    rejected_pixel: tuple[float, float],
    *,
    camera_height_m: float,
    pitch_below_horizon_deg: float,
    heading_deg: float,
    roll_deg: float,
    camera: CameraConfig,
    min_angle_below_horizon_deg: float,
) -> tuple[float, float]:
    """Píxel del segmento entre ``accepted_pixel`` y ``rejected_pixel`` donde el rayo deja
    de aceptarse, buscado por bisección. Devuelve el último aceptado.

    Bisección: se prueba el punto medio; si se acepta, el límite está entre él y
    el rechazado; si no, entre el aceptado y él. Cada vuelta parte el tramo por
    la mitad. Siempre se devuelve un píxel aceptado, así que su proyección
    existe y queda dentro de la zona válida.
    """
    for _iteration in range(BISECTION_ITERATIONS):
        middle_pixel = ((accepted_pixel[0] + rejected_pixel[0]) / 2,
                        (accepted_pixel[1] + rejected_pixel[1]) / 2)
        middle_point_m = project_pixel_to_water(
            middle_pixel[0], middle_pixel[1], camera_height_m=camera_height_m,
            pitch_below_horizon_deg=pitch_below_horizon_deg, heading_deg=heading_deg,
            roll_deg=roll_deg, camera=camera,
            min_angle_below_horizon_deg=min_angle_below_horizon_deg)
        if middle_point_m is None:
            rejected_pixel = middle_pixel
        else:
            accepted_pixel = middle_pixel
    return accepted_pixel


def build_arc_points(
    start_point_m: tuple[float, float],
    end_point_m: tuple[float, float],
    *,
    radius_m: float,
    arc_step_deg: float,
) -> list[tuple[float, float]]:
    """Puntos del arco de radio ``radius_m`` centrado en el origen, de la dirección de
    ``start_point_m`` a la de ``end_point_m`` (sin incluirlas), en orden.

    Hay dos maneras de ir de una dirección a otra (en sentido horario o
    antihorario): se toma la más corta. Motivo: vista desde el punto bajo el
    UAS, la huella abarca como mucho el campo de visión más el roll (unos
    65–70°), así que ningún arco de la huella supera los 180°; el camino largo
    daría una vuelta por detrás del UAS y el polígono se cruzaría consigo mismo.
    Con dos tramos rechazados (p. ej., las dos esquinas de arriba), cada arco es
    corto y queda a un lado del rumbo. Si los dos caminos miden 180°, se gira
    en sentido horario (no ocurre en la huella). Dos puntos seguidos están como
    mucho a ``arc_step_deg`` vistos desde el origen.
    """
    # Paso 1: direcciones de los dos extremos, en grados desde el norte.
    start_azimuth_deg = _compute_azimuth_deg(start_point_m)
    end_azimuth_deg = _compute_azimuth_deg(end_point_m)
    # Paso 2: cuántos grados hay que girar en sentido horario para ir del
    # extremo inicial al final. «% 360» lo deja en [0, 360).
    clockwise_sweep_deg = (end_azimuth_deg - start_azimuth_deg) % 360
    # Paso 3: si el giro horario no pasa de media vuelta (180°), es el corto y se
    # gira en ese sentido (grados positivos); si pasa, el corto es el contrario
    # (grados negativos: lo que falta para la vuelta completa, 360°).
    if clockwise_sweep_deg <= 180:
        sweep_deg = clockwise_sweep_deg
    else:
        sweep_deg = clockwise_sweep_deg - 360
    # Paso 4: puntos repartidos por igual, sin superar arc_step_deg entre dos
    # seguidos; no se incluyen los extremos (los pone quien llama).
    n_segments = math.ceil(abs(sweep_deg) / arc_step_deg)
    arc_points = []
    for segment_index in range(1, n_segments):
        azimuth_rad = math.radians(start_azimuth_deg + sweep_deg * segment_index / n_segments)
        # Con la dirección medida desde el norte: este = R·sen, norte = R·cos.
        arc_points.append((radius_m * math.sin(azimuth_rad), radius_m * math.cos(azimuth_rad)))
    return arc_points


def compute_camera_footprint(
    *,
    camera_height_m: float,
    pitch_below_horizon_deg: float,
    heading_deg: float,
    roll_deg: float,
    camera: CameraConfig,
    config: GeorefConfig,
) -> ProjectedFootprint | None:
    """Huella de la cámara sobre el agua, o None si no hay huella útil.

    Proyecta los píxeles del borde de la imagen; cada tramo rechazado se
    sustituye por el arco de radio altura / tan(ángulo mínimo) entre sus dos
    límites exactos. Devuelve None si ningún píxel del borde se acepta o si
    quedan menos de 3 vértices (un tramo aceptado tan corto que el arco no
    añade ningún punto).

    Vértices: un lado recto de la imagen se ve recto sobre el agua (el modelo
    de cámara sin distorsión conserva las rectas), así que de cada lado solo
    hacen falta sus extremos: las esquinas aceptadas y los límites exactos. Los
    demás píxeles del borde sirven para saber dónde cambia de aceptado a
    rechazado, pero no se guardan como vértices.
    """
    projection_arguments = dict(
        camera_height_m=camera_height_m, pitch_below_horizon_deg=pitch_below_horizon_deg,
        heading_deg=heading_deg, roll_deg=roll_deg, camera=camera,
        min_angle_below_horizon_deg=config.min_angle_below_horizon_deg)
    width_px = float(camera.image_width_px)
    height_px = float(camera.image_height_px)
    image_corners_px = {(0.0, 0.0), (width_px, 0.0), (width_px, height_px), (0.0, height_px)}

    # Paso 1: proyectar los píxeles del borde de la imagen, en orden.
    perimeter_pixels = build_perimeter_pixels(camera, config.edge_step_px)
    projected_points_m = [project_pixel_to_water(column_px, row_px, **projection_arguments)
                          for column_px, row_px in perimeter_pixels]
    is_accepted = [point_m is not None for point_m in projected_points_m]
    if not any(is_accepted):
        return None  # todo el borde por encima del ángulo mínimo

    # Paso 2: recorrer el borde y sustituir cada tramo rechazado por un arco.
    if all(is_accepted):
        # Sin horizonte: la huella es el cuadrilátero de las cuatro esquinas.
        vertices_m = [point_m for pixel, point_m in zip(perimeter_pixels, projected_points_m)
                      if pixel in image_corners_px]
    else:
        # Radio del arco: todos los rayos con el ángulo mínimo cortan el agua a
        # esta distancia del punto bajo el UAS.
        arc_radius_m = camera_height_m / math.tan(
            math.radians(config.min_angle_below_horizon_deg))
        n_pixels = len(perimeter_pixels)
        # Se empieza en un píxel aceptado que va justo después de uno rechazado:
        # así ningún tramo rechazado queda partido entre el final y el principio
        # de la lista. (Con index = 0, index − 1 = −1 es el último de la lista.)
        start_index = next(index for index in range(n_pixels)
                           if is_accepted[index] and not is_accepted[index - 1])
        vertices_m = []
        for offset in range(n_pixels):
            index = (start_index + offset) % n_pixels
            next_index = (index + 1) % n_pixels
            if is_accepted[index]:
                if perimeter_pixels[index] in image_corners_px:
                    vertices_m.append(projected_points_m[index])
                if not is_accepted[next_index]:
                    # Empieza un tramo rechazado: límite exacto de salida.
                    exit_pixel = find_limit_pixel(perimeter_pixels[index],
                                                  perimeter_pixels[next_index],
                                                  **projection_arguments)
                    exit_point_m = project_pixel_to_water(*exit_pixel, **projection_arguments)
                    vertices_m.append(exit_point_m)
            elif is_accepted[next_index]:
                # Termina el tramo rechazado: límite exacto de entrada y, entre
                # la salida y la entrada, el arco por el camino más corto.
                entry_pixel = find_limit_pixel(perimeter_pixels[next_index],
                                               perimeter_pixels[index], **projection_arguments)
                entry_point_m = project_pixel_to_water(*entry_pixel, **projection_arguments)
                vertices_m.extend(build_arc_points(exit_point_m, entry_point_m,
                                                   radius_m=arc_radius_m,
                                                   arc_step_deg=config.arc_step_deg))
                vertices_m.append(entry_point_m)

    # Paso 3: con menos de 3 vértices no hay polígono. Si los hay, la huella
    # comprueba al crearse que el polígono es válido y tiene área.
    if len(vertices_m) < 3:
        return None
    return ProjectedFootprint(vertices_m=tuple(vertices_m))
