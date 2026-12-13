# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Proyección de un píxel de la imagen sobre el agua (modelo de cámara pinhole).

Convenios:

- Píxel (columna, fila) en coordenadas continuas: (0, 0) es la esquina
  superior izquierda de la imagen y (ancho, alto) la inferior derecha. El
  punto principal (por donde pasa el eje de la cámara) es el centro de la
  imagen.
- Resultado (x_m, y_m) en metros en el plano local ENU: x hacia el este,
  y hacia el norte, con origen en el punto del agua que queda justo debajo
  del UAS. El agua es el plano z = 0 y la cámara está a ``camera_height_m``
  por encima.
- Pitch: grados por debajo del horizonte (0° = horizontal, 90° = mirando
  hacia abajo). Rumbo: grados desde el norte en sentido horario. Roll
  positivo: el lado derecho de la imagen baja.

Este módulo no importa nada del simulador (``scenarios``): con datos reales
no lo hay.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

# Cambio de ejes fijo: de los ejes de la cámara (x a la derecha de la imagen,
# y hacia abajo en la imagen, z hacia delante) a los de una cámara nivelada que
# mira al norte, en el plano local ENU. Cada fila dice qué eje de la cámara
# corresponde al eje ENU de esa fila. Es un giro de verdad (determinante 1),
# no un reflejo: solo reordena los ejes y cambia el sentido de uno.
CAMERA_TO_LEVEL_NORTH = Rotation.from_matrix([
    [1, 0, 0],   # este = derecha de la imagen (x de la cámara)
    [0, 0, 1],   # norte = hacia delante (z de la cámara)
    [0, -1, 0],  # arriba = lo contrario de «hacia abajo en la imagen» (−y de la cámara)
])


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


def _validate_min_angle(min_angle_below_horizon_deg: float) -> None:
    """Comprueba que el ángulo mínimo es finito y está estrictamente entre 0 y 90°.

    Con 0° o menos se aceptarían rayos horizontales o por encima del horizonte,
    que nunca cortan el agua; con 90° solo se aceptaría el rayo que baja en
    vertical. La usan GeorefConfig y project_pixel_to_water, para que las dos
    apliquen la misma regla.
    """
    _require(math.isfinite(min_angle_below_horizon_deg)
             and 0 < min_angle_below_horizon_deg < 90,
             f"min_angle_below_horizon_deg debe ser finito y estar entre 0 y 90° "
             f"sin incluirlos (recibido: {min_angle_below_horizon_deg})")


@dataclass(frozen=True)
class CameraConfig:
    """Datos de la cámara que hacen falta para proyectar (intrínsecos)."""

    # px, ancho de la imagen. Medido: las 1.030 imágenes de validación de
    # SeaDronesSee con metadatos completos miden 3840 × 2160.
    image_width_px: int = 3840
    # px, alto de la imagen (misma medida).
    image_height_px: int = 2160
    # grados, ángulo que abarca la imagen de lado a lado. Medido por nosotros
    # con la fila del horizonte en cuatro imágenes del lago (salen 64–65°),
    # porque los metadatos no traen datos de la cámara (D22). Solo vale para
    # la cámara del Mavic.
    horizontal_fov_deg: float = 65.0

    def __post_init__(self) -> None:
        """Comprueba que el tamaño de la imagen es positivo y que el campo de visión
        está estrictamente entre 0 y 180°."""
        # Las condiciones incluyen math.isfinite para rechazar NaN e infinitos.
        _require(math.isfinite(self.image_width_px) and self.image_width_px > 0,
                 f"image_width_px debe ser > 0 px (recibido: {self.image_width_px})")
        _require(math.isfinite(self.image_height_px) and self.image_height_px > 0,
                 f"image_height_px debe ser > 0 px (recibido: {self.image_height_px})")
        # Una cámara pinhole no puede abarcar 180° o más: la focal saldría 0 o negativa.
        _require(math.isfinite(self.horizontal_fov_deg) and 0 < self.horizontal_fov_deg < 180,
                 f"horizontal_fov_deg debe estar entre 0 y 180° sin incluirlos "
                 f"(recibido: {self.horizontal_fov_deg})")


@dataclass(frozen=True)
class GeorefConfig:
    """Parámetros de la georreferenciación (después llevará los errores de Monte Carlo)."""

    # grados, ángulo mínimo por debajo del horizonte para aceptar un rayo.
    # Supuesto nuestro: cerca del horizonte cada píxel equivale a muchos metros
    # y la posición no sirve para emparejar (a 10 m de altura, un rayo a 5°
    # corta el agua a unos 114 m y uno a 3° a unos 190 m). Se ajustará con las
    # incertidumbres de Monte Carlo.
    min_angle_below_horizon_deg: float = 5.0
    # px, separación máxima entre los puntos del borde de la imagen que se
    # proyectan para dibujar la huella (decisión del autor). Con 40 px salen
    # unos 300 puntos. Un lado recto de la imagen sigue siendo recto sobre el
    # agua, así que el paso solo influye en dónde se empieza a buscar el límite
    # del tramo rechazado, que después se afina por bisección.
    edge_step_px: float = 40.0
    # grados, separación máxima entre los puntos con que se dibuja el arco que
    # cierra la huella cuando parte de la imagen queda por encima del ángulo
    # mínimo. Los segmentos rectos entre esos puntos quedan algo por dentro del
    # arco: como mucho R · (1 − cos(paso / 2)), con R = altura / tan(ángulo
    # mínimo). Con 0,1° son menos de 0,6 mm incluso en la imagen más alta del
    # dataset (132 m, R ≈ 1,5 km). Supuesto nuestro.
    arc_step_deg: float = 0.1

    def __post_init__(self) -> None:
        """Comprueba que el ángulo mínimo es finito y está entre 0 y 90° (sin incluirlos)
        y que los dos pasos de la huella son finitos y mayores que 0."""
        _validate_min_angle(self.min_angle_below_horizon_deg)
        _require(math.isfinite(self.edge_step_px) and self.edge_step_px > 0,
                 f"edge_step_px debe ser finito y > 0 px (recibido: {self.edge_step_px})")
        _require(math.isfinite(self.arc_step_deg) and self.arc_step_deg > 0,
                 f"arc_step_deg debe ser finito y > 0° (recibido: {self.arc_step_deg})")


def compute_focal_length_px(camera: CameraConfig) -> float:
    """Distancia focal en píxeles: (ancho/2) / tan(campo de visión horizontal/2).

    Sale de un triángulo rectángulo: desde la cámara, el borde derecho de la
    imagen está a media anchura del centro y se ve con medio campo de visión.
    """
    half_width_px = camera.image_width_px / 2  # del centro de la imagen a un lado
    half_fov_rad = math.radians(camera.horizontal_fov_deg / 2)  # del eje de la cámara a un lado
    return half_width_px / math.tan(half_fov_rad)


def compute_reference_pixel(
    left_px: float, top_px: float, right_px: float, bottom_px: float
) -> tuple[float, float]:
    """Píxel que representa a una caja: el centro de su borde inferior.

    Ese punto aproxima la línea de flotación, que es lo que está en el agua.
    Recibe la caja completa (las cuatro esquinas, como las da el detector),
    aunque el borde superior (``top_px``) no hace falta para este cálculo.
    """
    return ((left_px + right_px) / 2, bottom_px)  # mitad entre izquierda y derecha, abajo


def compute_ray_directions_enu(
    column_px: float,
    row_px: float,
    *,
    pitch_below_horizon_deg: np.ndarray,
    heading_deg: np.ndarray,
    roll_deg: np.ndarray,
    horizontal_fov_deg: np.ndarray,
    image_width_px: int,
    image_height_px: int,
) -> np.ndarray:
    """Direcciones (vectores unitarios este, norte, arriba) de los rayos que salen por un
    mismo píxel con N orientaciones de la cámara y N campos de visión distintos.

    Devuelve un array N × 3: la fila i es el rayo de la orientación i. Es la
    versión para muchas muestras a la vez (Monte Carlo): NumPy y SciPy hacen las
    N cuentas de una vez, mucho más rápido que un bucle de Python. Las funciones
    de un solo rayo la llaman con N = 1, así que el convenio de los giros está
    escrito solo aquí.

    Lanza ValueError si los cuatro arrays no son de una dimensión y de la misma
    longitud, o si algún campo de visión no está estrictamente entre 0 y 180°.
    No comprueba el resto de los datos: lo hace quien la llama.
    """
    # Paso 0: los cuatro arrays, como arrays de NumPy de números reales, y de la
    # misma longitud (una orientación completa por muestra).
    pitch_deg = np.asarray(pitch_below_horizon_deg, dtype=float)
    heading_samples_deg = np.asarray(heading_deg, dtype=float)
    roll_samples_deg = np.asarray(roll_deg, dtype=float)
    fov_deg = np.asarray(horizontal_fov_deg, dtype=float)
    _require(pitch_deg.ndim == 1
             and pitch_deg.shape == heading_samples_deg.shape == roll_samples_deg.shape
             == fov_deg.shape,
             f"pitch, rumbo, roll y campo de visión deben ser arrays de una dimensión y de la "
             f"misma longitud (recibido: {pitch_deg.shape}, {heading_samples_deg.shape}, "
             f"{roll_samples_deg.shape}, {fov_deg.shape})")
    # Una cámara pinhole no puede abarcar 180° o más (como en CameraConfig).
    _require(bool(np.all((fov_deg > 0) & (fov_deg < 180))),
             "cada campo de visión debe estar entre 0 y 180° sin incluirlos")
    n_rays = len(pitch_deg)

    # Paso 1: el rayo en los ejes de la cámara. La imagen es como una pantalla
    # a una distancia igual a la focal: el píxel está a (columna − centro) a la
    # derecha y a (fila − centro) hacia abajo del eje de la cámara. La focal de
    # cada muestra sale de su campo de visión, con la misma fórmula que
    # compute_focal_length_px: (ancho/2) / tan(campo de visión/2).
    focal_px = (image_width_px / 2) / np.tan(np.radians(fov_deg / 2))
    ray_camera = np.column_stack([np.full(n_rays, column_px - image_width_px / 2),
                                  np.full(n_rays, row_px - image_height_px / 2),
                                  focal_px])
    # Paso 2: los mismos rayos con la cámara nivelada mirando al norte.
    ray_level_north = CAMERA_TO_LEVEL_NORTH.apply(ray_camera)
    # Paso 3: los tres giros sobre los ejes fijos (minúsculas en "yxz"), en este
    # orden: roll alrededor del norte, pitch alrededor del este, rumbo alrededor
    # de la vertical. Un ángulo positivo gira en sentido antihorario visto desde
    # la punta del eje, así que:
    # - pitch con signo menos: el giro positivo levantaría la vista y queremos bajarla;
    # - rumbo con signo menos: el giro positivo va del norte al oeste y el rumbo
    #   va del norte al este (sentido horario);
    # - roll sin signo: el giro positivo baja el lado este, que es el lado derecho
    #   de la imagen (nuestro convenio).
    # Con N filas de ángulos, Rotation guarda N giros y aplica a cada rayo el suyo.
    camera_attitudes = Rotation.from_euler(
        "yxz", np.column_stack([roll_samples_deg, -pitch_deg, -heading_samples_deg]),
        degrees=True)
    ray_enu = camera_attitudes.apply(ray_level_north)
    # Paso 4: longitud 1 (cada fila dividida por su longitud); solo importa la dirección.
    return ray_enu / np.linalg.norm(ray_enu, axis=1, keepdims=True)


def compute_ray_direction_enu(
    column_px: float,
    row_px: float,
    *,
    pitch_below_horizon_deg: float,
    heading_deg: float,
    roll_deg: float,
    camera: CameraConfig,
) -> np.ndarray:
    """Dirección (vector unitario este, norte, arriba) del rayo que sale de la cámara por ese píxel.

    Es compute_ray_directions_enu con una sola orientación (N = 1). No valida
    los datos: lo hace project_pixel_to_water, que es la función que se usa
    desde fuera.
    """
    ray_directions_enu = compute_ray_directions_enu(
        column_px, row_px, pitch_below_horizon_deg=np.array([pitch_below_horizon_deg]),
        heading_deg=np.array([heading_deg]), roll_deg=np.array([roll_deg]),
        horizontal_fov_deg=np.array([camera.horizontal_fov_deg]),
        image_width_px=camera.image_width_px, image_height_px=camera.image_height_px)
    return ray_directions_enu[0]  # la única fila


def intersect_rays_with_water(
    ray_directions_enu: np.ndarray,
    camera_heights_m: np.ndarray,
    min_angle_below_horizon_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Punto del agua donde corta cada rayo, para N rayos a la vez.

    ``ray_directions_enu`` es N × 3 (vectores unitarios este, norte, arriba) y
    ``camera_heights_m`` tiene N alturas: la cámara de la fila i está en
    (0, 0, altura i). Devuelve dos arrays:

    - los puntos (N × 2, x este e y norte en metros), con NaN en las filas rechazadas;
    - si cada rayo se acepta (N valores True/False).

    Un rayo se rechaza si baja menos de ``min_angle_below_horizon_deg`` por
    debajo del horizonte (incluye los horizontales y los que suben, que nunca
    llegan al agua) o si su altura es 0 o negativa (la cámara estaría bajo el
    agua; solo pasa con alturas perturbadas en el Monte Carlo). Es la única
    regla de rechazo de georef/: la usan la proyección de un píxel y el Monte Carlo.

    Lanza ValueError si las formas no casan o si el ángulo mínimo no está
    estrictamente entre 0 y 90°.
    """
    ray_directions = np.asarray(ray_directions_enu, dtype=float)
    heights_m = np.asarray(camera_heights_m, dtype=float)
    _require(ray_directions.ndim == 2 and ray_directions.shape[1] == 3
             and heights_m.shape == (len(ray_directions),),
             f"hacen falta N rayos de 3 componentes y N alturas (recibido: rayos "
             f"{ray_directions.shape}, alturas {heights_m.shape})")
    _validate_min_angle(min_angle_below_horizon_deg)
    east_components = ray_directions[:, 0]
    north_components = ray_directions[:, 1]
    up_components = ray_directions[:, 2]

    # Paso 1: cuántos grados baja cada rayo por debajo del horizonte: lo que baja
    # (−arriba) frente a lo que avanza en horizontal. Negativo si sube.
    horizontal_components = np.hypot(east_components, north_components)
    angles_below_horizon_deg = np.degrees(np.arctan2(-up_components, horizontal_components))
    # Paso 2: se aceptan los que bajan al menos el ángulo mínimo desde una altura positiva.
    accepted = (angles_below_horizon_deg >= min_angle_below_horizon_deg) & (heights_m > 0)

    # Paso 3: corte con el agua de los aceptados. La cámara está en
    # (0, 0, altura) y el rayo avanza t veces su dirección; llega al agua
    # (altura 0) cuando altura + t · arriba = 0, es decir, t = −altura / arriba.
    # El paso 2 garantiza que arriba < 0 en los aceptados, así que t es positivo.
    points_m = np.full((len(ray_directions), 2), np.nan)
    distances_along_ray_m = -heights_m[accepted] / up_components[accepted]
    points_m[accepted, 0] = distances_along_ray_m * east_components[accepted]
    points_m[accepted, 1] = distances_along_ray_m * north_components[accepted]
    return points_m, accepted


def project_pixel_to_water(
    column_px: float,
    row_px: float,
    *,
    camera_height_m: float,
    pitch_below_horizon_deg: float,
    heading_deg: float,
    roll_deg: float,
    camera: CameraConfig,
    min_angle_below_horizon_deg: float,
) -> tuple[float, float] | None:
    """Punto del agua (x_m, y_m) que se ve en ese píxel, o None si se rechaza.

    Se rechaza (None) si el rayo baja menos de ``min_angle_below_horizon_deg``
    por debajo del horizonte; eso incluye los rayos horizontales y los que
    apuntan por encima del horizonte, que nunca llegan al agua.

    Lanza ValueError si la altura no es positiva, si algún valor no es finito,
    si el píxel está fuera de la imagen (el borde cuenta como dentro) o si el
    ángulo mínimo no está estrictamente entre 0 y 90°.
    """
    # Paso 1: comprobar los datos. Primero que todos son números finitos (ni NaN
    # ni infinito), porque las demás comprobaciones no sirven con un NaN.
    for argument_name, value in (("column_px", column_px), ("row_px", row_px),
                                 ("camera_height_m", camera_height_m),
                                 ("pitch_below_horizon_deg", pitch_below_horizon_deg),
                                 ("heading_deg", heading_deg), ("roll_deg", roll_deg)):
        _require(math.isfinite(value), f"{argument_name} debe ser finito (recibido: {value})")
    _require(camera_height_m > 0,
             f"camera_height_m debe ser > 0 m (recibido: {camera_height_m})")
    # El borde cuenta como dentro: las esquinas de la imagen son (0, 0) y (ancho, alto).
    _require(0 <= column_px <= camera.image_width_px and 0 <= row_px <= camera.image_height_px,
             f"el píxel ({column_px}, {row_px}) está fuera de la imagen de "
             f"{camera.image_width_px} × {camera.image_height_px} px")
    _validate_min_angle(min_angle_below_horizon_deg)

    # Paso 2: dirección del rayo que sale de la cámara por ese píxel.
    ray_enu = compute_ray_direction_enu(
        column_px, row_px, pitch_below_horizon_deg=pitch_below_horizon_deg,
        heading_deg=heading_deg, roll_deg=roll_deg, camera=camera)

    # Paso 3: corte con el agua, con la misma regla de rechazo que el Monte
    # Carlo (intersect_rays_with_water, con un solo rayo: N = 1).
    points_m, accepted = intersect_rays_with_water(
        ray_enu[np.newaxis, :], np.array([camera_height_m]), min_angle_below_horizon_deg)
    if not accepted[0]:
        return None  # demasiado cerca del horizonte, horizontal o por encima
    # Como float de Python (no de NumPy), igual que antes de vectorizar.
    return (float(points_m[0, 0]), float(points_m[0, 1]))
