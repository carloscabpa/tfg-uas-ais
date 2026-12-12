# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del modelo de datos: objetos válidos, validaciones e inmutabilidad."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from tfg_uas_ais.datamodel import (
    AISMessage,
    AISPosition,
    Candidate,
    CorrelationResult,
    Detection,
    Footprint,
    FrameMeta,
    GeoDetection,
)

NAN = float("nan")
INF = float("inf")

# Instantes de prueba: uno correcto (UTC), uno sin zona y uno en UTC+1.
UTC_INSTANT = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
NAIVE_INSTANT = datetime(2026, 1, 1, 12, 0, 0)
UTC_PLUS_1_INSTANT = datetime(2026, 1, 1, 13, 0, 0, tzinfo=timezone(timedelta(hours=1)))

# Objetos válidos de referencia. Los tests de validación parten de ellos y
# cambian un solo campo con dataclasses.replace(), que crea un objeto nuevo
# llamando al constructor (y por tanto a __post_init__).
DETECTION = GeoDetection(detection_id="d1", x_m=120.0, y_m=-35.5, sigma_m=8.0)

MESSAGE = AISMessage(
    mmsi=224123456,
    timestamp_utc=UTC_INSTANT,
    x_m=100.0,
    y_m=50.0,
    sog_mps=3.5,
    cog_deg=90.0,
    ais_class="A",
    length_m=25.0,
)

POSITION = AISPosition(
    mmsi=224123456,
    x_m=110.5,
    y_m=50.0,
    sigma_m=12.0,
    sog_mps=3.5,
    cog_deg=90.0,
    ais_class="B",
    length_m=None,
    message_timestamp_utc=UTC_INSTANT,
    age_s=3.0,
    is_stale=False,
    is_extrapolated=True,
)

OBJECTS_WITH_POSITION = [DETECTION, MESSAGE, POSITION]


# --- Objetos válidos ---------------------------------------------------------


def test_geodetection_valida():
    """Una detección con valores correctos se crea y guarda sus campos."""
    assert DETECTION.detection_id == "d1"
    assert DETECTION.x_m == 120.0
    assert DETECTION.y_m == -35.5
    assert DETECTION.sigma_m == 8.0


def test_aismessage_valido():
    """Un mensaje AIS con valores correctos se crea y guarda sus campos."""
    assert MESSAGE.mmsi == 224123456
    assert MESSAGE.timestamp_utc == UTC_INSTANT
    assert MESSAGE.sog_mps == 3.5
    assert MESSAGE.cog_deg == 90.0
    assert MESSAGE.ais_class == "A"
    assert MESSAGE.length_m == 25.0


def test_aisposition_valida():
    """Una posición AIS con valores correctos (y eslora None) se crea."""
    assert POSITION.sigma_m == 12.0
    assert POSITION.length_m is None
    assert POSITION.message_timestamp_utc == UTC_INSTANT
    assert POSITION.age_s == 3.0
    assert POSITION.is_stale is False
    assert POSITION.is_extrapolated is True


@pytest.mark.parametrize("valid_changes", [
    {"cog_deg": 0.0},       # límite inferior del rumbo, incluido
    {"cog_deg": 359.9},     # justo por debajo del límite superior
    {"sog_mps": 0.0},       # barco parado
    {"age_s": 0.0},         # mensaje del mismo instante que la imagen
    {"length_m": 0.5},      # eslora pequeña pero positiva
])
def test_limites_validos_aisposition(valid_changes):
    """Los valores en el borde del intervalo válido se aceptan."""
    replace(POSITION, **valid_changes)  # no debe lanzar ninguna excepción


# --- Validaciones --------------------------------------------------------------
# Cada test cambia un campo a un valor inválido y comprueba que el constructor
# lanza ValueError. «match» comprueba además que el mensaje nombra el campo.


@pytest.mark.parametrize("valid_object", OBJECTS_WITH_POSITION)
@pytest.mark.parametrize("field_name", ["x_m", "y_m"])
@pytest.mark.parametrize("invalid_value", [NAN, INF, -INF])
def test_coordenada_no_finita(valid_object, field_name, invalid_value):
    """x_m e y_m deben ser números finitos en las tres clases."""
    with pytest.raises(ValueError, match=field_name):
        replace(valid_object, **{field_name: invalid_value})


@pytest.mark.parametrize("valid_object", [DETECTION, POSITION])
@pytest.mark.parametrize("invalid_value", [0.0, -1.0, NAN, INF])
def test_sigma_no_valida(valid_object, invalid_value):
    """sigma_m debe ser finita y > 0 en GeoDetection y AISPosition."""
    with pytest.raises(ValueError, match="sigma_m"):
        replace(valid_object, sigma_m=invalid_value)


@pytest.mark.parametrize("invalid_value", [-0.1, NAN, INF])
def test_edad_no_valida(invalid_value):
    """age_s debe ser finita y >= 0 en AISPosition."""
    with pytest.raises(ValueError, match="age_s"):
        replace(POSITION, age_s=invalid_value)


@pytest.mark.parametrize("valid_object", [MESSAGE, POSITION])
@pytest.mark.parametrize("invalid_value", [-0.1, NAN, INF])
def test_sog_no_valida(valid_object, invalid_value):
    """sog_mps debe ser finita y >= 0 en AISMessage y AISPosition."""
    with pytest.raises(ValueError, match="sog_mps"):
        replace(valid_object, sog_mps=invalid_value)


@pytest.mark.parametrize("valid_object", [MESSAGE, POSITION])
@pytest.mark.parametrize("invalid_value", [-1.0, 360.0, 400.0, NAN])
def test_cog_fuera_de_rango(valid_object, invalid_value):
    """cog_deg debe estar en [0, 360) en AISMessage y AISPosition."""
    with pytest.raises(ValueError, match="cog_deg"):
        replace(valid_object, cog_deg=invalid_value)


@pytest.mark.parametrize("valid_object", [MESSAGE, POSITION])
@pytest.mark.parametrize("invalid_value", ["C", "a", ""])
def test_clase_ais_invalida(valid_object, invalid_value):
    """ais_class debe ser exactamente "A" o "B" (se distinguen mayúsculas)."""
    with pytest.raises(ValueError, match="ais_class"):
        replace(valid_object, ais_class=invalid_value)


@pytest.mark.parametrize("valid_object", [MESSAGE, POSITION])
@pytest.mark.parametrize("invalid_value", [0.0, -5.0, NAN, INF])
def test_eslora_no_valida(valid_object, invalid_value):
    """length_m, si no es None, debe ser finita y > 0 en AISMessage y AISPosition."""
    with pytest.raises(ValueError, match="length_m"):
        replace(valid_object, length_m=invalid_value)


@pytest.mark.parametrize("invalid_instant", [NAIVE_INSTANT, UTC_PLUS_1_INSTANT])
def test_timestamp_mensaje_no_utc(invalid_instant):
    """timestamp_utc debe tener zona horaria con desfase UTC 0."""
    with pytest.raises(ValueError, match="timestamp_utc"):
        replace(MESSAGE, timestamp_utc=invalid_instant)


@pytest.mark.parametrize("invalid_instant", [NAIVE_INSTANT, UTC_PLUS_1_INSTANT])
def test_timestamp_posicion_no_utc(invalid_instant):
    """message_timestamp_utc debe tener zona horaria con desfase UTC 0."""
    with pytest.raises(ValueError, match="message_timestamp_utc"):
        replace(POSITION, message_timestamp_utc=invalid_instant)


# --- Inmutabilidad -------------------------------------------------------------


@pytest.mark.parametrize("valid_object", OBJECTS_WITH_POSITION)
def test_inmutable(valid_object):
    """Modificar un campo de un objeto ya creado lanza FrozenInstanceError."""
    with pytest.raises(FrozenInstanceError):
        valid_object.x_m = 0.0


# --- Huella --------------------------------------------------------------------
# Huella de referencia de los casos de prueba: x en [−100, 100], y en [−75, 75].
FOOTPRINT = Footprint(east_extent_m=200.0, north_extent_m=150.0)


@pytest.mark.parametrize("field_name", ["east_extent_m", "north_extent_m"])
@pytest.mark.parametrize("invalid_value", [0.0, -1.0, NAN, INF])
def test_huella_dimension_no_valida(field_name, invalid_value):
    """east_extent_m y north_extent_m deben ser finitos y > 0."""
    with pytest.raises(ValueError, match=field_name):
        replace(FOOTPRINT, **{field_name: invalid_value})


# Movido desde test_scenarios_generator.py: prueba Footprint.contains, que está
# en datamodel. Usa la huella de 160 × 90 m de la configuración por defecto del
# generador, de donde venía el test.
@pytest.mark.parametrize("x_m, y_m, expected_inside", [
    (0.0, 0.0, True),      # centro
    (80.0, 45.0, True),    # esquina, en el borde
    (-80.0, -45.0, True),  # esquina opuesta, en el borde
    (80.01, 0.0, False),   # justo fuera por el este
    (0.0, -45.01, False),  # justo fuera por el sur
])
def test_contains_incluye_el_borde(x_m, y_m, expected_inside):
    """contains() acepta el interior y el borde, y rechaza lo que queda fuera."""
    footprint = Footprint(east_extent_m=160.0, north_extent_m=90.0)
    assert footprint.contains(x_m, y_m) is expected_inside


@pytest.mark.parametrize("x_m, y_m, expected_distance_m", [
    (0.0, 0.0, 75.0),      # centro: el lado más cercano es el de arriba/abajo
    (90.0, 0.0, 10.0),     # cerca del lado derecho
    (-90.0, 0.0, 10.0),    # simétrico: cerca del lado izquierdo
    (0.0, 70.0, 5.0),      # cerca del lado de arriba
    (0.0, -70.0, 5.0),     # simétrico: cerca del lado de abajo
    (-95.0, -72.0, 3.0),   # esquina interior: se toma el lado más cercano (3 < 5)
    (100.0, 0.0, 0.0),     # sobre el borde: distancia 0
    (100.0, 75.0, 0.0),    # sobre la esquina
])
def test_huella_distancia_al_borde(x_m, y_m, expected_distance_m):
    """distance_to_edge_m es la distancia al lado más cercano de la huella."""
    assert FOOTPRINT.distance_to_edge_m(x_m, y_m) == pytest.approx(expected_distance_m)


@pytest.mark.parametrize("x_m, y_m", [
    (100.1, 0.0),   # justo fuera por la derecha
    (0.0, -75.1),   # justo fuera por abajo
    (150.0, 0.0),   # claramente fuera
    (NAN, 0.0),     # NaN no está dentro de la huella
])
def test_huella_distancia_punto_fuera(x_m, y_m):
    """Con un punto fuera de la huella, distance_to_edge_m lanza ValueError."""
    with pytest.raises(ValueError, match="distance_to_edge_m"):
        FOOTPRINT.distance_to_edge_m(x_m, y_m)


def test_huella_inmutable():
    """La huella no se puede modificar una vez creada."""
    with pytest.raises(FrozenInstanceError):
        FOOTPRINT.east_extent_m = 1.0


# --- Candidate -----------------------------------------------------------------


def test_candidate_valido():
    """Un candidato con solo detección, o con solo AIS, se crea; coste 0 incluido."""
    detection_candidate = Candidate(detection=DETECTION, ais=None, normalized_cost=0.0)
    ais_candidate = Candidate(detection=None, ais=POSITION, normalized_cost=1.5)
    assert detection_candidate.detection == DETECTION
    assert ais_candidate.ais == POSITION


@pytest.mark.parametrize("detection, ais", [
    (None, None),             # ninguno
    (DETECTION, POSITION),    # los dos
])
def test_candidate_sin_exactamente_uno(detection, ais):
    """Un candidato debe tener exactamente uno de detection o ais."""
    with pytest.raises(ValueError, match="exactamente uno"):
        Candidate(detection=detection, ais=ais, normalized_cost=1.0)


@pytest.mark.parametrize("invalid_value", [-0.1, NAN, INF, -INF])
def test_candidate_coste_no_valido(invalid_value):
    """normalized_cost debe ser finito y >= 0."""
    with pytest.raises(ValueError, match="normalized_cost"):
        Candidate(detection=DETECTION, ais=None, normalized_cost=invalid_value)


# --- CorrelationResult -----------------------------------------------------------
# Un resultado válido de cada categoría. Los tests de validación parten de
# ellos y cambian un campo con replace(), igual que con las clases anteriores.

CANDIDATE = Candidate(detection=None, ais=POSITION, normalized_cost=2.0)

COMPATIBLE_RESULT = CorrelationResult(
    category="compatible", detection=DETECTION, ais=POSITION,
    distance_m=5.0, normalized_cost=0.5, candidates=(CANDIDATE,),
)
AMBIGUOUS_RESULT = CorrelationResult(
    category="ambigua", detection=DETECTION, ais=POSITION,
    distance_m=27.0, normalized_cost=2.7, note="cerca de la barrera",
)
DETECTION_WITHOUT_AIS_RESULT = CorrelationResult(
    category="deteccion_sin_ais", detection=DETECTION, ais=None,
    distance_m=None, normalized_cost=None,
)
AIS_WITHOUT_DETECTION_RESULT = CorrelationResult(
    category="ais_sin_deteccion", detection=None, ais=POSITION,
    distance_m=None, normalized_cost=None, note="AIS obsoleto",
)
PAIRED_RESULTS = [COMPATIBLE_RESULT, AMBIGUOUS_RESULT]
UNPAIRED_RESULTS = [DETECTION_WITHOUT_AIS_RESULT, AIS_WITHOUT_DETECTION_RESULT]


def test_resultados_validos():
    """Un resultado de cada categoría se crea con los campos que le corresponden."""
    assert COMPATIBLE_RESULT.candidates == (CANDIDATE,)
    assert COMPATIBLE_RESULT.note == ""  # valor por defecto
    assert AMBIGUOUS_RESULT.note == "cerca de la barrera"
    assert DETECTION_WITHOUT_AIS_RESULT.candidates == ()  # valor por defecto
    assert AIS_WITHOUT_DETECTION_RESULT.ais == POSITION


def test_pareja_admite_coste_y_distancia_cero():
    """Distancia y coste 0 son válidos (detección y AIS en el mismo punto)."""
    replace(COMPATIBLE_RESULT, distance_m=0.0, normalized_cost=0.0)


@pytest.mark.parametrize("invalid_value", ["otra", "", "Compatible"])
def test_resultado_categoria_no_valida(invalid_value):
    """category debe ser una de las cuatro categorías (se distinguen mayúsculas)."""
    with pytest.raises(ValueError, match="category"):
        replace(COMPATIBLE_RESULT, category=invalid_value)


@pytest.mark.parametrize("invalid_value", [[CANDIDATE], (CANDIDATE, "no es un Candidate")])
def test_resultado_candidates_no_valido(invalid_value):
    """candidates debe ser una tupla (no una lista) y solo de Candidate."""
    with pytest.raises(ValueError, match="candidates"):
        replace(COMPATIBLE_RESULT, candidates=invalid_value)


@pytest.mark.parametrize("result", PAIRED_RESULTS)
@pytest.mark.parametrize("field_name", ["detection", "ais"])
def test_pareja_sin_detection_o_ais(result, field_name):
    """compatible y ambigua necesitan detección y AIS."""
    with pytest.raises(ValueError, match="obligatorios"):
        replace(result, **{field_name: None})


@pytest.mark.parametrize("result", PAIRED_RESULTS)
@pytest.mark.parametrize("field_name", ["distance_m", "normalized_cost"])
@pytest.mark.parametrize("invalid_value", [None, -0.1, NAN, INF, -INF])
def test_pareja_medida_no_valida(result, field_name, invalid_value):
    """En una pareja, distance_m y normalized_cost deben existir y ser finitos y >= 0."""
    with pytest.raises(ValueError, match=field_name):
        replace(result, **{field_name: invalid_value})


def test_ambigua_sin_nota():
    """Una pareja ambigua debe llevar el motivo en note."""
    with pytest.raises(ValueError, match="obligatoria"):
        replace(AMBIGUOUS_RESULT, note="")


@pytest.mark.parametrize("result", [COMPATIBLE_RESULT, DETECTION_WITHOUT_AIS_RESULT,
                                    AIS_WITHOUT_DETECTION_RESULT])
def test_nota_vacia_admitida_fuera_de_ambigua(result):
    """Fuera de ambigua, "" significa «sin nota» y es válido."""
    assert replace(result, note="").note == ""


@pytest.mark.parametrize("result", PAIRED_RESULTS + UNPAIRED_RESULTS)
@pytest.mark.parametrize("blank_note", [
    " ",       # un espacio
    "   ",     # varios espacios
    "\t",      # un tabulador
    " \n\t ",  # mezcla de espacios, salto de línea y tabulador
])
def test_nota_en_blanco(result, blank_note):
    """En ninguna categoría la nota puede estar en blanco."""
    with pytest.raises(ValueError, match="en blanco"):
        replace(result, note=blank_note)


@pytest.mark.parametrize("result", PAIRED_RESULTS + UNPAIRED_RESULTS)
def test_nota_minima_valida(result):
    """Frontera: un solo carácter visible, aunque tenga espacios alrededor, basta.

    Se guarda tal cual, sin recortar: la validación no cambia el dato.
    """
    assert replace(result, note=" x ").note == " x "


@pytest.mark.parametrize("changes", [
    {"ais": POSITION},   # sobra el AIS
    {"detection": None},  # falta la detección
])
def test_deteccion_sin_ais_campos_incorrectos(changes):
    """deteccion_sin_ais lleva solo la detección."""
    with pytest.raises(ValueError, match="deteccion_sin_ais"):
        replace(DETECTION_WITHOUT_AIS_RESULT, **changes)


@pytest.mark.parametrize("changes", [
    {"detection": DETECTION},  # sobra la detección
    {"ais": None},             # falta el AIS
])
def test_ais_sin_deteccion_campos_incorrectos(changes):
    """ais_sin_deteccion lleva solo el AIS."""
    with pytest.raises(ValueError, match="ais_sin_deteccion"):
        replace(AIS_WITHOUT_DETECTION_RESULT, **changes)


@pytest.mark.parametrize("result", UNPAIRED_RESULTS)
@pytest.mark.parametrize("field_name", ["distance_m", "normalized_cost"])
def test_sin_pareja_con_medida(result, field_name):
    """Sin pareja no hay distancia ni coste: deben ser None (también 0 se rechaza)."""
    with pytest.raises(ValueError, match=field_name):
        replace(result, **{field_name: 0.0})


@pytest.mark.parametrize("result", PAIRED_RESULTS + UNPAIRED_RESULTS)
def test_resultado_inmutable(result):
    """Un resultado no se puede modificar una vez creado."""
    with pytest.raises(FrozenInstanceError):
        result.note = "otra cosa"


# --- FrameMeta y Detection (I-10 e I-11) -------------------------------------------
# Se construyen dentro de funciones, no al cargar el fichero: si la validación
# fallara, solo caerían estos tests y no todo el fichero.

VALID_FRAME_FIELDS = dict(
    frame_id="3464.jpg", timestamp_utc=UTC_INSTANT, latitude_deg=47.67209,
    longitude_deg=9.267889, camera_height_m=10.0, height_sigma_m=1.5,
    pitch_below_horizon_deg=13.7, heading_deg=99.3, roll_deg=0.0, drone="mavic",
    site="lago_constanza", video_id="DJI_0032.MP4", frame_index=5415)
VALID_DETECTION_FIELDS = dict(
    detection_id="3464_gt_14810", frame_id="3464.jpg", left_px=100.0, top_px=200.0,
    right_px=150.0, bottom_px=220.0, confidence=None)


def test_framemeta_valida():
    """Con datos correctos se crea, también sin los campos opcionales."""
    FrameMeta(**VALID_FRAME_FIELDS)
    FrameMeta(**{**VALID_FRAME_FIELDS, "site": None, "video_id": None, "frame_index": None})


@pytest.mark.parametrize(
    "field_name, valid_limit",
    [("latitude_deg", 90.0), ("latitude_deg", -90.0), ("longitude_deg", 180.0),
     ("longitude_deg", -180.0), ("pitch_below_horizon_deg", 90.0),
     ("pitch_below_horizon_deg", -90.0), ("heading_deg", 0.0), ("height_sigma_m", 0.0),
     ("frame_index", 0)],
)
def test_limites_validos_framemeta(field_name, valid_limit):
    """Los extremos de cada rango se admiten (su pareja no válida está en el test siguiente)."""
    FrameMeta(**{**VALID_FRAME_FIELDS, field_name: valid_limit})


@pytest.mark.parametrize(
    "field_name, invalid_value",
    [("frame_id", ""), ("timestamp_utc", NAIVE_INSTANT), ("latitude_deg", NAN),
     ("latitude_deg", 90.001), ("longitude_deg", -180.001), ("camera_height_m", 0.0),
     ("camera_height_m", -1.0), ("height_sigma_m", -0.1), ("height_sigma_m", INF),
     ("pitch_below_horizon_deg", 90.001), ("heading_deg", 360.0), ("heading_deg", -0.001),
     ("roll_deg", NAN), ("frame_index", -1)],
)
def test_i10_framemeta_rechaza_valores_no_validos(field_name, invalid_value):
    """I-10: hora sin zona, coordenadas fuera de rango, altura ≤ 0, σ negativa,
    rumbo fuera de [0, 360), NaN, fotograma negativo o identificador vacío: ValueError."""
    with pytest.raises(ValueError, match=field_name):
        FrameMeta(**{**VALID_FRAME_FIELDS, field_name: invalid_value})


def test_detection_valida():
    """Una anotación (confianza None) y una predicción (confianza 0,9) se crean."""
    Detection(**VALID_DETECTION_FIELDS)
    Detection(**{**VALID_DETECTION_FIELDS, "confidence": 0.9})


@pytest.mark.parametrize(
    "changes",
    [dict(right_px=100.0),        # ancho 0
     dict(right_px=90.0),         # derecha antes que izquierda
     dict(bottom_px=200.0),       # alto 0
     dict(left_px=NAN),
     dict(confidence=1.2),
     dict(confidence=-0.1),
     dict(detection_id=""),
     dict(frame_id="")],
)
def test_i11_detection_rechaza_valores_no_validos(changes):
    """I-11: caja sin ancho o alto, NaN, confianza fuera de [0, 1] o identificador
    vacío: ValueError."""
    with pytest.raises(ValueError):
        Detection(**{**VALID_DETECTION_FIELDS, **changes})
