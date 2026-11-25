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
    Footprint,
    GeoDetection,
)

NAN = float("nan")
INF = float("inf")

# Instantes de prueba: uno correcto (UTC), uno sin zona y uno en UTC+1.
INSTANTE_UTC = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
INSTANTE_SIN_ZONA = datetime(2026, 1, 1, 12, 0, 0)
INSTANTE_UTC_MAS_1 = datetime(2026, 1, 1, 13, 0, 0, tzinfo=timezone(timedelta(hours=1)))

# Objetos válidos de referencia. Los tests de validación parten de ellos y
# cambian un solo campo con dataclasses.replace(), que crea un objeto nuevo
# llamando al constructor (y por tanto a __post_init__).
DETECCION = GeoDetection(det_id="d1", x_m=120.0, y_m=-35.5, sigma_m=8.0)

MENSAJE = AISMessage(
    mmsi=224123456,
    timestamp_utc=INSTANTE_UTC,
    x_m=100.0,
    y_m=50.0,
    sog_mps=3.5,
    cog_deg=90.0,
    ais_class="A",
    length_m=25.0,
)

POSICION = AISPosition(
    mmsi=224123456,
    x_m=110.5,
    y_m=50.0,
    sigma_m=12.0,
    sog_mps=3.5,
    cog_deg=90.0,
    ais_class="B",
    length_m=None,
    msg_timestamp=INSTANTE_UTC,
    age_s=3.0,
    stale=False,
    extrapolated=True,
)

TODAS = [DETECCION, MENSAJE, POSICION]


# --- Objetos válidos ---------------------------------------------------------


def test_geodetection_valida():
    """Una detección con valores correctos se crea y guarda sus campos."""
    assert DETECCION.det_id == "d1"
    assert DETECCION.x_m == 120.0
    assert DETECCION.y_m == -35.5
    assert DETECCION.sigma_m == 8.0


def test_aismessage_valido():
    """Un mensaje AIS con valores correctos se crea y guarda sus campos."""
    assert MENSAJE.mmsi == 224123456
    assert MENSAJE.timestamp_utc == INSTANTE_UTC
    assert MENSAJE.sog_mps == 3.5
    assert MENSAJE.cog_deg == 90.0
    assert MENSAJE.ais_class == "A"
    assert MENSAJE.length_m == 25.0


def test_aisposition_valida():
    """Una posición AIS con valores correctos (y eslora None) se crea."""
    assert POSICION.sigma_m == 12.0
    assert POSICION.length_m is None
    assert POSICION.msg_timestamp == INSTANTE_UTC
    assert POSICION.age_s == 3.0
    assert POSICION.stale is False
    assert POSICION.extrapolated is True


@pytest.mark.parametrize("cambios", [
    {"cog_deg": 0.0},       # límite inferior del rumbo, incluido
    {"cog_deg": 359.9},     # justo por debajo del límite superior
    {"sog_mps": 0.0},       # barco parado
    {"age_s": 0.0},         # mensaje del mismo instante que la imagen
    {"length_m": 0.5},      # eslora pequeña pero positiva
])
def test_limites_validos_aisposition(cambios):
    """Los valores en el borde del intervalo válido se aceptan."""
    replace(POSICION, **cambios)  # no debe lanzar ninguna excepción


# --- Validaciones --------------------------------------------------------------
# Cada test cambia un campo a un valor inválido y comprueba que el constructor
# lanza ValueError. «match» comprueba además que el mensaje nombra el campo.


@pytest.mark.parametrize("objeto", TODAS)
@pytest.mark.parametrize("campo", ["x_m", "y_m"])
@pytest.mark.parametrize("valor", [NAN, INF, -INF])
def test_coordenada_no_finita(objeto, campo, valor):
    """x_m e y_m deben ser números finitos en las tres clases."""
    with pytest.raises(ValueError, match=campo):
        replace(objeto, **{campo: valor})


@pytest.mark.parametrize("objeto", [DETECCION, POSICION])
@pytest.mark.parametrize("valor", [0.0, -1.0, NAN, INF])
def test_sigma_no_valida(objeto, valor):
    """sigma_m debe ser finita y > 0 en GeoDetection y AISPosition."""
    with pytest.raises(ValueError, match="sigma_m"):
        replace(objeto, sigma_m=valor)


@pytest.mark.parametrize("valor", [-0.1, NAN, INF])
def test_edad_no_valida(valor):
    """age_s debe ser finita y >= 0 en AISPosition."""
    with pytest.raises(ValueError, match="age_s"):
        replace(POSICION, age_s=valor)


@pytest.mark.parametrize("objeto", [MENSAJE, POSICION])
@pytest.mark.parametrize("valor", [-0.1, NAN, INF])
def test_sog_no_valida(objeto, valor):
    """sog_mps debe ser finita y >= 0 en AISMessage y AISPosition."""
    with pytest.raises(ValueError, match="sog_mps"):
        replace(objeto, sog_mps=valor)


@pytest.mark.parametrize("objeto", [MENSAJE, POSICION])
@pytest.mark.parametrize("valor", [-1.0, 360.0, 400.0, NAN])
def test_cog_fuera_de_rango(objeto, valor):
    """cog_deg debe estar en [0, 360) en AISMessage y AISPosition."""
    with pytest.raises(ValueError, match="cog_deg"):
        replace(objeto, cog_deg=valor)


@pytest.mark.parametrize("objeto", [MENSAJE, POSICION])
@pytest.mark.parametrize("valor", ["C", "a", ""])
def test_clase_ais_invalida(objeto, valor):
    """ais_class debe ser exactamente "A" o "B" (se distinguen mayúsculas)."""
    with pytest.raises(ValueError, match="ais_class"):
        replace(objeto, ais_class=valor)


@pytest.mark.parametrize("objeto", [MENSAJE, POSICION])
@pytest.mark.parametrize("valor", [0.0, -5.0, NAN, INF])
def test_eslora_no_valida(objeto, valor):
    """length_m, si no es None, debe ser finita y > 0 en AISMessage y AISPosition."""
    with pytest.raises(ValueError, match="length_m"):
        replace(objeto, length_m=valor)


@pytest.mark.parametrize("instante", [INSTANTE_SIN_ZONA, INSTANTE_UTC_MAS_1])
def test_timestamp_mensaje_no_utc(instante):
    """timestamp_utc debe tener zona horaria con desfase UTC 0."""
    with pytest.raises(ValueError, match="timestamp_utc"):
        replace(MENSAJE, timestamp_utc=instante)


@pytest.mark.parametrize("instante", [INSTANTE_SIN_ZONA, INSTANTE_UTC_MAS_1])
def test_timestamp_posicion_no_utc(instante):
    """msg_timestamp debe tener zona horaria con desfase UTC 0."""
    with pytest.raises(ValueError, match="msg_timestamp"):
        replace(POSICION, msg_timestamp=instante)


# --- Inmutabilidad -------------------------------------------------------------


@pytest.mark.parametrize("objeto", TODAS)
def test_inmutable(objeto):
    """Modificar un campo de un objeto ya creado lanza FrozenInstanceError."""
    with pytest.raises(FrozenInstanceError):
        objeto.x_m = 0.0


# --- Huella --------------------------------------------------------------------
# Huella de referencia de los casos de prueba: x en [−100, 100], y en [−75, 75].
HUELLA = Footprint(width_m=200.0, height_m=150.0)


@pytest.mark.parametrize("campo", ["width_m", "height_m"])
@pytest.mark.parametrize("valor", [0.0, -1.0, NAN, INF])
def test_huella_dimension_no_valida(campo, valor):
    """width_m y height_m deben ser finitos y > 0."""
    with pytest.raises(ValueError, match=campo):
        replace(HUELLA, **{campo: valor})


@pytest.mark.parametrize("x, y, esperada", [
    (0.0, 0.0, 75.0),      # centro: el lado más cercano es el de arriba/abajo
    (90.0, 0.0, 10.0),     # cerca del lado derecho
    (-90.0, 0.0, 10.0),    # simétrico: cerca del lado izquierdo
    (0.0, 70.0, 5.0),      # cerca del lado de arriba
    (0.0, -70.0, 5.0),     # simétrico: cerca del lado de abajo
    (-95.0, -72.0, 3.0),   # esquina interior: se toma el lado más cercano (3 < 5)
    (100.0, 0.0, 0.0),     # sobre el borde: distancia 0
    (100.0, 75.0, 0.0),    # sobre la esquina
])
def test_huella_distancia_al_borde(x, y, esperada):
    """distance_to_edge_m es la distancia al lado más cercano de la huella."""
    assert HUELLA.distance_to_edge_m(x, y) == pytest.approx(esperada)


@pytest.mark.parametrize("x, y", [
    (100.1, 0.0),   # justo fuera por la derecha
    (0.0, -75.1),   # justo fuera por abajo
    (150.0, 0.0),   # claramente fuera
    (NAN, 0.0),     # NaN no está dentro de la huella
])
def test_huella_distancia_punto_fuera(x, y):
    """Con un punto fuera de la huella, distance_to_edge_m lanza ValueError."""
    with pytest.raises(ValueError, match="distance_to_edge_m"):
        HUELLA.distance_to_edge_m(x, y)


def test_huella_inmutable():
    """La huella no se puede modificar una vez creada."""
    with pytest.raises(FrozenInstanceError):
        HUELLA.width_m = 1.0


# --- Candidate -----------------------------------------------------------------


def test_candidate_valido():
    """Un candidato con solo detección, o con solo AIS, se crea; coste 0 incluido."""
    con_deteccion = Candidate(detection=DETECCION, ais=None, normalized_cost=0.0)
    con_ais = Candidate(detection=None, ais=POSICION, normalized_cost=1.5)
    assert con_deteccion.detection == DETECCION
    assert con_ais.ais == POSICION


@pytest.mark.parametrize("detection, ais", [
    (None, None),             # ninguno
    (DETECCION, POSICION),    # los dos
])
def test_candidate_sin_exactamente_uno(detection, ais):
    """Un candidato debe tener exactamente uno de detection o ais."""
    with pytest.raises(ValueError, match="exactamente uno"):
        Candidate(detection=detection, ais=ais, normalized_cost=1.0)


@pytest.mark.parametrize("valor", [-0.1, NAN, INF, -INF])
def test_candidate_coste_no_valido(valor):
    """normalized_cost debe ser finito y >= 0."""
    with pytest.raises(ValueError, match="normalized_cost"):
        Candidate(detection=DETECCION, ais=None, normalized_cost=valor)


# --- CorrelationResult -----------------------------------------------------------
# Un resultado válido de cada categoría. Los tests de validación parten de
# ellos y cambian un campo con replace(), igual que con las clases anteriores.

CANDIDATO = Candidate(detection=None, ais=POSICION, normalized_cost=2.0)

COMPATIBLE = CorrelationResult(
    category="compatible", detection=DETECCION, ais=POSICION,
    distance_m=5.0, normalized_cost=0.5, candidates=(CANDIDATO,),
)
AMBIGUA = CorrelationResult(
    category="ambigua", detection=DETECCION, ais=POSICION,
    distance_m=27.0, normalized_cost=2.7, note="cerca de la barrera",
)
DETECCION_SIN_AIS = CorrelationResult(
    category="deteccion_sin_ais", detection=DETECCION, ais=None,
    distance_m=None, normalized_cost=None,
)
AIS_SIN_DETECCION = CorrelationResult(
    category="ais_sin_deteccion", detection=None, ais=POSICION,
    distance_m=None, normalized_cost=None, note="AIS obsoleto",
)
PAREJAS = [COMPATIBLE, AMBIGUA]
SIN_PAREJA = [DETECCION_SIN_AIS, AIS_SIN_DETECCION]


def test_resultados_validos():
    """Un resultado de cada categoría se crea con los campos que le corresponden."""
    assert COMPATIBLE.candidates == (CANDIDATO,)
    assert COMPATIBLE.note == ""  # valor por defecto
    assert AMBIGUA.note == "cerca de la barrera"
    assert DETECCION_SIN_AIS.candidates == ()  # valor por defecto
    assert AIS_SIN_DETECCION.ais == POSICION


def test_pareja_admite_coste_y_distancia_cero():
    """Distancia y coste 0 son válidos (detección y AIS en el mismo punto)."""
    replace(COMPATIBLE, distance_m=0.0, normalized_cost=0.0)


@pytest.mark.parametrize("valor", ["otra", "", "Compatible"])
def test_resultado_categoria_no_valida(valor):
    """category debe ser una de las cuatro categorías (se distinguen mayúsculas)."""
    with pytest.raises(ValueError, match="category"):
        replace(COMPATIBLE, category=valor)


@pytest.mark.parametrize("valor", [[CANDIDATO], (CANDIDATO, "no es un Candidate")])
def test_resultado_candidates_no_valido(valor):
    """candidates debe ser una tupla (no una lista) y solo de Candidate."""
    with pytest.raises(ValueError, match="candidates"):
        replace(COMPATIBLE, candidates=valor)


@pytest.mark.parametrize("resultado", PAREJAS)
@pytest.mark.parametrize("campo", ["detection", "ais"])
def test_pareja_sin_detection_o_ais(resultado, campo):
    """compatible y ambigua necesitan detección y AIS."""
    with pytest.raises(ValueError, match="obligatorios"):
        replace(resultado, **{campo: None})


@pytest.mark.parametrize("resultado", PAREJAS)
@pytest.mark.parametrize("campo", ["distance_m", "normalized_cost"])
@pytest.mark.parametrize("valor", [None, -0.1, NAN, INF, -INF])
def test_pareja_medida_no_valida(resultado, campo, valor):
    """En una pareja, distance_m y normalized_cost deben existir y ser finitos y >= 0."""
    with pytest.raises(ValueError, match=campo):
        replace(resultado, **{campo: valor})


def test_ambigua_sin_nota():
    """Una pareja ambigua debe llevar el motivo en note."""
    with pytest.raises(ValueError, match="obligatoria"):
        replace(AMBIGUA, note="")


@pytest.mark.parametrize("resultado", [COMPATIBLE, DETECCION_SIN_AIS, AIS_SIN_DETECCION])
def test_nota_vacia_admitida_fuera_de_ambigua(resultado):
    """Fuera de ambigua, "" significa «sin nota» y es válido."""
    assert replace(resultado, note="").note == ""


@pytest.mark.parametrize("resultado", PAREJAS + SIN_PAREJA)
@pytest.mark.parametrize("nota", [
    " ",       # un espacio
    "   ",     # varios espacios
    "\t",      # un tabulador
    " \n\t ",  # mezcla de espacios, salto de línea y tabulador
])
def test_nota_en_blanco(resultado, nota):
    """En ninguna categoría la nota puede estar en blanco."""
    with pytest.raises(ValueError, match="en blanco"):
        replace(resultado, note=nota)


@pytest.mark.parametrize("resultado", PAREJAS + SIN_PAREJA)
def test_nota_minima_valida(resultado):
    """Frontera: un solo carácter visible, aunque tenga espacios alrededor, basta.

    Se guarda tal cual, sin recortar: la validación no cambia el dato.
    """
    assert replace(resultado, note=" x ").note == " x "


@pytest.mark.parametrize("cambios", [
    {"ais": POSICION},   # sobra el AIS
    {"detection": None},  # falta la detección
])
def test_deteccion_sin_ais_campos_incorrectos(cambios):
    """deteccion_sin_ais lleva solo la detección."""
    with pytest.raises(ValueError, match="deteccion_sin_ais"):
        replace(DETECCION_SIN_AIS, **cambios)


@pytest.mark.parametrize("cambios", [
    {"detection": DETECCION},  # sobra la detección
    {"ais": None},             # falta el AIS
])
def test_ais_sin_deteccion_campos_incorrectos(cambios):
    """ais_sin_deteccion lleva solo el AIS."""
    with pytest.raises(ValueError, match="ais_sin_deteccion"):
        replace(AIS_SIN_DETECCION, **cambios)


@pytest.mark.parametrize("resultado", SIN_PAREJA)
@pytest.mark.parametrize("campo", ["distance_m", "normalized_cost"])
def test_sin_pareja_con_medida(resultado, campo):
    """Sin pareja no hay distancia ni coste: deben ser None (también 0 se rechaza)."""
    with pytest.raises(ValueError, match=campo):
        replace(resultado, **{campo: 0.0})


@pytest.mark.parametrize("resultado", PAREJAS + SIN_PAREJA)
def test_resultado_inmutable(resultado):
    """Un resultado no se puede modificar una vez creado."""
    with pytest.raises(FrozenInstanceError):
        resultado.note = "otra cosa"
