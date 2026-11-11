# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del modelo de datos: objetos válidos, validaciones e inmutabilidad."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from tfg_uas_ais.datamodel import AISMessage, AISPosition, GeoDetection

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
