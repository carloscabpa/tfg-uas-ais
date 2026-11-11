# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del generador de escenarios: configuración, barcos y huella."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tfg_uas_ais.scenarios.generator import (
    Footprint,
    ScenarioConfig,
    Vessel,
    footprint_from_config,
    generate_vessels,
    velocity_components,
)

NAN = float("nan")
INF = float("inf")
CONFIG = ScenarioConfig()  # configuración por defecto


def barcos(config=CONFIG, semilla=42):
    """Genera los barcos de una configuración con un Generator nuevo de esa semilla."""
    return generate_vessels(config, np.random.default_rng(semilla))


# --- Configuración ---------------------------------------------------------------


def test_config_por_defecto_valida():
    """La configuración por defecto se crea y tiene los valores acordados."""
    assert CONFIG.n_vessels == 20
    assert CONFIG.sigma_geo_m == 10.0
    assert CONFIG.sigma_sog_mps == 0.2
    assert CONFIG.sigma_cog_deg == 3.0
    assert CONFIG.t_image_utc.utcoffset() == timedelta(0)


def test_config_inmutable():
    """Modificar un campo de la configuración lanza FrozenInstanceError."""
    with pytest.raises(FrozenInstanceError):
        CONFIG.n_vessels = 5


@pytest.mark.parametrize("campo, valor", [
    ("n_vessels", 0),
    ("frac_without_ais", -0.1), ("frac_without_ais", 1.1), ("frac_without_ais", NAN),
    ("frac_class_b", -0.1), ("frac_class_b", 1.1), ("frac_class_b", NAN),
    ("sog_min_mps", -1.0), ("sog_min_mps", NAN),
    ("sog_max_mps", INF), ("sog_max_mps", NAN),
    ("report_interval_a_s", 0.0), ("report_interval_a_s", INF), ("report_interval_a_s", NAN),
    ("report_interval_b_s", 0.0), ("report_interval_b_s", INF), ("report_interval_b_s", NAN),
    ("sigma_gps_m", -1.0), ("sigma_gps_m", INF), ("sigma_gps_m", NAN),
    ("sigma_sog_mps", -0.1), ("sigma_sog_mps", INF), ("sigma_sog_mps", NAN),
    ("sigma_cog_deg", -0.1), ("sigma_cog_deg", INF), ("sigma_cog_deg", NAN),
    ("sigma_geo_m", 0.0), ("sigma_geo_m", INF), ("sigma_geo_m", NAN),
    ("p_detection", -0.1), ("p_detection", 1.1), ("p_detection", NAN),
    ("footprint_width_m", 0.0), ("footprint_width_m", INF), ("footprint_width_m", NAN),
    ("footprint_height_m", 0.0), ("footprint_height_m", INF), ("footprint_height_m", NAN),
    ("zone_width_m", INF), ("zone_width_m", NAN),
    ("zone_height_m", INF), ("zone_height_m", NAN),
])
def test_config_valor_invalido(campo, valor):
    """Cada parámetro fuera de su rango lanza ValueError que nombra el campo."""
    with pytest.raises(ValueError, match=campo):
        replace(CONFIG, **{campo: valor})


def test_config_sog_max_menor_que_min():
    """La velocidad máxima no puede ser menor que la mínima."""
    with pytest.raises(ValueError, match="sog_max_mps"):
        replace(CONFIG, sog_min_mps=5.0, sog_max_mps=4.0)


@pytest.mark.parametrize("campo_zona, campo_huella", [
    ("zone_width_m", "footprint_width_m"),
    ("zone_height_m", "footprint_height_m"),
])
def test_config_zona_menor_que_huella(campo_zona, campo_huella):
    """La zona de reparto no puede ser más pequeña que la huella."""
    huella = getattr(CONFIG, campo_huella)
    with pytest.raises(ValueError, match=campo_zona):
        replace(CONFIG, **{campo_zona: huella - 1})


@pytest.mark.parametrize("instante", [
    datetime(2026, 1, 1, 12, 0, 0),  # sin zona horaria
    datetime(2026, 1, 1, 13, 0, 0, tzinfo=timezone(timedelta(hours=1))),  # UTC+1
])
def test_config_instante_no_utc(instante):
    """t_image_utc debe tener zona horaria UTC."""
    with pytest.raises(ValueError, match="t_image_utc"):
        replace(CONFIG, t_image_utc=instante)


# --- Vessel ----------------------------------------------------------------------


@pytest.mark.parametrize("has_ais, mmsi, ais_class", [
    (True, None, "A"),        # con AIS pero sin mmsi
    (True, 224000001, None),  # con AIS pero sin clase
    (True, 224000001, "C"),   # clase inexistente
    (False, 224000001, None), # sin AIS pero con mmsi
    (False, None, "B"),       # sin AIS pero con clase
])
def test_vessel_incoherente(has_ais, mmsi, ais_class):
    """Un barco con campos AIS incoherentes no se puede crear."""
    with pytest.raises(ValueError, match="vessel_id"):
        Vessel(vessel_id=0, x_m=0.0, y_m=0.0, sog_mps=1.0, cog_deg=0.0,
               has_ais=has_ais, mmsi=mmsi, ais_class=ais_class)


# --- Velocidad -------------------------------------------------------------------


def test_velocidad_rumbo_norte():
    """Con cog = 0° el barco se mueve solo hacia el norte."""
    vx, vy = velocity_components(5.0, 0.0)
    assert vx == pytest.approx(0.0, abs=1e-12)
    assert vy == pytest.approx(5.0)


def test_velocidad_rumbo_este():
    """Con cog = 90° el barco se mueve solo hacia el este."""
    vx, vy = velocity_components(5.0, 90.0)
    assert vx == pytest.approx(5.0)
    assert vy == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("cog, signo_vx, signo_vy", [
    (180.0, 0, -1),  # sur
    (270.0, -1, 0),  # oeste
    (45.0, 1, 1),    # nordeste
])
def test_velocidad_otros_rumbos(cog, signo_vx, signo_vy):
    """Los demás rumbos dan componentes con el signo esperado y módulo = sog."""
    vx, vy = velocity_components(2.0, cog)
    assert np.sign(round(vx, 9)) == signo_vx
    assert np.sign(round(vy, 9)) == signo_vy
    assert np.hypot(vx, vy) == pytest.approx(2.0)


# --- Generación de barcos --------------------------------------------------------


def test_misma_semilla_mismos_barcos():
    """Con la misma semilla se obtienen exactamente los mismos barcos."""
    assert barcos(semilla=7) == barcos(semilla=7)


def test_semillas_distintas_barcos_distintos():
    """Con semillas distintas se obtienen barcos distintos."""
    assert barcos(semilla=7) != barcos(semilla=8)


def test_barcos_dentro_de_rangos():
    """Posiciones dentro de la zona, sog en su rango, cog en [0, 360) e ids 0…N-1."""
    resultado = barcos()
    assert [b.vessel_id for b in resultado] == list(range(CONFIG.n_vessels))
    for b in resultado:
        assert abs(b.x_m) <= CONFIG.zone_width_m / 2
        assert abs(b.y_m) <= CONFIG.zone_height_m / 2
        assert CONFIG.sog_min_mps <= b.sog_mps <= CONFIG.sog_max_mps
        assert 0 <= b.cog_deg < 360


@pytest.mark.parametrize("n, frac_sin_ais, frac_b, esperado_sin_ais, esperado_b", [
    (20, 0.2, 0.5, 4, 8),    # configuración por defecto
    (10, 0.0, 0.0, 0, 0),    # todos con AIS y todos de clase A
    (10, 1.0, 0.5, 10, 0),   # ninguno con AIS
    (10, 0.33, 1.0, 3, 7),   # 3,3 → 3 sin AIS; todos los demás de clase B
    (10, 0.25, 0.5, 2, 4),   # 2,5 → 2 (redondeo bancario); 8 × 0,5 = 4
])
@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_numero_exacto_sin_ais_y_clase_b(n, frac_sin_ais, frac_b,
                                         esperado_sin_ais, esperado_b, semilla):
    """El número de barcos sin AIS y de clase B es exacto, sea cual sea la semilla."""
    config = replace(CONFIG, n_vessels=n, frac_without_ais=frac_sin_ais, frac_class_b=frac_b)
    resultado = barcos(config, semilla)
    assert sum(not b.has_ais for b in resultado) == esperado_sin_ais
    assert sum(b.ais_class == "B" for b in resultado) == esperado_b


def test_mmsi_espanoles_y_unicos():
    """Los MMSI tienen 9 cifras, empiezan por 224 y no se repiten."""
    mmsis = [b.mmsi for b in barcos() if b.has_ais]
    assert len(set(mmsis)) == len(mmsis)
    for m in mmsis:
        assert len(str(m)) == 9
        assert str(m).startswith("224")


def test_sin_ais_no_siempre_los_primeros():
    """Los barcos sin AIS no son siempre los de índice más bajo (se barajan)."""
    ids_sin_ais = {
        tuple(b.vessel_id for b in barcos(semilla=s) if not b.has_ais) for s in range(5)
    }
    assert len(ids_sin_ais) > 1


# --- Huella ----------------------------------------------------------------------


def test_huella_desde_config():
    """La huella toma el ancho y el alto de la configuración."""
    huella = footprint_from_config(CONFIG)
    assert huella == Footprint(width_m=160.0, height_m=90.0)


@pytest.mark.parametrize("x, y, dentro", [
    (0.0, 0.0, True),      # centro
    (80.0, 45.0, True),    # esquina, en el borde
    (-80.0, -45.0, True),  # esquina opuesta, en el borde
    (80.01, 0.0, False),   # justo fuera por el este
    (0.0, -45.01, False),  # justo fuera por el sur
])
def test_huella_contiene(x, y, dentro):
    """contains() acepta el interior y el borde, y rechaza lo que queda fuera."""
    assert Footprint(width_m=160.0, height_m=90.0).contains(x, y) is dentro


@pytest.mark.parametrize("campo", ["footprint_width_m", "footprint_height_m"])
def test_cambiar_huella_cambia_barcos_dentro(campo):
    """Con la misma semilla, reducir el ancho o el alto deja menos barcos dentro."""
    resultado = barcos()  # los barcos solo dependen de la zona, no de la huella

    def dentro(config):
        huella = footprint_from_config(config)
        return {b.vessel_id for b in resultado if huella.contains(b.x_m, b.y_m)}

    grande = dentro(CONFIG)
    pequena = dentro(replace(CONFIG, **{campo: getattr(CONFIG, campo) / 2}))
    assert pequena < grande  # subconjunto estricto: algunos barcos han salido
