# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de cinemática: componentes de la velocidad y normalización del rumbo."""

import numpy as np
import pytest

from tfg_uas_ais.kinematics import compute_velocity_components, wrap_cog_deg

# --- Velocidad -------------------------------------------------------------------


def test_velocidad_rumbo_norte():
    """Con cog = 0° el barco se mueve solo hacia el norte."""
    east_velocity_mps, north_velocity_mps = compute_velocity_components(5.0, 0.0)
    assert east_velocity_mps == pytest.approx(0.0, abs=1e-12)
    assert north_velocity_mps == pytest.approx(5.0)


def test_velocidad_rumbo_este():
    """Con cog = 90° el barco se mueve solo hacia el este."""
    east_velocity_mps, north_velocity_mps = compute_velocity_components(5.0, 90.0)
    assert east_velocity_mps == pytest.approx(5.0)
    assert north_velocity_mps == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("cog_deg, expected_sign_east, expected_sign_north", [
    (180.0, 0, -1),  # sur
    (270.0, -1, 0),  # oeste
    (45.0, 1, 1),    # nordeste
])
def test_velocidad_otros_rumbos(cog_deg, expected_sign_east, expected_sign_north):
    """Los demás rumbos dan componentes con el signo esperado y módulo = sog."""
    east_velocity_mps, north_velocity_mps = compute_velocity_components(2.0, cog_deg)
    assert np.sign(round(east_velocity_mps, 9)) == expected_sign_east
    assert np.sign(round(north_velocity_mps, 9)) == expected_sign_north
    assert np.hypot(east_velocity_mps, north_velocity_mps) == pytest.approx(2.0)


# --- Rumbo al intervalo [0, 360) ---------------------------------------------------


@pytest.mark.parametrize("input_deg, expected_deg", [
    (0.0, 0.0),
    (90.0, 90.0),
    (360.0, 0.0),     # 360 es el mismo rumbo que 0
    (362.0, 2.0),     # se pasa por arriba
    (-2.0, 358.0),    # se pasa por abajo
    (-1e-14, 0.0),    # negativo minúsculo: el módulo daría 360.0 por redondeo
    (725.0, 5.0),     # más de una vuelta
])
def test_wrap_cog_deg_lleva_el_rumbo_a_0_360(input_deg, expected_deg):
    """wrap_cog_deg devuelve el rumbo equivalente dentro de [0, 360)."""
    wrapped_deg = wrap_cog_deg(input_deg)
    assert wrapped_deg == pytest.approx(expected_deg)
    assert 0 <= wrapped_deg < 360
