# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de cinemática: componentes de la velocidad y normalización del rumbo."""

import numpy as np
import pytest

from tfg_uas_ais.kinematics import velocity_components, wrap_cog_deg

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


# --- Rumbo al intervalo [0, 360) ---------------------------------------------------


@pytest.mark.parametrize("entrada, esperado", [
    (0.0, 0.0),
    (90.0, 90.0),
    (360.0, 0.0),     # 360 es el mismo rumbo que 0
    (362.0, 2.0),     # se pasa por arriba
    (-2.0, 358.0),    # se pasa por abajo
    (-1e-14, 0.0),    # negativo minúsculo: el módulo daría 360.0 por redondeo
    (725.0, 5.0),     # más de una vuelta
])
def test_wrap_cog(entrada, esperado):
    """wrap_cog_deg devuelve el rumbo equivalente dentro de [0, 360)."""
    resultado = wrap_cog_deg(entrada)
    assert resultado == pytest.approx(esperado)
    assert 0 <= resultado < 360
