# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la configuración de la correlación: valores por defecto y validación."""

from dataclasses import FrozenInstanceError, replace

import pytest

from tfg_uas_ais.correlation.correlate import CorrelationConfig

NAN = float("nan")
INF = float("inf")

CONFIG = CorrelationConfig()


def test_valores_por_defecto():
    """Los valores por defecto son los validados en ARQUITECTURA (4.6)."""
    assert CONFIG.max_pair_cost == 3.0
    assert CONFIG.ambiguity_margin == 1.0
    assert CONFIG.borderline_pair_cost == 2.5
    assert CONFIG.fixed_scale_m is None  # por defecto, coste normalizado por σ


@pytest.mark.parametrize("valid_changes", [
    {"fixed_scale_m": 10.0},    # modo de umbral fijo
    {"ambiguity_margin": 0.0},  # solo cuentan las alternativas más baratas
    {"borderline_pair_cost": 3.0},  # igual a max_pair_cost: desactiva el criterio de barrera
    {"max_pair_cost": 0.1, "borderline_pair_cost": 0.1},  # valores pequeños pero válidos
])
def test_limites_validos(valid_changes):
    """Los valores en el límite del intervalo válido se aceptan."""
    replace(CONFIG, **valid_changes)  # no debe lanzar ninguna excepción


@pytest.mark.parametrize("invalid_value", [0.0, -1.0, NAN, INF])
def test_max_pair_cost_no_valido(invalid_value):
    """max_pair_cost debe ser finito y > 0."""
    with pytest.raises(ValueError, match="max_pair_cost"):
        replace(CONFIG, max_pair_cost=invalid_value)


@pytest.mark.parametrize("invalid_value", [-0.1, NAN, INF])
def test_ambiguity_margin_no_valido(invalid_value):
    """ambiguity_margin debe ser finito y >= 0."""
    with pytest.raises(ValueError, match="ambiguity_margin"):
        replace(CONFIG, ambiguity_margin=invalid_value)


@pytest.mark.parametrize("invalid_value", [0.0, -1.0, 3.1, NAN, INF])
def test_borderline_pair_cost_no_valido(invalid_value):
    """borderline_pair_cost debe ser finito y cumplir 0 < borderline_pair_cost <= max_pair_cost.

    max_pair_cost vale 3,0 por defecto.
    """
    with pytest.raises(ValueError, match="borderline_pair_cost"):
        replace(CONFIG, borderline_pair_cost=invalid_value)


@pytest.mark.parametrize("invalid_value", [0.0, -10.0, NAN, INF])
def test_fixed_scale_m_no_valida(invalid_value):
    """fixed_scale_m debe ser None o finita y > 0 (con 0 se dividiría entre cero)."""
    with pytest.raises(ValueError, match="fixed_scale_m"):
        replace(CONFIG, fixed_scale_m=invalid_value)


def test_max_pair_cost_menor_que_borderline_pair_cost():
    """Bajar max_pair_cost por debajo de borderline_pair_cost también se rechaza."""
    with pytest.raises(ValueError, match="borderline_pair_cost"):
        replace(CONFIG, max_pair_cost=2.0)


def test_inmutable():
    """La configuración no se puede modificar una vez creada."""
    with pytest.raises(FrozenInstanceError):
        CONFIG.max_pair_cost = 5.0
