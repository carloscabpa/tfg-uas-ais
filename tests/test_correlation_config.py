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
    assert CONFIG.k_gate == 3.0
    assert CONFIG.delta_ambiguedad == 1.0
    assert CONFIG.k_borde == 2.5
    assert CONFIG.fixed_scale_m is None  # por defecto, coste normalizado por σ


@pytest.mark.parametrize("cambios", [
    {"fixed_scale_m": 10.0},    # modo de umbral fijo
    {"delta_ambiguedad": 0.0},  # solo cuentan las alternativas más baratas
    {"k_borde": 3.0},           # k_borde = k_gate: desactiva el criterio de barrera
    {"k_gate": 0.1, "k_borde": 0.1},  # valores pequeños pero válidos
])
def test_limites_validos(cambios):
    """Los valores en el límite del intervalo válido se aceptan."""
    replace(CONFIG, **cambios)  # no debe lanzar ninguna excepción


@pytest.mark.parametrize("valor", [0.0, -1.0, NAN, INF])
def test_k_gate_no_valido(valor):
    """k_gate debe ser finito y > 0."""
    with pytest.raises(ValueError, match="k_gate"):
        replace(CONFIG, k_gate=valor)


@pytest.mark.parametrize("valor", [-0.1, NAN, INF])
def test_delta_ambiguedad_no_valido(valor):
    """delta_ambiguedad debe ser finito y >= 0."""
    with pytest.raises(ValueError, match="delta_ambiguedad"):
        replace(CONFIG, delta_ambiguedad=valor)


@pytest.mark.parametrize("valor", [0.0, -1.0, 3.1, NAN, INF])
def test_k_borde_no_valido(valor):
    """k_borde debe ser finito y cumplir 0 < k_borde <= k_gate (3,0 por defecto)."""
    with pytest.raises(ValueError, match="k_borde"):
        replace(CONFIG, k_borde=valor)


@pytest.mark.parametrize("valor", [0.0, -10.0, NAN, INF])
def test_fixed_scale_m_no_valida(valor):
    """fixed_scale_m debe ser None o finita y > 0 (con 0 se dividiría entre cero)."""
    with pytest.raises(ValueError, match="fixed_scale_m"):
        replace(CONFIG, fixed_scale_m=valor)


def test_k_gate_menor_que_k_borde():
    """Bajar k_gate por debajo de k_borde también se rechaza."""
    with pytest.raises(ValueError, match="k_borde"):
        replace(CONFIG, k_gate=2.0)


def test_inmutable():
    """La configuración no se puede modificar una vez creada."""
    with pytest.raises(FrozenInstanceError):
        CONFIG.k_gate = 5.0
