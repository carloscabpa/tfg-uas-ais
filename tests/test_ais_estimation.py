# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la estimación del estado AIS en el instante de la imagen."""

import ast
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import tfg_uas_ais.ais
from tfg_uas_ais.ais.estimation import AISConfig, estimate_positions
from tfg_uas_ais.datamodel import AISMessage
from tfg_uas_ais.scenarios.generator import ScenarioConfig, generate_scenario

NAN = float("nan")
INF = float("inf")
T = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)  # instante de la imagen
CONFIG = AISConfig()  # configuración por defecto


def mensaje(mmsi=224000001, segundos_antes=0.0, x=0.0, y=0.0, sog=0.0, cog=0.0):
    """Crea un AISMessage emitido `segundos_antes` segundos antes de T (negativo = después)."""
    return AISMessage(
        mmsi=mmsi,
        timestamp_utc=T - timedelta(seconds=segundos_antes),
        x_m=x, y_m=y, sog_mps=sog, cog_deg=cog,
        ais_class="A", length_m=None,
    )


# --- Configuración ---------------------------------------------------------------


def test_config_por_defecto():
    """La configuración por defecto tiene los valores acordados."""
    assert (CONFIG.sigma_gps_m, CONFIG.drift_k, CONFIG.max_age_s, CONFIG.window_s) == (
        10.0, 0.1, 60.0, 300.0)


@pytest.mark.parametrize("campo, valor", [
    ("sigma_gps_m", 0.0), ("sigma_gps_m", -1.0), ("sigma_gps_m", NAN), ("sigma_gps_m", INF),
    ("drift_k", -0.1), ("drift_k", NAN), ("drift_k", INF),
    ("max_age_s", -1.0), ("max_age_s", NAN), ("max_age_s", INF),
    ("window_s", 0.0), ("window_s", NAN), ("window_s", INF),
])
def test_config_valor_invalido(campo, valor):
    """Cada parámetro fuera de su rango lanza ValueError que nombra el campo."""
    with pytest.raises(ValueError, match=campo):
        replace(CONFIG, **{campo: valor})


def test_config_max_age_mayor_que_window():
    """max_age_s no puede superar window_s."""
    with pytest.raises(ValueError, match="max_age_s debe ser <= window_s"):
        AISConfig(max_age_s=400.0, window_s=300.0)


def test_t_imagen_no_utc():
    """estimate_positions rechaza un instante de imagen sin zona horaria."""
    with pytest.raises(ValueError, match="t_image_utc"):
        estimate_positions([mensaje()], datetime(2026, 1, 1, 12, 0, 0), CONFIG)


# --- Selección de mensajes -------------------------------------------------------


def test_sin_mensajes():
    """Sin mensajes, el resultado es una tupla vacía."""
    assert estimate_positions([], T, CONFIG) == ()


def test_varios_mensajes_usa_el_ultimo_anterior():
    """Con varios mensajes de un barco se usa el más reciente anterior a la imagen."""
    mensajes = [
        mensaje(segundos_antes=30.0, x=1.0),
        mensaje(segundos_antes=10.0, x=2.0),   # el bueno
        mensaje(segundos_antes=20.0, x=3.0),   # el orden de entrada no importa
        mensaje(segundos_antes=-5.0, x=4.0),   # posterior a la imagen
    ]
    (posicion,) = estimate_positions(mensajes, T, CONFIG)
    assert posicion.msg_timestamp == T - timedelta(seconds=10.0)
    assert posicion.x_m == 2.0  # sog = 0: no se desplaza
    assert posicion.age_s == 10.0


def test_mensaje_posterior_se_ignora():
    """Un barco cuyo único mensaje es posterior a la imagen no aparece."""
    assert estimate_positions([mensaje(segundos_antes=-1.0)], T, CONFIG) == ()


def test_mensaje_fuera_de_ventana_se_ignora():
    """Un mensaje más antiguo que window_s se ignora."""
    assert estimate_positions([mensaje(segundos_antes=300.001)], T, CONFIG) == ()


def test_mensaje_en_el_limite_de_la_ventana_se_conserva():
    """Un mensaje con edad exactamente igual a window_s se conserva."""
    (posicion,) = estimate_positions([mensaje(segundos_antes=300.0)], T, CONFIG)
    assert posicion.age_s == 300.0


def test_resultado_ordenado_por_mmsi():
    """El resultado sale ordenado por mmsi aunque la entrada venga desordenada."""
    mensajes = [mensaje(mmsi=224000003), mensaje(mmsi=224000001), mensaje(mmsi=224000002)]
    mmsis = [p.mmsi for p in estimate_positions(mensajes, T, CONFIG)]
    assert mmsis == [224000001, 224000002, 224000003]


# --- Cálculo de cada posición ----------------------------------------------------


def test_sigma_calculada_a_mano():
    """σ = σ_gps + k · sog · edad = 10 + 0,1 · 8 · 30 = 34 m."""
    (posicion,) = estimate_positions([mensaje(segundos_antes=30.0, sog=8.0)], T, CONFIG)
    assert posicion.sigma_m == pytest.approx(34.0)
    assert posicion.extrapolated is True


def test_extrapolacion_hacia_el_este():
    """Un barco a 8 m/s con rumbo 90° avanza 240 m hacia el este en 30 s."""
    m = mensaje(segundos_antes=30.0, x=100.0, y=50.0, sog=8.0, cog=90.0)
    (posicion,) = estimate_positions([m], T, CONFIG)
    assert posicion.x_m == pytest.approx(340.0)
    assert posicion.y_m == pytest.approx(50.0)


def test_frontera_stale():
    """Con edad = max_age_s no es stale; con un poco más, sí."""
    en_limite = estimate_positions([mensaje(segundos_antes=60.0)], T, CONFIG)[0]
    pasado = estimate_positions([mensaje(segundos_antes=60.001)], T, CONFIG)[0]
    assert en_limite.stale is False
    assert pasado.stale is True


def test_edad_cero():
    """Con edad 0, extrapolated es False y la posición es la del mensaje."""
    m = mensaje(segundos_antes=0.0, x=12.5, y=-7.0, sog=5.0, cog=45.0)
    (posicion,) = estimate_positions([m], T, CONFIG)
    assert posicion.age_s == 0.0
    assert posicion.extrapolated is False
    assert (posicion.x_m, posicion.y_m) == (12.5, -7.0)
    assert posicion.sigma_m == CONFIG.sigma_gps_m


def test_copia_campos_del_mensaje():
    """sog, cog, clase y eslora pasan del mensaje a la posición sin cambios."""
    m = replace(mensaje(segundos_antes=5.0, sog=3.0, cog=200.0), ais_class="B", length_m=12.0)
    (posicion,) = estimate_positions([m], T, CONFIG)
    assert (posicion.sog_mps, posicion.cog_deg) == (3.0, 200.0)
    assert (posicion.ais_class, posicion.length_m) == ("B", 12.0)


# --- Integración con el generador ------------------------------------------------


@pytest.mark.parametrize("semilla", range(10))
def test_ida_y_vuelta_sin_ruido(semilla):
    """Escenario sin ruido → estimación → posición estimada = posición real.

    El generador lleva cada barco hacia atrás (x − v·edad) y la estimación lo
    trae hacia delante (+ v·edad). Sin ruido deben coincidir; se usa una
    tolerancia de 1e-9 m por el redondeo de coma flotante de las dos operaciones.
    """
    sin_ruido = replace(ScenarioConfig(), sigma_gps_m=0.0, sigma_sog_mps=0.0,
                        sigma_cog_deg=0.0)
    escenario = generate_scenario(sin_ruido, semilla)
    posiciones = estimate_positions(escenario.ais_messages, sin_ruido.t_image_utc, CONFIG)

    barco_por_mmsi = {b.mmsi: b for b in escenario.vessels if b.has_ais}
    assert {p.mmsi for p in posiciones} == set(barco_por_mmsi)
    for p in posiciones:
        barco = barco_por_mmsi[p.mmsi]
        assert p.x_m == pytest.approx(barco.x_m, abs=1e-9)
        assert p.y_m == pytest.approx(barco.y_m, abs=1e-9)


# --- Dependencias ----------------------------------------------------------------


def modulos_importados(fichero: Path) -> set[str]:
    """Nombres de todos los módulos que importa un fichero .py, leídos con ast.

    Para «import a.b» devuelve "a.b"; para «from a import b» devuelve "a" y
    "a.b", de modo que también se detecta «from tfg_uas_ais import scenarios».
    """
    arbol = ast.parse(fichero.read_text(encoding="utf-8"))
    nombres = set()
    for nodo in ast.walk(arbol):  # recorre todos los nodos del árbol
        if isinstance(nodo, ast.Import):
            nombres.update(alias.name for alias in nodo.names)
        elif isinstance(nodo, ast.ImportFrom):
            modulo = nodo.module or ""  # None en «from . import x»
            nombres.add(modulo)
            nombres.update(f"{modulo}.{alias.name}" for alias in nodo.names)
    return nombres


def test_ais_no_depende_de_scenarios():
    """Ningún fichero de ais/ importa el simulador (scenarios)."""
    carpeta = Path(tfg_uas_ais.ais.__file__).parent
    ficheros = sorted(carpeta.glob("*.py"))
    assert ficheros, "no se han encontrado ficheros en ais/"
    for fichero in ficheros:
        for nombre in modulos_importados(fichero):
            assert "scenarios" not in nombre.split("."), (
                f"{fichero.name} importa {nombre}: ais/ no debe depender de scenarios/")
