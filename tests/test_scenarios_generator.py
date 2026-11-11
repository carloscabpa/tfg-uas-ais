# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del generador de escenarios: configuración, barcos, huella y mensajes AIS."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tfg_uas_ais.kinematics import velocity_components
from tfg_uas_ais.scenarios.generator import (
    Footprint,
    ScenarioConfig,
    Vessel,
    footprint_from_config,
    generate_ais_messages,
    generate_vessels,
)

NAN = float("nan")
INF = float("inf")
CONFIG = ScenarioConfig()  # configuración por defecto


def barcos(config=CONFIG, semilla=42):
    """Genera los barcos de una configuración con un Generator nuevo de esa semilla."""
    return generate_vessels(config, np.random.default_rng(semilla))


def barcos_y_mensajes(config=CONFIG, semilla=42):
    """Genera barcos y mensajes AIS con un mismo Generator, en ese orden."""
    rng = np.random.default_rng(semilla)
    vessels = generate_vessels(config, rng)
    return vessels, generate_ais_messages(vessels, config, rng)


# Configuración sin ningún ruido AIS, para comprobar las fórmulas exactas.
SIN_RUIDO = replace(CONFIG, sigma_gps_m=0.0, sigma_sog_mps=0.0, sigma_cog_deg=0.0)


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


# --- Mensajes AIS ------------------------------------------------------------------


def test_un_mensaje_por_barco_con_ais():
    """Hay un mensaje por cada barco con AIS y ninguno de los barcos sin AIS."""
    vessels, mensajes = barcos_y_mensajes()
    mmsi_con_ais = {b.mmsi for b in vessels if b.has_ais}
    assert len(mensajes) == len(mmsi_con_ais)
    assert {m.mmsi for m in mensajes} == mmsi_con_ais


def test_sin_ais_sin_mensajes():
    """Si ningún barco lleva AIS, no se genera ningún mensaje."""
    _, mensajes = barcos_y_mensajes(replace(CONFIG, frac_without_ais=1.0))
    assert mensajes == ()


def test_mensajes_ordenados_por_mmsi():
    """Los mensajes se devuelven ordenados por mmsi."""
    _, mensajes = barcos_y_mensajes()
    mmsis = [m.mmsi for m in mensajes]
    assert mmsis == sorted(mmsis)


def test_mensaje_copia_clase_y_sin_eslora():
    """Cada mensaje lleva la clase AIS de su barco y la eslora en None."""
    vessels, mensajes = barcos_y_mensajes()
    clase_por_mmsi = {b.mmsi: b.ais_class for b in vessels if b.has_ais}
    for m in mensajes:
        assert m.ais_class == clase_por_mmsi[m.mmsi]
        assert m.length_m is None


@pytest.mark.parametrize("semilla", range(20))
def test_edades_dentro_del_intervalo_de_su_clase(semilla):
    """La edad de cada mensaje está en [0, intervalo de emisión de su clase]."""
    _, mensajes = barcos_y_mensajes(semilla=semilla)
    intervalos = {"A": CONFIG.report_interval_a_s, "B": CONFIG.report_interval_b_s}
    for m in mensajes:
        edad = (CONFIG.t_image_utc - m.timestamp_utc).total_seconds()
        assert 0 <= edad <= intervalos[m.ais_class]


def test_sin_ruido_posicion_exacta():
    """Sin ruido, posición del mensaje = posición real − velocidad × edad, exactamente."""
    vessels, mensajes = barcos_y_mensajes(SIN_RUIDO)
    barco_por_mmsi = {b.mmsi: b for b in vessels if b.has_ais}
    for m in mensajes:
        b = barco_por_mmsi[m.mmsi]
        edad = (SIN_RUIDO.t_image_utc - m.timestamp_utc).total_seconds()
        vx, vy = velocity_components(b.sog_mps, b.cog_deg)
        assert m.x_m == b.x_m - vx * edad
        assert m.y_m == b.y_m - vy * edad


def test_sin_ruido_sog_y_cog_reales():
    """Sin ruido, el sog y el cog del mensaje coinciden con los reales."""
    vessels, mensajes = barcos_y_mensajes(SIN_RUIDO)
    barco_por_mmsi = {b.mmsi: b for b in vessels if b.has_ais}
    for m in mensajes:
        assert m.sog_mps == barco_por_mmsi[m.mmsi].sog_mps
        assert m.cog_deg == barco_por_mmsi[m.mmsi].cog_deg


def test_con_ruido_sog_y_cog_distintos_de_los_reales():
    """Con el ruido por defecto, el sog y el cog enviados difieren de los reales."""
    vessels, mensajes = barcos_y_mensajes()
    barco_por_mmsi = {b.mmsi: b for b in vessels if b.has_ais}
    assert all(m.sog_mps != barco_por_mmsi[m.mmsi].sog_mps for m in mensajes)
    assert all(m.cog_deg != barco_por_mmsi[m.mmsi].cog_deg for m in mensajes)


def test_con_ruido_siempre_valido():
    """Con ruido fuerte y barcos casi parados, todos los mensajes son válidos.

    La configuración fuerza los casos límite: sog real ≤ 0,3 m/s con ruido de
    σ = 0,5 m/s (habrá sog negativos que recortar) y σ_cog = 30° (habrá rumbos
    que se salen de [0, 360)). Si algún ajuste fallara, AISMessage lanzaría
    ValueError al crearse. Se comprueba además que esos casos han ocurrido.
    """
    config = replace(CONFIG, sog_max_mps=0.3, sigma_sog_mps=0.5, sigma_cog_deg=30.0)
    hubo_recorte = hubo_vuelta = False
    for semilla in range(200):
        vessels, mensajes = barcos_y_mensajes(config, semilla)
        barco_por_mmsi = {b.mmsi: b for b in vessels if b.has_ais}
        for m in mensajes:
            assert m.sog_mps >= 0
            assert 0 <= m.cog_deg < 360
            hubo_recorte |= m.sog_mps == 0.0
            hubo_vuelta |= abs(m.cog_deg - barco_por_mmsi[m.mmsi].cog_deg) > 180
    assert hubo_recorte and hubo_vuelta


def test_ruido_gps_con_la_sigma_configurada():
    """El error de posición tiene una desviación típica próxima a sigma_gps_m.

    Con barcos parados, la posición del mensaje es la real más el ruido, así
    que la desviación típica de la diferencia debe aproximarse a σ_gps.
    """
    config = replace(CONFIG, n_vessels=2000, frac_without_ais=0.0,
                     sog_max_mps=0.0, sigma_gps_m=10.0)
    vessels, mensajes = barcos_y_mensajes(config)
    barco_por_mmsi = {b.mmsi: b for b in vessels}
    errores_x = [m.x_m - barco_por_mmsi[m.mmsi].x_m for m in mensajes]
    errores_y = [m.y_m - barco_por_mmsi[m.mmsi].y_m for m in mensajes]
    assert np.std(errores_x) == pytest.approx(10.0, rel=0.05)
    assert np.std(errores_y) == pytest.approx(10.0, rel=0.05)


def test_mensajes_reproducibles():
    """Misma semilla → mensajes idénticos; semillas distintas → mensajes distintos."""
    assert barcos_y_mensajes(semilla=3) == barcos_y_mensajes(semilla=3)
    assert barcos_y_mensajes(semilla=3)[1] != barcos_y_mensajes(semilla=4)[1]
