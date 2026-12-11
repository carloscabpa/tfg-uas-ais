# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de la estimación del estado AIS en el instante de la imagen."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from tfg_uas_ais.ais.estimation import AISConfig, estimate_positions
from tfg_uas_ais.datamodel import AISMessage
from tfg_uas_ais.scenarios.generator import ScenarioConfig, generate_scenario

NAN = float("nan")
INF = float("inf")
IMAGE_TIMESTAMP_UTC = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)  # instante de la imagen
CONFIG = AISConfig()  # configuración por defecto


def make_message(mmsi=224000001, seconds_before_image=0.0, x_m=0.0, y_m=0.0, sog_mps=0.0,
                 cog_deg=0.0):
    """Crea un AISMessage emitido `seconds_before_image` segundos antes de la imagen.

    Un valor negativo significa después de la imagen.
    """
    return AISMessage(
        mmsi=mmsi,
        timestamp_utc=IMAGE_TIMESTAMP_UTC - timedelta(seconds=seconds_before_image),
        x_m=x_m, y_m=y_m, sog_mps=sog_mps, cog_deg=cog_deg,
        ais_class="A", length_m=None,
    )


# --- Configuración ---------------------------------------------------------------


def test_config_por_defecto():
    """La configuración por defecto tiene los valores acordados."""
    assert (CONFIG.sigma_gps_m, CONFIG.drift_factor, CONFIG.stale_after_s,
            CONFIG.discard_after_s) == (10.0, 0.1, 60.0, 300.0)


@pytest.mark.parametrize("field_name, invalid_value", [
    ("sigma_gps_m", 0.0), ("sigma_gps_m", -1.0), ("sigma_gps_m", NAN), ("sigma_gps_m", INF),
    ("drift_factor", -0.1), ("drift_factor", NAN), ("drift_factor", INF),
    ("stale_after_s", -1.0), ("stale_after_s", NAN), ("stale_after_s", INF),
    ("discard_after_s", 0.0), ("discard_after_s", NAN), ("discard_after_s", INF),
])
def test_config_valor_invalido(field_name, invalid_value):
    """Cada parámetro fuera de su rango lanza ValueError que nombra el campo."""
    with pytest.raises(ValueError, match=field_name):
        replace(CONFIG, **{field_name: invalid_value})


def test_config_umbral_de_obsoleto_mayor_que_descarte():
    """stale_after_s no puede superar discard_after_s."""
    with pytest.raises(ValueError, match="stale_after_s debe ser <= discard_after_s"):
        AISConfig(stale_after_s=400.0, discard_after_s=300.0)


def test_image_timestamp_utc_rechaza_instante_no_utc():
    """estimate_positions rechaza un instante de imagen sin zona horaria."""
    with pytest.raises(ValueError, match="image_timestamp_utc"):
        estimate_positions([make_message()], datetime(2026, 1, 1, 12, 0, 0), CONFIG)


# --- Selección de mensajes -------------------------------------------------------


def test_sin_mensajes():
    """Sin mensajes, el resultado es una tupla vacía."""
    assert estimate_positions([], IMAGE_TIMESTAMP_UTC, CONFIG) == ()


def test_varios_mensajes_usa_el_ultimo_anterior():
    """Con varios mensajes de un barco se usa el más reciente anterior a la imagen."""
    messages = [
        make_message(seconds_before_image=30.0, x_m=1.0),
        make_message(seconds_before_image=10.0, x_m=2.0),   # el bueno
        make_message(seconds_before_image=20.0, x_m=3.0),   # el orden de entrada no importa
        make_message(seconds_before_image=-5.0, x_m=4.0),   # posterior a la imagen
    ]
    (position,) = estimate_positions(messages, IMAGE_TIMESTAMP_UTC, CONFIG)
    assert position.message_timestamp_utc == IMAGE_TIMESTAMP_UTC - timedelta(seconds=10.0)
    assert position.x_m == 2.0  # sog = 0: no se desplaza
    assert position.age_s == 10.0


def test_mensaje_posterior_se_ignora():
    """Un barco cuyo único mensaje es posterior a la imagen no aparece."""
    assert estimate_positions([make_message(seconds_before_image=-1.0)],
                              IMAGE_TIMESTAMP_UTC, CONFIG) == ()


def test_mensaje_fuera_de_ventana_se_ignora():
    """Un mensaje más antiguo que discard_after_s se ignora."""
    assert estimate_positions([make_message(seconds_before_image=300.001)],
                              IMAGE_TIMESTAMP_UTC, CONFIG) == ()


def test_mensaje_en_el_limite_de_la_ventana_se_conserva():
    """Un mensaje con edad exactamente igual a discard_after_s se conserva."""
    (position,) = estimate_positions([make_message(seconds_before_image=300.0)],
                                     IMAGE_TIMESTAMP_UTC, CONFIG)
    assert position.age_s == 300.0


def test_resultado_ordenado_por_mmsi():
    """El resultado sale ordenado por mmsi aunque la entrada venga desordenada."""
    messages = [make_message(mmsi=224000003), make_message(mmsi=224000001),
                make_message(mmsi=224000002)]
    returned_mmsis = [position.mmsi
                      for position in estimate_positions(messages, IMAGE_TIMESTAMP_UTC, CONFIG)]
    assert returned_mmsis == [224000001, 224000002, 224000003]


def test_dos_barcos_con_el_mismo_mmsi_se_funden_en_uno():
    """Caso límite conocido: dos barcos distintos con el mismo MMSI se funden en uno.

    Los mensajes se agrupan por mmsi, así que solo queda una posición, la del
    mensaje más reciente (barco B), y el barco A desaparece sin aviso. Se prueban
    los dos órdenes de entrada para que el resultado no dependa de cuál llega antes.
    """
    # Los dos con el MMSI por defecto de make_message, parados (sog = 0, así que la
    # posición no se extrapola) y a 500 m uno de otro, para que la posición diga de
    # qué barco es. A emitió hace 20 s y B hace 5 s: el de B es el más reciente.
    vessel_a_message = make_message(seconds_before_image=20.0, x_m=0.0)
    vessel_b_message = make_message(seconds_before_image=5.0, x_m=500.0)
    for messages in ([vessel_a_message, vessel_b_message],
                     [vessel_b_message, vessel_a_message]):
        positions = estimate_positions(messages, IMAGE_TIMESTAMP_UTC, CONFIG)
        assert len(positions) == 1
        assert positions[0].x_m == 500.0
        assert positions[0].age_s == 5.0


# --- Cálculo de cada posición ----------------------------------------------------


def test_sigma_calculada_a_mano():
    """σ = σ_gps + k · sog · edad = 10 + 0,1 · 8 · 30 = 34 m."""
    (position,) = estimate_positions([make_message(seconds_before_image=30.0, sog_mps=8.0)],
                                     IMAGE_TIMESTAMP_UTC, CONFIG)
    assert position.sigma_m == pytest.approx(34.0)
    assert position.is_extrapolated is True


def test_extrapolacion_hacia_el_este():
    """Un barco a 8 m/s con rumbo 90° avanza 240 m hacia el este en 30 s."""
    message = make_message(seconds_before_image=30.0, x_m=100.0, y_m=50.0, sog_mps=8.0,
                           cog_deg=90.0)
    (position,) = estimate_positions([message], IMAGE_TIMESTAMP_UTC, CONFIG)
    assert position.x_m == pytest.approx(340.0)
    assert position.y_m == pytest.approx(50.0)


def test_frontera_de_obsoleto():
    """Con edad = stale_after_s no es obsoleto; con un poco más, sí."""
    at_limit_position = estimate_positions(
        [make_message(seconds_before_image=60.0)], IMAGE_TIMESTAMP_UTC, CONFIG)[0]
    past_limit_position = estimate_positions(
        [make_message(seconds_before_image=60.001)], IMAGE_TIMESTAMP_UTC, CONFIG)[0]
    assert at_limit_position.is_stale is False
    assert past_limit_position.is_stale is True


def test_edad_cero():
    """Con edad 0, is_extrapolated es False y la posición es la del mensaje."""
    message = make_message(seconds_before_image=0.0, x_m=12.5, y_m=-7.0, sog_mps=5.0,
                           cog_deg=45.0)
    (position,) = estimate_positions([message], IMAGE_TIMESTAMP_UTC, CONFIG)
    assert position.age_s == 0.0
    assert position.is_extrapolated is False
    assert (position.x_m, position.y_m) == (12.5, -7.0)
    assert position.sigma_m == CONFIG.sigma_gps_m


def test_copia_campos_del_mensaje():
    """sog, cog, clase y eslora pasan del mensaje a la posición sin cambios."""
    message = replace(make_message(seconds_before_image=5.0, sog_mps=3.0, cog_deg=200.0),
                      ais_class="B", length_m=12.0)
    (position,) = estimate_positions([message], IMAGE_TIMESTAMP_UTC, CONFIG)
    assert (position.sog_mps, position.cog_deg) == (3.0, 200.0)
    assert (position.ais_class, position.length_m) == ("B", 12.0)


# --- Integración con el generador ------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_ida_y_vuelta_sin_ruido(seed):
    """Escenario sin ruido → estimación → posición estimada = posición real.

    El generador lleva cada barco hacia atrás (x − v·edad) y la estimación lo
    trae hacia delante (+ v·edad). Sin ruido deben coincidir; se usa una
    tolerancia de 1e-9 m por el redondeo de coma flotante de las dos operaciones.
    """
    noiseless_config = replace(ScenarioConfig(), gps_noise_sigma_m=0.0, sog_noise_sigma_mps=0.0,
                               cog_noise_sigma_deg=0.0)
    scenario = generate_scenario(noiseless_config, seed)
    positions = estimate_positions(scenario.ais_messages, noiseless_config.image_timestamp_utc,
                                   CONFIG)

    vessel_by_mmsi = {vessel.mmsi: vessel for vessel in scenario.vessels if vessel.has_ais}
    assert {position.mmsi for position in positions} == set(vessel_by_mmsi)
    for position in positions:
        vessel = vessel_by_mmsi[position.mmsi]
        assert position.x_m == pytest.approx(vessel.x_m, abs=1e-9)
        assert position.y_m == pytest.approx(vessel.y_m, abs=1e-9)
