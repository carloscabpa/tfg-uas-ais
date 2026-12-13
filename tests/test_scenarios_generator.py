# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del generador de escenarios: configuración, barcos, huella, AIS y detecciones."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tfg_uas_ais.kinematics import compute_velocity_components
from tfg_uas_ais.scenarios.generator import (
    MMSI_POOL,
    MMSI_PREFIX,
    Footprint,
    ScenarioConfig,
    Vessel,
    assign_ais_identities,
    build_footprint_from_config,
    generate_ais_messages,
    generate_detections,
    generate_scenario,
    generate_vessels,
)

NAN = float("nan")
INF = float("inf")
CONFIG = ScenarioConfig()  # configuración por defecto


def make_vessels(config=CONFIG, seed=42):
    """Genera los barcos de una configuración con un Generator nuevo de esa semilla."""
    return generate_vessels(config, np.random.default_rng(seed))


def make_vessels_and_messages(config=CONFIG, seed=42):
    """Genera barcos y mensajes AIS con un mismo Generator, en ese orden."""
    rng = np.random.default_rng(seed)
    vessels = generate_vessels(config, rng)
    return vessels, generate_ais_messages(vessels, config, rng)


# Configuración sin ningún ruido AIS, para comprobar las fórmulas exactas.
NOISELESS_CONFIG = replace(CONFIG, gps_noise_sigma_m=0.0, sog_noise_sigma_mps=0.0,
                           cog_noise_sigma_deg=0.0)


# --- Configuración ---------------------------------------------------------------


def test_config_por_defecto_valida():
    """La configuración por defecto se crea y tiene los valores acordados."""
    assert CONFIG.n_vessels == 20
    assert CONFIG.sigma_geo_m == 10.0
    assert CONFIG.sog_noise_sigma_mps == 0.2
    assert CONFIG.cog_noise_sigma_deg == 3.0
    assert CONFIG.ais_delay_s == 0.0  # sin retraso: los escenarios de antes no cambian
    assert CONFIG.image_timestamp_utc.utcoffset() == timedelta(0)


def test_config_inmutable():
    """Modificar un campo de la configuración lanza FrozenInstanceError."""
    with pytest.raises(FrozenInstanceError):
        CONFIG.n_vessels = 5


@pytest.mark.parametrize("field_name, invalid_value", [
    ("n_vessels", 0),
    ("fraction_without_ais", -0.1), ("fraction_without_ais", 1.1),
    ("fraction_without_ais", NAN),
    ("fraction_class_b", -0.1), ("fraction_class_b", 1.1), ("fraction_class_b", NAN),
    ("sog_min_mps", -1.0), ("sog_min_mps", NAN),
    ("sog_max_mps", INF), ("sog_max_mps", NAN),
    ("report_interval_class_a_s", 0.0), ("report_interval_class_a_s", INF),
    ("report_interval_class_a_s", NAN),
    ("report_interval_class_b_s", 0.0), ("report_interval_class_b_s", INF),
    ("report_interval_class_b_s", NAN),
    ("gps_noise_sigma_m", -1.0), ("gps_noise_sigma_m", INF), ("gps_noise_sigma_m", NAN),
    ("sog_noise_sigma_mps", -0.1), ("sog_noise_sigma_mps", INF), ("sog_noise_sigma_mps", NAN),
    ("cog_noise_sigma_deg", -0.1), ("cog_noise_sigma_deg", INF), ("cog_noise_sigma_deg", NAN),
    ("ais_delay_s", -1.0), ("ais_delay_s", INF), ("ais_delay_s", NAN),
    ("sigma_geo_m", 0.0), ("sigma_geo_m", INF), ("sigma_geo_m", NAN),
    ("detection_probability", -0.1), ("detection_probability", 1.1),
    ("detection_probability", NAN),
    ("footprint_east_extent_m", 0.0), ("footprint_east_extent_m", INF),
    ("footprint_east_extent_m", NAN),
    ("footprint_north_extent_m", 0.0), ("footprint_north_extent_m", INF),
    ("footprint_north_extent_m", NAN),
    ("zone_east_extent_m", INF), ("zone_east_extent_m", NAN),
    ("zone_north_extent_m", INF), ("zone_north_extent_m", NAN),
])
def test_config_valor_invalido(field_name, invalid_value):
    """Cada parámetro fuera de su rango lanza ValueError que nombra el campo."""
    with pytest.raises(ValueError, match=field_name):
        replace(CONFIG, **{field_name: invalid_value})


def test_config_sog_max_menor_que_min():
    """La velocidad máxima no puede ser menor que la mínima."""
    with pytest.raises(ValueError, match="sog_max_mps"):
        replace(CONFIG, sog_min_mps=5.0, sog_max_mps=4.0)


@pytest.mark.parametrize("zone_field_name, footprint_field_name", [
    ("zone_east_extent_m", "footprint_east_extent_m"),
    ("zone_north_extent_m", "footprint_north_extent_m"),
])
def test_config_zona_menor_que_huella(zone_field_name, footprint_field_name):
    """La zona de reparto no puede ser más pequeña que la huella."""
    footprint_extent_m = getattr(CONFIG, footprint_field_name)
    with pytest.raises(ValueError, match=zone_field_name):
        replace(CONFIG, **{zone_field_name: footprint_extent_m - 1})


@pytest.mark.parametrize("invalid_instant", [
    datetime(2026, 1, 1, 12, 0, 0),  # sin zona horaria
    datetime(2026, 1, 1, 13, 0, 0, tzinfo=timezone(timedelta(hours=1))),  # UTC+1
])
def test_config_instante_no_utc(invalid_instant):
    """image_timestamp_utc debe tener zona horaria UTC."""
    with pytest.raises(ValueError, match="image_timestamp_utc"):
        replace(CONFIG, image_timestamp_utc=invalid_instant)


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
    assert make_vessels(seed=7) == make_vessels(seed=7)


def test_semillas_distintas_barcos_distintos():
    """Con semillas distintas se obtienen barcos distintos."""
    assert make_vessels(seed=7) != make_vessels(seed=8)


def test_barcos_dentro_de_rangos():
    """Posiciones dentro de la zona, sog en su rango, cog en [0, 360) e ids 0…N-1."""
    vessels = make_vessels()
    assert [vessel.vessel_id for vessel in vessels] == list(range(CONFIG.n_vessels))
    for vessel in vessels:
        assert abs(vessel.x_m) <= CONFIG.zone_east_extent_m / 2
        assert abs(vessel.y_m) <= CONFIG.zone_north_extent_m / 2
        assert CONFIG.sog_min_mps <= vessel.sog_mps <= CONFIG.sog_max_mps
        assert 0 <= vessel.cog_deg < 360


@pytest.mark.parametrize(
    "n_vessels, fraction_without_ais, fraction_class_b, expected_without_ais, expected_class_b",
    [
        (20, 0.2, 0.5, 4, 8),    # configuración por defecto
        (10, 0.0, 0.0, 0, 0),    # todos con AIS y todos de clase A
        (10, 1.0, 0.5, 10, 0),   # ninguno con AIS
        (10, 0.33, 1.0, 3, 7),   # 3,3 → 3 sin AIS; todos los demás de clase B
        (10, 0.25, 0.5, 2, 4),   # 2,5 → 2 (redondeo bancario); 8 × 0,5 = 4
    ])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_numero_exacto_sin_ais_y_clase_b(n_vessels, fraction_without_ais, fraction_class_b,
                                         expected_without_ais, expected_class_b, seed):
    """El número de barcos sin AIS y de clase B es exacto, sea cual sea la semilla."""
    config = replace(CONFIG, n_vessels=n_vessels, fraction_without_ais=fraction_without_ais,
                     fraction_class_b=fraction_class_b)
    vessels = make_vessels(config, seed)
    assert sum(not vessel.has_ais for vessel in vessels) == expected_without_ais
    assert sum(vessel.ais_class == "B" for vessel in vessels) == expected_class_b


def test_mmsi_espanoles_y_unicos():
    """Los MMSI tienen 9 cifras, empiezan por 224 y no se repiten."""
    mmsi_values = [vessel.mmsi for vessel in make_vessels() if vessel.has_ais]
    assert len(set(mmsi_values)) == len(mmsi_values)
    for mmsi in mmsi_values:
        assert len(str(mmsi)) == 9
        assert str(mmsi).startswith("224")


def test_sin_ais_no_siempre_los_primeros():
    """Los barcos sin AIS no son siempre los de índice más bajo (se barajan)."""
    vessel_ids_without_ais_per_seed = {
        tuple(vessel.vessel_id for vessel in make_vessels(seed=seed) if not vessel.has_ais)
        for seed in range(5)
    }
    assert len(vessel_ids_without_ais_per_seed) > 1


# --- Huella ----------------------------------------------------------------------


def test_huella_desde_config():
    """La huella toma su extensión este y norte de la configuración."""
    footprint = build_footprint_from_config(CONFIG)
    assert footprint == Footprint(east_extent_m=160.0, north_extent_m=90.0)


@pytest.mark.parametrize("field_name", ["footprint_east_extent_m", "footprint_north_extent_m"])
def test_cambiar_huella_cambia_barcos_dentro(field_name):
    """Con la misma semilla, reducir la extensión este o norte deja menos barcos dentro."""
    vessels = make_vessels()  # los barcos solo dependen de la zona, no de la huella

    def find_vessel_ids_inside(config):
        footprint = build_footprint_from_config(config)
        return {vessel.vessel_id for vessel in vessels
                if footprint.contains(vessel.x_m, vessel.y_m)}

    large_inside_ids = find_vessel_ids_inside(CONFIG)
    small_inside_ids = find_vessel_ids_inside(
        replace(CONFIG, **{field_name: getattr(CONFIG, field_name) / 2}))
    assert small_inside_ids < large_inside_ids  # subconjunto estricto: algunos barcos han salido


# --- Mensajes AIS ------------------------------------------------------------------


def test_un_mensaje_por_barco_con_ais():
    """Hay un mensaje por cada barco con AIS y ninguno de los barcos sin AIS."""
    vessels, messages = make_vessels_and_messages()
    mmsi_with_ais = {vessel.mmsi for vessel in vessels if vessel.has_ais}
    assert len(messages) == len(mmsi_with_ais)
    assert {message.mmsi for message in messages} == mmsi_with_ais


def test_sin_ais_sin_mensajes():
    """Si ningún barco lleva AIS, no se genera ningún mensaje."""
    _, messages = make_vessels_and_messages(replace(CONFIG, fraction_without_ais=1.0))
    assert messages == ()


def test_mensajes_ordenados_por_mmsi():
    """Los mensajes se devuelven ordenados por mmsi."""
    _, messages = make_vessels_and_messages()
    mmsi_values = [message.mmsi for message in messages]
    assert mmsi_values == sorted(mmsi_values)


def test_mensaje_copia_clase_y_sin_eslora():
    """Cada mensaje lleva la clase AIS de su barco y la eslora en None."""
    vessels, messages = make_vessels_and_messages()
    ais_class_by_mmsi = {vessel.mmsi: vessel.ais_class for vessel in vessels if vessel.has_ais}
    for message in messages:
        assert message.ais_class == ais_class_by_mmsi[message.mmsi]
        assert message.length_m is None


@pytest.mark.parametrize("seed", range(20))
def test_edades_dentro_del_intervalo_de_su_clase(seed):
    """La edad de cada mensaje está en [0, intervalo de emisión de su clase]."""
    _, messages = make_vessels_and_messages(seed=seed)
    report_interval_by_class = {"A": CONFIG.report_interval_class_a_s,
                                "B": CONFIG.report_interval_class_b_s}
    for message in messages:
        age_s = (CONFIG.image_timestamp_utc - message.timestamp_utc).total_seconds()
        assert 0 <= age_s <= report_interval_by_class[message.ais_class]


def test_sin_ruido_posicion_exacta():
    """Sin ruido, posición del mensaje = posición real − velocidad × edad, exactamente."""
    vessels, messages = make_vessels_and_messages(NOISELESS_CONFIG)
    vessel_by_mmsi = {vessel.mmsi: vessel for vessel in vessels if vessel.has_ais}
    for message in messages:
        vessel = vessel_by_mmsi[message.mmsi]
        age_s = (NOISELESS_CONFIG.image_timestamp_utc - message.timestamp_utc).total_seconds()
        east_velocity_mps, north_velocity_mps = compute_velocity_components(
            vessel.sog_mps, vessel.cog_deg)
        assert message.x_m == vessel.x_m - east_velocity_mps * age_s
        assert message.y_m == vessel.y_m - north_velocity_mps * age_s


def test_sin_ruido_sog_y_cog_reales():
    """Sin ruido, el sog y el cog del mensaje coinciden con los reales."""
    vessels, messages = make_vessels_and_messages(NOISELESS_CONFIG)
    vessel_by_mmsi = {vessel.mmsi: vessel for vessel in vessels if vessel.has_ais}
    for message in messages:
        assert message.sog_mps == vessel_by_mmsi[message.mmsi].sog_mps
        assert message.cog_deg == vessel_by_mmsi[message.mmsi].cog_deg


def test_con_ruido_sog_y_cog_distintos_de_los_reales():
    """Con el ruido por defecto, el sog y el cog enviados difieren de los reales."""
    vessels, messages = make_vessels_and_messages()
    vessel_by_mmsi = {vessel.mmsi: vessel for vessel in vessels if vessel.has_ais}
    assert all(message.sog_mps != vessel_by_mmsi[message.mmsi].sog_mps for message in messages)
    assert all(message.cog_deg != vessel_by_mmsi[message.mmsi].cog_deg for message in messages)


def test_con_ruido_siempre_valido():
    """Con ruido fuerte y barcos casi parados, todos los mensajes son válidos.

    La configuración fuerza los casos límite: sog real ≤ 0,3 m/s con ruido de
    σ = 0,5 m/s (habrá sog negativos que recortar) y σ_cog = 30° (habrá rumbos
    que se salen de [0, 360)). Si algún ajuste fallara, AISMessage lanzaría
    ValueError al crearse. Se comprueba además que esos casos han ocurrido.
    """
    config = replace(CONFIG, sog_max_mps=0.3, sog_noise_sigma_mps=0.5, cog_noise_sigma_deg=30.0)
    sog_was_clipped = cog_was_wrapped = False
    for seed in range(200):
        vessels, messages = make_vessels_and_messages(config, seed)
        vessel_by_mmsi = {vessel.mmsi: vessel for vessel in vessels if vessel.has_ais}
        for message in messages:
            assert message.sog_mps >= 0
            assert 0 <= message.cog_deg < 360
            sog_was_clipped |= message.sog_mps == 0.0
            cog_was_wrapped |= abs(message.cog_deg - vessel_by_mmsi[message.mmsi].cog_deg) > 180
    assert sog_was_clipped and cog_was_wrapped


def test_ruido_gps_con_la_sigma_configurada():
    """El error de posición tiene una desviación típica próxima a gps_noise_sigma_m.

    Con barcos parados, la posición del mensaje es la real más el ruido, así
    que la desviación típica de la diferencia debe aproximarse a σ_gps.
    """
    config = replace(CONFIG, n_vessels=2000, fraction_without_ais=0.0,
                     sog_max_mps=0.0, gps_noise_sigma_m=10.0)
    vessels, messages = make_vessels_and_messages(config)
    vessel_by_mmsi = {vessel.mmsi: vessel for vessel in vessels}
    east_errors_m = [message.x_m - vessel_by_mmsi[message.mmsi].x_m for message in messages]
    north_errors_m = [message.y_m - vessel_by_mmsi[message.mmsi].y_m for message in messages]
    assert np.std(east_errors_m) == pytest.approx(10.0, rel=0.05)
    assert np.std(north_errors_m) == pytest.approx(10.0, rel=0.05)


def test_mensajes_reproducibles():
    """Misma semilla → mensajes idénticos; semillas distintas → mensajes distintos."""
    assert make_vessels_and_messages(seed=3) == make_vessels_and_messages(seed=3)
    assert make_vessels_and_messages(seed=3)[1] != make_vessels_and_messages(seed=4)[1]


# --- Retraso fijo de los mensajes AIS (experimento 1) -----------------------------

TEST_DELAY_S = 30.0
DELAYED_CONFIG = replace(CONFIG, ais_delay_s=TEST_DELAY_S)


@pytest.mark.parametrize("seed", range(5))
def test_retraso_no_cambia_barcos_ni_detecciones(seed):
    """Con la misma semilla, el retraso no cambia barcos, detecciones ni verdad.

    El retraso no extrae números aleatorios: si lo hiciera, se desplazarían
    los sorteos posteriores y las detecciones serían distintas.
    """
    undelayed_scenario = generate_scenario(CONFIG, seed)
    delayed_scenario = generate_scenario(DELAYED_CONFIG, seed)
    assert delayed_scenario.vessels == undelayed_scenario.vessels
    assert delayed_scenario.detections == undelayed_scenario.detections
    assert (delayed_scenario.true_vessel_id_by_detection
            == undelayed_scenario.true_vessel_id_by_detection)


@pytest.mark.parametrize("seed", range(5))
def test_retraso_envejece_cada_mensaje(seed):
    """Con retraso, cada mensaje es exactamente TEST_DELAY_S más antiguo y nada más cambia.

    - Instante: exactamente TEST_DELAY_S antes (sin error de redondeo).
    - Velocidad y rumbo enviados: idénticos (mismo ruido).
    - Posición: desplazada hacia atrás lo que el barco recorre en TEST_DELAY_S.
    """
    vessels, undelayed_messages = make_vessels_and_messages(CONFIG, seed)
    _, delayed_messages = make_vessels_and_messages(DELAYED_CONFIG, seed)
    vessel_by_mmsi = {vessel.mmsi: vessel for vessel in vessels if vessel.has_ais}
    assert ([message.mmsi for message in delayed_messages]
            == [message.mmsi for message in undelayed_messages])
    for undelayed_message, delayed_message in zip(undelayed_messages, delayed_messages):
        assert (undelayed_message.timestamp_utc - delayed_message.timestamp_utc
                == timedelta(seconds=TEST_DELAY_S))
        assert delayed_message.sog_mps == undelayed_message.sog_mps
        assert delayed_message.cog_deg == undelayed_message.cog_deg
        vessel = vessel_by_mmsi[delayed_message.mmsi]
        east_velocity_mps, north_velocity_mps = compute_velocity_components(
            vessel.sog_mps, vessel.cog_deg)
        assert delayed_message.x_m == pytest.approx(
            undelayed_message.x_m - east_velocity_mps * TEST_DELAY_S, abs=1e-9)
        assert delayed_message.y_m == pytest.approx(
            undelayed_message.y_m - north_velocity_mps * TEST_DELAY_S, abs=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_edades_con_retraso(seed):
    """Con retraso, la edad está en [retraso, retraso + intervalo de su clase]."""
    _, messages = make_vessels_and_messages(DELAYED_CONFIG, seed)
    report_interval_by_class = {"A": CONFIG.report_interval_class_a_s,
                                "B": CONFIG.report_interval_class_b_s}
    for message in messages:
        age_s = (CONFIG.image_timestamp_utc - message.timestamp_utc).total_seconds()
        assert TEST_DELAY_S <= age_s <= TEST_DELAY_S + report_interval_by_class[message.ais_class]


# --- Detecciones y verdad de referencia ------------------------------------------

# Huella igual a la zona: todos los barcos son visibles (para tests estadísticos).
ALL_VISIBLE_CONFIG = replace(CONFIG, footprint_east_extent_m=CONFIG.zone_east_extent_m,
                             footprint_north_extent_m=CONFIG.zone_north_extent_m)


def find_vessel_ids_inside_footprint(scenario):
    """Conjunto de vessel_id de los barcos que están dentro de la huella."""
    return {vessel.vessel_id for vessel in scenario.vessels
            if scenario.footprint.contains(vessel.x_m, vessel.y_m)}


@pytest.mark.parametrize("seed", range(20))
def test_ninguna_deteccion_fuera_de_la_huella(seed):
    """Todas las detecciones proceden de barcos dentro de la huella."""
    scenario = generate_scenario(CONFIG, seed)
    for vessel_id in scenario.true_vessel_id_by_detection.values():
        vessel = scenario.vessels[vessel_id]
        assert scenario.footprint.contains(vessel.x_m, vessel.y_m)


def test_verdad_coherente_con_detecciones():
    """La verdad tiene una entrada por detección y cada barco aparece una vez como mucho."""
    scenario = generate_scenario(CONFIG, 42)
    assert (set(scenario.true_vessel_id_by_detection)
            == {detection.detection_id for detection in scenario.detections})
    vessel_ids = list(scenario.true_vessel_id_by_detection.values())
    assert len(vessel_ids) == len(set(vessel_ids))


def test_probabilidad_uno_detecta_todos_los_visibles():
    """Con detection_probability = 1 se detectan exactamente los barcos dentro de la huella."""
    scenario = generate_scenario(replace(CONFIG, detection_probability=1.0), 42)
    assert (set(scenario.true_vessel_id_by_detection.values())
            == find_vessel_ids_inside_footprint(scenario))


def test_probabilidad_cero_no_detecta_nada():
    """Con detection_probability = 0 no hay detecciones ni verdad."""
    scenario = generate_scenario(replace(CONFIG, detection_probability=0.0), 42)
    assert scenario.detections == ()
    assert scenario.true_vessel_id_by_detection == {}


def test_proporcion_detectada_proxima_a_p():
    """Con muchos barcos visibles, la fracción detectada se aproxima a detection_probability."""
    config = replace(ALL_VISIBLE_CONFIG, n_vessels=2000, detection_probability=0.7)
    scenario = generate_scenario(config, 42)
    assert len(scenario.detections) / config.n_vessels == pytest.approx(0.7, abs=0.03)


def test_sigma_de_las_detecciones():
    """Todas las detecciones llevan sigma_m = sigma_geo_m."""
    scenario = generate_scenario(CONFIG, 42)
    assert all(detection.sigma_m == CONFIG.sigma_geo_m for detection in scenario.detections)


def test_ruido_geo_con_la_sigma_configurada():
    """El error de posición de las detecciones tiene desviación típica ≈ sigma_geo_m."""
    config = replace(ALL_VISIBLE_CONFIG, n_vessels=2000, detection_probability=1.0,
                     sigma_geo_m=10.0)
    scenario = generate_scenario(config, 42)
    east_errors_m, north_errors_m = [], []
    for detection in scenario.detections:
        vessel = scenario.vessels[scenario.true_vessel_id_by_detection[detection.detection_id]]
        east_errors_m.append(detection.x_m - vessel.x_m)
        north_errors_m.append(detection.y_m - vessel.y_m)
    assert np.std(east_errors_m) == pytest.approx(10.0, rel=0.05)
    assert np.std(north_errors_m) == pytest.approx(10.0, rel=0.05)


def test_detecciones_de_barcos_sin_ais_conservan_su_identidad():
    """Un barco sin AIS detectado aparece en la verdad con su vessel_id; su mmsi es None."""
    config = replace(ALL_VISIBLE_CONFIG, detection_probability=1.0)
    scenario = generate_scenario(config, 42)
    vessel_ids_without_ais = [vessel_id
                              for vessel_id in scenario.true_vessel_id_by_detection.values()
                              if not scenario.vessels[vessel_id].has_ais]
    assert len(vessel_ids_without_ais) == round(config.n_vessels * config.fraction_without_ais)
    assert all(scenario.vessels[vessel_id].mmsi is None for vessel_id in vessel_ids_without_ais)


def test_orden_de_detecciones_barajado():
    """El orden de las detecciones no sigue siempre el orden de los barcos."""
    config = replace(ALL_VISIBLE_CONFIG, detection_probability=1.0)
    detected_vessel_orders = [
        list(generate_scenario(config, seed).true_vessel_id_by_detection.values())
        for seed in range(5)]
    assert any(vessel_order != sorted(vessel_order) for vessel_order in detected_vessel_orders)


def test_generate_detections_directo():
    """generate_detections devuelve tuplas de GeoDetection y un dict de verdad."""
    rng = np.random.default_rng(0)
    vessels = generate_vessels(CONFIG, rng)
    detections, true_vessel_id_by_detection = generate_detections(vessels, CONFIG, rng)
    assert isinstance(detections, tuple)
    assert ([detection.detection_id for detection in detections]
            == [f"d{detection_number}" for detection_number in range(len(detections))])
    assert set(true_vessel_id_by_detection) == {detection.detection_id for detection in detections}


# --- Escenario completo ----------------------------------------------------------


def test_misma_semilla_escenario_identico():
    """Con la misma semilla, el escenario completo es idéntico."""
    assert generate_scenario(CONFIG, 7) == generate_scenario(CONFIG, 7)


def test_semillas_distintas_escenarios_distintos():
    """Con semillas distintas, los escenarios difieren."""
    assert generate_scenario(CONFIG, 7) != generate_scenario(CONFIG, 8)


def test_escenario_sigue_el_orden_documentado():
    """generate_scenario equivale a barcos → AIS → detecciones con un único Generator."""
    rng = np.random.default_rng(5)
    vessels = generate_vessels(CONFIG, rng)
    messages = generate_ais_messages(vessels, CONFIG, rng)
    detections, true_vessel_id_by_detection = generate_detections(vessels, CONFIG, rng)
    scenario = generate_scenario(CONFIG, 5)
    assert scenario.vessels == vessels
    assert scenario.ais_messages == messages
    assert scenario.detections == detections
    assert scenario.true_vessel_id_by_detection == true_vessel_id_by_detection
    assert scenario.seed == 5
    assert scenario.config == CONFIG
    assert scenario.footprint == build_footprint_from_config(CONFIG)


def build_detected_position_by_vessel(scenario):
    """Diccionario vessel_id → (x, y) detectada, para comparar escenarios."""
    return {scenario.true_vessel_id_by_detection[detection.detection_id]:
            (detection.x_m, detection.y_m) for detection in scenario.detections}


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("field_name", ["footprint_east_extent_m", "footprint_north_extent_m"])
def test_cambiar_huella_cambia_detecciones_pero_no_barcos_ni_ais(field_name, seed):
    """Reducir la huella solo quita detecciones; barcos, AIS y el resto no cambian.

    Con detection_probability < 1, gracias a los números aleatorios comunes,
    los barcos detectados con la huella pequeña son un subconjunto de los
    detectados con la grande y tienen exactamente la misma posición detectada.
    """
    config = replace(CONFIG, detection_probability=0.7)
    large_scenario = generate_scenario(config, seed)
    small_scenario = generate_scenario(
        replace(config, **{field_name: getattr(config, field_name) / 2}), seed)
    assert small_scenario.vessels == large_scenario.vessels
    assert small_scenario.ais_messages == large_scenario.ais_messages
    large_position_by_vessel = build_detected_position_by_vessel(large_scenario)
    small_position_by_vessel = build_detected_position_by_vessel(small_scenario)
    assert set(small_position_by_vessel) <= set(large_position_by_vessel)
    for vessel_id, position in small_position_by_vessel.items():
        assert position == large_position_by_vessel[vessel_id]


def test_sorteo_independiente_de_la_huella():
    """Un barco detectado con la huella pequeña se detecta también con la grande.

    Se cuentan, en muchas semillas, los barcos que están dentro de la huella
    pequeña: con la grande deben detectarse exactamente los mismos.
    """
    config = replace(CONFIG, detection_probability=0.5)
    small_config = replace(config, footprint_east_extent_m=config.footprint_east_extent_m / 2)
    for seed in range(30):
        large_scenario = generate_scenario(config, seed)
        small_scenario = generate_scenario(small_config, seed)
        inside_small_ids = find_vessel_ids_inside_footprint(small_scenario)
        detected_in_large_ids = (
            set(large_scenario.true_vessel_id_by_detection.values()) & inside_small_ids)
        assert detected_in_large_ids == set(small_scenario.true_vessel_id_by_detection.values())


def test_escenario_inmutable():
    """Reasignar un campo del escenario lanza FrozenInstanceError."""
    scenario = generate_scenario(CONFIG, 0)
    with pytest.raises(FrozenInstanceError):
        scenario.detections = ()


# --- Reparto de AIS, clases y MMSI (assign_ais_identities, 13/12) ------------------
# Se extrajo de generate_vessels para reutilizarlo en el experimento híbrido.
# GEN-02 compara con una copia congelada del código de antes (commit 543bca0).


def generate_vessels_before_extraction(config, rng):
    """Copia congelada de generate_vessels antes de extraer assign_ais_identities.

    No se toca: es la referencia con la que se comprueba que el cambio no altera
    los barcos ni el orden de los números aleatorios.
    """
    vessel_count = config.n_vessels
    n_without_ais = round(vessel_count * config.fraction_without_ais)
    n_with_ais = vessel_count - n_without_ais
    n_class_b = round(n_with_ais * config.fraction_class_b)
    east_positions_m = rng.uniform(-config.zone_east_extent_m / 2,
                                   config.zone_east_extent_m / 2, size=vessel_count)
    north_positions_m = rng.uniform(-config.zone_north_extent_m / 2,
                                    config.zone_north_extent_m / 2, size=vessel_count)
    sog_values_mps = rng.uniform(config.sog_min_mps, config.sog_max_mps, size=vessel_count)
    cog_values_deg = rng.uniform(0.0, 360.0, size=vessel_count)
    shuffled_indices = rng.permutation(vessel_count)
    indices_with_ais = shuffled_indices[n_without_ais:]
    ais_class_by_vessel = {int(vessel_index): ("B" if position_in_list < n_class_b else "A")
                           for position_in_list, vessel_index in enumerate(indices_with_ais)}
    mmsi_suffixes = rng.choice(MMSI_POOL, size=n_with_ais, replace=False)
    mmsi_by_vessel = {int(vessel_index): MMSI_PREFIX + int(suffix)
                      for vessel_index, suffix in zip(indices_with_ais, mmsi_suffixes)}
    vessels = []
    for vessel_index in range(vessel_count):
        has_ais = vessel_index in ais_class_by_vessel
        vessels.append(Vessel(
            vessel_id=vessel_index, x_m=float(east_positions_m[vessel_index]),
            y_m=float(north_positions_m[vessel_index]),
            sog_mps=float(sog_values_mps[vessel_index]),
            cog_deg=float(cog_values_deg[vessel_index]), has_ais=has_ais,
            mmsi=mmsi_by_vessel.get(vessel_index),
            ais_class=ais_class_by_vessel.get(vessel_index)))
    return tuple(vessels)


def test_gen01_assign_ais_identities_numero_exacto():
    """GEN-01: con 5 barcos, 20 % sin AIS y la mitad de clase B: 1 sin AIS, 2 de
    clase B y 2 de clase A; MMSI distintos, de 9 cifras y con prefijo 224."""
    ais_class_by_vessel, mmsi_by_vessel = assign_ais_identities(
        5, replace(CONFIG, fraction_without_ais=0.2, fraction_class_b=0.5),
        np.random.default_rng(7))
    assert set(ais_class_by_vessel) == set(mmsi_by_vessel)
    assert len(ais_class_by_vessel) == 4  # 5 − round(5 × 0,2) = 4 con AIS
    assert sorted(ais_class_by_vessel.values()) == ["A", "A", "B", "B"]
    assert set(ais_class_by_vessel) <= set(range(5))
    assert len(set(mmsi_by_vessel.values())) == 4
    assert all(224_000_000 <= mmsi < 225_000_000 for mmsi in mmsi_by_vessel.values())


@pytest.mark.parametrize("config", [
    CONFIG,
    replace(CONFIG, n_vessels=5),
    replace(CONFIG, n_vessels=7, fraction_without_ais=0.5, fraction_class_b=0.3),
    replace(CONFIG, n_vessels=3, fraction_without_ais=0.0, fraction_class_b=1.0),
])
def test_gen02_generate_vessels_igual_que_antes_de_extraer(config):
    """GEN-02: para las semillas 0–99, generate_vessels da los mismos barcos que la
    copia congelada y deja el generador aleatorio en el mismo punto (el siguiente
    número sorteado coincide), así que los mensajes y detecciones no cambian."""
    for seed in range(100):
        rng_now = np.random.default_rng(seed)
        rng_before = np.random.default_rng(seed)
        assert generate_vessels(config, rng_now) == generate_vessels_before_extraction(
            config, rng_before)
        assert rng_now.random() == rng_before.random()


def test_gen03_prefijo_de_mmsi_configurable():
    """GEN-03: con prefijo 225 (otro MID de España), todos los MMSI empiezan por 225."""
    _, mmsi_by_vessel = assign_ais_identities(20, CONFIG, np.random.default_rng(3),
                                              mmsi_prefix=225_000_000)
    assert mmsi_by_vessel
    assert all(225_000_000 <= mmsi < 226_000_000 for mmsi in mmsi_by_vessel.values())


@pytest.mark.parametrize("invalid_prefix", [224_000_001, 22_400_000, 1_000_000_000, -224_000_000])
def test_gen04_prefijo_que_no_da_nueve_cifras_lanza_error(invalid_prefix):
    """GEN-04: el prefijo debe dejar libres las 6 últimas cifras y dar MMSI de 9
    cifras; si no, ValueError."""
    with pytest.raises(ValueError, match="mmsi_prefix"):
        assign_ais_identities(5, CONFIG, np.random.default_rng(0), mmsi_prefix=invalid_prefix)
