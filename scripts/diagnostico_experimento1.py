# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Diagnósticos del experimento 1: ¿por qué, con retraso 0, muchas detecciones
acaban emparejadas con un AIS equivocado?

Con retraso 0 se repite el núcleo simulado del experimento 1 (mismas funciones)
en configuraciones que aíslan una causa:

- referencia: configuración por defecto (20 barcos);
- (a) ruido casi nulo: en el generador, ruido del GPS (``gps_noise_sigma_m``),
  de la velocidad y del rumbo a 0 y σ de georreferenciación al mínimo
  ``MIN_SIGMA_M``; en la estimación AIS, ``sigma_gps_m`` también al mínimo
  (la validación exige > 0). ``drift_factor`` sigue en 0,1;
- (a′) como (a) y además ``drift_factor = 0``: la σ del AIS ya no crece con la edad;
- (b) 5 barcos en la zona (menos densidad), resto por defecto.

Para cada uno imprime, por modo, acierto, pareja correcta, pareja equivocada
y discrepancia correcta (media ± IC 95 %, en % de detecciones) y un desglose
de las parejas equivocadas (recuento total en todas las semillas): si el barco
real lleva AIS y de dónde es el MMSI elegido (barco detectado, barco en la foto
no detectado o barco fuera de la foto).

No escribe ficheros. Uso (desde la raíz del repo):
uv run --no-sync python scripts/diagnostico_experimento1.py
"""

from collections import Counter
from dataclasses import replace

# Script hermano en scripts/: Python añade la carpeta del script ejecutado a
# las rutas de búsqueda, así que se importa directamente.
import experimento1_edad_ais as experiment1

from tfg_uas_ais.ais.estimation import AISConfig, estimate_positions
from tfg_uas_ais.correlation.correlate import correlate
from tfg_uas_ais.evaluation.outcomes import build_true_mmsi_by_detection
from tfg_uas_ais.scenarios.generator import ScenarioConfig, generate_scenario

# 50 escenarios bastan para un diagnóstico, que busca causas y no cifras
# precisas (decisión nuestra). Sin ruido, los aciertos no pueden superar el
# porcentaje de detecciones de barcos con AIS: el generador quita el AIS a 1 de
# cada 5 barcos de la zona, así que ese techo es el 80 % en promedio, aunque en
# cada foto la proporción cambia.
SEEDS = tuple(range(50))
# m, σ mínima donde la validación exige > 0: una millonésima de metro; en la
# práctica, cero.
MIN_SIGMA_M = 1e-6
PRINTED_METRICS = ("compatible_right", "pair_right", "pair_wrong", "no_ais_right")

# Escenario sin ruido: un 0 apaga cada ruido del generador; la σ de
# georreferenciación no puede ser 0 y va al mínimo.
NOISELESS_SCENARIO_CONFIG = replace(experiment1.SCENARIO_CONFIG, sigma_geo_m=MIN_SIGMA_M,
                                    gps_noise_sigma_m=0.0, sog_noise_sigma_mps=0.0,
                                    cog_noise_sigma_deg=0.0)

# Etiquetas de los diagnósticos: se imprimen y el test las usa para elegir uno.
REFERENCE_LABEL = "referencia (por defecto, 20 barcos)"
NOISELESS_LABEL = "(a) ruido casi nulo"
NOISELESS_NO_DRIFT_LABEL = "(a′) ruido casi nulo y duda del AIS que no crece con la edad"
LOW_DENSITY_LABEL = "(b) 5 barcos en la zona"
# etiqueta → (configuración del escenario, configuración de la estimación AIS).
# Todas con retraso 0 (el valor por defecto de ais_delay_s).
DIAGNOSTICS = {
    REFERENCE_LABEL: (experiment1.SCENARIO_CONFIG, experiment1.AIS_CONFIG),
    NOISELESS_LABEL: (NOISELESS_SCENARIO_CONFIG,
                      replace(experiment1.AIS_CONFIG, sigma_gps_m=MIN_SIGMA_M)),
    NOISELESS_NO_DRIFT_LABEL: (NOISELESS_SCENARIO_CONFIG,
                               replace(experiment1.AIS_CONFIG, sigma_gps_m=MIN_SIGMA_M,
                                       drift_factor=0.0)),
    LOW_DENSITY_LABEL: (replace(experiment1.SCENARIO_CONFIG, n_vessels=5),
                        experiment1.AIS_CONFIG),
}


def run_diagnostic(scenario_config: ScenarioConfig, ais_config: AISConfig,
                   seeds) -> list[dict]:
    """Ejecuta el núcleo simulado del experimento 1 y devuelve su resumen (una línea por modo)."""
    rows = []
    for seed in seeds:
        rows.extend(experiment1.run_scenario(scenario_config, ais_config, seed))
    return experiment1.summarize(rows)


def count_wrong_pair_origins(scenario_config: ScenarioConfig, ais_config: AISConfig,
                             seeds) -> dict[str, Counter]:
    """Cuenta, por modo, las parejas equivocadas según su origen.

    La clave de cada recuento es (barco real, origen del MMSI elegido):

    - barco real: «con AIS» o «sin AIS»;
    - origen: el barco del MMSI elegido está detectado, está en la foto pero
      no se detectó, o está fuera de la foto.
    """
    origin_counts_by_mode = {mode: Counter() for mode in experiment1.MODES}
    for seed in seeds:
        scenario = generate_scenario(scenario_config, seed)
        ais_positions = estimate_positions(scenario.ais_messages,
                                           scenario_config.image_timestamp_utc, ais_config)
        true_mmsi_by_detection = build_true_mmsi_by_detection(scenario)
        vessel_by_mmsi = {vessel.mmsi: vessel for vessel in scenario.vessels if vessel.has_ais}
        # vessel_id de los detectados.
        detected_vessel_ids = set(scenario.true_vessel_id_by_detection.values())

        correlation_config_by_mode = experiment1.build_correlation_config_by_mode(
            scenario_config, ais_config)
        for mode, correlation_config in correlation_config_by_mode.items():
            results = correlate(scenario.detections, ais_positions, scenario.footprint,
                                correlation_config)
            for result in results:
                if result.detection is None or result.ais is None:
                    continue  # solo parejas
                true_mmsi = true_mmsi_by_detection[result.detection.detection_id]
                if result.ais.mmsi == true_mmsi:
                    continue  # pareja correcta
                chosen_vessel = vessel_by_mmsi[result.ais.mmsi]
                if chosen_vessel.vessel_id in detected_vessel_ids:
                    mmsi_origin = "MMSI de un barco detectado"
                elif scenario.footprint.contains(chosen_vessel.x_m, chosen_vessel.y_m):
                    mmsi_origin = "MMSI de un barco en la foto no detectado"
                else:
                    mmsi_origin = "MMSI de un barco fuera de la foto"
                true_vessel_kind = ("barco real con AIS" if true_mmsi is not None
                                    else "barco real sin AIS")
                origin_counts_by_mode[mode][(true_vessel_kind, mmsi_origin)] += 1
    return origin_counts_by_mode


def main() -> None:
    """Imprime la tabla y el desglose de cada diagnóstico."""
    # Formatos de impresión: la barrera con 3 cifras significativas (:.3g), que
    # sirve tanto para decenas de metros como para millonésimas; los porcentajes
    # con un decimal (:.1f); los anchos (<12, <20, <42) solo alinean las columnas.
    for diagnostic_name, (scenario_config, ais_config) in DIAGNOSTICS.items():
        fixed_scale_m = experiment1.compute_fixed_scale_m(scenario_config, ais_config)
        fixed_max_distance_m = experiment1.CORRELATION_CONFIG.max_pair_cost * fixed_scale_m
        print(f"\n=== {diagnostic_name} (barrera fija = {fixed_max_distance_m:.3g} m) ===")
        for summary_row in run_diagnostic(scenario_config, ais_config, SEEDS):
            metrics_text = "  ".join(
                f"{metric}={summary_row[f'{metric}_mean_pct']:.1f}"
                f"±{summary_row[f'{metric}_ci95_pct']:.1f}"
                for metric in PRINTED_METRICS)
            print(f"{summary_row['mode']:<12} n_scenarios={summary_row['n_scenarios']}  "
                  f"{metrics_text}")
        origin_counts_by_mode = count_wrong_pair_origins(scenario_config, ais_config, SEEDS)
        for mode, origin_counts in origin_counts_by_mode.items():
            print(f"  parejas equivocadas ({mode}), total {sum(origin_counts.values())}:")
            for (true_vessel_kind, mmsi_origin), count in sorted(origin_counts.items()):
                print(f"    {true_vessel_kind:<20} {mmsi_origin:<42} {count}")


if __name__ == "__main__":
    main()
