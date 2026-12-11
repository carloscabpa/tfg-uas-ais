# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Diagnósticos del experimento 1: ¿por qué, con retraso 0, muchas detecciones
acaban emparejadas con un AIS equivocado?

Con retraso 0 se repite la cadena del experimento 1 (mismas funciones) en
configuraciones que aíslan una causa:

- referencia: configuración por defecto (20 barcos);
- (a) ruido casi nulo: σ del GPS, de la velocidad y del rumbo enviados a 0, y
  σ de georreferenciación y σ del GPS en la estimación AIS al mínimo
  ``MINIMO_M`` (la validación exige > 0). ``drift_k`` sigue en 0,1;
- (a′) como (a) y además ``drift_k = 0``: la σ del AIS ya no crece con la edad;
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
import experimento1_edad_ais as exp1

from tfg_uas_ais.ais.estimation import AISConfig, estimate_positions
from tfg_uas_ais.correlation.correlate import correlate
from tfg_uas_ais.evaluation.outcomes import build_true_mmsi_by_detection
from tfg_uas_ais.scenarios.generator import ScenarioConfig, generate_scenario

SEMILLAS = tuple(range(50))
MINIMO_M = 1e-6  # m, σ mínima donde la validación exige > 0
METRICAS = ("acierto", "pareja_correcta", "pareja_equivocada", "discrepancia_correcta")

SIN_RUIDO = replace(exp1.CONFIG_ESCENARIO, sigma_geo_m=MINIMO_M, gps_noise_sigma_m=0.0,
                    sog_noise_sigma_mps=0.0, cog_noise_sigma_deg=0.0)
# nombre → (configuración del escenario, configuración de la estimación AIS).
# Todas con retraso 0 (el valor por defecto de ais_delay_s).
DIAGNOSTICOS = {
    "referencia (por defecto, 20 barcos)": (exp1.CONFIG_ESCENARIO, exp1.CONFIG_AIS),
    "(a) ruido casi nulo": (SIN_RUIDO, replace(exp1.CONFIG_AIS, sigma_gps_m=MINIMO_M)),
    "(a') ruido casi nulo y drift_k = 0":
        (SIN_RUIDO, replace(exp1.CONFIG_AIS, sigma_gps_m=MINIMO_M, drift_factor=0.0)),
    "(b) 5 barcos en la zona": (replace(exp1.CONFIG_ESCENARIO, n_vessels=5), exp1.CONFIG_AIS),
}


def run_diagnostic(config_escenario: ScenarioConfig, config_ais: AISConfig,
                   semillas) -> list[dict]:
    """Ejecuta la cadena del experimento 1 y devuelve su resumen (una línea por modo)."""
    filas = []
    for semilla in semillas:
        filas.extend(exp1.run_scenario(config_escenario, config_ais, semilla))
    return exp1.summarize(filas)


def wrong_pair_origins(config_escenario: ScenarioConfig, config_ais: AISConfig,
                       semillas) -> dict[str, Counter]:
    """Cuenta, por modo, las parejas equivocadas según su origen.

    La clave de cada recuento es (barco real, origen del MMSI elegido):

    - barco real: «con AIS» o «sin AIS»;
    - origen: el barco del MMSI elegido está detectado, está en la foto pero
      no se detectó, o está fuera de la foto.
    """
    origenes = {modo: Counter() for modo in exp1.MODOS}
    for semilla in semillas:
        escenario = generate_scenario(config_escenario, semilla)
        posiciones = estimate_positions(escenario.ais_messages,
                                        config_escenario.image_timestamp_utc, config_ais)
        verdad = build_true_mmsi_by_detection(escenario)
        barco_por_mmsi = {b.mmsi: b for b in escenario.vessels if b.has_ais}
        # vessel_id de los detectados.
        detectados = set(escenario.true_vessel_id_by_detection.values())

        configs = exp1.correlation_configs(config_escenario, config_ais)
        for modo, config_correlacion in configs.items():
            resultados = correlate(escenario.detections, posiciones, escenario.footprint,
                                   config_correlacion)
            for resultado in resultados:
                if resultado.detection is None or resultado.ais is None:
                    continue  # solo parejas
                mmsi_real = verdad[resultado.detection.detection_id]
                if resultado.ais.mmsi == mmsi_real:
                    continue  # pareja correcta
                elegido = barco_por_mmsi[resultado.ais.mmsi]
                if elegido.vessel_id in detectados:
                    origen = "MMSI de un barco detectado"
                elif escenario.footprint.contains(elegido.x_m, elegido.y_m):
                    origen = "MMSI de un barco en la foto no detectado"
                else:
                    origen = "MMSI de un barco fuera de la foto"
                barco = "barco real con AIS" if mmsi_real is not None else "barco real sin AIS"
                origenes[modo][(barco, origen)] += 1
    return origenes


def main() -> None:
    """Imprime la tabla y el desglose de cada diagnóstico."""
    for nombre, (config_escenario, config_ais) in DIAGNOSTICOS.items():
        barrera_m = (exp1.CONFIG_CORRELACION.max_pair_cost
                     * exp1.fixed_scale_m(config_escenario, config_ais))
        print(f"\n=== {nombre} (barrera fija = {barrera_m:.3g} m) ===")
        for linea in run_diagnostic(config_escenario, config_ais, SEMILLAS):
            valores = "  ".join(
                f"{m}={linea[f'{m}_media_pct']:.1f}±{linea[f'{m}_ic95_pct']:.1f}"
                for m in METRICAS)
            print(f"{linea['modo']:<12} n_esc={linea['n_escenarios']}  {valores}")
        for modo, contador in wrong_pair_origins(config_escenario, config_ais,
                                                 SEMILLAS).items():
            print(f"  parejas equivocadas ({modo}), total {sum(contador.values())}:")
            for (barco, origen), k in sorted(contador.items()):
                print(f"    {barco:<20} {origen:<42} {k}")


if __name__ == "__main__":
    main()
