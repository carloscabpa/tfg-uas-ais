# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del diagnóstico de las ambiguas del experimento 1 (pocos escenarios, sin leer runs/)."""

from dataclasses import replace

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import diagnostico_ambiguas as ambiguous_diagnostic
import experimento1_edad_ais as experiment1

# Un caso pequeño para que el test sea rápido: una densidad (20 barcos, la de
# estrés, donde salen más ambiguas), un retraso (0 s) y dos semillas.
VESSEL_COUNTS = (20,)
AIS_DELAYS_S = (0.0,)
SEEDS = (0, 1)


def run_experiment1_rows():
    """Filas de ``experimento1_edad_ais.run_scenario`` para el mismo caso pequeño."""
    rows = []
    for n_vessels in VESSEL_COUNTS:
        for ais_delay_s in AIS_DELAYS_S:
            scenario_config = replace(experiment1.SCENARIO_CONFIG, n_vessels=n_vessels,
                                      ais_delay_s=ais_delay_s)
            for seed in SEEDS:
                rows.extend(experiment1.run_scenario(scenario_config, experiment1.AIS_CONFIG,
                                                     seed))
    return rows


def test_run_ambiguous_details_reproduce_los_recuentos_de_run_scenario():
    """Los recuentos por escenario son los mismos que da el experimento 1, fila a fila."""
    _, scenario_rows = ambiguous_diagnostic.run_ambiguous_details(
        VESSEL_COUNTS, AIS_DELAYS_S, SEEDS)
    assert scenario_rows == run_experiment1_rows()


def test_run_ambiguous_details_da_una_fila_por_cada_ambigua():
    """El detalle tiene una fila por cada ambigua que cuenta el experimento 1."""
    ambiguous_detail_rows, _ = ambiguous_diagnostic.run_ambiguous_details(
        VESSEL_COUNTS, AIS_DELAYS_S, SEEDS)
    n_ambiguous = sum(row["ambigua_correcta"] + row["ambigua_incorrecta"]
                      for row in run_experiment1_rows())
    assert len(ambiguous_detail_rows) == n_ambiguous > 0
