# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script de diagnóstico del experimento 1."""

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import diagnostico_experimento1 as experiment1_diagnostic
import experimento1_edad_ais as experiment1

SEEDS = range(5)
NOISELESS_NO_DRIFT_DIAGNOSTIC = experiment1_diagnostic.DIAGNOSTICS[
    experiment1_diagnostic.NOISELESS_NO_DRIFT_LABEL]
REFERENCE_DIAGNOSTIC = experiment1_diagnostic.DIAGNOSTICS[experiment1_diagnostic.REFERENCE_LABEL]


def test_sin_ruido_ni_deriva_no_hay_parejas_equivocadas():
    """Sin ruido y sin crecimiento de σ, toda pareja es la correcta en los dos modos.

    Es la verificación del núcleo simulado (generador → estimación AIS →
    correlación → evaluación): si algo emparejase mal, aparecería aquí.
    """
    summary_rows = experiment1_diagnostic.run_diagnostic(*NOISELESS_NO_DRIFT_DIAGNOSTIC, SEEDS)
    for summary_row in summary_rows:
        assert summary_row["pareja_equivocada_media_pct"] == 0.0
        assert summary_row["falsa_alarma_media_pct"] == 0.0
    origin_counts_by_mode = experiment1_diagnostic.count_wrong_pair_origins(
        *NOISELESS_NO_DRIFT_DIAGNOSTIC, SEEDS)
    for origin_counts in origin_counts_by_mode.values():
        assert sum(origin_counts.values()) == 0


def test_desglose_cuadra_con_las_parejas_equivocadas():
    """El desglose suma, por modo, tantas parejas como las equivocadas del recuento."""
    scenario_config, ais_config = REFERENCE_DIAGNOSTIC
    rows = []
    for seed in SEEDS:
        rows.extend(experiment1.run_scenario(scenario_config, ais_config, seed))
    origin_counts_by_mode = experiment1_diagnostic.count_wrong_pair_origins(
        scenario_config, ais_config, SEEDS)
    for mode, origin_counts in origin_counts_by_mode.items():
        n_wrong_pairs = sum(row["error_peligroso"] + row["ambigua_incorrecta"]
                            for row in rows if row["modo"] == mode)
        assert sum(origin_counts.values()) == n_wrong_pairs > 0
