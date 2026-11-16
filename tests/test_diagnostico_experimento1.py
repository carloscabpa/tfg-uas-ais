# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests del script de diagnóstico del experimento 1."""

# scripts/ está en las rutas de búsqueda gracias a tests/conftest.py.
import diagnostico_experimento1 as diagnostico

SEMILLAS = range(5)
SIN_RUIDO_NI_DERIVA = diagnostico.DIAGNOSTICOS["(a') ruido casi nulo y drift_k = 0"]
REFERENCIA = diagnostico.DIAGNOSTICOS["referencia (por defecto, 20 barcos)"]


def test_sin_ruido_ni_deriva_no_hay_parejas_equivocadas():
    """Sin ruido y sin crecimiento de σ, toda pareja es la correcta en los dos modos.

    Es una comprobación de la cadena completa (generador → estimación AIS →
    correlación → evaluación): si algo emparejase mal, aparecería aquí.
    """
    for linea in diagnostico.run_diagnostic(*SIN_RUIDO_NI_DERIVA, SEMILLAS):
        assert linea["pareja_equivocada_media_pct"] == 0.0
        assert linea["falsa_alarma_media_pct"] == 0.0
    for contador in diagnostico.wrong_pair_origins(*SIN_RUIDO_NI_DERIVA, SEMILLAS).values():
        assert sum(contador.values()) == 0


def test_desglose_cuadra_con_las_parejas_equivocadas():
    """El desglose suma, por modo, tantas parejas como las equivocadas del recuento."""
    config_escenario, config_ais = REFERENCIA
    filas = []
    for semilla in SEMILLAS:
        filas.extend(diagnostico.exp1.run_scenario(config_escenario, config_ais, semilla))
    origenes = diagnostico.wrong_pair_origins(config_escenario, config_ais, SEMILLAS)
    for modo, contador in origenes.items():
        equivocadas = sum(fila["error_peligroso"] + fila["ambigua_incorrecta"]
                          for fila in filas if fila["modo"] == modo)
        assert sum(contador.values()) == equivocadas > 0
