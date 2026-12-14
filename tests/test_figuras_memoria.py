# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Tests de los datos que entran en las figuras sencillas de la memoria
(``scripts/figuras_memoria.py``). No se comprueba el dibujo, solo los números y
las comprobaciones de los títulos, con filas escritas a mano."""

import pytest

import experimento2_hibrido as experiment2
import figuras_memoria as memory_figures

NORTH_SEA = experiment2.NORTH_SEA_SITE
LAKE = experiment2.LAKE_CONSTANCE_SITE


# --- a) Validación de la georreferenciación (A7) ---------------------------------------------


def make_georef_row(part, scenario, circle_within_3sigma, meets):
    """Fila de ``resumen_escenarios.csv`` como la lee csv.DictReader (todo texto)."""
    return {"part": part, "scenario": scenario,
            "circle_within_3sigma": str(circle_within_3sigma),
            "meets_three_sigma_criterion": str(meets)}


def make_georef_rows():
    rows = []
    for part in ("B", "A"):  # desordenadas a propósito
        rows += [make_georef_row(part, "S2", 0.82, False),
                 make_georef_row(part, "S0", 1.0, True),
                 make_georef_row(part, "S3b", 0.995, True),
                 make_georef_row(part, "S1", 0.996, True),
                 make_georef_row(part, "S3a", 0.985, False)]
    return rows


def test_build_georef_bars_porcentaje_fuera_y_orden():
    bars = memory_figures.build_georef_bars(make_georef_rows())
    assert [(bar["part"], bar["scenario"]) for bar in bars] == [
        (part, scenario) for part in ("A", "B") for scenario in ("S0", "S1", "S2", "S3a", "S3b")]
    bar_by_key = {(bar["part"], bar["scenario"]): bar for bar in bars}
    assert bar_by_key[("A", "S2")]["outside_three_sigma_pct"] == pytest.approx(18.0)
    assert bar_by_key[("A", "S1")]["outside_three_sigma_pct"] == pytest.approx(0.4)
    assert bar_by_key[("A", "S0")]["outside_three_sigma_pct"] == pytest.approx(0.0)
    assert bar_by_key[("B", "S3a")]["meets_criterion"] is False
    assert bar_by_key[("B", "S3b")]["meets_criterion"] is True


def test_build_georef_bars_se_para_si_el_criterio_no_cuadra_con_el_porcentaje():
    """1,5 % fuera de 3σ no puede «cumplir» el límite del 1,1 %."""
    rows = make_georef_rows()
    rows[0] = make_georef_row("B", "S2", 0.985, True)
    with pytest.raises(ValueError):
        memory_figures.build_georef_bars(rows)


def test_build_georef_bars_frontera_del_limite():
    """Justo en el 1,1 % cumple (criterio «como mucho»); por encima, no."""
    at_limit = [make_georef_row("A", "S0", 1 - 0.011, True)]
    assert memory_figures.build_georef_bars(at_limit)[0]["meets_criterion"] is True
    above_limit = [make_georef_row("A", "S0", 1 - 0.0111, True)]
    with pytest.raises(ValueError):
        memory_figures.build_georef_bars(above_limit)


GEOREF_TITLE_START = ("Con los errores de telemetría supuestos, la σ de Monte Carlo cubre el "
                      "error: S0 y S1 cumplen el límite del 1,1 %;\ncon errores mayores o "
                      "sesgos ")


def test_build_georef_title_solo_nombra_los_que_no_cumplen():
    """S2 y S3a no cumplen en ninguna parte; S3b cumple en las dos y no se nombra."""
    bars = memory_figures.build_georef_bars(make_georef_rows())
    assert memory_figures.build_georef_title(bars) == GEOREF_TITLE_START + "lo superan S2 y S3a"


def test_build_georef_title_mira_cada_parte_por_separado():
    """Si S3b solo falla en la parte B, el título no puede decir que lo supera sin
    más (el fallo del primer borrador): dice en qué parte."""
    rows = [make_georef_row("B", "S3b", 0.988, False) if (row["part"], row["scenario"])
            == ("B", "S3b") else row for row in make_georef_rows()]
    assert memory_figures.build_georef_title(memory_figures.build_georef_bars(rows)) == (
        GEOREF_TITLE_START
        + "lo superan S2 y S3a, y S3b solo con las geometrías de las fotos reales")


def test_build_georef_title_un_solo_escenario_que_falla_en_una_parte():
    rows = [make_georef_row(part, scenario, 0.995, True)
            for part in ("A", "B") for scenario in ("S0", "S1", "S2")]
    rows[2] = make_georef_row("A", "S2", 0.98, False)
    assert memory_figures.build_georef_title(memory_figures.build_georef_bars(rows)) == (
        GEOREF_TITLE_START + "lo supera S2 solo con la rejilla de geometrías")


def test_build_georef_title_un_solo_escenario_que_falla_en_todas_las_partes():
    rows = [make_georef_row(part, scenario, 0.995 if scenario != "S2" else 0.98,
                            scenario != "S2")
            for part in ("A", "B") for scenario in ("S0", "S1", "S2")]
    assert memory_figures.build_georef_title(memory_figures.build_georef_bars(rows)) == (
        GEOREF_TITLE_START + "lo supera S2")


def test_build_georef_title_sin_escenarios_que_fallen():
    rows = [make_georef_row(part, scenario, 0.995, True)
            for part in ("A", "B") for scenario in ("S0", "S1")]
    assert memory_figures.build_georef_title(memory_figures.build_georef_bars(rows)) == (
        "Con los errores de telemetría supuestos, la σ de Monte Carlo cubre el error: "
        "S0 y S1 cumplen el límite del 1,1 %")


def test_join_with_and():
    assert memory_figures.join_with_and(["S2"]) == "S2"
    assert memory_figures.join_with_and(["S2", "S3a"]) == "S2 y S3a"
    assert memory_figures.join_with_and(["S2", "S3a", "S3b"]) == "S2, S3a y S3b"


def test_build_georef_title_comprueba_lo_que_dice():
    bars = memory_figures.build_georef_bars(make_georef_rows())
    assert "S0 y S1" in memory_figures.build_georef_title(bars)
    # Si S1 no cumpliera en alguna parte, el título sería falso: el script se para.
    rows = make_georef_rows()
    rows = [make_georef_row(row["part"], row["scenario"], 0.98, False)
            if (row["part"], row["scenario"]) == ("A", "S1") else row for row in rows]
    with pytest.raises(ValueError):
        memory_figures.build_georef_title(memory_figures.build_georef_bars(rows))


# --- b) y c) Experimento 2 -----------------------------------------------------------------


def make_experiment2_row(site, detector, ais_delay_s, metric, numerator, denominator,
                         variant=experiment2.MAIN_VARIANT):
    return {"site": site, "detector": detector, "ais_delay_s": str(float(ais_delay_s)),
            "variant": variant, "metric": metric, "numerator": str(numerator),
            "denominator": str(denominator),
            "value_pct": str(100 * numerator / denominator)}


def make_vessel_rows():
    rows = []
    for site in (NORTH_SEA, LAKE):
        for detector in ("perfecto", "sahi_greedynmm"):
            for ais_delay_s in (0.0, 30.0):
                compatible_right = 30 if detector == "perfecto" else 20
                pair_right = 70 if detector == "perfecto" else 50
                if ais_delay_s:
                    compatible_right //= 2
                rows += [make_experiment2_row(site, detector, ais_delay_s,
                                              "vessel_compatible_right", compatible_right, 200),
                         make_experiment2_row(site, detector, ais_delay_s,
                                              "vessel_pair_right", pair_right, 200),
                         make_experiment2_row(site, detector, ais_delay_s,
                                              "vessel_no_ais_right",
                                              20 if ais_delay_s == 0 else 8, 50)]
    # Una fila de la otra variante que no debe entrar.
    rows.append(make_experiment2_row(NORTH_SEA, "perfecto", 0.0, "vessel_compatible_right",
                                     199, 200, variant="without_out_of_photo"))
    return rows


def test_build_vessel_shares_suman_100_y_amarillo_es_la_diferencia():
    shares = memory_figures.build_vessel_shares(
        make_vessel_rows(), ais_delay_s=0.0, sites=(NORTH_SEA, LAKE),
        detectors=("perfecto", "sahi_greedynmm"))
    assert [(share["site"], share["detector"]) for share in shares] == [
        (site, detector) for site in (NORTH_SEA, LAKE)
        for detector in ("perfecto", "sahi_greedynmm")]
    perfect_share = shares[0]
    assert perfect_share["right_pct"] == pytest.approx(15.0)    # 30 de 200
    assert perfect_share["review_pct"] == pytest.approx(20.0)   # (70 − 30) de 200
    assert perfect_share["missed_pct"] == pytest.approx(65.0)   # el resto
    assert perfect_share["n_with_ais"] == 200
    for share in shares:
        assert share["right_pct"] + share["review_pct"] + share["missed_pct"] == pytest.approx(100)


def test_build_vessel_shares_usa_el_retraso_pedido():
    shares = memory_figures.build_vessel_shares(
        make_vessel_rows(), ais_delay_s=30.0, sites=(NORTH_SEA,), detectors=("perfecto",))
    assert shares[0]["right_pct"] == pytest.approx(7.5)  # 15 de 200
    assert shares[0]["review_pct"] == pytest.approx(27.5)  # (70 − 15) de 200


def test_build_vessel_shares_se_para_si_los_denominadores_no_coinciden():
    rows = make_vessel_rows()
    rows[1] = make_experiment2_row(NORTH_SEA, "perfecto", 0.0, "vessel_pair_right", 70, 199)
    with pytest.raises(ValueError):
        memory_figures.build_vessel_shares(rows, ais_delay_s=0.0, sites=(NORTH_SEA,),
                                           detectors=("perfecto",))


def test_build_no_ais_flagged_por_sitio_detector_y_retraso():
    flagged = memory_figures.build_no_ais_flagged(
        make_vessel_rows(), ais_delays_s=(0.0, 30.0), sites=(NORTH_SEA, LAKE),
        detectors=("perfecto", "sahi_greedynmm"))
    assert len(flagged) == 2 * 2 * 2
    first = flagged[0]
    assert (first["site"], first["detector"], first["ais_delay_s"]) == (NORTH_SEA, "perfecto", 0.0)
    assert first["flagged_pct"] == pytest.approx(40.0)  # 20 de 50
    assert flagged[1]["ais_delay_s"] == 30.0
    assert flagged[1]["flagged_pct"] == pytest.approx(16.0)  # 8 de 50
    assert first["n_without_ais"] == 50


def test_build_no_ais_title_se_para_si_no_baja_en_todos():
    rows = make_vessel_rows()
    flagged = memory_figures.build_no_ais_flagged(
        rows, ais_delays_s=(0.0, 30.0), sites=(NORTH_SEA, LAKE),
        detectors=("perfecto", "sahi_greedynmm"))
    assert "30 s" in memory_figures.build_no_ais_title(flagged)
    flagged[1] = dict(flagged[1], flagged_pct=45.0)  # con 30 s, más que con 0 s
    with pytest.raises(ValueError):
        memory_figures.build_no_ais_title(flagged)


# --- d) y e) Curvas de operación ------------------------------------------------------------


def make_curve_row(parameter, value, review_pct, silent_error_pct, **key_columns):
    row = {"parameter": parameter, "value": "" if value is None else str(value),
           "review_pct": str(review_pct), "silent_error_pct": str(silent_error_pct)}
    row.update({column: str(column_value) for column, column_value in key_columns.items()})
    return row


def make_simulator_rows():
    rows = []
    for ais_delay_s in (0.0, 30.0):
        offset = 10 if ais_delay_s else 0
        rows += [make_curve_row("ambiguity_margin", 1.0, 40 + offset, 5,
                                n_vessels=5, ais_delay_s=ais_delay_s),
                 make_curve_row("ambiguity_margin", 0.0, 20 + offset, 12,
                                n_vessels=5, ais_delay_s=ais_delay_s),
                 make_curve_row("ambiguity_margin", 2.0, 60 + offset, 3,
                                n_vessels=5, ais_delay_s=ais_delay_s),
                 # Mismo valor 1, pero de otra familia: no es un punto de δ.
                 make_curve_row("borderline_pair_cost", 1.0, 99, 99,
                                n_vessels=5, ais_delay_s=ais_delay_s),
                 make_curve_row("no_ambiguity", None, 0, 25,
                                n_vessels=5, ais_delay_s=ais_delay_s),
                 # Otra densidad: no debe entrar.
                 make_curve_row("ambiguity_margin", 1.0, 77, 77,
                                n_vessels=20, ais_delay_s=ais_delay_s)]
    return rows


def test_build_margin_curve_solo_delta_ordenado_y_puntos_marcados():
    curve = memory_figures.build_margin_curve(
        make_simulator_rows(), {"n_vessels": 5, "ais_delay_s": 30.0}, chosen_margin=1.0)
    assert curve["margins"] == [0.0, 1.0, 2.0]
    assert curve["review_pct"] == [30.0, 50.0, 70.0]
    assert curve["silent_error_pct"] == [12.0, 5.0, 3.0]
    # El simulador no tiene falsos positivos del detector: la columna no existe.
    assert curve["false_positive_silent_pct"] is None
    assert curve["chosen"] == {"margin": 1.0, "review_pct": 50.0, "silent_error_pct": 5.0,
                               "false_positive_silent_pct": None}
    assert curve["no_ambiguity"] == {"review_pct": 0.0, "silent_error_pct": 25.0}


def test_build_margin_curve_se_para_sin_el_delta_elegido():
    with pytest.raises(ValueError):
        memory_figures.build_margin_curve(
            make_simulator_rows(), {"n_vessels": 5, "ais_delay_s": 0.0}, chosen_margin=1.5)


def test_build_margin_curve_se_para_si_hay_puntos_repetidos():
    rows = make_simulator_rows() + [make_curve_row("ambiguity_margin", 2.0, 1, 1, n_vessels=5,
                                                   ais_delay_s=0.0)]
    with pytest.raises(ValueError):
        memory_figures.build_margin_curve(rows, {"n_vessels": 5, "ais_delay_s": 0.0},
                                          chosen_margin=1.0)


def make_hybrid_rows(site, detector, ais_delay_s, points):
    """Filas del resumen del híbrido: ``points`` es (parámetro, valor, revisión,
    error sin aviso, falsos positivos sin aviso)."""
    return [dict(make_curve_row(parameter, value, review_pct, silent_error_pct, site=site,
                                detector=detector, ais_delay_s=ais_delay_s),
                 false_positive_silent_pct=str(false_positive_pct))
            for parameter, value, review_pct, silent_error_pct, false_positive_pct in points]


def make_hybrid_curve(detector, chosen_silent_pct, false_positive_pct, *, site=NORTH_SEA,
                      ais_delay_s=0.0):
    """Curva de δ del híbrido con tres puntos y el de sin ambigüedad. Las cajas
    falsas sin aviso valen ``false_positive_pct`` con δ = 1 y bajan algo al subir δ
    (cero en todos los puntos si es cero)."""
    rows = make_hybrid_rows(site, detector, ais_delay_s, [
        ("ambiguity_margin", 0.0, 25, 20, 1.2 * false_positive_pct),
        ("ambiguity_margin", 1.0, 60, chosen_silent_pct, false_positive_pct),
        ("ambiguity_margin", 3.0, 70, chosen_silent_pct - 1, 0.9 * false_positive_pct),
        ("no_ambiguity", None, 0, 30, 1.5 * false_positive_pct)])
    return memory_figures.build_margin_curve(
        rows, {"site": site, "detector": detector, "ais_delay_s": ais_delay_s},
        chosen_margin=1.0)


def test_build_margin_curve_del_hibrido_por_sitio_y_detector():
    rows = (make_hybrid_rows(NORTH_SEA, "perfecto", 0.0, [("ambiguity_margin", 1.0, 60, 2, 0)])
            + make_hybrid_rows(NORTH_SEA, "sahi_greedynmm", 0.0,
                               [("ambiguity_margin", 1.0, 70, 9, 6),
                                ("ambiguity_margin", 3.0, 75, 8, 5),
                                ("no_ambiguity", None, 0, 28, 7)])
            + make_hybrid_rows(LAKE, "perfecto", 0.0, [("ambiguity_margin", 1.0, 80, 3, 0)]))
    curve = memory_figures.build_margin_curve(
        rows, {"site": NORTH_SEA, "detector": "sahi_greedynmm", "ais_delay_s": 0.0},
        chosen_margin=1.0)
    assert curve["chosen"] == {"margin": 1.0, "review_pct": 70.0, "silent_error_pct": 9.0,
                               "false_positive_silent_pct": 6.0}
    assert curve["false_positive_silent_pct"] == [6.0, 5.0]
    assert curve["no_ambiguity"]["silent_error_pct"] == 28.0


def make_simulator_curves():
    return {ais_delay_s: memory_figures.build_margin_curve(
                make_simulator_rows(), {"n_vessels": 5, "ais_delay_s": ais_delay_s},
                chosen_margin=1.0)
            for ais_delay_s in (0.0, 30.0)}


def test_build_simulator_curve_title_cubre_los_dos_retrasos():
    title = memory_figures.build_simulator_curve_title(make_simulator_curves(),
                                                       chosen_margin=1.0)
    assert title == ("Con δ = 1, el error sin aviso baja del 25 % al 5 % revisando el 40 % "
                     "(AIS reciente),\ny del 25 % al 5 % revisando el 50 % (AIS de hace 30 s)")


def test_build_simulator_curve_title_comprueba_que_el_error_baja():
    curve_by_delay = make_simulator_curves()
    curve_by_delay[30.0]["chosen"]["silent_error_pct"] = 30.0  # peor que sin ambigüedad
    with pytest.raises(ValueError):
        memory_figures.build_simulator_curve_title(curve_by_delay, chosen_margin=1.0)


def test_describe_delay():
    assert memory_figures.describe_delay(0.0) == "AIS reciente"
    assert memory_figures.describe_delay(30.0) == "AIS de hace 30 s"


def make_hybrid_curve_by_key(sahi_false_positive_pct=4.0):
    return {(site, detector, ais_delay_s): make_hybrid_curve(
                detector, 5 if detector == "perfecto" else 9,
                0.0 if detector == "perfecto" else sahi_false_positive_pct,
                site=site, ais_delay_s=ais_delay_s)
            for site in (NORTH_SEA, LAKE) for detector in ("perfecto", "sahi_greedynmm")
            for ais_delay_s in (0.0, 30.0)}


def test_build_hybrid_curve_title_comprueba_las_cajas_falsas():
    """El título dice que queda un error que δ no puede quitar: con δ al máximo, el
    detector real tiene que seguir teniendo cajas falsas sin aviso."""
    assert memory_figures.build_hybrid_curve_title(make_hybrid_curve_by_key()) == (
        "Con el detector real, δ = 1 sigue funcionando, pero queda un error que δ no puede "
        "quitar:\nlas cajas falsas del detector")
    with pytest.raises(ValueError):
        memory_figures.build_hybrid_curve_title(make_hybrid_curve_by_key(0.0))


def test_build_hybrid_curve_title_comprueba_que_el_error_baja():
    curve_by_key = make_hybrid_curve_by_key()
    curve_by_key[(LAKE, "perfecto", 30.0)]["chosen"]["silent_error_pct"] = 31.0
    with pytest.raises(ValueError):
        memory_figures.build_hybrid_curve_title(curve_by_key)


def test_build_simple_hybrid_curve_title_con_los_numeros_de_delta_1():
    # 8,6 y no 8,5: Python redondea los empates al par (8,5 → 8); con datos reales
    # un empate exacto no se da (el valor del mar del Norte es 8,53).
    curve_by_detector = {"perfecto": make_hybrid_curve("perfecto", 2.9, 0.0),
                         "sahi_greedynmm": make_hybrid_curve("sahi_greedynmm", 12.8, 8.6)}
    assert memory_figures.build_simple_hybrid_curve_title(curve_by_detector) == (
        "Con δ = 1, el error sin aviso queda en el 3 % con el detector perfecto\ny en el 13 % "
        "con SAHI (GREEDYNMM), de los que 9 puntos son cajas falsas del detector\n"
        "(mar del Norte, AIS reciente)")


def test_build_simple_hybrid_curve_title_se_para_si_el_real_no_tiene_mas_error():
    curve_by_detector = {"perfecto": make_hybrid_curve("perfecto", 12.0, 0.0),
                         "sahi_greedynmm": make_hybrid_curve("sahi_greedynmm", 11.0, 8.5)}
    with pytest.raises(ValueError):
        memory_figures.build_simple_hybrid_curve_title(curve_by_detector)


def test_detector_label_son_los_nombres_de_la_memoria():
    assert memory_figures.DETECTOR_LABEL == {"perfecto": "perfecto", "yolo": "YOLO",
                                             "sahi": "SAHI (NMS)",
                                             "sahi_greedynmm": "SAHI (GREEDYNMM)"}


def test_detector_curve_style_no_repite_los_estilos_de_los_retrasos():
    """En las curvas, azul con círculos es «AIS de hace 0 s» y naranja con cuadrados
    «AIS de hace 30 s»: los detectores no pueden usar esos colores ni esos marcadores,
    ni ninguna pareja color-marcador de las figuras completas (15 y 45 s)."""
    style_by_detector = memory_figures.DETECTOR_CURVE_STYLE
    assert style_by_detector == {"perfecto": {"color": "#4D4D4D", "marker": "D"},
                                 "sahi_greedynmm": {"color": "#CC79A7", "marker": "^"}}
    main_delay_styles = [memory_figures.DELAY_STYLE[ais_delay_s]
                         for ais_delay_s in memory_figures.CURVE_DELAYS_S]
    for style in style_by_detector.values():
        assert style["color"] not in {delay_style["color"] for delay_style in main_delay_styles}
        assert style["marker"] not in {delay_style["marker"] for delay_style in main_delay_styles}
        assert style not in memory_figures.DELAY_STYLE.values()


def test_row_matches_compara_numeros_como_numeros():
    """«1» y «1.0» son el mismo δ; un CSV podría escribir cualquiera de los dos."""
    assert memory_figures.row_matches({"value": "1", "ais_delay_s": "30"},
                                      {"value": 1.0, "ais_delay_s": 30.0})
    assert not memory_figures.row_matches({"value": "1.25"}, {"value": 1.0})
    assert memory_figures.row_matches({"site": "lago_constanza"}, {"site": "lago_constanza"})


def test_format_pct_con_coma_decimal():
    assert memory_figures.format_pct(4.94) == "4,9 %"
    assert memory_figures.format_pct(38.06, n_decimals=0) == "38 %"
