# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Métricas de la validación de la georreferenciación en el simulador (A7).

Cada prueba es una caja georreferenciada con telemetría con error y comparada
con su posición verdadera. Aquí se resume un grupo de pruebas (una celda de la
rejilla, un intervalo de ángulos o un escenario):

- el error de posición (media, mediana, percentil 90), separado en la dirección
  del rayo (con signo, para ver el sesgo de las vistas rasantes) y transversal;
- cuántas cajas se rechazan por el ángulo mínimo, cuántas no son fiables y
  cuántas tienen una telemetría imposible;
- la **cobertura** de la σ de Monte Carlo: qué fracción de los errores queda
  dentro de 1, 2 y 3 σ, de dos formas:
  (a) círculo de radio k · σ, con σ = √λ_max (lo que usa la correlación);
  (b) distancia de Mahalanobis con la covarianza completa (diagnóstico).
  Con error normal en dos ejes, lo esperado en (b) es 1 − e^(−k²/2): 39 %,
  86 % y 98,9 %. Con el círculo basta con llegar como mínimo a eso (decisión
  del autor, 13/12).
- dos intervalos al 95 % para cada cobertura: Wilson (trata las cajas como
  independientes) y bootstrap por fotograma (las cajas de un mismo fotograma
  comparten el error de la telemetría). El criterio de aprobado se aplica al
  círculo con la estimación puntual, con el bootstrap al lado (decisión del
  autor, 13/12).

Este módulo no sabe nada del simulador: recibe filas con los campos que
describe ``summarize_trials``.
"""

import math

import numpy as np
from scipy import stats

# Estado de cada prueba (los valores quedan en español en los CSV).
STATUS_SITUATED = "situada"  # entra en la correlación: se mide su error y su cobertura
STATUS_REJECTED_MIN_ANGLE = "descartada_angulo_minimo"  # rayo a menos del ángulo mínimo
STATUS_UNRELIABLE = "no_fiable"  # más del 5 % de las muestras del Monte Carlo rechazadas
STATUS_IMPOSSIBLE_TELEMETRY = "telemetria_imposible"  # altura con error ≤ 0 (decisión del autor)
# Nombre de cada estado en las claves del resumen (en inglés, como el resto de columnas).
COLUMN_BY_STATUS = {STATUS_SITUATED: "situated", STATUS_REJECTED_MIN_ANGLE: "rejected_min_angle",
                    STATUS_UNRELIABLE: "unreliable",
                    STATUS_IMPOSSIBLE_TELEMETRY: "impossible_telemetry"}
# Múltiplos de σ en los que se mide la cobertura: 1, 2 y 3 σ (los de la §4.4).
SIGMA_MULTIPLES = (1, 2, 3)
# Fracción máxima de errores fuera de 3 σ para aprobar: 1,1 % (decisión del
# autor, 13/12). Es lo que deja fuera una normal en dos ejes: 1 − 98,9 %.
MAX_OUTSIDE_THREE_SIGMA_FRACTION = 0.011
# Nivel de confianza de los intervalos: 95 %, el habitual (el mismo de los
# intervalos del experimento 1, D20).
CONFIDENCE_LEVEL = 0.95
# Percentil alto del resumen del error: el valor que no supera el 90 % de las
# cajas (el mismo que en georreferenciar_seadronessee).
HIGH_PERCENTILE = 90


def _require(condition: bool, error_message: str) -> None:
    """Lanza ValueError con el mensaje dado si la condición no se cumple."""
    if not condition:
        raise ValueError(error_message)


def decompose_error_along_ray(error_east_m: float, error_north_m: float,
                              ray_azimuth_deg: float) -> tuple[float, float]:
    """Separa un error de posición en la dirección del rayo y en la transversal.

    ``ray_azimuth_deg`` es el rumbo (0 = norte, sentido horario) de la línea que
    va del punto bajo el dron a la posición verdadera. Devuelve (en el rayo,
    transversal) en metros:

    - en el rayo: positivo si la estimación queda más lejos del dron que la
      verdad (es lo que se espera con vistas rasantes, por la asimetría de D = h / tan α);
    - transversal: positivo si queda a la derecha del rayo, mirando desde el dron.
    """
    azimuth_rad = math.radians(ray_azimuth_deg)
    # Vector unitario del rayo (rumbo náutico: el seno va con el este) y el de
    # su derecha (girado 90° en sentido horario).
    along_east, along_north = math.sin(azimuth_rad), math.cos(azimuth_rad)
    right_east, right_north = math.cos(azimuth_rad), -math.sin(azimuth_rad)
    return (error_east_m * along_east + error_north_m * along_north,
            error_east_m * right_east + error_north_m * right_north)


def compute_mahalanobis_distance(error_east_m: float, error_north_m: float,
                                 east_variance_m2: float, north_variance_m2: float,
                                 east_north_covariance_m2: float) -> float:
    """Distancia de Mahalanobis de un error: √(eᵀ Σ⁻¹ e), sin unidad.

    Mide el error en «número de σ» en su propia dirección: con la nube alargada,
    10 m en el eje largo pueden ser 1 σ y en el corto 10 σ. Devuelve NaN si la
    covarianza tiene algún NaN o no se puede invertir (determinante ≤ 0).
    """
    covariance_values = (east_variance_m2, north_variance_m2, east_north_covariance_m2)
    if any(math.isnan(value) for value in covariance_values):
        return math.nan
    determinant_m4 = east_variance_m2 * north_variance_m2 - east_north_covariance_m2 ** 2
    if determinant_m4 <= 0:
        return math.nan
    covariance_m2 = np.array([[east_variance_m2, east_north_covariance_m2],
                              [east_north_covariance_m2, north_variance_m2]])
    error_m = np.array([error_east_m, error_north_m])
    # Σ⁻¹ e resolviendo el sistema Σ · x = e (más preciso que invertir Σ).
    return math.sqrt(float(error_m @ np.linalg.solve(covariance_m2, error_m)))


def compute_expected_coverage(sigma_multiple: float) -> float:
    """Fracción esperada de errores dentro de k σ con error normal en dos ejes.

    Es la χ² con 2 grados de libertad evaluada en k² (la misma cuenta que
    justifica ``max_pair_cost`` = 3 en la correlación): 1 − e^(−k²/2).
    """
    return float(stats.chi2.cdf(sigma_multiple ** 2, df=2))


def compute_wilson_interval(successes: int, trials: int,
                            confidence_level: float = CONFIDENCE_LEVEL) -> tuple[float, float]:
    """Intervalo de Wilson de una proporción (SciPy, ``binomtest``).

    Trata cada prueba como independiente. Lanza ValueError si no hay pruebas.
    """
    _require(trials >= 1 and 0 <= successes <= trials,
             f"recuento imposible: {successes} de {trials}")
    interval = stats.binomtest(successes, trials).proportion_ci(
        confidence_level=confidence_level, method="wilson")
    return float(interval.low), float(interval.high)


def compute_frame_bootstrap_interval(
    inside_by_frame, total_by_frame, *, rng: np.random.Generator, n_resamples: int,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> tuple[float, float]:
    """Intervalo bootstrap de una proporción remuestreando fotogramas, no cajas.

    ``inside_by_frame[i]`` cajas dentro de ``total_by_frame[i]`` en el
    fotograma i. Las cajas de un fotograma comparten el error de la telemetría,
    así que no son independientes: se remuestrean fotogramas enteros (con
    reemplazo) y en cada remuestreo la proporción es Σ dentro / Σ total. El
    intervalo es el de los percentiles 2,5 y 97,5 (método «percentile» de
    ``scipy.stats.bootstrap``, el más fácil de explicar).

    ``paired=True``: cada fotograma se remuestrea con su pareja (dentro, total);
    sin emparejar, SciPy mezclaría los «dentro» de unos fotogramas con los
    totales de otros.

    Lanza ValueError si las longitudes no casan, si hay menos de 2 fotogramas
    (con uno solo no hay nada que remuestrear), si no hay pruebas o si en algún
    fotograma hay más dentro que pruebas.
    """
    inside_counts = np.asarray(inside_by_frame, dtype=float)
    total_counts = np.asarray(total_by_frame, dtype=float)
    _require(inside_counts.shape == total_counts.shape and inside_counts.ndim == 1
             and len(inside_counts) >= 2,
             "hacen falta dos listas de recuentos de al menos 2 fotogramas y de la misma longitud")
    _require(bool(np.all((inside_counts >= 0) & (inside_counts <= total_counts))),
             "en cada fotograma, las cajas dentro deben estar entre 0 y el total")
    _require(total_counts.sum() > 0, "no hay ninguna prueba")

    def compute_pooled_proportion(inside_sample, total_sample, axis=-1):
        """Proporción de un remuestreo: Σ dentro / Σ total (sobre el eje de los fotogramas)."""
        return inside_sample.sum(axis=axis) / total_sample.sum(axis=axis)

    result = stats.bootstrap((inside_counts, total_counts), compute_pooled_proportion,
                             paired=True, vectorized=True, n_resamples=n_resamples,
                             confidence_level=confidence_level, method="percentile", rng=rng)
    return float(result.confidence_interval.low), float(result.confidence_interval.high)


def count_within(normalized_errors, sigma_multiple: float) -> tuple[int, int]:
    """(cuántos errores normalizados son ≤ k, cuántos hay). El límite cuenta como dentro.

    Lanza ValueError si hay algún valor no finito, para no contarlo en silencio como «fuera».
    """
    values = np.asarray(normalized_errors, dtype=float)
    _require(bool(np.all(np.isfinite(values))), "hay errores normalizados no finitos")
    return int(np.count_nonzero(values <= sigma_multiple)), len(values)


def meets_three_sigma_criterion(outside_count: int, trials: int,
                                max_outside_fraction: float = MAX_OUTSIDE_THREE_SIGMA_FRACTION
                                ) -> bool:
    """True si la fracción de errores fuera de 3 σ no supera el máximo (1,1 %)."""
    _require(trials >= 1 and 0 <= outside_count <= trials,
             f"recuento imposible: {outside_count} de {trials}")
    return outside_count / trials <= max_outside_fraction


def _compute_mean(values: list[float]) -> float | None:
    """Media de una lista; None si está vacía."""
    return float(np.mean(values)) if values else None


def _compute_percentile(values: list[float], percentile: float) -> float | None:
    """Percentil (interpolación lineal de NumPy); None si la lista está vacía."""
    return float(np.percentile(values, percentile)) if values else None


def summarize_trials(trial_rows: list[dict], *, rng: np.random.Generator,
                     n_resamples: int) -> dict:
    """Resumen de un grupo de pruebas.

    Cada fila tiene: ``status`` (uno de los STATUS_*), ``frame_key`` (de qué
    fotograma simulado es) y, en las situadas y no fiables, ``error_m``,
    ``along_ray_error_m``, ``across_ray_error_m``, ``normalized_error`` (error /
    σ) y ``mahalanobis_distance``.

    El error y la cobertura se miden solo con las situadas (las que entrarían en
    la correlación); el error de las no fiables va aparte. Con ninguna situada,
    los valores son None. ``rng`` y ``n_resamples`` son los del bootstrap.
    """
    summary = {"n_trials": len(trial_rows)}
    for status, column in COLUMN_BY_STATUS.items():
        count = sum(1 for row in trial_rows if row["status"] == status)
        summary[f"n_{column}"] = count
        summary[f"pct_{column}"] = 100 * count / len(trial_rows) if trial_rows else None

    # Error de las situadas, y de las no fiables aparte.
    situated_rows = [row for row in trial_rows if row["status"] == STATUS_SITUATED]
    errors_m = [row["error_m"] for row in situated_rows]
    summary["error_mean_m"] = _compute_mean(errors_m)
    summary["error_median_m"] = _compute_percentile(errors_m, 50)
    summary[f"error_p{HIGH_PERCENTILE}_m"] = _compute_percentile(errors_m, HIGH_PERCENTILE)
    summary["along_ray_error_mean_m"] = _compute_mean(
        [row["along_ray_error_m"] for row in situated_rows])
    summary["across_ray_error_mean_m"] = _compute_mean(
        [row["across_ray_error_m"] for row in situated_rows])
    unreliable_errors_m = [row["error_m"] for row in trial_rows
                           if row["status"] == STATUS_UNRELIABLE]
    summary["unreliable_error_median_m"] = _compute_percentile(unreliable_errors_m, 50)
    summary[f"unreliable_error_p{HIGH_PERCENTILE}_m"] = _compute_percentile(
        unreliable_errors_m, HIGH_PERCENTILE)

    # Cobertura: círculo (error / σ) y Mahalanobis, con sus dos intervalos.
    # Las filas situadas se agrupan por fotograma una sola vez (para el bootstrap).
    situated_rows_by_frame_key = {}
    for row in situated_rows:
        situated_rows_by_frame_key.setdefault(row["frame_key"], []).append(row)
    frame_keys = sorted(situated_rows_by_frame_key)
    for method, column in (("circle", "normalized_error"), ("mahalanobis", "mahalanobis_distance")):
        for sigma_multiple in SIGMA_MULTIPLES:
            prefix = f"{method}_within_{sigma_multiple}sigma"
            if not situated_rows:
                for suffix in ("", "_wilson_low", "_wilson_high", "_bootstrap_low",
                               "_bootstrap_high"):
                    summary[prefix + suffix] = None
                continue
            inside_count, trials = count_within([row[column] for row in situated_rows],
                                                sigma_multiple)
            summary[prefix] = inside_count / trials
            summary[prefix + "_wilson_low"], summary[prefix + "_wilson_high"] = (
                compute_wilson_interval(inside_count, trials))
            if len(frame_keys) < 2:
                # Con un solo fotograma no hay bootstrap por fotograma.
                summary[prefix + "_bootstrap_low"] = summary[prefix + "_bootstrap_high"] = None
                continue
            inside_by_frame = [count_within([row[column]
                                             for row in situated_rows_by_frame_key[frame_key]],
                                            sigma_multiple)[0] for frame_key in frame_keys]
            total_by_frame = [len(situated_rows_by_frame_key[frame_key])
                              for frame_key in frame_keys]
            summary[prefix + "_bootstrap_low"], summary[prefix + "_bootstrap_high"] = (
                compute_frame_bootstrap_interval(inside_by_frame, total_by_frame, rng=rng,
                                                 n_resamples=n_resamples))
    for sigma_multiple in SIGMA_MULTIPLES:
        summary[f"expected_within_{sigma_multiple}sigma"] = compute_expected_coverage(
            sigma_multiple)

    # Criterio de aprobado: círculo, fuera de 3 σ, estimación puntual.
    if situated_rows:
        inside_count, trials = count_within([row["normalized_error"] for row in situated_rows],
                                            SIGMA_MULTIPLES[-1])
        summary["meets_three_sigma_criterion"] = meets_three_sigma_criterion(
            trials - inside_count, trials)
    else:
        summary["meets_three_sigma_criterion"] = None
    return summary
