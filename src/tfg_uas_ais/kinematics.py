# TFG – Sistema de vigilancia portuaria mediante UAS y AIS
# Grado en Ingeniería Informática – Universidad Internacional de La Rioja (UNIR)
# Autor: Carlos · Licencia: AGPL-3.0
"""Cinemática básica de barcos: velocidad en componentes y normalización del rumbo.

Funciones compartidas por el simulador (``scenarios``) y por el tratamiento de
AIS (``ais``). Están en un módulo propio para que ``ais`` no dependa del
simulador: con datos reales no hay simulador.

Convenciones (las mismas que ``datamodel``): plano local con ``x`` hacia el
este e ``y`` hacia el norte; velocidades en m/s; rumbos en grados, 0 = norte y
sentido horario.
"""

import math


def velocity_components(sog_mps: float, cog_deg: float) -> tuple[float, float]:
    """Descompone velocidad y rumbo náutico en componentes (vx este, vy norte), en m/s.

    El rumbo náutico se mide desde el norte en sentido horario, al revés que el
    ángulo matemático (desde el este, antihorario). Por eso el seno va con el
    eje este y el coseno con el norte: con cog = 0° el barco va al norte
    (vx = 0, vy = sog) y con cog = 90° va al este (vx = sog, vy ≈ 0).
    """
    cog_rad = math.radians(cog_deg)
    return sog_mps * math.sin(cog_rad), sog_mps * math.cos(cog_rad)


def wrap_cog_deg(cog_deg: float) -> float:
    """Lleva un rumbo cualquiera al intervalo [0, 360) grados.

    Usa el módulo de Python, que con divisor positivo siempre da un resultado
    no negativo (-2 % 360 = 358). Caso límite de coma flotante: un valor
    negativo minúsculo (p. ej. -1e-14) da 360.0 por redondeo, así que ese
    resultado se convierte en 0.0, que es el mismo rumbo.
    """
    resultado = cog_deg % 360.0
    return 0.0 if resultado == 360.0 else resultado
