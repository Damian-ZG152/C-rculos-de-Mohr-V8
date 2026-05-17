"""
Programa Mohr V8 - App Streamlit autoejecutable

Esta versión corrige el error:
    TypeError: show_results_tab() missing 1 required positional argument: 'current_problem_type'

Incluye dos modos de solución:
1) Tipo 1: esfuerzos en un elemento girado.
2) Tipo 2: ángulo para que no haya esfuerzo cortante y esfuerzos principales.

Uso recomendado:
    streamlit run Programa_Mohr_V8.py

También puede ejecutarse con el botón Run del editor; el archivo se relanza
automáticamente con Streamlit.

Dependencias:
    pip install streamlit numpy pandas matplotlib
"""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


# =============================================================================
# BLOQUE PARA EVITAR "missing ScriptRunContext"
# =============================================================================

def _running_inside_streamlit() -> bool:
    """Detecta si el script ya está siendo ejecutado por Streamlit."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:
            return get_script_run_ctx() is not None
    except Exception:
        return False


def _ensure_streamlit_execution() -> None:
    """
    Si el archivo se ejecuta como Python normal, lo relanza automáticamente como:
        python -m streamlit run archivo.py
    """
    if _running_inside_streamlit():
        return

    script_path = Path(__file__).resolve()

    print("\n" + "=" * 78)
    print("Este archivo es una app de Streamlit.")
    print("Se detectó ejecución como Python normal.")
    print("Relanzando automáticamente con Streamlit...")
    print("=" * 78 + "\n")

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script_path),
        "--server.headless=false",
    ]

    try:
        subprocess.run(command, check=False)
    except FileNotFoundError:
        print("\nNo se pudo iniciar Streamlit.")
        print("Instala dependencias con:")
        print("    pip install streamlit numpy pandas matplotlib")
    except KeyboardInterrupt:
        print("\nAplicación cerrada por el usuario.")

    sys.exit(0)


_ensure_streamlit_execution()


# =============================================================================
# IMPORTACIONES DE LA APP
# =============================================================================

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


EPS = 1e-12

PROBLEM_TYPE_1 = "Tipo 1: esfuerzos en un elemento girado"
PROBLEM_TYPE_2 = "Tipo 2: ángulo sin cortante y esfuerzos principales"


# =============================================================================
# MODELOS DE DATOS
# =============================================================================

@dataclass
class StressState:
    """Estado plano de esfuerzos."""
    sigma_x: float
    sigma_y: float
    tau_xy: float


@dataclass
class MohrResults:
    """Resultados principales del círculo de Mohr."""
    center: float
    radius: float
    sigma_1: float
    sigma_2: float
    tau_max_in_plane: float
    theta_p1_deg: Optional[float]
    theta_p2_deg: Optional[float]
    theta_s1_deg: Optional[float]
    theta_s2_deg: Optional[float]


# =============================================================================
# FUNCIONES DE CÁLCULO
# =============================================================================

def normalize_angle_deg(angle: float, period: float = 180.0) -> float:
    """Normaliza un ángulo al intervalo [0, period)."""
    return angle % period


def signed_theta_from_inputs(angle_magnitude_deg: float, rotation_sense: str) -> float:
    """
    Convierte la magnitud del ángulo y su sentido en un ángulo con signo.

    Convención:
    - Antihorario: positivo.
    - Horario: negativo.
    """
    magnitude = abs(float(angle_magnitude_deg))

    if rotation_sense == "Horario":
        return -magnitude

    return magnitude


def transform_stress(state: StressState, theta_deg: float) -> Tuple[float, float, float]:
    """
    Calcula σx', σy' y τx'y' para un giro físico θ.

    Ecuaciones usadas:
        σx' = (σx+σy)/2 + ((σx-σy)/2) cos(2θ) + τxy sin(2θ)
        σy' = (σx+σy)/2 - ((σx-σy)/2) cos(2θ) - τxy sin(2θ)
        τx'y' = -((σx-σy)/2) sin(2θ) + τxy cos(2θ)
    """
    sx = state.sigma_x
    sy = state.sigma_y
    txy = state.tau_xy

    theta_rad = math.radians(theta_deg)

    avg = (sx + sy) / 2.0
    half_diff = (sx - sy) / 2.0

    sigma_xp = avg + half_diff * math.cos(2.0 * theta_rad) + txy * math.sin(2.0 * theta_rad)
    sigma_yp = avg - half_diff * math.cos(2.0 * theta_rad) - txy * math.sin(2.0 * theta_rad)
    tau_xpyp = -half_diff * math.sin(2.0 * theta_rad) + txy * math.cos(2.0 * theta_rad)

    return sigma_xp, sigma_yp, tau_xpyp


def compute_mohr_results(state: StressState) -> MohrResults:
    """Calcula centro, radio, esfuerzos principales y direcciones principales."""
    sx = state.sigma_x
    sy = state.sigma_y
    txy = state.tau_xy

    center = (sx + sy) / 2.0
    half_diff = (sx - sy) / 2.0
    radius = math.sqrt(half_diff**2 + txy**2)

    sigma_1 = center + radius
    sigma_2 = center - radius
    tau_max_in_plane = radius

    if radius < EPS:
        theta_p1 = None
        theta_p2 = None
        theta_s1 = None
        theta_s2 = None
    else:
        # atan2 conserva el cuadrante correcto de 2θ.
        theta_candidate = 0.5 * math.degrees(math.atan2(txy, half_diff))
        sigma_candidate, _, _ = transform_stress(state, theta_candidate)

        # El candidato puede corresponder a σ1 o σ2. Se verifica numéricamente.
        if abs(sigma_candidate - sigma_1) <= abs(sigma_candidate - sigma_2):
            theta_p1 = normalize_angle_deg(theta_candidate)
        else:
            theta_p1 = normalize_angle_deg(theta_candidate + 90.0)

        theta_p2 = normalize_angle_deg(theta_p1 + 90.0)
        theta_s1 = normalize_angle_deg(theta_p1 + 45.0)
        theta_s2 = normalize_angle_deg(theta_p1 - 45.0)

    return MohrResults(
        center=center,
        radius=radius,
        sigma_1=sigma_1,
        sigma_2=sigma_2,
        tau_max_in_plane=tau_max_in_plane,
        theta_p1_deg=theta_p1,
        theta_p2_deg=theta_p2,
        theta_s1_deg=theta_s1,
        theta_s2_deg=theta_s2,
    )


def theta_for_current_mode(state: StressState, mohr: MohrResults) -> float:
    """
    Determina el ángulo θ que se usará en las gráficas y transformaciones.

    Tipo 1:
        Usa el ángulo que introduce el usuario.

    Tipo 2:
        Usa una dirección principal, porque ahí τx'y' = 0.
    """
    problem_type = st.session_state.get("problem_type", PROBLEM_TYPE_1)

    if problem_type == PROBLEM_TYPE_2:
        selected_plane = st.session_state.get("selected_principal_plane", "Plano de σ1")

        if selected_plane == "Plano de σ2":
            return float(mohr.theta_p2_deg or 0.0)

        return float(mohr.theta_p1_deg or 0.0)

    return signed_theta_from_inputs(
        angle_magnitude_deg=float(st.session_state.theta_magnitude),
        rotation_sense=str(st.session_state.rotation_sense),
    )


# =============================================================================
# FORMATO
# =============================================================================

def fmt(value: Optional[float], decimals: int = 4) -> str:
    """Formatea un número para mostrarlo."""
    if value is None:
        return "Indeterminado"

    if abs(value) < 10 ** (-(decimals + 2)):
        value = 0.0

    return f"{value:,.{decimals}f}"


def latex_num(value: float, decimals: int = 4) -> str:
    """Formatea un número para LaTeX."""
    if abs(value) < 10 ** (-(decimals + 2)):
        value = 0.0

    return f"{value:.{decimals}f}"


def latex_value(value: float, decimals: int = 4) -> str:
    """Devuelve el valor entre paréntesis para sustituciones."""
    return rf"\left({latex_num(value, decimals)}\right)"


def unit_text(unit: str) -> str:
    """Evita problemas de LaTeX con unidades con símbolos especiales."""
    if unit == "Unidad consistente":
        return ""
    return f" {unit}"


# =============================================================================
# TABLAS
# =============================================================================

def results_dataframe(
    state: StressState,
    transformed: Tuple[float, float, float],
    mohr: MohrResults,
    theta_deg: float,
    rotation_sense: str,
    unit: str,
    decimals: int,
) -> pd.DataFrame:
    """Construye la tabla general de resultados."""
    sigma_xp, sigma_yp, tau_xpyp = transformed

    rows = [
        ("Datos de entrada", "σx", state.sigma_x, unit),
        ("Datos de entrada", "σy", state.sigma_y, unit),
        ("Datos de entrada", "τxy", state.tau_xy, unit),
        ("Ángulo usado", "θ", theta_deg, "grados"),
        ("Ángulo usado", "2θ en Mohr", 2.0 * theta_deg, "grados"),
        ("Sentido introducido", "Sentido", rotation_sense, ""),
        ("Círculo de Mohr", "Centro C", mohr.center, unit),
        ("Círculo de Mohr", "Radio R", mohr.radius, unit),
        ("Plano transformado", "σx'", sigma_xp, unit),
        ("Plano transformado", "σy'", sigma_yp, unit),
        ("Plano transformado", "τx'y'", tau_xpyp, unit),
        ("Esfuerzos principales", "σ1 = C + R", mohr.sigma_1, unit),
        ("Esfuerzos principales", "σ2 = C - R", mohr.sigma_2, unit),
        ("Cortante máximo", "τmax = R", mohr.tau_max_in_plane, unit),
        ("Ángulos principales", "θp para σ1", mohr.theta_p1_deg, "grados"),
        ("Ángulos principales", "θp para σ2", mohr.theta_p2_deg, "grados"),
        ("Ángulos de cortante máximo", "θs1", mohr.theta_s1_deg, "grados"),
        ("Ángulos de cortante máximo", "θs2", mohr.theta_s2_deg, "grados"),
    ]

    formatted_rows = []
    for group, magnitude, value, value_unit in rows:
        if isinstance(value, str):
            value_text = value
        else:
            value_text = fmt(value, decimals)

        formatted_rows.append(
            {
                "Grupo": group,
                "Magnitud": magnitude,
                "Valor": value_text,
                "Unidad": value_unit,
            }
        )

    return pd.DataFrame(formatted_rows)


def principal_problem_dataframe(mohr: MohrResults, unit: str, decimals: int) -> pd.DataFrame:
    """Tabla específica para el problema tipo 2."""
    if mohr.theta_p1_deg is None or mohr.theta_p2_deg is None:
        return pd.DataFrame(
            [
                {
                    "Resultado": "Direcciones principales",
                    "Valor": "Indeterminado",
                    "Unidad": "",
                    "Interpretación": "El radio del círculo es cero; cualquier plano tiene τ = 0.",
                }
            ]
        )

    rows = [
        {
            "Resultado": "θ para que σx′ = σ1",
            "Valor": fmt(mohr.theta_p1_deg, decimals),
            "Unidad": "grados",
            "Interpretación": (
                "Giro físico del elemento donde τx′y′ = 0 y el esfuerzo sobre la cara x′ "
                "es el esfuerzo principal mayor."
            ),
        },
        {
            "Resultado": "θ equivalente para σ1",
            "Valor": fmt(equivalent_angle_minus90_to_90(mohr.theta_p1_deg), decimals),
            "Unidad": "grados",
            "Interpretación": "Misma orientación física expresada en el intervalo [-90°, 90°).",
        },
        {
            "Resultado": "θ para que σx′ = σ2",
            "Valor": fmt(mohr.theta_p2_deg, decimals),
            "Unidad": "grados",
            "Interpretación": (
                "Plano perpendicular al anterior. También tiene τx′y′ = 0, "
                "pero sobre la cara x′ queda el esfuerzo principal menor."
            ),
        },
        {
            "Resultado": "θ equivalente para σ2",
            "Valor": fmt(equivalent_angle_minus90_to_90(mohr.theta_p2_deg), decimals),
            "Unidad": "grados",
            "Interpretación": "Misma orientación física expresada en el intervalo [-90°, 90°).",
        },
        {
            "Resultado": "Separación entre planos principales",
            "Valor": "90.0000",
            "Unidad": "grados",
            "Interpretación": "Los planos principales siempre son perpendiculares entre sí.",
        },
        {
            "Resultado": "σ1",
            "Valor": fmt(mohr.sigma_1, decimals),
            "Unidad": unit,
            "Interpretación": "Esfuerzo principal mayor.",
        },
        {
            "Resultado": "σ2",
            "Valor": fmt(mohr.sigma_2, decimals),
            "Unidad": unit,
            "Interpretación": "Esfuerzo principal menor.",
        },
        {
            "Resultado": "τ en planos principales",
            "Valor": fmt(0.0, decimals),
            "Unidad": unit,
            "Interpretación": "En los planos principales no actúa cortante.",
        },
    ]

    return pd.DataFrame(rows)


def equivalent_angle_minus90_to_90(angle_deg: Optional[float]) -> Optional[float]:
    """
    Convierte un ángulo a un equivalente dentro del intervalo [-90°, 90°).

    En transformación de esfuerzos, los planos equivalentes se repiten cada 180°.
    Por ejemplo:
        95.30° equivale a -84.70°
    """
    if angle_deg is None:
        return None

    return ((angle_deg + 90.0) % 180.0) - 90.0


def principal_planes_dataframe(
    state: StressState,
    mohr: MohrResults,
    unit: str,
    decimals: int,
) -> pd.DataFrame:
    """
    Muestra las dos orientaciones principales y qué esfuerzo queda sobre x′.

    Esto evita la confusión más común:
    - un ángulo puede hacer τ = 0 pero dejar σ2 sobre la cara x′;
    - el otro ángulo, separado 90°, deja σ1 sobre la cara x′.
    """
    rows = []

    if mohr.theta_p1_deg is None or mohr.theta_p2_deg is None:
        return pd.DataFrame(
            [
                {
                    "Plano": "Indeterminado",
                    "θ [0°,180°)": "Indeterminado",
                    "θ equivalente [-90°,90°)": "Indeterminado",
                    f"σx′ [{unit}]": "Indeterminado",
                    f"σy′ [{unit}]": "Indeterminado",
                    f"τx′y′ [{unit}]": "Indeterminado",
                    "Lectura": "El radio del círculo es cero; cualquier plano es principal.",
                }
            ]
        )

    for plane_name, theta in [
        ("Plano donde σx′ = σ1", mohr.theta_p1_deg),
        ("Plano donde σx′ = σ2", mohr.theta_p2_deg),
    ]:
        sigma_xp, sigma_yp, tau_xpyp = transform_stress(state, theta)

        rows.append(
            {
                "Plano": plane_name,
                "θ [0°,180°)": fmt(theta, decimals),
                "θ equivalente [-90°,90°)": fmt(equivalent_angle_minus90_to_90(theta), decimals),
                f"σx′ [{unit}]": fmt(sigma_xp, decimals),
                f"σy′ [{unit}]": fmt(sigma_yp, decimals),
                f"τx′y′ [{unit}]": fmt(tau_xpyp, decimals),
                "Lectura": (
                    "Este es el plano principal usado para σ1."
                    if plane_name.endswith("σ1")
                    else "Este es el plano perpendicular; sobre x′ queda σ2."
                ),
            }
        )

    return pd.DataFrame(rows)


def mohr_coordinates_dataframe(
    state: StressState,
    transformed: Tuple[float, float, float],
    mohr: MohrResults,
    unit: str,
    decimals: int,
) -> pd.DataFrame:
    """Tabla con coordenadas importantes del círculo de Mohr."""
    sigma_xp, sigma_yp, tau_xpyp = transformed

    rows = [
        ("Centro del círculo", "C", mohr.center, 0.0, "Centro geométrico del círculo: (C, 0)."),
        ("Estado original sobre cara x", "X", state.sigma_x, state.tau_xy, "Punto original: (σx, τxy)."),
        ("Estado original sobre cara y", "Y", state.sigma_y, -state.tau_xy, "Punto opuesto: (σy, -τxy)."),
        ("Estado transformado sobre cara x′", "X′", sigma_xp, tau_xpyp, "Punto girado: (σx′, τx′y′)."),
        ("Estado transformado sobre cara y′", "Y′", sigma_yp, -tau_xpyp, "Punto opuesto girado: (σy′, -τx′y′)."),
        ("Esfuerzo principal mayor", "σ1", mohr.sigma_1, 0.0, "Intersección derecha con el eje σ; τ = 0."),
        ("Esfuerzo principal menor", "σ2", mohr.sigma_2, 0.0, "Intersección izquierda con el eje σ; τ = 0."),
        ("Cortante máximo positivo", "+τmax", mohr.center, mohr.radius, "Coordenada (C, R)."),
        ("Cortante máximo negativo", "-τmax", mohr.center, -mohr.radius, "Coordenada (C, -R)."),
    ]

    formatted_rows = []
    for description, point, sigma_coord, tau_coord, meaning in rows:
        formatted_rows.append(
            {
                "Elemento": description,
                "Punto": point,
                f"σ [{unit}]": fmt(sigma_coord, decimals),
                f"τ [{unit}]": fmt(tau_coord, decimals),
                "Coordenada": f"({fmt(sigma_coord, decimals)}, {fmt(tau_coord, decimals)})",
                "Interpretación": meaning,
            }
        )

    return pd.DataFrame(formatted_rows)


# =============================================================================
# GRÁFICAS
# =============================================================================

def rotation_matrix(theta_deg: float) -> np.ndarray:
    """Matriz de rotación 2D."""
    theta = math.radians(theta_deg)
    return np.array(
        [
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ]
    )


def draw_arrow(
    ax,
    start: np.ndarray,
    vector: np.ndarray,
    linewidth: float = 1.6,
    head_width: float = 0.055,
    head_length: float = 0.085,
) -> None:
    """Dibuja una flecha sin colocar texto encima."""
    if np.linalg.norm(vector) < 1e-9:
        return

    ax.arrow(
        start[0],
        start[1],
        vector[0],
        vector[1],
        length_includes_head=True,
        head_width=head_width,
        head_length=head_length,
        linewidth=linewidth,
        overhang=0.2,
    )


def add_external_label(
    ax,
    xy: np.ndarray,
    xytext: np.ndarray,
    text: str,
    ha: str = "center",
) -> None:
    """
    Coloca una etiqueta fuera del bloque con una línea guía.

    Esto evita que los textos se encimen sobre el elemento girado.
    """
    ax.annotate(
        text,
        xy=(xy[0], xy[1]),
        xytext=(xytext[0], xytext[1]),
        textcoords="data",
        ha=ha,
        va="center",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.65", alpha=0.88),
        arrowprops=dict(arrowstyle="-", lw=1.0, color="0.35", shrinkA=3, shrinkB=3),
    )


def plot_rotated_stress_element(
    transformed: Tuple[float, float, float],
    theta_deg: float,
    unit: str,
    decimals: int,
    label_mode: str = "Etiquetas externas",
    show_zero_shear_arrows: bool = False,
):
    """
    Grafica el bloque girado con esfuerzos transformados.

    Cambios de esta versión:
    - Las etiquetas se colocan fuera del elemento con líneas guía.
    - Si τx′y′ es prácticamente cero, se ocultan las flechas de cortante por defecto.
    - Se amplía el margen del dibujo para que no se encimen los textos.
    """
    sigma_xp, sigma_yp, tau_xpyp = transformed

    half_side = 1.0
    base_corners = np.array(
        [
            [-half_side, -half_side],
            [half_side, -half_side],
            [half_side, half_side],
            [-half_side, half_side],
            [-half_side, -half_side],
        ]
    )

    rot = rotation_matrix(theta_deg)
    corners = base_corners @ rot.T

    e_x = rot @ np.array([1.0, 0.0])
    e_y = rot @ np.array([0.0, 1.0])

    max_stress = max(abs(sigma_xp), abs(sigma_yp), abs(tau_xpyp), 1.0)
    normal_scale = 0.62 / max_stress
    shear_scale = 0.52 / max_stress

    fig, ax = plt.subplots(figsize=(9.5, 7.5))

    # Elemento
    ax.plot(corners[:, 0], corners[:, 1], linewidth=2.4)
    ax.fill(corners[:, 0], corners[:, 1], alpha=0.10)

    # Ejes locales x' y y'
    draw_arrow(ax, np.array([0.0, 0.0]), 1.35 * e_x, linewidth=1.8)
    draw_arrow(ax, np.array([0.0, 0.0]), 1.35 * e_y, linewidth=1.8)
    ax.text(*(1.48 * e_x), "x′", fontsize=12, ha="center", va="center")
    ax.text(*(1.48 * e_y), "y′", fontsize=12, ha="center", va="center")

    # Arco de referencia del giro.
    arc_radius = 1.55
    arc_angles = np.linspace(0.0, math.radians(theta_deg), 80)
    if len(arc_angles) > 1:
        ax.plot(
            arc_radius * np.cos(arc_angles),
            arc_radius * np.sin(arc_angles),
            linestyle="--",
            linewidth=1.2,
        )

    # Posición de la etiqueta del ángulo, separada del bloque.
    angle_label_pos = np.array([2.15, 0.20]) if theta_deg >= 0 else np.array([2.15, -0.20])
    ax.text(
        angle_label_pos[0],
        angle_label_pos[1],
        f"θ = {fmt(theta_deg, 2)}°",
        fontsize=11,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.70", alpha=0.88),
    )

    # Centros de caras.
    face_px = half_side * e_x
    face_nx = -half_side * e_x
    face_py = half_side * e_y
    face_ny = -half_side * e_y

    # Flechas normales.
    normal_px = sigma_xp * normal_scale * e_x
    normal_nx = sigma_xp * normal_scale * (-e_x)
    normal_py = sigma_yp * normal_scale * e_y
    normal_ny = sigma_yp * normal_scale * (-e_y)

    draw_arrow(ax, face_px, normal_px)
    draw_arrow(ax, face_nx, normal_nx)
    draw_arrow(ax, face_py, normal_py)
    draw_arrow(ax, face_ny, normal_ny)

    # Cortantes. Se omiten si son cero, salvo que el usuario pida verlos.
    draw_shear = show_zero_shear_arrows or abs(tau_xpyp) > 10 ** (-(decimals + 1))

    if draw_shear:
        draw_arrow(ax, face_px - 0.22 * e_y, tau_xpyp * shear_scale * e_y)
        draw_arrow(ax, face_nx + 0.22 * e_y, -tau_xpyp * shear_scale * e_y)
        draw_arrow(ax, face_py - 0.22 * e_x, tau_xpyp * shear_scale * e_x)
        draw_arrow(ax, face_ny + 0.22 * e_x, -tau_xpyp * shear_scale * e_x)

    # Etiquetas externas o compactas.
    if label_mode == "Etiquetas externas":
        # Puntos objetivo para líneas guía.
        px_target = face_px + normal_px
        py_target = face_py + normal_py

        # Etiquetas colocadas en zonas fijas fuera del bloque.
        add_external_label(
            ax,
            px_target,
            np.array([2.45, 0.95]),
            rf"$\sigma_{{x'}}={fmt(sigma_xp, decimals)}$",
            ha="left",
        )
        add_external_label(
            ax,
            py_target,
            np.array([-2.45, 1.55]),
            rf"$\sigma_{{y'}}={fmt(sigma_yp, decimals)}$",
            ha="right",
        )

        if draw_shear:
            tau_target = face_px - 0.22 * e_y + tau_xpyp * shear_scale * e_y
            add_external_label(
                ax,
                tau_target,
                np.array([2.45, -1.10]),
                rf"$\tau_{{x'y'}}={fmt(tau_xpyp, decimals)}$",
                ha="left",
            )
        else:
            ax.text(
                2.45,
                -1.10,
                rf"$\tau_{{x'y'}}={fmt(tau_xpyp, decimals)}$",
                fontsize=10,
                ha="left",
                va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.65", alpha=0.88),
            )

    # Resumen fijo dentro de la gráfica, lejos del elemento.
    text = (
        f"Valores transformados{unit_text(unit)}\n"
        f"σx′ = {fmt(sigma_xp, decimals)}\n"
        f"σy′ = {fmt(sigma_yp, decimals)}\n"
        f"τx′y′ = {fmt(tau_xpyp, decimals)}"
    )
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        fontsize=10,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.65", alpha=0.88),
    )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.5)
    ax.axhline(0.0, linewidth=0.8)
    ax.axvline(0.0, linewidth=0.8)
    ax.set_xlabel("Eje global x")
    ax.set_ylabel("Eje global y")
    ax.set_title("Bloque girado con esfuerzos transformados")

    # Margen más grande para que quepan las etiquetas externas.
    ax.set_xlim(-2.85, 2.85)
    ax.set_ylim(-2.15, 2.35)

    fig.tight_layout()
    return fig


def plot_mohr_2d(
    state: StressState,
    transformed: Tuple[float, float, float],
    mohr: MohrResults,
    theta_deg: float,
    invert_tau_axis: bool,
):
    """Grafica el círculo de Mohr 2D."""
    sigma_xp, sigma_yp, tau_xpyp = transformed

    c = mohr.center
    r = mohr.radius

    angle = np.linspace(0.0, 2.0 * np.pi, 720)
    x_circle = c + r * np.cos(angle)
    y_circle = r * np.sin(angle)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(x_circle, y_circle, label="Círculo de Mohr")

    points: Dict[str, Tuple[float, float]] = {
        "C(C, 0)": (c, 0.0),
        "X(σx, τxy)": (state.sigma_x, state.tau_xy),
        "Y(σy, -τxy)": (state.sigma_y, -state.tau_xy),
        "X′(σx′, τx′y′)": (sigma_xp, tau_xpyp),
        "Y′(σy′, -τx′y′)": (sigma_yp, -tau_xpyp),
        "σ1(σ1, 0)": (mohr.sigma_1, 0.0),
        "σ2(σ2, 0)": (mohr.sigma_2, 0.0),
    }

    for label, (x, y) in points.items():
        ax.scatter(x, y, s=35)
        ax.annotate(label, xy=(x, y), xytext=(7, 7), textcoords="offset points", fontsize=9)

    ax.plot([c, state.sigma_x], [0.0, state.tau_xy], linestyle="--", linewidth=1, label="Radio al estado original")
    ax.plot([c, sigma_xp], [0.0, tau_xpyp], linestyle="--", linewidth=1, label=f"Radio al plano θ = {theta_deg:g}°")

    ax.axhline(0.0, linewidth=1)
    ax.axvline(0.0, linewidth=1)
    ax.set_xlabel("Esfuerzo normal, σ")
    ax.set_ylabel("Esfuerzo cortante, τ")
    ax.set_title("Círculo de Mohr para esfuerzo plano")
    ax.grid(True, linewidth=0.5)
    ax.set_aspect("equal", adjustable="box")

    margin = max(0.15 * max(r, 1.0), 0.5)
    ax.set_xlim(c - r - margin, c + r + margin)
    ax.set_ylim(-r - margin, r + margin)

    if invert_tau_axis:
        ax.invert_yaxis()
        ax.set_ylabel("Esfuerzo cortante, τ  (+ hacia abajo)")

    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    return fig


def plot_mohr_3d_from_principal_stresses(
    sigma_1: float,
    sigma_2: float,
    sigma_3: float,
    invert_tau_axis: bool,
):
    """Grafica tres círculos de Mohr usando σ1, σ2 y σ3."""
    principal = sorted([sigma_1, sigma_2, sigma_3], reverse=True)
    sigma_I, sigma_II, sigma_III = principal

    pairs = [
        ("σI - σII", sigma_I, sigma_II),
        ("σII - σIII", sigma_II, sigma_III),
        ("σI - σIII", sigma_I, sigma_III),
    ]

    fig, ax = plt.subplots(figsize=(8, 6))
    angle = np.linspace(0.0, 2.0 * np.pi, 720)

    max_radius = 0.0

    for label, a, b in pairs:
        center = (a + b) / 2.0
        radius = abs(a - b) / 2.0
        max_radius = max(max_radius, radius)

        ax.plot(
            center + radius * np.cos(angle),
            radius * np.sin(angle),
            label=f"{label}: C={center:.4g}, R={radius:.4g}",
        )

    for label, value in {"σI": sigma_I, "σII": sigma_II, "σIII": sigma_III}.items():
        ax.scatter(value, 0.0, s=35)
        ax.annotate(label, xy=(value, 0.0), xytext=(7, 7), textcoords="offset points", fontsize=9)

    ax.axhline(0.0, linewidth=1)
    ax.axvline(0.0, linewidth=1)
    ax.set_xlabel("Esfuerzo normal, σ")
    ax.set_ylabel("Esfuerzo cortante, τ")
    ax.set_title("Tres círculos de Mohr a partir de esfuerzos principales")
    ax.grid(True, linewidth=0.5)
    ax.set_aspect("equal", adjustable="box")

    left = min(principal)
    right = max(principal)
    margin = max(0.15 * max(max_radius, 1.0), 0.5)
    ax.set_xlim(left - margin, right + margin)
    ax.set_ylim(-max_radius - margin, max_radius + margin)

    if invert_tau_axis:
        ax.invert_yaxis()
        ax.set_ylabel("Esfuerzo cortante, τ  (+ hacia abajo)")

    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    return fig


# =============================================================================
# ESTADO Y EJEMPLOS
# =============================================================================

def initialize_state() -> None:
    """Inicializa valores por defecto."""
    defaults = {
        "problem_type": PROBLEM_TYPE_1,
        "sigma_x": -32.9,
        "sigma_y": 0.0,
        "tau_xy": -3.08,
        "theta_magnitude": 30.0,
        "rotation_sense": "Horario",
        "selected_principal_plane": "Plano de σ1",
        "unit": "Unidad consistente",
        "decimals": 4,
        "invert_tau_axis": True,
        "show_3d": True,
        "sigma_3": 0.0,
        "element_label_mode": "Etiquetas externas",
        "show_zero_shear_arrows": False,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_class_example_1() -> None:
    """Ejemplo 1: esfuerzos en elemento girado 30° horario."""
    st.session_state.problem_type = PROBLEM_TYPE_1
    st.session_state.sigma_x = -32.9
    st.session_state.sigma_y = 0.0
    st.session_state.tau_xy = -3.08
    st.session_state.theta_magnitude = 30.0
    st.session_state.rotation_sense = "Horario"
    st.session_state.selected_principal_plane = "Plano de σ1"
    st.session_state.sigma_3 = 0.0


def load_class_example_2() -> None:
    """Ejemplo 2: esfuerzos en elemento girado 30° antihorario."""
    st.session_state.problem_type = PROBLEM_TYPE_1
    st.session_state.sigma_x = -8.0
    st.session_state.sigma_y = 12.0
    st.session_state.tau_xy = -6.0
    st.session_state.theta_magnitude = 30.0
    st.session_state.rotation_sense = "Antihorario"
    st.session_state.selected_principal_plane = "Plano de σ1"
    st.session_state.sigma_3 = 0.0


def load_principal_example() -> None:
    """
    Ejemplo tipo 2 de clase: encontrar el ángulo para que no exista cortante.

    Datos del ejemplo:
    - σx = -32.9
    - σy = 0
    - τxy = -3.08

    Con estos datos:
    - C = -16.45
    - R ≈ 16.74
    - σ1 ≈ 0.29
    - σ2 ≈ -33.19
    - una dirección principal está cerca de 5.30°
    - la otra está a 95.30°
    """
    st.session_state.problem_type = PROBLEM_TYPE_2
    st.session_state.sigma_x = -32.9
    st.session_state.sigma_y = 0.0
    st.session_state.tau_xy = -3.08
    st.session_state.theta_magnitude = 5.30
    st.session_state.rotation_sense = "Antihorario"
    st.session_state.selected_principal_plane = "Plano de σ1"
    st.session_state.sigma_3 = 0.0


# =============================================================================
# INTERFAZ
# =============================================================================

def build_sidebar() -> None:
    """Construye la barra lateral."""
    with st.sidebar:
        st.header("Datos de entrada")

        st.markdown("### Modo de solución")
        st.radio(
            "Tipo de problema",
            options=[PROBLEM_TYPE_1, PROBLEM_TYPE_2],
            key="problem_type",
            help=(
                "Tipo 1: se conoce el ángulo y se buscan esfuerzos transformados. "
                "Tipo 2: se busca el ángulo que anula el cortante."
            ),
        )

        st.markdown("### Ejemplos rápidos")
        st.button("Cargar Ejemplo 1: 30° horario", on_click=load_class_example_1)
        st.button("Cargar Ejemplo 2: 30° antihorario", on_click=load_class_example_2)
        st.button("Cargar Ejemplo 2 de clase: sin cortante", on_click=load_principal_example)

        st.divider()

        st.selectbox(
            "Unidad de trabajo",
            options=["Unidad consistente", "MPa", "kg/cm²", "kPa", "Pa", "ton/m²", "psi"],
            key="unit",
            help="Usa la misma unidad para σx, σy y τxy.",
        )

        st.number_input("σx", key="sigma_x", format="%.6f")
        st.number_input("σy", key="sigma_y", format="%.6f")
        st.number_input("τxy", key="tau_xy", format="%.6f")

        st.divider()

        if st.session_state.problem_type == PROBLEM_TYPE_1:
            st.markdown("### Giro del elemento")
            st.number_input(
                "|θ|, magnitud del ángulo en grados",
                min_value=0.0,
                max_value=360.0,
                key="theta_magnitude",
                format="%.6f",
            )

            st.radio(
                "Sentido del giro",
                options=["Antihorario", "Horario"],
                key="rotation_sense",
                horizontal=True,
                help="Horario se interpreta como θ negativo; antihorario como θ positivo.",
            )
        else:
            st.markdown("### Plano principal a mostrar")
            st.radio(
                "Selecciona el plano del bloque girado",
                options=["Plano de σ1", "Plano de σ2"],
                key="selected_principal_plane",
                horizontal=True,
                help="Ambos planos tienen τx′y′ = 0; están separados 90°.",
            )
            st.info("En este modo la app calcula automáticamente θ para eliminar el cortante.")

        st.divider()

        st.slider("Decimales mostrados", min_value=2, max_value=8, key="decimals")

        st.checkbox(
            "Graficar +τ hacia abajo en el círculo de Mohr",
            key="invert_tau_axis",
            help="Convención común en algunos diagramas de clase.",
        )

        st.checkbox(
            "Mostrar tres círculos de Mohr",
            key="show_3d",
            help="Para esfuerzo plano normalmente se toma σ3 = 0.",
        )

        if st.session_state.show_3d:
            st.number_input("σ3 para gráfica 3D", key="sigma_3", format="%.6f")

        st.divider()

        st.markdown("### Visualización del bloque")
        st.radio(
            "Modo de etiquetas",
            options=["Etiquetas externas", "Etiquetas compactas"],
            key="element_label_mode",
            horizontal=False,
            help=(
                "Etiquetas externas evita que los textos se encimen con el elemento. "
                "Etiquetas compactas deja solo una tabla de valores dentro de la gráfica."
            ),
        )

        st.checkbox(
            "Dibujar flechas de cortante aunque τx′y′ = 0",
            key="show_zero_shear_arrows",
            help="Si el cortante es cero, normalmente conviene ocultar esas flechas para no saturar el dibujo.",
        )


def show_results_tab(
    state: StressState,
    transformed: Tuple[float, float, float],
    mohr: MohrResults,
    theta_deg: float,
    rotation_sense: str,
    unit: str,
    decimals: int,
    problem_type: str,
) -> None:
    """Muestra resultados numéricos."""
    st.subheader("Resumen numérico")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"Centro C [{unit}]", fmt(mohr.center, decimals))
    col2.metric(f"Radio R [{unit}]", fmt(mohr.radius, decimals))
    col3.metric(f"σ1 [{unit}]", fmt(mohr.sigma_1, decimals))
    col4.metric(f"σ2 [{unit}]", fmt(mohr.sigma_2, decimals))

    col5, col6, col7, col8 = st.columns(4)
    col5.metric(f"τmax [{unit}]", fmt(mohr.tau_max_in_plane, decimals))
    col6.metric("θ usado [°]", fmt(theta_deg, decimals))
    col7.metric("θp para σ1 [°]", fmt(mohr.theta_p1_deg, decimals))
    col8.metric("θp para σ2 [°]", fmt(mohr.theta_p2_deg, decimals))

    sigma_xp, sigma_yp, tau_xpyp = transformed

    if mohr.radius < EPS:
        st.info(
            "El radio del círculo es prácticamente cero. "
            "El estado es isotrópico en el plano y no hay una dirección principal única."
        )

    if problem_type == PROBLEM_TYPE_2:
        st.markdown("### Resultados específicos del problema tipo 2")
        st.dataframe(
            principal_problem_dataframe(mohr=mohr, unit=unit, decimals=decimals),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Comparación de las dos orientaciones principales")
        st.dataframe(
            principal_planes_dataframe(
                state=state,
                mohr=mohr,
                unit=unit,
                decimals=decimals,
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.info(
            "Nota: los dos ángulos eliminan el cortante. La diferencia es cuál esfuerzo "
            "queda sobre la cara x′. En uno queda σ1 y en el otro queda σ2."
        )

        st.markdown("### Verificación de ausencia de cortante")
        st.latex(
            rf"\theta={latex_num(theta_deg, decimals)}^\circ"
            rf"\qquad\Rightarrow\qquad"
            rf"\tau_{{x'y'}}={latex_num(tau_xpyp, decimals)}"
        )

        if abs(tau_xpyp) < 1e-7:
            st.success("Con este ángulo, τx′y′ es prácticamente cero.")
        else:
            st.warning("El cortante no aparece exactamente como cero por redondeo numérico.")

    st.markdown("### Esfuerzos sobre el elemento mostrado")

    transformed_df = pd.DataFrame(
        {
            "Magnitud": ["σx′", "σy′", "τx′y′"],
            "Valor": [fmt(sigma_xp, decimals), fmt(sigma_yp, decimals), fmt(tau_xpyp, decimals)],
            "Unidad": [unit, unit, unit],
            "Interpretación": [
                "Esfuerzo normal sobre la cara x′",
                "Esfuerzo normal sobre la cara y′",
                "Esfuerzo cortante transformado",
            ],
        }
    )

    st.dataframe(transformed_df, use_container_width=True, hide_index=True)

    st.markdown("### Tabla completa")
    st.dataframe(
        results_dataframe(
            state=state,
            transformed=transformed,
            mohr=mohr,
            theta_deg=theta_deg,
            rotation_sense=rotation_sense,
            unit=unit,
            decimals=decimals,
        ),
        use_container_width=True,
        hide_index=True,
    )


def show_element_tab(
    transformed: Tuple[float, float, float],
    theta_deg: float,
    unit: str,
    decimals: int,
    problem_type: str,
    label_mode: str,
    show_zero_shear_arrows: bool,
) -> None:
    """Muestra el bloque girado."""
    st.subheader("Bloque girado")

    if problem_type == PROBLEM_TYPE_2:
        st.info(
            "En modo tipo 2, el bloque se dibuja con el ángulo principal seleccionado. "
            "Por eso el cortante debe aparecer como cero o casi cero."
        )

    fig = plot_rotated_stress_element(
        transformed=transformed,
        theta_deg=theta_deg,
        unit=unit,
        decimals=decimals,
        label_mode=label_mode,
        show_zero_shear_arrows=show_zero_shear_arrows,
    )

    st.pyplot(fig, clear_figure=True)

    st.caption(
        "Para evitar textos encimados, usa el modo 'Etiquetas externas'. "
        "Si el cortante es cero, sus flechas se ocultan por defecto."
    )


def show_mohr_tab(
    state: StressState,
    transformed: Tuple[float, float, float],
    mohr: MohrResults,
    theta_deg: float,
    unit: str,
    decimals: int,
    invert_tau_axis: bool,
    show_3d: bool,
    sigma_3: float,
) -> None:
    """Muestra la lectura detallada y gráfica del círculo de Mohr."""
    st.subheader("Lectura detallada del círculo de Mohr")

    st.markdown(
        """
        En el círculo de Mohr, cada punto se lee como una coordenada **(σ, τ)**:

        - El eje horizontal es el esfuerzo normal **σ**.
        - El eje vertical es el esfuerzo cortante **τ**.
        - El centro siempre está en **(C, 0)**.
        - Los esfuerzos principales están sobre el eje σ, porque ahí **τ = 0**.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Centro", f"({fmt(mohr.center, decimals)}, 0)")
    col2.metric("Radio", fmt(mohr.radius, decimals))
    col3.metric("Giro en Mohr", f"2θ = {fmt(2.0 * theta_deg, decimals)}°")

    st.markdown("### Coordenadas importantes")
    st.dataframe(
        mohr_coordinates_dataframe(
            state=state,
            transformed=transformed,
            mohr=mohr,
            unit=unit,
            decimals=decimals,
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Coordenadas en notación matemática")
    sigma_xp, sigma_yp, tau_xpyp = transformed

    st.latex(rf"C=\left({latex_num(mohr.center, decimals)},\,0\right)")
    st.latex(
        rf"X=\left(\sigma_x,\tau_{{xy}}\right)"
        rf"=\left({latex_num(state.sigma_x, decimals)},\,{latex_num(state.tau_xy, decimals)}\right)"
    )
    st.latex(
        rf"Y=\left(\sigma_y,-\tau_{{xy}}\right)"
        rf"=\left({latex_num(state.sigma_y, decimals)},\,{latex_num(-state.tau_xy, decimals)}\right)"
    )
    st.latex(
        rf"X'=\left(\sigma_{{x'}},\tau_{{x'y'}}\right)"
        rf"=\left({latex_num(sigma_xp, decimals)},\,{latex_num(tau_xpyp, decimals)}\right)"
    )
    st.latex(
        rf"Y'=\left(\sigma_{{y'}},-\tau_{{x'y'}}\right)"
        rf"=\left({latex_num(sigma_yp, decimals)},\,{latex_num(-tau_xpyp, decimals)}\right)"
    )
    st.latex(
        rf"\sigma_1=\left({latex_num(mohr.sigma_1, decimals)},\,0\right),"
        rf"\qquad"
        rf"\sigma_2=\left({latex_num(mohr.sigma_2, decimals)},\,0\right)"
    )
    st.latex(
        rf"\tau_{{max}}^+=\left({latex_num(mohr.center, decimals)},\,{latex_num(mohr.radius, decimals)}\right),"
        rf"\qquad"
        rf"\tau_{{max}}^-=\left({latex_num(mohr.center, decimals)},\,{latex_num(-mohr.radius, decimals)}\right)"
    )

    st.markdown("### Relación entre giro físico y giro en Mohr")
    st.latex(
        rf"\theta={latex_num(theta_deg, decimals)}^\circ"
        rf"\qquad\Longrightarrow\qquad"
        rf"2\theta={latex_num(2.0 * theta_deg, decimals)}^\circ"
    )

    st.divider()

    st.subheader("Gráfica del círculo de Mohr")
    fig = plot_mohr_2d(
        state=state,
        transformed=transformed,
        mohr=mohr,
        theta_deg=theta_deg,
        invert_tau_axis=invert_tau_axis,
    )
    st.pyplot(fig, clear_figure=True)

    if show_3d:
        st.divider()
        st.subheader("Tres círculos de Mohr")
        fig_3d = plot_mohr_3d_from_principal_stresses(
            sigma_1=mohr.sigma_1,
            sigma_2=mohr.sigma_2,
            sigma_3=sigma_3,
            invert_tau_axis=invert_tau_axis,
        )
        st.pyplot(fig_3d, clear_figure=True)


def show_formulas_tab(
    state: StressState,
    transformed: Tuple[float, float, float],
    mohr: MohrResults,
    theta_deg: float,
    unit: str,
    decimals: int,
    problem_type: str,
) -> None:
    """Muestra fórmulas generales y sustituidas."""
    sx = state.sigma_x
    sy = state.sigma_y
    txy = state.tau_xy
    sigma_xp, sigma_yp, tau_xpyp = transformed

    st.subheader("Fórmulas usadas con sustitución numérica")

    st.info(
        f"Datos: σx = {fmt(sx, decimals)} {unit}, "
        f"σy = {fmt(sy, decimals)} {unit}, "
        f"τxy = {fmt(txy, decimals)} {unit}, "
        f"θ = {fmt(theta_deg, decimals)}°."
    )

    if problem_type == PROBLEM_TYPE_2:
        st.success(
            "Modo tipo 2 activo: el ángulo θ se calculó para que τx′y′ = 0."
        )

    st.markdown("### 1. Centro")
    st.latex(r"C=\frac{\sigma_x+\sigma_y}{2}")
    st.latex(rf"C=\frac{{{latex_num(sx, decimals)}+{latex_num(sy, decimals)}}}{{2}}")
    st.latex(rf"C={latex_num(mohr.center, decimals)}")

    st.markdown("### 2. Radio")
    st.latex(r"R=\sqrt{\left(\frac{\sigma_x-\sigma_y}{2}\right)^2+\tau_{xy}^{2}}")
    st.latex(
        rf"R=\sqrt{{"
        rf"\left(\frac{{{latex_num(sx, decimals)}-{latex_num(sy, decimals)}}}{{2}}\right)^2"
        rf"+{latex_value(txy, decimals)}^2"
        rf"}}"
    )
    st.latex(rf"R={latex_num(mohr.radius, decimals)}")

    st.markdown("### 3. Transformación de esfuerzos")
    st.latex(
        r"\sigma_{x'}=\frac{\sigma_x+\sigma_y}{2}"
        r"+\frac{\sigma_x-\sigma_y}{2}\cos(2\theta)"
        r"+\tau_{xy}\sin(2\theta)"
    )
    st.latex(
        rf"\sigma_{{x'}}="
        rf"\frac{{{latex_num(sx, decimals)}+{latex_num(sy, decimals)}}}{{2}}"
        rf"+\frac{{{latex_num(sx, decimals)}-{latex_num(sy, decimals)}}}{{2}}"
        rf"\cos({latex_num(2.0 * theta_deg, decimals)}^\circ)"
        rf"+{latex_value(txy, decimals)}\sin({latex_num(2.0 * theta_deg, decimals)}^\circ)"
    )
    st.latex(rf"\sigma_{{x'}}={latex_num(sigma_xp, decimals)}")

    st.latex(
        r"\sigma_{y'}=\frac{\sigma_x+\sigma_y}{2}"
        r"-\frac{\sigma_x-\sigma_y}{2}\cos(2\theta)"
        r"-\tau_{xy}\sin(2\theta)"
    )
    st.latex(
        rf"\sigma_{{y'}}="
        rf"\frac{{{latex_num(sx, decimals)}+{latex_num(sy, decimals)}}}{{2}}"
        rf"-\frac{{{latex_num(sx, decimals)}-{latex_num(sy, decimals)}}}{{2}}"
        rf"\cos({latex_num(2.0 * theta_deg, decimals)}^\circ)"
        rf"-{latex_value(txy, decimals)}\sin({latex_num(2.0 * theta_deg, decimals)}^\circ)"
    )
    st.latex(rf"\sigma_{{y'}}={latex_num(sigma_yp, decimals)}")

    st.latex(
        r"\tau_{x'y'}=-\frac{\sigma_x-\sigma_y}{2}\sin(2\theta)"
        r"+\tau_{xy}\cos(2\theta)"
    )
    st.latex(
        rf"\tau_{{x'y'}}="
        rf"-\frac{{{latex_num(sx, decimals)}-{latex_num(sy, decimals)}}}{{2}}"
        rf"\sin({latex_num(2.0 * theta_deg, decimals)}^\circ)"
        rf"+{latex_value(txy, decimals)}\cos({latex_num(2.0 * theta_deg, decimals)}^\circ)"
    )
    st.latex(rf"\tau_{{x'y'}}={latex_num(tau_xpyp, decimals)}")

    st.markdown("### 4. Esfuerzos principales")
    st.latex(
        r"\sigma_{1,2}=\frac{\sigma_x+\sigma_y}{2}"
        r"\pm\sqrt{\left(\frac{\sigma_x-\sigma_y}{2}\right)^2+\tau_{xy}^{2}}"
    )
    st.latex(
        rf"\sigma_{{1,2}}={latex_num(mohr.center, decimals)}"
        rf"\pm {latex_num(mohr.radius, decimals)}"
    )
    st.latex(
        rf"\sigma_1={latex_num(mohr.sigma_1, decimals)},"
        rf"\qquad"
        rf"\sigma_2={latex_num(mohr.sigma_2, decimals)}"
    )

    st.markdown("### 5. Ángulo para eliminar cortante")
    st.latex(
        r"\tau_{x'y'}=0"
        r"\quad\Rightarrow\quad"
        r"\tan(2\theta_p)="
        r"\frac{\tau_{xy}}{\left(\frac{\sigma_x-\sigma_y}{2}\right)}"
    )

    st.markdown(
        "La forma con tangente puede perder el cuadrante. Por eso, en el código se calcula:"
    )

    st.latex(
        r"2\theta_p=\operatorname{atan2}"
        r"\left(\tau_{xy},\frac{\sigma_x-\sigma_y}{2}\right)"
    )

    st.markdown("Sustitución:")
    st.latex(
        rf"2\theta_p=\operatorname{{atan2}}"
        rf"\left({latex_num(txy, decimals)},"
        rf"\frac{{{latex_num(sx, decimals)}-{latex_num(sy, decimals)}}}{{2}}\right)"
    )

    if mohr.theta_p1_deg is not None and mohr.theta_p2_deg is not None:
        theta_ref = 0.5 * math.degrees(math.atan2(txy, (sx - sy) / 2.0))
        st.latex(
            rf"\theta_\mathrm{{ref}}={latex_num(theta_ref, decimals)}^\circ"
        )

        st.markdown(
            "Ese ángulo de referencia puede corresponder a σ1 o a σ2. "
            "El programa verifica cuál esfuerzo aparece sobre la cara x′ y etiqueta los planos así:"
        )

        st.latex(
            rf"\theta_{{\sigma_1}}={latex_num(mohr.theta_p1_deg, decimals)}^\circ"
            rf"\equiv {latex_num(equivalent_angle_minus90_to_90(mohr.theta_p1_deg), decimals)}^\circ,"
            rf"\qquad"
            rf"\theta_{{\sigma_2}}={latex_num(mohr.theta_p2_deg, decimals)}^\circ"
            rf"\equiv {latex_num(equivalent_angle_minus90_to_90(mohr.theta_p2_deg), decimals)}^\circ"
        )


def show_download_tab(
    state: StressState,
    transformed: Tuple[float, float, float],
    mohr: MohrResults,
    theta_deg: float,
    rotation_sense: str,
    unit: str,
    decimals: int,
) -> None:
    """Permite descargar resultados."""
    st.subheader("Descargar resultados")

    df = results_dataframe(
        state=state,
        transformed=transformed,
        mohr=mohr,
        theta_deg=theta_deg,
        rotation_sense=rotation_sense,
        unit=unit,
        decimals=decimals,
    )

    csv_data = df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Descargar tabla de resultados en CSV",
        data=csv_data,
        file_name="resultados_mohr.csv",
        mime="text/csv",
    )


# =============================================================================
# APP PRINCIPAL
# =============================================================================

def main() -> None:
    """Función principal de la app."""
    st.set_page_config(
        page_title="Círculo de Mohr",
        page_icon="⚙️",
        layout="wide",
    )

    initialize_state()

    st.title("Círculo(s) de Mohr y esfuerzos principales")
    st.caption(
        "App para Mecánica de Materiales II. Resuelve transformación de esfuerzos, "
        "círculo de Mohr, esfuerzos principales y ángulo sin cortante."
    )

    build_sidebar()

    state = StressState(
        sigma_x=float(st.session_state.sigma_x),
        sigma_y=float(st.session_state.sigma_y),
        tau_xy=float(st.session_state.tau_xy),
    )

    mohr = compute_mohr_results(state)
    theta_deg = theta_for_current_mode(state=state, mohr=mohr)
    transformed = transform_stress(state=state, theta_deg=theta_deg)

    unit = str(st.session_state.unit)
    decimals = int(st.session_state.decimals)
    problem_type = str(st.session_state.problem_type)
    rotation_sense = str(st.session_state.rotation_sense)

    tab_results, tab_element, tab_mohr, tab_formulas, tab_download = st.tabs(
        [
            "Resultados",
            "Bloque girado",
            "Círculo de Mohr",
            "Fórmulas usadas",
            "Descarga",
        ]
    )

    with tab_results:
        show_results_tab(
            state=state,
            transformed=transformed,
            mohr=mohr,
            theta_deg=theta_deg,
            rotation_sense=rotation_sense,
            unit=unit,
            decimals=decimals,
            problem_type=problem_type,
        )

    with tab_element:
        show_element_tab(
            transformed=transformed,
            theta_deg=theta_deg,
            unit=unit,
            decimals=decimals,
            problem_type=problem_type,
            label_mode=str(st.session_state.element_label_mode),
            show_zero_shear_arrows=bool(st.session_state.show_zero_shear_arrows),
        )

    with tab_mohr:
        show_mohr_tab(
            state=state,
            transformed=transformed,
            mohr=mohr,
            theta_deg=theta_deg,
            unit=unit,
            decimals=decimals,
            invert_tau_axis=bool(st.session_state.invert_tau_axis),
            show_3d=bool(st.session_state.show_3d),
            sigma_3=float(st.session_state.sigma_3),
        )

    with tab_formulas:
        show_formulas_tab(
            state=state,
            transformed=transformed,
            mohr=mohr,
            theta_deg=theta_deg,
            unit=unit,
            decimals=decimals,
            problem_type=problem_type,
        )

    with tab_download:
        show_download_tab(
            state=state,
            transformed=transformed,
            mohr=mohr,
            theta_deg=theta_deg,
            rotation_sense=rotation_sense,
            unit=unit,
            decimals=decimals,
        )


if __name__ == "__main__":
    main()
