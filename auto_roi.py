from __future__ import annotations

import ctypes
from ctypes import wintypes
import time
import cv2
import mss
import numpy as np


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


def is_window_fullscreen(win_roi: dict[str, int], tolerance_px: int = 8) -> bool:
    user32 = ctypes.windll.user32
    screen_w = user32.GetSystemMetrics(0)
    screen_h = user32.GetSystemMetrics(1)

    with mss.mss() as sct:
        for mon in sct.monitors[1:]:
            if (
                abs(win_roi["width"] - mon["width"]) <= tolerance_px
                and abs(win_roi["height"] - mon["height"]) <= tolerance_px
            ):
                return True

    return (
        abs(win_roi["width"] - screen_w) <= tolerance_px
        and abs(win_roi["height"] - screen_h) <= tolerance_px
    )


def get_active_window_client_roi() -> dict[str, int]:
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        raise RuntimeError("No se detectó ninguna ventana activa.")

    rect = _RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("No se pudo obtener GetClientRect.")

    pt_tl = wintypes.POINT(rect.left, rect.top)
    pt_br = wintypes.POINT(rect.right, rect.bottom)
    user32.ClientToScreen(hwnd, ctypes.byref(pt_tl))
    user32.ClientToScreen(hwnd, ctypes.byref(pt_br))

    width = pt_br.x - pt_tl.x
    height = pt_br.y - pt_tl.y
    if width <= 0 or height <= 0:
        raise RuntimeError("La ventana activa está minimizada o tiene tamaño 0.")

    return {"left": pt_tl.x, "top": pt_tl.y, "width": width, "height": height}


def detect_game_roi_auto(
    min_saturation: int = 40,
    top_ui_margin: int = 90,
) -> tuple[dict[str, int], str]:
    """
    Detecta el área principal del juego dentro de la ventana activa ignorando
    barras superiores del navegador y márgenes neutros/laterales.
    """
    win_roi = get_active_window_client_roi()

    if is_window_fullscreen(win_roi):
        return win_roi, "PANTALLA_COMPLETA"

    with mss.mss() as sct:
        raw = np.array(sct.grab(win_roi))
        bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    offset_y = min(top_ui_margin, bgr.shape[0] // 4)
    sub = bgr[offset_y:, :]
    sub_h, sub_w = sub.shape[:2]

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    # Cielo azul claro / saturado típico de Flappy Bird + zonas de juego
    sky_mask = cv2.inRange(hsv, (85, 35, 140), (120, 255, 255))
    sat_mask = cv2.inRange(hsv, (0, min_saturation, 60), (180, 255, 255))
    mask = cv2.bitwise_or(sky_mask, sat_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return win_roi, "VENTANA_SIN_RECORTE"

    best_box: tuple[int, int, int, int] | None = None
    best_score = -1.0
    win_cx = sub_w * 0.5

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 180 or h < 220:
            continue
        area = float(w * h)
        box_cx = x + w * 0.5
        center_penalty = 1.0 - min(0.5, abs(box_cx - win_cx) / max(1.0, win_cx))
        # Favorece bloques de aspecto vertical/cuadrado centrados (evita banners horizontales)
        ratio = h / max(1.0, float(w))
        aspect_bonus = 1.15 if 0.8 <= ratio <= 2.4 else 0.75
        score = area * center_penalty * aspect_bonus
        if score > best_score:
            best_score = score
            best_box = (x, y, w, h)

    if best_box is None:
        return win_roi, "VENTANA_SIN_RECORTE"

    x, y, w, h = best_box
    cropped_roi = {
        "left": win_roi["left"] + x,
        "top": win_roi["top"] + offset_y + y,
        "width": w,
        "height": h,
    }
    return cropped_roi, "VENTANA_RECORTADA"


def scale_flappy_params(
    roi: dict[str, int],
    base_w: int = 430,
    base_h: int = 600,
) -> dict[str, object]:
    """Escala proporcionalmente parámetros físicos y zonas de UI al tamaño detectado."""
    sx = roi["width"] / base_w
    sy = roi["height"] / base_h

    return {
        "roi": roi,
        "ground_top": min(roi["height"] - 10, round(485 * sy)),
        "bird_x0": max(0, round(60 * sx)),
        "bird_x1": min(roi["width"], round(185 * sx)),
        "play_y0": max(0, round(270 * sy)),
        "play_y1": min(roi["height"] - 4, round(575 * sy)),
        "play_min_w": max(30, round(60 * sx)),
        "play_max_w": min(roi["width"], round(250 * sx)),
        "play_min_h": max(16, round(24 * sy)),
        "play_max_h": min(roi["height"], round(120 * sy)),
        "g_prior_px_s2": round(1300.0 * sy, 1),
        "dv_prior_px_s": round(360.0 * sy, 1),
        "gap_margin_px": max(10.0, round(12.0 * sy, 1)),
        "ceiling_margin_px": max(16.0, round(22.0 * sy, 1)),
    }


if __name__ == "__main__":
    print("Enfoca la ventana del juego (tienes 3 segundos)...")
    time.sleep(3.0)
    roi, mode = detect_game_roi_auto()
    scaled = scale_flappy_params(roi)
    print(f"\nModo detectado: {mode}")
    print(f"ROI: {scaled['roi']}")