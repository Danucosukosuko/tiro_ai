from __future__ import annotations

import math
import ssl
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from flask import Flask, abort, jsonify, redirect, render_template_string, request, url_for

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

PROCESS_MAX_SIDE = 1920
TARGET_BASE_SIZE = 1200


# Robust detection knobs
HIT_MIN_SCORE = 30.0
HIT_DARKNESS_ZSCORE = 1.1


BULLSEYE_MIN_RADIUS_RATIO = 0.03
BULLSEYE_MAX_RADIUS_RATIO = 0.22


def detect_bullseye_center(gray: np.ndarray, board_mask: Optional[np.ndarray] = None) -> Optional[Tuple[float, float, float]]:
    """Detecta el centro negro principal de la diana y devuelve (cx, cy, radius)."""
    h, w = gray.shape[:2]
    work = cv2.GaussianBlur(gray, (7, 7), 0)

    if board_mask is None:
        board_mask = np.ones((h, w), dtype=np.uint8) * 255

    blackhat = cv2.morphologyEx(work, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    enhanced = cv2.addWeighted(work, 0.75, blackhat, 1.6, 0)
    enhanced = cv2.bitwise_and(enhanced, enhanced, mask=board_mask)

    min_r = max(10, int(min(h, w) * BULLSEYE_MIN_RADIUS_RATIO))
    max_r = max(min_r + 4, int(min(h, w) * BULLSEYE_MAX_RADIUS_RATIO))

    best = None
    circles = cv2.HoughCircles(
        enhanced,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(18, min(h, w) // 6),
        param1=120,
        param2=18,
        minRadius=min_r,
        maxRadius=max_r,
    )

    if circles is not None:
        for x, y, r in np.round(circles[0]).astype(int):
            if x < 0 or y < 0 or x >= w or y >= h:
                continue
            if board_mask[y, x] == 0:
                continue

            core = np.zeros_like(gray, dtype=np.uint8)
            ring = np.zeros_like(gray, dtype=np.uint8)
            cv2.circle(core, (x, y), max(3, int(r * 0.65)), 255, -1)
            cv2.circle(ring, (x, y), max(5, int(r * 1.7)), 255, -1)
            ring = cv2.subtract(ring, core)
            core = cv2.bitwise_and(core, board_mask)
            ring = cv2.bitwise_and(ring, board_mask)
            if cv2.countNonZero(core) < 20 or cv2.countNonZero(ring) < 20:
                continue

            core_dark = 255.0 - cv2.mean(gray, mask=core)[0]
            ring_dark = 255.0 - cv2.mean(gray, mask=ring)[0]
            contrast = core_dark - ring_dark
            centered = 1.0 - (math.hypot(x - w / 2.0, y - h / 2.0) / max(1.0, 0.8 * min(w, h)))
            score = (r * r) * (1.0 + 0.08 * core_dark) * (1.0 + 0.15 * max(0.0, contrast)) * (1.0 + max(0.0, centered))

            if best is None or score > best[0]:
                best = (score, float(x), float(y), float(r))

    if best is not None:
        return best[1], best[2], best[3]
    return None


def _multi_scale_dark_response(reference_gray: np.ndarray, aligned_gray: np.ndarray, board_mask: np.ndarray) -> np.ndarray:
    """Combina varias respuestas para resaltar perforaciones oscuras nuevas."""
    ref = reference_gray.astype(np.float32)
    cur = aligned_gray.astype(np.float32)

    # Normalización local para reducir cambios de iluminación global
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    ref_eq = clahe.apply(reference_gray)
    cur_eq = clahe.apply(aligned_gray)

    raw_dark = cv2.subtract(ref, cur)
    eq_dark = cv2.subtract(ref_eq.astype(np.float32), cur_eq.astype(np.float32))

    # Laplaciano de Gaussiana multiescala (pequeños agujeros)
    log_small = cv2.GaussianBlur(raw_dark, (0, 0), 1.0)
    log_small = cv2.Laplacian(log_small, cv2.CV_32F, ksize=3)
    log_small = np.maximum(log_small, 0)

    log_large = cv2.GaussianBlur(raw_dark, (0, 0), 1.8)
    log_large = cv2.Laplacian(log_large, cv2.CV_32F, ksize=3)
    log_large = np.maximum(log_large, 0)

    response = (0.55 * raw_dark) + (0.30 * eq_dark) + (0.45 * log_small) + (0.30 * log_large)
    response = np.clip(response, 0, 255).astype(np.uint8)
    response = cv2.GaussianBlur(response, (5, 5), 0)
    return cv2.bitwise_and(response, response, mask=board_mask)

MIN_HIT_DISTANCE_PX = 18
MIN_HIT_AREA_PX = 24
MIN_HIT_DARKNESS_DELTA = 4.0

TARGET_MARKER_POINTS = np.array(
    [
        [85.0, 85.0],
        [1115.0, 85.0],
        [1115.0, 1115.0],
        [85.0, 1115.0],
    ],
    dtype=np.float32,
)

MARKER_SEARCH_RATIO = 0.35
MARKER_MIN_AREA_PX = 8
MARKER_MIN_CIRCULARITY = 0.22
MARKER_MIN_DARKNESS = 8.0

BOARD_ERODE_PX = 24
BOARD_FALLBACK_MARGIN_RATIO = 0.07
BOARD_EDGE_REJECT_PX = 10.0

TLS_DIR = Path("tls")
TLS_DIR.mkdir(exist_ok=True)
CERT_PATH = TLS_DIR / "server.fullchain.pem"
KEY_PATH = TLS_DIR / "server.key"

sessions_lock = threading.Lock()
sessions: Dict[str, "SessionState"] = {}


@dataclass
class SessionState:
    sid: str
    reference: Optional[np.ndarray] = None
    reference_ts: Optional[float] = None
    reference_markers: Optional[np.ndarray] = None

    calibration_frame: Optional[np.ndarray] = None
    calibration_ts: Optional[float] = None
    calibration_markers: Optional[np.ndarray] = None

    manual_reference_markers: Optional[np.ndarray] = None

    last_markers: Optional[np.ndarray] = None
    last_frame: Optional[np.ndarray] = None
    last_frame_ts: Optional[float] = None

    hits: List[Dict[str, Any]] = field(default_factory=list)
    result: Dict[str, Any] = field(
        default_factory=lambda: {
            "found": False,
            "hits": [],
            "message": "Esperando cámara…",
            "aligned_size": None,
            "total_points": 0,
            "zone_summary": {str(i): 0 for i in range(1, 11)},
            "markers": [],
            "manual_markers": [],
            "reference_size": None,
            "target_size": [TARGET_BASE_SIZE, TARGET_BASE_SIZE],
            "calibration_ready": False,
            "calibration_ts": None,
            "manual_markers_ready": False,
        }
    )


def get_session(sid: str) -> SessionState:
    with sessions_lock:
        if sid not in sessions:
            sessions[sid] = SessionState(sid=sid)
        return sessions[sid]


def fit_max_side(img: np.ndarray, max_side: int = PROCESS_MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return img
    scale = max_side / float(side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def decode_frame(data: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(data, np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def find_contours(binary_img: np.ndarray):
    out = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return out[0] if len(out) == 2 else out[1]


def extract_sid_from_request(req) -> Optional[str]:
    for k in ("sid", "id"):
        v = req.args.get(k)
        if v:
            return v

    if len(req.args) == 1:
        key = next(iter(req.args.keys()))
        val = req.args.get(key)
        if val:
            return val
        return key

    raw = req.query_string.decode("utf-8", "ignore").strip()
    if raw and "=" not in raw:
        return raw

    return None


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def markers_to_pct(markers, w: int, h: int):
    if markers is None:
        return []
    return [
        {
            "x_pct": (float(p[0]) / w) * 100.0,
            "y_pct": (float(p[1]) / h) * 100.0,
        }
        for p in markers
    ]


def board_mask_from_markers(markers: Optional[np.ndarray], w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)

    if markers is not None and len(markers) == 4:
        pts = markers.astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 255)
        erode_px = max(8, min(BOARD_ERODE_PX, max(8, int(min(w, h) * 0.03))))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        mask = cv2.erode(mask, k, iterations=1)
        return mask

    x0 = int(w * BOARD_FALLBACK_MARGIN_RATIO)
    y0 = int(h * BOARD_FALLBACK_MARGIN_RATIO)
    x1 = int(w * (1.0 - BOARD_FALLBACK_MARGIN_RATIO))
    y1 = int(h * (1.0 - BOARD_FALLBACK_MARGIN_RATIO))
    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness=-1)

    erode_px = max(8, min(BOARD_ERODE_PX, max(8, int(min(w, h) * 0.02))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
    mask = cv2.erode(mask, k, iterations=1)
    return mask


def _best_marker_candidate_in_roi(
    roi_gray: np.ndarray,
    corner_name: str,
) -> Optional[Dict[str, float]]:
    roi_h, roi_w = roi_gray.shape[:2]
    if roi_w < 8 or roi_h < 8:
        return None

    blur = cv2.GaussianBlur(roi_gray, (5, 5), 0)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, k5)

    _, th_dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, th_bh = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask = cv2.bitwise_or(th_dark, th_bh)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5, iterations=1)

    contours = find_contours(mask)
    if not contours:
        return None

    if corner_name == "tl":
        target = (0.0, 0.0)
    elif corner_name == "tr":
        target = (float(roi_w - 1), 0.0)
    elif corner_name == "br":
        target = (float(roi_w - 1), float(roi_h - 1))
    else:
        target = (0.0, float(roi_h - 1))

    min_area = max(MARKER_MIN_AREA_PX, int(roi_w * roi_h * 0.00004))
    max_area = max(min_area + 1, int(roi_w * roi_h * 0.12))

    candidates = []

    for c in contours:
        a = cv2.contourArea(c)
        if a < min_area or a > max_area:
            continue

        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue

        circ = 4.0 * np.pi * a / (peri * peri + 1e-6)
        if circ < MARKER_MIN_CIRCULARITY:
            continue

        x, y, bw, bh = cv2.boundingRect(c)
        if bw <= 0 or bh <= 0:
            continue

        ar = bw / float(bh)
        if ar < 0.50 or ar > 1.85:
            continue

        M = cv2.moments(c)
        if M["m00"] == 0:
            continue

        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])

        dist = math.hypot(cx - target[0], cy - target[1])
        if dist > max(roi_w, roi_h) * 0.95:
            continue

        blob_mask = np.zeros_like(roi_gray, dtype=np.uint8)
        cv2.drawContours(blob_mask, [c], -1, 255, thickness=-1)
        darkness = 255.0 - cv2.mean(roi_gray, mask=blob_mask)[0]
        if darkness < MARKER_MIN_DARKNESS:
            continue

        fill = a / float(max(1.0, bw * bh))
        score = (
            a
            * (1.0 + 3.5 * circ)
            * (1.0 + 1.8 * fill)
            * (1.0 + 0.015 * darkness)
            * (1.0 + 3.0 / (1.0 + dist))
        )

        candidates.append(
            {
                "x": cx,
                "y": cy,
                "score": float(score),
                "circ": float(circ),
                "dark": float(darkness),
                "area": float(a),
            }
        )

    if not candidates:
        try:
            circles = cv2.HoughCircles(
                blur,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=max(6, min(roi_w, roi_h) // 6),
                param1=80,
                param2=10,
                minRadius=max(2, int(min(roi_w, roi_h) * 0.02)),
                maxRadius=max(5, int(min(roi_w, roi_h) * 0.22)),
            )
            if circles is not None:
                circles = np.round(circles[0]).astype(int)
                for x, y, r in circles:
                    if x < 0 or y < 0 or x >= roi_w or y >= roi_h:
                        continue

                    dist = math.hypot(float(x) - target[0], float(y) - target[1])
                    if dist > max(roi_w, roi_h) * 0.95:
                        continue

                    rr = max(2, int(r))
                    cmask = np.zeros_like(roi_gray, dtype=np.uint8)
                    cv2.circle(cmask, (int(x), int(y)), rr, 255, thickness=-1)
                    darkness = 255.0 - cv2.mean(roi_gray, mask=cmask)[0]
                    if darkness < MARKER_MIN_DARKNESS:
                        continue

                    score = (
                        (rr * rr * np.pi)
                        * (1.0 + 0.02 * darkness)
                        * (1.0 + 3.0 / (1.0 + dist))
                    )
                    candidates.append(
                        {
                            "x": float(x),
                            "y": float(y),
                            "score": float(score),
                            "circ": 1.0,
                            "dark": float(darkness),
                            "area": float(rr * rr * np.pi),
                        }
                    )
        except cv2.error:
            pass

    if not candidates:
        return None

    return max(candidates, key=lambda d: d["score"])


def detect_alignment_markers(bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    Detecta 4 marcadores pequeños y redondos/cuadrados en las esquinas.
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    board_mask = board_mask_from_markers(None, w, h)
    bullseye = detect_bullseye_center(gray, board_mask=board_mask)

    center_x = bullseye[0] if bullseye is not None else (w / 2.0)
    center_y = bullseye[1] if bullseye is not None else (h / 2.0)

    roi_w = max(60, int(w * MARKER_SEARCH_RATIO))
    roi_h = max(60, int(h * MARKER_SEARCH_RATIO))

    rois = {
        "tl": (0, 0, roi_w, roi_h),
        "tr": (max(0, w - roi_w), 0, roi_w, roi_h),
        "br": (max(0, w - roi_w), max(0, h - roi_h), roi_w, roi_h),
        "bl": (0, max(0, h - roi_h), roi_w, roi_h),
    }

    selected = []

    for name, (x0, y0, rw, rh) in rois.items():
        x1 = min(w, x0 + rw)
        y1 = min(h, y0 + rh)
        roi = gray[y0:y1, x0:x1]

        best = _best_marker_candidate_in_roi(roi, name)
        if best is None:
            continue

        selected.append(
            {
                "x": float(x0) + float(best["x"]),
                "y": float(y0) + float(best["y"]),
                "score": float(best["score"]),
            }
        )

    if len(selected) < 4:
        roi_w2 = max(80, int(w * 0.42))
        roi_h2 = max(80, int(h * 0.42))
        rois2 = {
            "tl": (0, 0, roi_w2, roi_h2),
            "tr": (max(0, w - roi_w2), 0, roi_w2, roi_h2),
            "br": (max(0, w - roi_w2), max(0, h - roi_h2), roi_w2, roi_h2),
            "bl": (0, max(0, h - roi_h2), roi_w2, roi_h2),
        }

        selected2 = []
        for name, (x0, y0, rw, rh) in rois2.items():
            x1 = min(w, x0 + rw)
            y1 = min(h, y0 + rh)
            roi = gray[y0:y1, x0:x1]

            best = _best_marker_candidate_in_roi(roi, name)
            if best is None:
                continue

            selected2.append(
                {
                    "x": float(x0) + float(best["x"]),
                    "y": float(y0) + float(best["y"]),
                    "score": float(best["score"]),
                }
            )

        if len(selected2) > len(selected):
            selected = selected2

    if len(selected) < 4:
        return None

    quadrants: Dict[str, List[Dict[str, float]]] = {"tl": [], "tr": [], "br": [], "bl": []}
    for c in selected:
        if c["x"] <= center_x and c["y"] <= center_y:
            quadrants["tl"].append(c)
        elif c["x"] > center_x and c["y"] <= center_y:
            quadrants["tr"].append(c)
        elif c["x"] > center_x and c["y"] > center_y:
            quadrants["br"].append(c)
        else:
            quadrants["bl"].append(c)

    ordered = []
    for key in ("tl", "tr", "br", "bl"):
        if quadrants[key]:
            ordered.append(max(quadrants[key], key=lambda d: d["score"]))

    if len(ordered) < 4:
        return None

    pts = np.array([[c["x"], c["y"]] for c in ordered], dtype=np.float32)
    return order_points(pts)


def project_reference_point_to_target(
    x: float,
    y: float,
    ref_w: int,
    ref_h: int,
    ref_markers: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Proyecta un punto de la referencia a la diana SVG.
    Si hay marcadores, usa homografía.
    """
    if ref_markers is not None and len(ref_markers) == 4:
        try:
            H = cv2.getPerspectiveTransform(
                ref_markers.astype(np.float32),
                TARGET_MARKER_POINTS.astype(np.float32),
            )
            pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
            mapped = cv2.perspectiveTransform(pt, H)[0, 0]
            tx = float(mapped[0])
            ty = float(mapped[1])
            return (
                max(0.0, min(float(TARGET_BASE_SIZE), tx)),
                max(0.0, min(float(TARGET_BASE_SIZE), ty)),
            )
        except cv2.error:
            pass

    tx = (float(x) / max(1.0, float(ref_w))) * TARGET_BASE_SIZE
    ty = (float(y) / max(1.0, float(ref_h))) * TARGET_BASE_SIZE
    return (
        max(0.0, min(float(TARGET_BASE_SIZE), tx)),
        max(0.0, min(float(TARGET_BASE_SIZE), ty)),
    )


def target_coords_to_pct(tx: float, ty: float) -> Tuple[float, float]:
    return (tx / TARGET_BASE_SIZE) * 100.0, (ty / TARGET_BASE_SIZE) * 100.0


def align_to_reference(
    reference_bgr: np.ndarray,
    current_bgr: np.ndarray,
    reference_markers: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    ref_gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    cur_gray = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2GRAY)

    h, w = ref_gray.shape[:2]
    aligned = cur_gray.copy()
    current_markers = None

    try:
        if reference_markers is None:
            reference_markers = detect_alignment_markers(reference_bgr)

        current_markers = detect_alignment_markers(current_bgr)
        ref_center = detect_bullseye_center(ref_gray)
        cur_center = detect_bullseye_center(cur_gray)

        if reference_markers is not None and current_markers is not None:
            src_pts = current_markers.astype(np.float32)
            dst_pts = reference_markers.astype(np.float32)

            if ref_center is not None and cur_center is not None:
                src_pts = np.vstack([src_pts, np.array([[cur_center[0], cur_center[1]]], dtype=np.float32)])
                dst_pts = np.vstack([dst_pts, np.array([[ref_center[0], ref_center[1]]], dtype=np.float32)])

                H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.5)
            else:
                H = cv2.getPerspectiveTransform(src_pts[:4], dst_pts[:4])

            if H is not None:
                aligned = cv2.warpPerspective(
                    cur_gray,
                    H,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                return ref_gray, aligned, current_markers
    except cv2.error:
        pass

    try:
        if cur_gray.shape[:2] != ref_gray.shape[:2]:
            cur_gray = cv2.resize(cur_gray, (w, h), interpolation=cv2.INTER_AREA)

        orb = cv2.ORB_create(
            nfeatures=4000,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,
            fastThreshold=7,
        )
        kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)
        kp_cur, des_cur = orb.detectAndCompute(cur_gray, None)

        if (
            des_ref is not None
            and des_cur is not None
            and len(kp_ref) >= 8
            and len(kp_cur) >= 8
        ):
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            raw = matcher.knnMatch(des_cur, des_ref, k=2)

            good = []
            for pair in raw:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good.append(m)

            if len(good) >= 10:
                src = np.float32([kp_cur[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

                H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                if H is not None:
                    aligned = cv2.warpPerspective(
                        cur_gray,
                        H,
                        (w, h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
    except cv2.error:
        pass

    try:
        ref_f = cv2.GaussianBlur(ref_gray, (5, 5), 0).astype(np.float32) / 255.0
        aln_f = cv2.GaussianBlur(aligned, (5, 5), 0).astype(np.float32) / 255.0

        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1e-5)
        cv2.findTransformECC(
            ref_f,
            aln_f,
            warp,
            cv2.MOTION_AFFINE,
            criteria,
            None,
            1,
        )
        aligned = cv2.warpAffine(
            aligned,
            warp,
            (w, h),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except cv2.error:
        pass

    return ref_gray, aligned, current_markers


def is_far_enough(candidate_xy: Tuple[float, float], existing_hits: List[Dict[str, Any]], min_dist_px: int) -> bool:
    cx, cy = candidate_xy
    for h in existing_hits:
        dx = cx - h["x"]
        dy = cy - h["y"]
        if (dx * dx + dy * dy) ** 0.5 < min_dist_px:
            return False
    return True


def detect_hits(
    reference_gray: np.ndarray,
    aligned_gray: np.ndarray,
    existing_hits: List[Dict[str, Any]],
    board_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    h, w = reference_gray.shape[:2]
    area = float(h * w)

    if board_mask is None:
        board_mask = np.ones((h, w), dtype=np.uint8) * 255

    if board_mask.shape[:2] != (h, w):
        board_mask = cv2.resize(board_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    if cv2.countNonZero(board_mask) == 0:
        return []

    dist_map = cv2.distanceTransform(board_mask, cv2.DIST_L2, 5)

    diff = _multi_scale_dark_response(reference_gray, aligned_gray, board_mask)

    valid = diff[board_mask > 0]
    valid = valid[valid > 0]

    if valid.size < 12:
        return []

    mean_val = float(valid.mean())
    std_val = float(valid.std())
    q90 = float(np.percentile(valid, 90))
    q97 = float(np.percentile(valid, 97))

    thr_val = int(max(16.0, min(86.0, max(mean_val + (2.0 + HIT_DARKNESS_ZSCORE) * std_val, q90 * 0.86, q97 * 0.58))))

    _, th = cv2.threshold(diff, thr_val, 255, cv2.THRESH_BINARY)
    th = cv2.bitwise_and(th, th, mask=board_mask)

    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel3, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel5, iterations=2)

    contours = find_contours(th)
    if not contours:
        return []

    board_area = float(cv2.countNonZero(board_mask))
    min_area = max(MIN_HIT_AREA_PX, int(board_area * 0.000012))
    max_area = max(min_area + 1, int(board_area * 0.003))

    candidates = []

    for c in contours:
        a = cv2.contourArea(c)
        if a < min_area or a > max_area:
            continue

        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue

        circ = 4.0 * np.pi * a / (peri * peri + 1e-6)
        if circ < 0.18:
            continue

        x, y, bw, bh = cv2.boundingRect(c)
        if bw <= 0 or bh <= 0:
            continue

        compactness = a / float(max(1.0, bw * bh))
        if compactness < 0.25:
            continue

        M = cv2.moments(c)
        if M["m00"] == 0:
            continue

        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])

        ix = int(min(max(round(cx), 0), w - 1))
        iy = int(min(max(round(cy), 0), h - 1))

        if board_mask[iy, ix] == 0:
            continue

        if dist_map[iy, ix] < BOARD_EDGE_REJECT_PX:
            continue

        comp_mask = np.zeros_like(reference_gray, dtype=np.uint8)
        cv2.drawContours(comp_mask, [c], -1, 255, thickness=-1)
        comp_mask = cv2.bitwise_and(comp_mask, board_mask)

        if cv2.countNonZero(comp_mask) == 0:
            continue

        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        ring_mask = cv2.dilate(comp_mask, ring_kernel, iterations=1)
        ring_mask = cv2.subtract(ring_mask, comp_mask)
        ring_mask = cv2.bitwise_and(ring_mask, board_mask)

        if cv2.countNonZero(ring_mask) < 10:
            continue

        ref_inner = cv2.mean(reference_gray, mask=comp_mask)[0]
        cur_inner = cv2.mean(aligned_gray, mask=comp_mask)[0]
        ref_ring = cv2.mean(reference_gray, mask=ring_mask)[0]
        cur_ring = cv2.mean(aligned_gray, mask=ring_mask)[0]

        delta_inner = ref_inner - cur_inner
        delta_ring = ref_ring - cur_ring
        local_contrast = cur_ring - cur_inner

        if delta_inner < MIN_HIT_DARKNESS_DELTA:
            continue

        if delta_inner < (delta_ring + 1.5):
            continue

        if local_contrast < 3.0:
            continue

        dark_map = diff
        dark_map = cv2.bitwise_and(dark_map, dark_map, mask=board_mask)
        roi_mean = cv2.mean(dark_map, mask=comp_mask)[0]

        score = (
            a
            * (1.0 + 3.0 * circ)
            * (1.0 + 2.0 * compactness)
            * (1.0 + 0.15 * delta_inner)
            * (1.0 + 0.12 * local_contrast)
            * (1.0 + 0.02 * roi_mean)
            * (1.0 + 0.20 * max(0.0, delta_inner - delta_ring))
        )

        if score < HIT_MIN_SCORE:
            continue

        candidates.append(
            {
                "x": cx,
                "y": cy,
                "score": float(score),
                "area": float(a),
                "circ": float(circ),
                "dark": float(delta_inner),
            }
        )

    if not candidates:
        return []

    candidates.sort(key=lambda d: d["score"], reverse=True)

    new_hits = []
    for cand in candidates:
        if is_far_enough((cand["x"], cand["y"]), existing_hits + new_hits, MIN_HIT_DISTANCE_PX):
            new_hits.append(cand)

    return new_hits


def score_hit(x: float, y: float, w: int, h: int) -> tuple[int, str]:
    cx = w / 2.0
    cy = h / 2.0
    d = math.hypot(x - cx, y - cy)

    scale = min(w, h) / float(TARGET_BASE_SIZE)

    bands = [
        (35 * scale, 10, "10"),
        (70 * scale, 9, "9"),
        (110 * scale, 8, "8"),
        (160 * scale, 7, "7"),
        (220 * scale, 6, "6"),
        (280 * scale, 5, "5"),
        (340 * scale, 4, "4"),
        (400 * scale, 3, "3"),
        (480 * scale, 2, "2"),
        (560 * scale, 1, "1"),
    ]

    for radius, points, zone in bands:
        if d <= radius:
            return points, zone

    return 0, "0"


def process_uploaded_frame(sid: str, frame_bytes: bytes, calibrate: bool = False):
    state = get_session(sid)

    img = decode_frame(frame_bytes)
    if img is None:
        return False, "No se pudo leer el frame"

    img = fit_max_side(img, PROCESS_MAX_SIDE)
    now = time.time()

    cur_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    current_markers = detect_alignment_markers(img)

    with sessions_lock:
        state.last_frame = img
        state.last_frame_ts = now
        state.last_markers = current_markers

    if calibrate:
        with sessions_lock:
            state.reference = img.copy()
            state.reference_ts = now
            state.reference_markers = current_markers

            state.calibration_frame = img.copy()
            state.calibration_ts = now
            state.calibration_markers = current_markers

            state.manual_reference_markers = None

            state.hits = []

            state.result = {
                "found": False,
                "hits": [],
                "markers": markers_to_pct(current_markers, img.shape[1], img.shape[0]) if current_markers is not None else [],
                "manual_markers": [],
                "zone_summary": {str(i): 0 for i in range(1, 11)},
                "total_points": 0,
                "message": (
                    "Calibración guardada y enviada a la vista."
                    if current_markers is not None
                    else "Calibración guardada, pero no se detectaron bien los marcadores. Puedes ajustarlos manualmente en la vista."
                ),
                "aligned_size": [int(img.shape[1]), int(img.shape[0])],
                "reference_size": [int(img.shape[1]), int(img.shape[0])],
                "target_size": [TARGET_BASE_SIZE, TARGET_BASE_SIZE],
                "calibration_ready": True,
                "calibration_ts": now,
                "manual_markers_ready": False,
            }
        return True, "Calibración guardada"

    if state.reference is None:
        with sessions_lock:
            state.result = {
                "found": False,
                "hits": [],
                "message": "Sin referencia. Pulsa Calibrar referencia.",
                "markers": markers_to_pct(current_markers, img.shape[1], img.shape[0]) if current_markers is not None else [],
                "manual_markers": [],
                "zone_summary": {str(i): 0 for i in range(1, 11)},
                "total_points": 0,
                "aligned_size": [int(img.shape[1]), int(img.shape[0])],
                "reference_size": None,
                "target_size": [TARGET_BASE_SIZE, TARGET_BASE_SIZE],
                "calibration_ready": False,
                "calibration_ts": None,
                "manual_markers_ready": False,
            }
        return True, "Sin referencia. Pulsa Calibrar referencia."

    ref_markers = state.manual_reference_markers if state.manual_reference_markers is not None else state.reference_markers
    ref_gray, aligned_gray, cur_markers = align_to_reference(state.reference, img, ref_markers)
    ref_mask = board_mask_from_markers(ref_markers, ref_gray.shape[1], ref_gray.shape[0])
    new_hits = detect_hits(ref_gray, aligned_gray, state.hits, board_mask=ref_mask)

    with sessions_lock:
        ref_h, ref_w = ref_gray.shape[:2]

        for h in new_hits:
            points, zone = score_hit(h["x"], h["y"], ref_w, ref_h)
            tx, ty = project_reference_point_to_target(
                h["x"],
                h["y"],
                ref_w,
                ref_h,
                ref_markers,
            )
            tx_pct, ty_pct = target_coords_to_pct(tx, ty)

            state.hits.append(
                {
                    "x": h["x"],
                    "y": h["y"],
                    "score": h["score"],
                    "ts": now,
                    "area": h["area"],
                    "circ": h["circ"],
                    "dark": h["dark"],
                    "points": points,
                    "zone": zone,
                    "x_ref_pct": (h["x"] / ref_w) * 100.0,
                    "y_ref_pct": (h["y"] / ref_h) * 100.0,
                    "x_svg_pct": tx_pct,
                    "y_svg_pct": ty_pct,
                }
            )

        total_points = sum(int(h.get("points", 0)) for h in state.hits)

        zone_summary = {str(i): 0 for i in range(1, 11)}
        for hit in state.hits:
            z = str(hit.get("zone", "0"))
            if z in zone_summary:
                zone_summary[z] += 1

        state.result = {
            "found": len(new_hits) > 0,
            "hits": list(state.hits),
            "markers": markers_to_pct(current_markers, img.shape[1], img.shape[0]) if current_markers is not None else [],
            "manual_markers": markers_to_pct(state.manual_reference_markers, ref_w, ref_h) if state.manual_reference_markers is not None else [],
            "zone_summary": zone_summary,
            "total_points": total_points,
            "message": (
                f"{len(new_hits)} nuevo(s) impacto(s) detectado(s)"
                if new_hits
                else "Referencia lista. Esperando impacto…"
            ),
            "aligned_size": [int(ref_w), int(ref_h)],
            "reference_size": [int(ref_w), int(ref_h)],
            "target_size": [TARGET_BASE_SIZE, TARGET_BASE_SIZE],
            "calibration_ready": state.calibration_frame is not None,
            "calibration_ts": state.calibration_ts,
            "manual_markers_ready": state.manual_reference_markers is not None,
        }

    return True, state.result["message"]


def _save_upload_to_path(file_storage, dest_path: Path):
    dest_path.write_bytes(file_storage.read())


def _validate_tls(certfile: Path, keyfile: Path):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(certfile), keyfile=str(keyfile))
    return ctx


def _handle_tls_upload(cert_fs, key_fs, chain_fs=None):
    cert_tmp = TLS_DIR / "_upload_cert.pem"
    key_tmp = TLS_DIR / "_upload_key.pem"
    chain_tmp = TLS_DIR / "_upload_chain.pem"
    fullchain_tmp = TLS_DIR / "_upload_fullchain.pem"

    try:
        _save_upload_to_path(cert_fs, cert_tmp)
        _save_upload_to_path(key_fs, key_tmp)

        if chain_fs and getattr(chain_fs, "filename", ""):
            _save_upload_to_path(chain_fs, chain_tmp)
            fullchain_tmp.write_bytes(cert_tmp.read_bytes() + b"\n" + chain_tmp.read_bytes())
        else:
            fullchain_tmp.write_bytes(cert_tmp.read_bytes())

        _validate_tls(fullchain_tmp, key_tmp)

        CERT_PATH.write_bytes(fullchain_tmp.read_bytes())
        KEY_PATH.write_bytes(key_tmp.read_bytes())

        return (
            "Certificados guardados y validados correctamente. Reinicia la app o recárgala para usar HTTPS.",
            "ok",
        )
    finally:
        for p in (cert_tmp, key_tmp, chain_tmp, fullchain_tmp):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


def get_ssl_context():
    if CERT_PATH.exists() and KEY_PATH.exists():
        return (str(CERT_PATH), str(KEY_PATH))
    return None


INDEX_PAGE = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Detector de impactos</title>
  <style>
    body{
      margin:0; min-height:100vh; display:grid; place-items:center;
      font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;
      background:linear-gradient(135deg,#f7f7fb,#ecf4ff);
      color:#111827;
    }
    .card{
      width:min(92vw,760px);
      background:rgba(255,255,255,.92);
      border:1px solid rgba(0,0,0,.08);
      border-radius:24px;
      box-shadow:0 18px 48px rgba(0,0,0,.08);
      padding:28px;
    }
    h1{margin:0 0 12px;font-size:clamp(28px,4vw,44px)}
    p{line-height:1.5}
    .btn{
      border:none; border-radius:16px; padding:14px 18px; font-weight:800;
      background:#111827; color:#fff; cursor:pointer; font-size:16px;
    }
    .small{opacity:.75;font-size:.95rem}
    code{background:#eef2f7;padding:2px 6px;border-radius:8px}
    a{color:#2563eb}
  </style>
</head>
<body>
  <div class="card">
    <h1>Detector de impactos 🎯</h1>
    <p>Crea una sesión, abre el host en el móvil y la vista en pantalla. El sistema alinea frames usando marcadores de esquina y compara contra una referencia limpia.</p>
    <form method="post" action="/new">
      <button class="btn" type="submit">Generar sesión</button>
    </form>
    <p class="small">La cámara del móvil suele exigir <strong>HTTPS</strong> o <strong>localhost</strong>.</p>
    <p class="small"><a href="/tls">Subir certificados TLS</a></p>
  </div>
</body>
</html>
"""

SESSION_PAGE = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sesión {{ sid }}</title>
  <style>
    body{
      margin:0; min-height:100vh; display:grid; place-items:center;
      background:#0b1020; color:#e5e7eb;
      font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;
    }
    .card{
      width:min(92vw,780px);
      background:rgba(17,24,39,.88);
      border:1px solid rgba(255,255,255,.08);
      border-radius:24px;
      box-shadow:0 18px 50px rgba(0,0,0,.28);
      padding:28px;
    }
    h1{margin:0 0 10px;font-size:clamp(26px,4vw,40px)}
    .row{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
    .btn{
      display:inline-block; text-decoration:none; border:none; cursor:pointer;
      padding:12px 16px; border-radius:14px; font-weight:800; font-size:15px;
      background:#e5e7eb; color:#0b1020;
    }
    .btn.primary{background:#7dd3fc}
    .btn.green{background:#86efac}
    code{
      display:block; margin:10px 0 0; padding:12px; border-radius:14px;
      background:#111827; color:#f3f4f6; overflow:auto
    }
    .small{opacity:.82;line-height:1.5}
  </style>
</head>
<body>
  <div class="card">
    <h1>Sesión creada ✅</h1>
    <div class="small">ID:</div>
    <code>{{ sid }}</code>
    <div class="row">
      <a class="btn primary" href="{{ host_url }}" target="_blank">Abrir host (móvil)</a>
      <a class="btn green" href="{{ view_url }}" target="_blank">Abrir vista</a>
      <a class="btn" href="/">Crear otra</a>
    </div>
    <p class="small">En el móvil: abre el host, apunta a la diana y pulsa <strong>Calibrar referencia</strong> con la diana limpia.</p>
  </div>
</body>
</html>
"""

HOST_PAGE = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <title>Host {{ sid }}</title>
  <style>
    :root{
      --bg:#f8fafc; --card:#fff; --ink:#111827; --muted:#6b7280; --line:#e5e7eb;
      --btn:#111827; --blue:#2563eb; --green:#16a34a;
    }
    body{
      margin:0;background:var(--bg);color:var(--ink);
      font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;
    }
    .wrap{max-width:1020px;margin:0 auto;padding:14px}
    .card{
      background:var(--card); border:1px solid var(--line); border-radius:20px;
      box-shadow:0 10px 28px rgba(15,23,42,.07); padding:14px; margin-bottom:14px;
    }
    h1{margin:0 0 8px;font-size:28px}
    p{margin:8px 0;line-height:1.45;color:var(--muted)}
    .row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:12px}
    .btn{
      appearance:none;border:none;border-radius:14px;padding:12px 16px;font-size:15px;
      font-weight:800;color:#fff;background:var(--btn);cursor:pointer
    }
    .btn.blue{background:var(--blue)}
    .btn.green{background:var(--green)}
    .btn.gray{background:#374151}
    .camera-select{
      min-width: 260px;
      flex: 1 1 260px;
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 12px 14px;
      font-weight: 700;
      background: #fff;
      color: #111827;
    }
    .video-wrap{
      position:relative;
      width:100%;
    }
    video{
      width:100%; border-radius:16px; background:#000; aspect-ratio: 16 / 9;
      object-fit:cover; display:block;
    }
    .overlay-hint{
      position:absolute; inset:0; pointer-events:none;
      border-radius:16px;
      box-shadow: inset 0 0 0 2px rgba(255,255,255,.25);
    }
    .cross{
      position:absolute; left:50%; top:50%; width:42px; height:42px;
      transform:translate(-50%,-50%); pointer-events:none; opacity:.75;
    }
    .cross:before,.cross:after{
      content:""; position:absolute; left:50%; top:50%; width:42px; height:3px;
      background:rgba(125,211,252,.95); border-radius:3px; transform-origin:center;
    }
    .cross:before{transform:translate(-50%,-50%) rotate(45deg)}
    .cross:after{transform:translate(-50%,-50%) rotate(-45deg)}
    #markerBox,#manualBox{
      position:absolute;
      inset:0;
      width:100%;
      height:100%;
      pointer-events:none;
      overflow:visible;
    }
    #markerPoly{
      fill:rgba(0,0,0,0);
      stroke:#22c55e;
      stroke-width:0.8;
      stroke-linejoin:round;
      stroke-linecap:round;
      stroke-dasharray:2.5 1.5;
      filter: drop-shadow(0 0 2px rgba(34,197,94,.35));
    }
    #markerDots circle{
      filter: drop-shadow(0 0 2px rgba(34,197,94,.35));
    }
    #manualPoly{
      fill:rgba(0,0,0,0);
      stroke:#2563eb;
      stroke-width:1;
      stroke-linejoin:round;
      stroke-linecap:round;
      stroke-dasharray:3 2;
      filter: drop-shadow(0 0 2px rgba(37,99,235,.35));
    }
    #manualDots circle{
      filter: drop-shadow(0 0 2px rgba(37,99,235,.35));
    }
    .manualLock{
      position:absolute;
      inset:12px 12px auto auto;
      z-index:8;
      padding:6px 10px;
      border-radius:999px;
      background:rgba(17,24,39,.86);
      color:#fff;
      font-size:12px;
      font-weight:800;
      display:none;
    }
    .manualShade{
      position:absolute;
      inset:0;
      background:rgba(15,23,42,.14);
      backdrop-filter: blur(0.5px);
      border-radius:16px;
      display:none;
      z-index:6;
      pointer-events:none;
    }
    .status{
      padding:10px 12px;background:#f9fafb;border:1px solid var(--line);border-radius:12px;font-size:14px;color:#111827
    }
    .small{font-size:13px;color:var(--muted)}
    code{background:#f3f4f6;padding:2px 6px;border-radius:8px}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Host cámara 📷</h1>
      <p>Preview real de la cámara. Los frames se mandan al servidor para detección.</p>
      <div class="status" id="status">Iniciando cámara…</div>

      <div class="row">
        <select id="cameraSelect" class="camera-select"></select>
        <button class="btn gray" id="refreshCamsBtn" type="button">Actualizar cámaras</button>
      </div>

      <div class="row">
        <button class="btn blue" id="calibrateBtn">Calibrar referencia</button>
        <button class="btn green" id="toggleBtn">Pausar envío</button>
        <button class="btn gray" id="restartBtn">Reiniciar cámara</button>
      </div>

      <p class="small">Sesión: <code>{{ sid }}</code></p>
      <p class="small">Si hay referencias manuales activas, el host las muestra bloqueadas. Al cambiar de cámara se borra la referencia y tendrás que calibrar otra vez.</p>
    </div>

    <div class="card">
      <div class="video-wrap">
        <video id="video" autoplay playsinline muted></video>
        <div class="overlay-hint"></div>
        <div class="cross"></div>
        <div class="manualShade" id="manualShade"></div>
        <div class="manualLock" id="manualLock">REFERENCIA MANUAL ACTIVA</div>
        <svg id="markerBox" viewBox="0 0 100 100" preserveAspectRatio="none">
          <polygon id="markerPoly" points=""></polygon>
          <g id="markerDots"></g>
        </svg>
        <svg id="manualBox" viewBox="0 0 100 100" preserveAspectRatio="none">
          <polygon id="manualPoly" points=""></polygon>
          <g id="manualDots"></g>
        </svg>
      </div>
    </div>
  </div>

<script>
const sid = "{{ sid }}";
const video = document.getElementById("video");
const statusBox = document.getElementById("status");
const calibrateBtn = document.getElementById("calibrateBtn");
const toggleBtn = document.getElementById("toggleBtn");
const restartBtn = document.getElementById("restartBtn");
const refreshCamsBtn = document.getElementById("refreshCamsBtn");
const cameraSelect = document.getElementById("cameraSelect");
const markerPoly = document.getElementById("markerPoly");
const markerDots = document.getElementById("markerDots");
const manualPoly = document.getElementById("manualPoly");
const manualDots = document.getElementById("manualDots");
const manualLock = document.getElementById("manualLock");
const manualShade = document.getElementById("manualShade");

let stream = null;
let running = true;
let sendEnabled = true;
let busy = false;
let lastBlob = null;
let loopToken = 0;
let selectedDeviceId = localStorage.getItem("target_camera_device_id") || "";
const canvas = document.createElement("canvas");

async function sleep(ms){ return new Promise(r => setTimeout(r, ms)); }
function setStatus(t){ statusBox.textContent = t; }

function renderMarkers(markers) {
  markerPoly.setAttribute("points", "");
  markerDots.innerHTML = "";

  if (!Array.isArray(markers) || markers.length === 0) {
    return;
  }

  if (markers.length === 4) {
    const pts = markers.map(m => `${m.x_pct},${m.y_pct}`).join(" ");
    markerPoly.setAttribute("points", pts);
  }

  for (const m of markers) {
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("cx", String(m.x_pct));
    c.setAttribute("cy", String(m.y_pct));
    c.setAttribute("r", "1.8");
    c.setAttribute("fill", "#22c55e");
    c.setAttribute("stroke", "#052e16");
    c.setAttribute("stroke-width", "0.6");
    markerDots.appendChild(c);
  }
}

function renderManual(markers) {
  manualPoly.setAttribute("points", "");
  manualDots.innerHTML = "";

  if (!Array.isArray(markers) || markers.length === 0) {
    manualLock.style.display = "none";
    manualShade.style.display = "none";
    return;
  }

  if (markers.length === 4) {
    const pts = markers.map(m => `${m.x_pct},${m.y_pct}`).join(" ");
    manualPoly.setAttribute("points", pts);
  }

  for (const m of markers) {
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("cx", String(m.x_pct));
    c.setAttribute("cy", String(m.y_pct));
    c.setAttribute("r", "2.0");
    c.setAttribute("fill", "#2563eb");
    c.setAttribute("stroke", "#1e3a8a");
    c.setAttribute("stroke-width", "0.6");
    manualDots.appendChild(c);
  }

  manualLock.style.display = "block";
  manualShade.style.display = "block";
}

async function refreshState() {
  try {
    const res = await fetch("/api/result/" + encodeURIComponent(sid), { cache: "no-store" });
    const data = await res.json();

    if (data && data.message) setStatus(data.message);

    if (Array.isArray(data?.markers)) {
      renderMarkers(data.markers);
    }

    if (Array.isArray(data?.manual_markers)) {
      renderManual(data.manual_markers);
    } else {
      renderManual([]);
    }
  } catch (err) {
    console.error(err);
  }
}

async function refreshCameraList(keepSelected = true) {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter(d => d.kind === "videoinput");

    const prev = selectedDeviceId;
    cameraSelect.innerHTML = "";

    if (!cams.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No hay cámaras detectadas";
      cameraSelect.appendChild(opt);
      return;
    }

    cams.forEach((cam, idx) => {
      const opt = document.createElement("option");
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Cámara ${idx + 1}`;
      cameraSelect.appendChild(opt);
    });

    let wanted = "";
    if (keepSelected && prev && cams.some(c => c.deviceId === prev)) {
      wanted = prev;
    } else if (selectedDeviceId && cams.some(c => c.deviceId === selectedDeviceId)) {
      wanted = selectedDeviceId;
    } else {
      wanted = cams[0].deviceId;
    }

    if (wanted) {
      cameraSelect.value = wanted;
      selectedDeviceId = wanted;
      localStorage.setItem("target_camera_device_id", wanted);
    }
  } catch (err) {
    console.error(err);
  }
}

async function stopCamera() {
  running = false;
  loopToken++;
  if (stream) {
    try {
      stream.getTracks().forEach(t => t.stop());
    } catch {}
    stream = null;
  }
}

async function resetReferenceOnServer() {
  try {
    await fetch("/api/reset_reference/" + encodeURIComponent(sid), {
      method: "POST",
      cache: "no-store"
    });
  } catch (err) {
    console.error(err);
  }
}

async function startCamera(deviceId = "") {
  try {
    await stopCamera();

    setStatus("Pidiendo cámara…");

    const videoConstraints = deviceId
      ? {
          deviceId: { exact: deviceId },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
          frameRate: { ideal: 30, max: 30 }
        }
      : {
          facingMode: { ideal: "environment" },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
          frameRate: { ideal: 30, max: 30 }
        };

    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: videoConstraints
    });

    video.srcObject = stream;
    await video.play();

    const track = stream.getVideoTracks()[0];
    const settings = track ? track.getSettings() : {};
    if (settings.deviceId) {
      selectedDeviceId = settings.deviceId;
      localStorage.setItem("target_camera_device_id", selectedDeviceId);
    }

    await refreshCameraList(true);

    setStatus("Cámara lista. Pulsa Calibrar referencia.");
    running = true;
    const myToken = ++loopToken;
    captureLoop(myToken);
  } catch (err) {
    console.error(err);
    setStatus("No se pudo abrir la cámara: " + err.message);
  }
}

async function changeCamera(deviceId) {
  selectedDeviceId = deviceId || "";
  localStorage.setItem("target_camera_device_id", selectedDeviceId);
  await resetReferenceOnServer();
  await startCamera(selectedDeviceId);
  setStatus("Cámara cambiada. Pulsa Calibrar referencia.");
}

async function canvasToBlob(canvasEl, quality) {
  return await new Promise((resolve) => {
    canvasEl.toBlob((blob) => resolve(blob), "image/jpeg", quality);
  });
}

async function sendFrame(blob, calibrate=false) {
  if (!blob || busy) return null;
  busy = true;
  try {
    const fd = new FormData();
    fd.append("frame", blob, "frame.jpg");
    if (calibrate) fd.append("calibrate", "1");

    const res = await fetch("/api/frame/" + encodeURIComponent(sid), {
      method: "POST",
      body: fd,
      cache: "no-store"
    });
    const data = await res.json();
    if (data && data.message) setStatus(data.message);
    if (data && Array.isArray(data.result?.markers)) {
      renderMarkers(data.result.markers);
    }
    if (data && Array.isArray(data.result?.manual_markers)) {
      renderManual(data.result.manual_markers);
    }
    return data;
  } catch (err) {
    console.error(err);
    setStatus("Error enviando frame: " + err.message);
    return null;
  } finally {
    busy = false;
  }
}

async function captureOnce() {
  if (!sendEnabled || !video.videoWidth || !video.videoHeight || busy) return;

  const w = video.videoWidth;
  const h = video.videoHeight;

  canvas.width = w;
  canvas.height = h;

  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, w, h);

  lastBlob = await canvasToBlob(canvas, 0.90);
  await sendFrame(lastBlob, false);
}

async function captureLoop(token) {
  while (running && token === loopToken) {
    await captureOnce();
    await sleep(160);
  }
}

cameraSelect.addEventListener("change", async () => {
  await changeCamera(cameraSelect.value);
});

refreshCamsBtn.addEventListener("click", async () => {
  await refreshCameraList(true);
});

calibrateBtn.addEventListener("click", async () => {
  if (!lastBlob) {
    setStatus("Aún no hay frame para calibrar.");
    return;
  }
  await sendFrame(lastBlob, true);
});

toggleBtn.addEventListener("click", () => {
  sendEnabled = !sendEnabled;
  toggleBtn.textContent = sendEnabled ? "Pausar envío" : "Reanudar envío";
  setStatus(sendEnabled ? "Envío reanudado" : "Envío pausado");
});

restartBtn.addEventListener("click", async () => {
  await changeCamera(cameraSelect.value || selectedDeviceId || "");
});

async function boot() {
  await startCamera(selectedDeviceId);
  await refreshCameraList(true);
  await refreshState();
}

video.addEventListener("loadedmetadata", () => {
  refreshState();
});

boot();
refreshState();
setInterval(refreshState, 500);
</script>
</body>
</html>
"""

VIEW_PAGE = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Vista {{ sid }}</title>
  <style>
    body{
      margin:0; background:#f8fafc; color:#111827;
      font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;
    }
    .wrap{max-width:1180px;margin:0 auto;padding:14px}
    .card{
      background:#fff;border:1px solid #e5e7eb;border-radius:20px;
      box-shadow:0 10px 28px rgba(15,23,42,.06);
      padding:14px;margin-bottom:14px
    }
    h1{margin:0 0 8px;font-size:28px}
    p{margin:8px 0;line-height:1.45;color:#4b5563}
    .status{
      padding:10px 12px;background:#f9fafb;border:1px solid #e5e7eb;border-radius:12px;font-size:14px;
    }
    .scoreBox{
      padding:10px 12px;
      background:#ecfdf5;
      border:1px solid #bbf7d0;
      border-radius:12px;
      font-size:14px;
      color:#14532d;
      margin-top:8px;
    }
    .toolbar{display:flex;gap:10px;flex-wrap:wrap;margin-top:12px}
    .btn{
      border:none;border-radius:14px;padding:12px 16px;
      font-weight:800; cursor:pointer; background:#111827; color:#fff;
    }
    .btn.blue{background:#2563eb}
    .btn.gray{background:#374151}
    .btn.green{background:#16a34a}
    .small{font-size:13px;color:#6b7280}
    code{background:#f3f4f6;padding:2px 6px;border-radius:8px}
    .legend{display:flex;gap:10px;flex-wrap:wrap;margin-top:8px}
    .dot{display:inline-flex;align-items:center;gap:6px}
    .sw{width:10px;height:10px;border-radius:50%;background:#ef4444;display:inline-block}

    .boards{
      display:grid;
      grid-template-columns: 1fr 1fr;
      gap:14px;
      align-items:start;
      margin-top:12px;
    }
    @media (max-width: 900px){
      .boards{grid-template-columns: 1fr;}
    }

    .panel-title{
      display:flex;
      justify-content:space-between;
      gap:10px;
      align-items:center;
      margin-bottom:10px;
    }
    .panel-title strong{
      font-size:15px;
    }
    .panel-note{
      font-size:12px;
      color:#6b7280;
    }

    .board-wrap{
      width:100%;
      position:relative;
      background:#fff;
      border-radius:18px;
      overflow:hidden;
      border:1px solid #e5e7eb;
      aspect-ratio: 1 / 1;
    }
    .board-wrap.ref{
      background:#fafafa;
      overflow:hidden;
    }
    .board-wrap.target{
      background:#fff;
    }
    .board-wrap.calib{
      background:#f8fafc;
      cursor: crosshair;
    }

    .board{
      position:absolute;
      inset:0;
      width:100%;
      height:100%;
      object-fit:contain;
      user-select:none;
      pointer-events:none;
    }

    .board.ref-base{
      opacity:1;
      filter:brightness(1.02) contrast(.98);
    }
    .board.ref-overlay{
      opacity:.35;
      mix-blend-mode:multiply;
      filter:contrast(1.03) saturate(.95);
    }

    #refHitsLayer, #targetHitsLayer, #calibLayer{
      position:absolute;
      inset:0;
      pointer-events:none;
      z-index:5;
    }

    .hitWrap{
      position:absolute;
      transform:translate(-50%,-50%);
      pointer-events:none;
      display:flex;
      flex-direction:column;
      align-items:center;
      z-index:5;
    }
    .hit{
      position:relative;
      width:16px;
      height:16px;
      filter: drop-shadow(0 0 2px rgba(255,255,255,.95));
    }
    .hit:before,.hit:after{
      content:"";
      position:absolute;
      left:50%;
      top:50%;
      width:16px;
      height:3px;
      border-radius:2px;
      background:#ef4444;
      transform-origin:center;
    }
    .hit:before{transform:translate(-50%,-50%) rotate(45deg)}
    .hit:after{transform:translate(-50%,-50%) rotate(-45deg)}
    .hitLabel{
      margin-top:2px;
      font-size:12px;
      font-weight:800;
      color:#111827;
      text-align:center;
      background:rgba(255,255,255,.85);
      border-radius:999px;
      padding:1px 6px;
      display:inline-block;
    }
    .emptyState{
      position:absolute;
      inset:0;
      display:grid;
      place-items:center;
      color:#6b7280;
      font-size:14px;
      text-align:center;
      padding:18px;
      z-index:2;
      pointer-events:none;
    }

    .calibBadge{
      position:absolute;
      left:10px;
      top:10px;
      z-index:8;
      background:rgba(17,24,39,.84);
      color:#fff;
      padding:6px 10px;
      border-radius:999px;
      font-size:12px;
      font-weight:800;
      backdrop-filter: blur(8px);
    }
    .manualBadge{
      position:absolute;
      right:10px;
      top:10px;
      z-index:8;
      background:rgba(22,163,74,.92);
      color:#fff;
      padding:6px 10px;
      border-radius:999px;
      font-size:12px;
      font-weight:800;
      backdrop-filter: blur(8px);
      display:none;
    }
    .manualHelp{
      font-size:13px;
      color:#065f46;
      margin-top:8px;
      padding:10px 12px;
      border:1px solid #a7f3d0;
      background:#ecfdf5;
      border-radius:12px;
      display:none;
    }

    #manualBox{
      position:absolute;
      inset:0;
      width:100%;
      height:100%;
      pointer-events:none;
      z-index:7;
    }
    #manualPoly{
      fill:rgba(0,0,0,0);
      stroke:#16a34a;
      stroke-width:1;
      stroke-linejoin:round;
      stroke-linecap:round;
      stroke-dasharray:3 2;
      filter: drop-shadow(0 0 2px rgba(22,163,74,.35));
    }
    #manualDots circle{
      filter: drop-shadow(0 0 2px rgba(22,163,74,.35));
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Vista en directo 🎯</h1>
      <p>La referencia se ve en un panel, la diana SVG en otro y la calibración queda aparte. Desde aquí puedes ajustar los 4 puntos manualmente.</p>
      <div class="status" id="status">Cargando…</div>
      <div class="scoreBox" id="scoreBox">Puntos totales: 0</div>
      <div class="toolbar">
        <button class="btn blue" id="clearBtn">Borrar impactos</button>
        <button class="btn" id="exportBtn">Exportar PNG</button>
      </div>
      <div class="legend small">
        <span class="dot"><span class="sw"></span> impacto detectado</span>
      </div>
      <p class="small">Sesión: <code>{{ sid }}</code></p>
    </div>

    <div class="boards">
      <div class="card">
        <div class="panel-title">
          <strong>Referencia de cámara</strong>
          <span class="panel-note">Imagen capturada al calibrar</span>
        </div>
        <div class="board-wrap ref" id="refWrap">
          <img class="board ref-base" id="refImg" src="" alt="Referencia">
          <img class="board ref-overlay" id="refOverlay" src="" alt="Referencia superpuesta" style="display:none;">
          <div id="refHitsLayer"></div>
          <div class="emptyState" id="refEmpty">Aún no hay referencia.<br>Calibra el host con la diana limpia.</div>
        </div>
      </div>

      <div class="card">
        <div class="panel-title">
          <strong>Diana SVG</strong>
          <span class="panel-note">Posición proyectada correcta</span>
        </div>
        <div class="board-wrap target" id="targetWrap">
          <img class="board" id="targetImg" src="/target.svg" alt="Diana">
          <div id="targetHitsLayer"></div>
        </div>
      </div>

      <div class="card" style="grid-column:1 / -1;">
        <div class="panel-title">
          <strong>Calibración</strong>
          <span class="panel-note">Última imagen enviada con el botón de calibrar</span>
        </div>

        <div class="toolbar" style="margin-top:0;">
          <button class="btn green" id="manualBtn">Añadir referencias manualmente</button>
          <button class="btn gray" id="manualClearBtn">Borrar referencias manuales</button>
        </div>

        <div class="manualHelp" id="manualHelp">
          Pulsa 4 veces sobre los puntos de esquina de la imagen. Se guardará el polígono automáticamente.
        </div>

        <div class="board-wrap calib" id="calibWrap">
          <img class="board" id="calibImg" src="" alt="Calibración">
          <div id="calibLayer"></div>
          <div class="calibBadge" id="calibBadge" style="display:none;">CALIBRACIÓN</div>
          <div class="manualBadge" id="manualBadge">MANUAL ACTIVO</div>
          <svg id="manualBox" viewBox="0 0 100 100" preserveAspectRatio="none">
            <polygon id="manualPoly" points=""></polygon>
            <g id="manualDots"></g>
          </svg>
          <div class="emptyState" id="calibEmpty">Sin calibración todavía.</div>
        </div>
      </div>
    </div>

    <div class="card">
      <p class="small" id="debug"></p>
    </div>
  </div>

<script>
const sid = "{{ sid }}";
const statusBox = document.getElementById("status");
const scoreBox = document.getElementById("scoreBox");
const debug = document.getElementById("debug");
const refHitsLayer = document.getElementById("refHitsLayer");
const targetHitsLayer = document.getElementById("targetHitsLayer");
const calibLayer = document.getElementById("calibLayer");
const clearBtn = document.getElementById("clearBtn");
const exportBtn = document.getElementById("exportBtn");
const refImg = document.getElementById("refImg");
const refOverlay = document.getElementById("refOverlay");
const refEmpty = document.getElementById("refEmpty");
const refWrap = document.getElementById("refWrap");
const targetImg = document.getElementById("targetImg");
const targetWrap = document.getElementById("targetWrap");
const calibImg = document.getElementById("calibImg");
const calibWrap = document.getElementById("calibWrap");
const calibEmpty = document.getElementById("calibEmpty");
const calibBadge = document.getElementById("calibBadge");
const manualBadge = document.getElementById("manualBadge");
const manualBtn = document.getElementById("manualBtn");
const manualClearBtn = document.getElementById("manualClearBtn");
const manualHelp = document.getElementById("manualHelp");
const manualPoly = document.getElementById("manualPoly");
const manualDots = document.getElementById("manualDots");

let currentHits = [];
let currentManualMarkers = [];
let manualMode = false;
let manualDraftPoints = [];

function setStatus(t){ statusBox.textContent = t; }

function updateWrapAspectFromImage(img, wrap) {
  if (img.naturalWidth && img.naturalHeight) {
    wrap.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`;
  }
}

function setReferenceBoard(src, ts) {
  if (!src) {
    refImg.removeAttribute("src");
    refOverlay.style.display = "none";
    refEmpty.style.display = "grid";
    refHitsLayer.innerHTML = "";
    return;
  }

  const fullSrc = src + (src.includes("?") ? "&" : "?") + "t=" + (ts || Date.now());
  refImg.src = fullSrc;
  refOverlay.src = fullSrc;
  refOverlay.style.display = "block";
  refEmpty.style.display = "none";
}

function setCalibrationBoard(src, ts) {
  if (!src) {
    calibImg.removeAttribute("src");
    calibEmpty.style.display = "grid";
    calibBadge.style.display = "none";
    calibLayer.innerHTML = "";
    return;
  }

  const fullSrc = src + (src.includes("?") ? "&" : "?") + "t=" + (ts || Date.now());
  calibImg.src = fullSrc;
  calibEmpty.style.display = "none";
  calibBadge.style.display = "block";
}

function renderRefHits(hits) {
  refHitsLayer.innerHTML = "";
  if (!Array.isArray(hits)) return;

  for (const hit of hits) {
    const x = Number(hit.x_ref_pct ?? 0);
    const y = Number(hit.y_ref_pct ?? 0);

    const wrap = document.createElement("div");
    wrap.className = "hitWrap";
    wrap.style.left = x + "%";
    wrap.style.top = y + "%";

    const el = document.createElement("div");
    el.className = "hit";

    const label = document.createElement("div");
    label.className = "hitLabel";
    label.textContent = String(hit.points ?? 0);

    wrap.appendChild(el);
    wrap.appendChild(label);
    refHitsLayer.appendChild(wrap);
  }
}

function renderTargetHits(hits) {
  targetHitsLayer.innerHTML = "";
  if (!Array.isArray(hits)) return;

  for (const hit of hits) {
    const x = Number(hit.x_svg_pct ?? 0);
    const y = Number(hit.y_svg_pct ?? 0);

    const wrap = document.createElement("div");
    wrap.className = "hitWrap";
    wrap.style.left = x + "%";
    wrap.style.top = y + "%";

    const el = document.createElement("div");
    el.className = "hit";

    const label = document.createElement("div");
    label.className = "hitLabel";
    label.textContent = String(hit.points ?? 0);

    wrap.appendChild(el);
    wrap.appendChild(label);
    targetHitsLayer.appendChild(wrap);
  }
}

function renderManualOverlay(markers) {
  manualPoly.setAttribute("points", "");
  manualDots.innerHTML = "";

  if (!Array.isArray(markers) || markers.length === 0) {
    manualBadge.style.display = "none";
    return;
  }

  manualBadge.style.display = "block";

  const pts = markers.map(m => `${m.x_pct},${m.y_pct}`).join(" ");
  manualPoly.setAttribute("points", pts);

  for (const m of markers) {
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("cx", String(m.x_pct));
    c.setAttribute("cy", String(m.y_pct));
    c.setAttribute("r", "1.9");
    c.setAttribute("fill", "#16a34a");
    c.setAttribute("stroke", "#052e16");
    c.setAttribute("stroke-width", "0.6");
    manualDots.appendChild(c);
  }
}

function renderZoneSummary(zoneSummary) {
  if (!zoneSummary) return "";
  const keys = ["10","9","8","7","6","5","4","3","2","1"];
  return keys.map(k => `${k}:${zoneSummary[k] || 0}`).join("  ");
}

function setManualMode(on) {
  manualMode = on;
  if (manualMode) {
    manualHelp.style.display = "block";
    manualBtn.textContent = "Salir del modo manual";
    manualDraftPoints = [];
    renderManualOverlay([]);
    setStatus("Modo manual activo: pulsa 4 veces sobre la imagen de calibración.");
  } else {
    manualHelp.style.display = "none";
    manualBtn.textContent = "Añadir referencias manualmente";
    manualDraftPoints = [];
  }
}

function addManualPointFromEvent(ev) {
  if (!manualMode) return;
  if (!calibImg.src) {
    setStatus("Primero carga una calibración.");
    return;
  }

  const rect = calibWrap.getBoundingClientRect();
  const x = ((ev.clientX - rect.left) / rect.width) * 100.0;
  const y = ((ev.clientY - rect.top) / rect.height) * 100.0;

  if (x < 0 || x > 100 || y < 0 || y > 100) return;
  if (manualDraftPoints.length >= 4) return;

  manualDraftPoints.push({
    x_pct: Math.max(0, Math.min(100, x)),
    y_pct: Math.max(0, Math.min(100, y)),
  });

  renderManualOverlay(manualDraftPoints);
  setStatus(`Punto manual ${manualDraftPoints.length}/4 añadido.`);

  if (manualDraftPoints.length === 4) {
    saveManualMarkers();
  }
}

async function saveManualMarkers() {
  try {
    const res = await fetch("/api/manual_markers/" + encodeURIComponent(sid), {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        markers: manualDraftPoints
      })
    });

    const data = await res.json();
    if (!res.ok || !data.ok) {
      throw new Error(data.message || "No se pudieron guardar los marcadores manuales");
    }

    currentManualMarkers = Array.isArray(data.manual_markers) ? data.manual_markers : manualDraftPoints.slice();
    renderManualOverlay(currentManualMarkers);
    setManualMode(false);
    setStatus(data.message || "Marcadores manuales guardados.");
  } catch (err) {
    console.error(err);
    setStatus("Error guardando marcadores manuales: " + err.message);
    setManualMode(true);
    renderManualOverlay(manualDraftPoints);
  }
}

async function clearManualMarkers() {
  try {
    const res = await fetch("/api/manual_markers/" + encodeURIComponent(sid) + "/clear", {
      method: "POST"
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      throw new Error(data.message || "No se pudieron borrar los marcadores manuales");
    }

    currentManualMarkers = [];
    manualDraftPoints = [];
    renderManualOverlay([]);
    setManualMode(false);
    setStatus(data.message || "Marcadores manuales borrados.");
  } catch (err) {
    console.error(err);
    setStatus("Error borrando marcadores manuales: " + err.message);
  }
}

async function refresh() {
  try {
    const res = await fetch("/api/result/" + encodeURIComponent(sid), {cache:"no-store"});
    const data = await res.json();

    if (data.message) setStatus(data.message);

    if (data.reference_ready) {
      setReferenceBoard("/api/reference/" + encodeURIComponent(sid) + ".jpg", data.reference_ts || Date.now());
    } else {
      setReferenceBoard(null);
    }

    if (data.calibration_ready) {
      setCalibrationBoard("/api/calibration/" + encodeURIComponent(sid) + ".jpg", data.calibration_ts || Date.now());
    } else {
      setCalibrationBoard(null);
    }

    currentManualMarkers = Array.isArray(data.manual_markers) ? data.manual_markers : [];
    if (!manualMode) renderManualOverlay(currentManualMarkers);

    currentHits = Array.isArray(data.hits) ? data.hits : [];
    renderRefHits(currentHits);
    renderTargetHits(currentHits);

    const totalPoints = Number(data.total_points || 0);
    scoreBox.textContent = "Puntos totales: " + totalPoints;

    const zoneSummary = renderZoneSummary(data.zone_summary || {});
    if (currentHits.length) {
      const last = currentHits[currentHits.length - 1];
      debug.innerHTML =
        "Impactos: " + currentHits.length +
        " | Puntos totales: <strong>" + totalPoints + "</strong>" +
        " | último: " + (last.points ?? 0) + " pts" +
        " | zona: " + (last.zone ?? "-") +
        "<br>" + zoneSummary +
        "<br>Referencia X: " + Number(last.x_ref_pct ?? 0).toFixed(2) + "%" +
        " | Y: " + Number(last.y_ref_pct ?? 0).toFixed(2) + "%" +
        "<br>Diana SVG X: " + Number(last.x_svg_pct ?? 0).toFixed(2) + "%" +
        " | Y: " + Number(last.y_svg_pct ?? 0).toFixed(2) + "%";
    } else {
      debug.textContent = zoneSummary || "Sin impactos detectados todavía.";
    }
  } catch (err) {
    console.error(err);
    setStatus("Error leyendo estado: " + err.message);
  }
}

async function clearHits() {
  try {
    await fetch("/api/clear/" + encodeURIComponent(sid), { method: "POST" });
    currentHits = [];
    renderRefHits(currentHits);
    renderTargetHits(currentHits);
    setStatus("Impactos borrados.");
    scoreBox.textContent = "Puntos totales: 0";
    debug.textContent = "Sin impactos detectados todavía.";
  } catch (err) {
    console.error(err);
    setStatus("Error borrando impactos: " + err.message);
  }
}

async function exportPNG() {
  const canvas = document.createElement("canvas");
  canvas.width = targetImg.naturalWidth || 1200;
  canvas.height = targetImg.naturalHeight || 1200;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const target = new Image();
  target.src = targetImg.src;
  await new Promise((resolve, reject) => {
    target.onload = resolve;
    target.onerror = reject;
  });
  ctx.drawImage(target, 0, 0, canvas.width, canvas.height);

  ctx.lineWidth = 8;
  ctx.strokeStyle = "#ef4444";

  for (const hit of currentHits) {
    const x = (Number(hit.x_svg_pct ?? 0) / 100.0) * canvas.width;
    const y = (Number(hit.y_svg_pct ?? 0) / 100.0) * canvas.height;
    const size = 14;

    ctx.beginPath();
    ctx.moveTo(x - size, y - size);
    ctx.lineTo(x + size, y + size);
    ctx.moveTo(x + size, y - size);
    ctx.lineTo(x - size, y + size);
    ctx.stroke();
  }

  const a = document.createElement("a");
  a.download = "diana_" + sid + ".png";
  a.href = canvas.toDataURL("image/png");
  a.click();
}

clearBtn.addEventListener("click", clearHits);
exportBtn.addEventListener("click", exportPNG);
manualBtn.addEventListener("click", () => setManualMode(!manualMode));
manualClearBtn.addEventListener("click", clearManualMarkers);
calibWrap.addEventListener("click", addManualPointFromEvent);

refImg.addEventListener("load", () => {
  updateWrapAspectFromImage(refImg, refWrap);
  updateWrapAspectFromImage(refOverlay, refWrap);
});

targetImg.addEventListener("load", () => {
  updateWrapAspectFromImage(targetImg, targetWrap);
});

calibImg.addEventListener("load", () => {
  updateWrapAspectFromImage(calibImg, calibWrap);
});

refresh();
setInterval(refresh, 120);
</script>
</body>
</html>
"""

TARGET_SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg width="1200" height="1200" viewBox="0 0 1200 1200" xmlns="http://www.w3.org/2000/svg">
  <rect width="1200" height="1200" fill="#ffffff"/>

  <circle cx="85" cy="85" r="48" fill="#000000"/>
  <circle cx="1115" cy="85" r="48" fill="#000000"/>
  <circle cx="85" cy="1115" r="48" fill="#000000"/>
  <circle cx="1115" cy="1115" r="48" fill="#000000"/>

  <circle cx="600" cy="600" r="560" fill="none" stroke="#c8c8c8" stroke-width="3"/>
  <circle cx="600" cy="600" r="500" fill="none" stroke="#c8c8c8" stroke-width="3"/>
  <circle cx="600" cy="600" r="440" fill="none" stroke="#c8c8c8" stroke-width="3"/>
  <circle cx="600" cy="600" r="380" fill="none" stroke="#c8c8c8" stroke-width="3"/>
  <circle cx="600" cy="600" r="320" fill="none" stroke="#c8c8c8" stroke-width="3"/>
  <circle cx="600" cy="600" r="260" fill="none" stroke="#c8c8c8" stroke-width="3"/>
  <circle cx="600" cy="600" r="200" fill="none" stroke="#c8c8c8" stroke-width="3"/>

  <circle cx="600" cy="600" r="165" fill="#000000"/>
  <circle cx="600" cy="600" r="130" fill="none" stroke="#f2f2f2" stroke-width="3"/>
  <circle cx="600" cy="600" r="100" fill="none" stroke="#f2f2f2" stroke-width="3"/>
  <circle cx="600" cy="600" r="70" fill="none" stroke="#f2f2f2" stroke-width="3"/>
  <circle cx="600" cy="600" r="35" fill="none" stroke="#f2f2f2" stroke-width="3"/>
  <circle cx="600" cy="600" r="14" fill="#ffffff"/>

  <line x1="600" y1="40" x2="600" y2="1160" stroke="#e6e6e6" stroke-width="2"/>
  <line x1="40" y1="600" x2="1160" y2="600" stroke="#e6e6e6" stroke-width="2"/>

  <g font-family="Arial, Helvetica, sans-serif" font-size="30" fill="#666666" text-anchor="middle">
    <text x="600" y="72">1</text>
    <text x="600" y="132">2</text>
    <text x="600" y="192">3</text>
    <text x="600" y="252">4</text>
    <text x="600" y="312">5</text>
    <text x="600" y="372">6</text>
    <text x="600" y="432" fill="#ffffff">7</text>
    <text x="600" y="492" fill="#ffffff">8</text>
    <text x="600" y="552" fill="#ffffff">9</text>

    <text x="600" y="648" fill="#ffffff">9</text>
    <text x="600" y="708" fill="#ffffff">8</text>
    <text x="600" y="768" fill="#ffffff">7</text>
    <text x="600" y="828">6</text>
    <text x="600" y="888">5</text>
    <text x="600" y="948">4</text>
    <text x="600" y="1008">3</text>
    <text x="600" y="1068">2</text>
    <text x="600" y="1128">1</text>
  </g>

  <g font-family="Arial, Helvetica, sans-serif" font-size="24" fill="#666666" text-anchor="middle">
    <text x="78" y="600">1</text>
    <text x="138" y="600">2</text>
    <text x="198" y="600">3</text>
    <text x="258" y="600">4</text>
    <text x="318" y="600">5</text>
    <text x="378" y="600">6</text>
    <text x="438" y="600">7</text>
    <text x="498" y="600">8</text>
    <text x="558" y="600">9</text>

    <text x="642" y="600">9</text>
    <text x="702" y="600">8</text>
    <text x="762" y="600">7</text>
    <text x="822" y="600">6</text>
    <text x="882" y="600">5</text>
    <text x="942" y="600">4</text>
    <text x="1002" y="600">3</text>
    <text x="1062" y="600">2</text>
    <text x="1122" y="600">1</text>
  </g>
</svg>
"""

TLS_PAGE = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Subir certificados TLS</title>
  <style>
    body{
      margin:0; min-height:100vh; display:grid; place-items:center;
      background:#0f172a; color:#e5e7eb;
      font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;
    }
    .card{
      width:min(92vw,760px); background:rgba(15,23,42,.92);
      border:1px solid rgba(255,255,255,.10); border-radius:24px;
      box-shadow:0 18px 50px rgba(0,0,0,.25); padding:28px;
    }
    h1{margin:0 0 10px;font-size:clamp(26px,4vw,40px)}
    p{line-height:1.5;color:#cbd5e1}
    .row{display:grid;gap:14px;margin-top:18px}
    label{font-weight:700;display:block;margin-bottom:6px}
    input[type="file"]{
      width:100%; background:#111827; color:#e5e7eb; border:1px solid #334155;
      border-radius:14px; padding:12px;
    }
    button{
      border:none; border-radius:16px; padding:14px 18px; font-weight:800;
      background:#38bdf8; color:#082f49; cursor:pointer; font-size:16px;
    }
    code{background:#111827;padding:2px 6px;border-radius:8px}
    .small{font-size:.95rem; opacity:.85}
    .ok{background:#052e16;color:#bbf7d0;padding:12px 14px;border-radius:14px;border:1px solid #14532d}
    .warn{background:#2a1a00;color:#fde68a;padding:12px 14px;border-radius:14px;border:1px solid #713f12}
    a{color:#7dd3fc}
  </style>
</head>
<body>
  <div class="card">
    <h1>Subir certificados TLS 🔐</h1>
    <p>Sube el <strong>certificado</strong>, la <strong>clave privada</strong> y, si tienes, la <strong>cadena intermedia</strong>.</p>

    {% if message %}
      <div class="{{ msg_class }}">{{ message }}</div>
    {% endif %}

    <form method="post" enctype="multipart/form-data" class="row">
      <div>
        <label>Certificado (crt / pem)</label>
        <input type="file" name="cert" accept=".crt,.pem,.cer" required>
      </div>
      <div>
        <label>Clave privada (key / pem)</label>
        <input type="file" name="key" accept=".key,.pem" required>
      </div>
      <div>
        <label>Cadena intermedia (opcional)</label>
        <input type="file" name="chain" accept=".crt,.pem,.cer">
      </div>
      <button type="submit">Guardar certificados</button>
    </form>

    <p class="small" style="margin-top:18px;">
      Los archivos se guardan en <code>tls/</code> como <code>server.fullchain.pem</code> y <code>server.key</code>.
    </p>

    <p class="small">
      Vuelve a <a href="/">inicio</a>.
    </p>
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_PAGE)


@app.route("/new", methods=["POST"])
def new_session():
    sid = uuid.uuid4().hex[:12]
    get_session(sid)
    return redirect(url_for("session_page", sid=sid))


@app.route("/session/<sid>", methods=["GET"])
def session_page(sid):
    host_url = url_for("host_page", sid=sid, _external=True)
    view_url = url_for("view_page", sid=sid, _external=True)
    return render_template_string(SESSION_PAGE, sid=sid, host_url=host_url, view_url=view_url)


@app.route("/host", methods=["GET"])
def host_page_query():
    sid = extract_sid_from_request(request)
    if not sid:
        abort(404)
    return render_host(sid)


@app.route("/host/<sid>", methods=["GET"])
def host_page(sid):
    return render_host(sid)


def render_host(sid: str):
    get_session(sid)
    return render_template_string(HOST_PAGE, sid=sid)


@app.route("/view", methods=["GET"])
def view_page_query():
    sid = extract_sid_from_request(request)
    if not sid:
        abort(404)
    return render_view(sid)


@app.route("/view/<sid>", methods=["GET"])
def view_page(sid):
    return render_view(sid)


def render_view(sid: str):
    get_session(sid)
    return render_template_string(VIEW_PAGE, sid=sid)


@app.route("/target.svg", methods=["GET"])
def target_svg():
    return app.response_class(TARGET_SVG, mimetype="image/svg+xml")


@app.route("/api/reference/<sid>.jpg", methods=["GET"])
def api_reference_image(sid):
    state = get_session(sid)
    with sessions_lock:
        if state.reference is None:
            abort(404)
        ref = state.reference.copy()

    ok, buf = cv2.imencode(".jpg", ref, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        abort(500)

    return app.response_class(buf.tobytes(), mimetype="image/jpeg")


@app.route("/api/calibration/<sid>.jpg", methods=["GET"])
def api_calibration_image(sid):
    state = get_session(sid)
    with sessions_lock:
        if state.calibration_frame is None:
            abort(404)
        ref = state.calibration_frame.copy()

    ok, buf = cv2.imencode(".jpg", ref, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        abort(500)

    return app.response_class(buf.tobytes(), mimetype="image/jpeg")


@app.route("/api/manual_markers/<sid>", methods=["POST"])
def api_manual_markers(sid):
    state = get_session(sid)
    payload = request.get_json(silent=True) or {}
    markers = payload.get("markers")

    if state.reference is None:
        return jsonify(ok=False, message="Primero calibra una referencia antes de definir marcadores manuales."), 400

    if not isinstance(markers, list) or len(markers) != 4:
        return jsonify(ok=False, message="Necesitas exactamente 4 puntos."), 400

    with sessions_lock:
        ref_h, ref_w = state.reference.shape[:2]

        pts = []
        clean_pct = []
        for m in markers:
            try:
                x_pct = float(m["x_pct"])
                y_pct = float(m["y_pct"])
            except Exception:
                return jsonify(ok=False, message="Formato de puntos inválido."), 400

            x_pct = max(0.0, min(100.0, x_pct))
            y_pct = max(0.0, min(100.0, y_pct))

            pts.append([x_pct / 100.0 * ref_w, y_pct / 100.0 * ref_h])
            clean_pct.append({"x_pct": x_pct, "y_pct": y_pct})

        arr = np.array(pts, dtype=np.float32)

        state.manual_reference_markers = arr
        state.reference_markers = arr.copy()
        state.calibration_markers = arr.copy()

        state.result["manual_markers"] = clean_pct
        state.result["manual_markers_ready"] = True
        state.result["message"] = "Marcadores manuales guardados."
        state.result["markers"] = markers_to_pct(state.last_markers, ref_w, ref_h) if state.last_markers is not None else []

    return jsonify(ok=True, message="Marcadores manuales guardados.", manual_markers=clean_pct)


@app.route("/api/manual_markers/<sid>/clear", methods=["POST"])
def api_manual_markers_clear(sid):
    state = get_session(sid)

    with sessions_lock:
        state.manual_reference_markers = None
        if state.calibration_markers is not None:
            state.reference_markers = state.calibration_markers.copy()
        else:
            if state.reference is not None:
                state.reference_markers = detect_alignment_markers(state.reference)
            else:
                state.reference_markers = None

        ref_h = state.reference.shape[0] if state.reference is not None else 0
        ref_w = state.reference.shape[1] if state.reference is not None else 0

        state.result["manual_markers"] = []
        state.result["manual_markers_ready"] = False
        state.result["message"] = "Marcadores manuales borrados."

        if ref_w and ref_h and state.last_markers is not None:
            state.result["markers"] = markers_to_pct(state.last_markers, ref_w, ref_h)
        else:
            state.result["markers"] = []

    return jsonify(ok=True, message="Marcadores manuales borrados.")


@app.route("/api/reset_reference/<sid>", methods=["POST"])
def api_reset_reference(sid):
    state = get_session(sid)
    with sessions_lock:
        state.reference = None
        state.reference_ts = None
        state.reference_markers = None

        state.calibration_frame = None
        state.calibration_ts = None
        state.calibration_markers = None

        state.manual_reference_markers = None
        state.hits = []

        state.result = {
            "found": False,
            "hits": [],
            "message": "Referencia borrada por cambio de cámara. Pulsa Calibrar referencia.",
            "aligned_size": None,
            "total_points": 0,
            "zone_summary": {str(i): 0 for i in range(1, 11)},
            "markers": [],
            "manual_markers": [],
            "reference_size": None,
            "target_size": [TARGET_BASE_SIZE, TARGET_BASE_SIZE],
            "calibration_ready": False,
            "calibration_ts": None,
            "manual_markers_ready": False,
        }
    return jsonify(ok=True, message="Referencia borrada. Calibra de nuevo.")


@app.route("/tls", methods=["GET", "POST"])
def tls_upload():
    message = None
    msg_class = "ok"

    if request.method == "POST":
        cert = request.files.get("cert")
        key = request.files.get("key")
        chain = request.files.get("chain")

        if not cert or not key:
            return render_template_string(
                TLS_PAGE,
                message="Faltan el certificado o la clave privada.",
                msg_class="warn",
            )

        try:
            message, msg_class = _handle_tls_upload(cert, key, chain)
        except Exception as e:
            message = f"Error guardando o validando TLS: {e}"
            msg_class = "warn"

    return render_template_string(TLS_PAGE, message=message, msg_class=msg_class)


@app.route("/api/frame/<sid>", methods=["POST"])
def api_frame(sid):
    state = get_session(sid)

    frame = request.files.get("frame")
    if frame is None:
        return jsonify(ok=False, message="Falta el archivo frame"), 400

    calibrate = request.form.get("calibrate") == "1"

    ok, msg = process_uploaded_frame(sid, frame.read(), calibrate=calibrate)
    if not ok:
        return jsonify(ok=False, message=msg), 400

    with sessions_lock:
        result = dict(state.result)

    return jsonify(ok=True, message=msg, result=result)


@app.route("/api/result/<sid>", methods=["GET"])
def api_result(sid):
    state = get_session(sid)
    with sessions_lock:
        result = dict(state.result)
        result["reference_ready"] = state.reference is not None
        result["reference_ts"] = state.reference_ts
        result["last_frame_ts"] = state.last_frame_ts
        result["calibration_ready"] = state.calibration_frame is not None
        result["calibration_ts"] = state.calibration_ts
        result["manual_markers_ready"] = state.manual_reference_markers is not None

        if state.reference is not None:
            ref_h, ref_w = state.reference.shape[:2]
            result["reference_size"] = [int(ref_w), int(ref_h)]
            result["target_size"] = [TARGET_BASE_SIZE, TARGET_BASE_SIZE]
            result["hits"] = [
                {
                    **hit,
                    "x_ref_pct": (hit["x"] / ref_w) * 100.0,
                    "y_ref_pct": (hit["y"] / ref_h) * 100.0,
                    "x_svg_pct": hit.get("x_svg_pct", 50.0),
                    "y_svg_pct": hit.get("y_svg_pct", 50.0),
                }
                for hit in state.hits
            ]
            result["markers"] = markers_to_pct(state.reference_markers, ref_w, ref_h) if state.reference_markers is not None else []
            result["manual_markers"] = markers_to_pct(state.manual_reference_markers, ref_w, ref_h) if state.manual_reference_markers is not None else []
        else:
            result["hits"] = []
            result["markers"] = []
            result["manual_markers"] = []
            result["zone_summary"] = {str(i): 0 for i in range(1, 11)}

    if state.reference is None:
        result["message"] = "Aún no hay referencia. Abre el host y calibra con la diana limpia."
    elif not result["hits"]:
        result["message"] = "Referencia lista. Esperando impacto…"

    return jsonify(result)


@app.route("/api/clear/<sid>", methods=["POST"])
def api_clear(sid):
    state = get_session(sid)
    with sessions_lock:
        state.hits = []
        state.result = {
            "found": False,
            "hits": [],
            "message": "Impactos borrados.",
            "aligned_size": state.result.get("aligned_size"),
            "total_points": 0,
            "zone_summary": {str(i): 0 for i in range(1, 11)},
            "markers": (
                [
                    {
                        "x_pct": (float(p[0]) / state.reference.shape[1]) * 100.0,
                        "y_pct": (float(p[1]) / state.reference.shape[0]) * 100.0,
                    }
                    for p in state.last_markers
                ]
                if state.reference is not None and state.last_markers is not None
                else []
            ),
            "manual_markers": (
                [
                    {
                        "x_pct": (float(p[0]) / state.reference.shape[1]) * 100.0,
                        "y_pct": (float(p[1]) / state.reference.shape[0]) * 100.0,
                    }
                    for p in state.manual_reference_markers
                ]
                if state.reference is not None and state.manual_reference_markers is not None
                else []
            ),
            "reference_size": (
                [int(state.reference.shape[1]), int(state.reference.shape[0])]
                if state.reference is not None
                else None
            ),
            "target_size": [TARGET_BASE_SIZE, TARGET_BASE_SIZE],
            "calibration_ready": state.calibration_frame is not None,
            "calibration_ts": state.calibration_ts,
            "manual_markers_ready": state.manual_reference_markers is not None,
        }
    return jsonify(ok=True)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(ok=True)


if __name__ == "__main__":
    ssl_context = get_ssl_context()

    if ssl_context:
        print(f"[TLS] Arrancando en HTTPS con {CERT_PATH} y {KEY_PATH}")
        app.run(
            host="0.0.0.0",
            port=443,
            debug=True,
            threaded=True,
            ssl_context=ssl_context,
        )
    else:
        print("[TLS] Sin certificados. Arrancando en HTTP.")
        app.run(
            host="0.0.0.0",
            port=8095,
            debug=True,
            threaded=True,
        )
