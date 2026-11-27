"""Gerçek dünya telefon fotoğraflarına dayanıklı Optik Okuyucu (OMR) motoru.

Özellikler:
- Gölge ve ışık düzeltmesi: Morfolojik kapanış + GaussianBlur ile arka plan
  aydınlatma tahmini ve bölme normalizasyonu, ardından Adaptive Thresholding.
- Kağıt kenarı tespiti: Yumuşatma (bilateral + GaussianBlur), Canny kenar bulma,
  morfolojik kapama ve en büyük 4 köşeli dışbükey kontur (approxPolyDP) ile
  kesin kağıt sınırı tespiti ve perspektif düzeltmesi (warpPerspective).
- Çerçeve içi baloncuk tespiti: RETR_TREE + eşmerkezli halka tekilleştirme +
  ızgara (grid) tutarlılığı filtresi (boş baloncuk içindeki A-E harflerine ve
  kağıttaki diğer metin/el yazılarına dayanıklı).
- Otomatik satır/sütun yönelim tespiti, şablon hizalama ve aşamalı debug
  görselleri üretimi.
"""

from __future__ import annotations

import json
import math
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class Bubble:
    """Tespit edilen tek bir işaretleme baloncuğu."""

    cx: float
    cy: float
    x: float
    y: float
    w: float
    h: float
    area: float
    fill_ratio: float = 0.0
    is_filled: bool = False


def _load_image_unicode(path: Path) -> np.ndarray:
    file_bytes = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return image


def _save_image_unicode(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if ok:
        encoded.tofile(str(path))


def _resize_for_processing(
    image: np.ndarray, max_dim: int = 1600
) -> tuple[np.ndarray, float]:
    """Yüksek çözünürlüklü telefon fotoğraflarını tutarlı ölçeğe getirir."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image, 1.0
    scale = max_dim / float(longest)
    resized = cv2.resize(
        image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA
    )
    return resized, scale


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Dört köşeyi [sol-üst, sağ-üst, sağ-alt, sol-alt] sırasına koyar."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1).ravel()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def remove_shadows(gray: np.ndarray) -> np.ndarray:
    """Morfolojik kapama ve GaussianBlur ile gölge/ışık eşitsizliklerini giderir."""
    h, w = gray.shape[:2]
    # Çekirdek boyutu yakın çekimdeki büyük dolu baloncuklardan da geniş olmalı
    k = max(51, int(min(h, w) * 0.14) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(dilated, (k, k), 0)
    # Kağıt arka planını beyaz (~255) seviyesine normalize et
    normalized = cv2.divide(gray, bg, scale=255)
    return normalized


def find_paper_quad(
    image: np.ndarray,
    debug_prefix: Path | None = None,
) -> np.ndarray | None:
    """Görüntüdeki en büyük 4 köşeli kağıt sınırını (approxPolyDP) tespit eder."""
    work, scale = _resize_for_processing(image, max_dim=1200)
    h, w = work.shape[:2]
    img_area = float(h * w)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]

    # Arka plan gürültüsünü (ahşap doku, klavye tuşları) yumuşat
    smooth = cv2.bilateralFilter(gray, 9, 75, 75)
    blurred = cv2.GaussianBlur(smooth, (7, 7), 0)

    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    paper_flat = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, close_k, iterations=2)

    # 1) Beyaz kağıt maskesi: yüksek parlaklık + düşük doygunluk (ahşap masa ve siyah klavyeyi ayırır)
    s_blur = cv2.GaussianBlur(s_ch, (7, 7), 0)
    v_blur = cv2.GaussianBlur(v_ch, (7, 7), 0)
    low_sat = cv2.inRange(s_blur, 0, 48)
    high_val = cv2.inRange(v_blur, 115, 255)
    paper_color_mask = cv2.bitwise_and(low_sat, high_val)
    paper_color_mask = cv2.morphologyEx(paper_color_mask, cv2.MORPH_OPEN, edge_kernel, iterations=2)
    paper_color_mask = cv2.morphologyEx(paper_color_mask, cv2.MORPH_CLOSE, close_k, iterations=3)

    # 2) Yumuşatılmış görüntüde Canny kenar tespiti
    med = float(np.median(paper_flat))
    c_low = int(max(15, 0.55 * med))
    c_high = int(min(220, 1.35 * med))
    canny_auto = cv2.Canny(paper_flat, c_low, c_high)
    edges_auto = cv2.morphologyEx(canny_auto, cv2.MORPH_CLOSE, edge_kernel, iterations=2)
    edges_auto = cv2.dilate(edges_auto, edge_kernel, iterations=1)

    # 3) Kağıt renk maskesinin Canny kenarı
    canny_paper = cv2.Canny(paper_color_mask, 50, 150)
    edges_paper = cv2.morphologyEx(canny_paper, cv2.MORPH_CLOSE, edge_kernel, iterations=2)

    def _best_quad_from_mask(mask: np.ndarray) -> tuple[np.ndarray | None, float]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        local_quad: np.ndarray | None = None
        local_area = 0.0
        for cnt in contours[:10]:
            area = cv2.contourArea(cnt)
            if area < img_area * 0.20 or area > img_area * 0.96:
                continue
            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            for eps in (0.015, 0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    q_area = cv2.contourArea(approx)
                    if q_area > local_area:
                        local_area = q_area
                        local_quad = approx.reshape(4, 2).astype(np.float32)
                    break
        return local_quad, local_area

    # Yakın çekim (sadece optik form) tespiti: kağıt maskesi 3+ kenara dayanıyorsa
    # dış kağıt köşeleri kadraj dışındadır; perspektif kırpması gerekmez.
    border_touches = sum(
        [
            int(np.mean(paper_color_mask[0:8, :] > 0) > 0.5),
            int(np.mean(paper_color_mask[-8:, :] > 0) > 0.5),
            int(np.mean(paper_color_mask[:, 0:8] > 0) > 0.5),
            int(np.mean(paper_color_mask[:, -8:] > 0) > 0.5),
        ]
    )

    if border_touches >= 3:
        best_quad = None
    else:
        # Önce beyaz kağıt maskesi + kenarından ara; bulunamazsa genel Canny kenarına düş
        best_quad, _ = _best_quad_from_mask(paper_color_mask)
        if best_quad is None:
            best_quad, _ = _best_quad_from_mask(edges_paper)
        if best_quad is None:
            best_quad, _ = _best_quad_from_mask(edges_auto)

    if debug_prefix is not None:
        vis = work.copy()
        if best_quad is not None:
            pts = _order_quad_points(best_quad).astype(np.int32)
            cv2.polylines(vis, [pts], True, (0, 220, 0), 4)
            for idx, (px, py) in enumerate(pts):
                cv2.circle(vis, (int(px), int(py)), 10, (0, 0, 255), -1)
                cv2.putText(
                    vis,
                    str(idx + 1),
                    (int(px) + 12, int(py) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
        edge_bgr = cv2.cvtColor(edges_paper, cv2.COLOR_GRAY2BGR)
        combined = np.hstack([edge_bgr, vis])
        _save_image_unicode(
            debug_prefix.with_name(f"{debug_prefix.name}_01_paper_boundary.png"),
            combined,
        )

    if best_quad is None:
        return None
    return best_quad / scale


def warp_paper(
    image: np.ndarray,
    debug_prefix: Path | None = None,
    target_max_dim: int = 1600,
) -> tuple[np.ndarray, bool]:
    """Kağıt sınırını tespit eder ve perspektif düzeltmesi (warpPerspective) uygular."""
    quad = find_paper_quad(image, debug_prefix=debug_prefix)
    if quad is None:
        resized, _ = _resize_for_processing(image, max_dim=target_max_dim)
        if debug_prefix is not None:
            _save_image_unicode(
                debug_prefix.with_name(f"{debug_prefix.name}_02_warped_fallback.png"),
                resized,
            )
        return resized, False

    rect = _order_quad_points(quad)
    tl, tr, br, bl = rect

    width_top = float(np.linalg.norm(tr - tl))
    width_bottom = float(np.linalg.norm(br - bl))
    max_width = max(int(round(max(width_top, width_bottom))), 200)

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = max(int(round(max(height_right, height_left))), 200)

    # Çıktıyı tutarlı çözünürlük aralığına (1200..target_max_dim) getir
    longest = max(max_width, max_height)
    if longest > target_max_dim:
        s = target_max_dim / float(longest)
        max_width = int(round(max_width * s))
        max_height = int(round(max_height * s))
    elif longest < 1200:
        s = 1200.0 / float(longest)
        max_width = int(round(max_width * s))
        max_height = int(round(max_height * s))

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height), flags=cv2.INTER_CUBIC)

    if debug_prefix is not None:
        _save_image_unicode(
            debug_prefix.with_name(f"{debug_prefix.name}_02_warped.png"),
            warped,
        )

    return warped, True


def _preprocess_for_bubbles(
    warped: np.ndarray,
    debug_prefix: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Gölge giderme + Adaptive Thresholding uygulayıp (norm_gray, adaptive_bin) döner."""
    h, w = warped.shape[:2]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    norm_gray = remove_shadows(gray)
    blurred = cv2.GaussianBlur(norm_gray, (3, 3), 0)

    # Hem tam sayfa hem yakın çekim baloncuklarına uyarlı blok boyutu
    block_size = max(31, int(min(h, w) * 0.065) | 1)
    adaptive_bin = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        8,
    )

    # İnce / noktalı basılı baloncuk halkalarındaki kopuklukları kapat
    close_sz = max(3, int(min(h, w) * 0.0035) | 1)
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_sz, close_sz))
    adaptive_clean = cv2.morphologyEx(adaptive_bin, cv2.MORPH_CLOSE, k_small, iterations=1)

    if debug_prefix is not None:
        vis = np.hstack(
            [
                cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(adaptive_clean, cv2.COLOR_GRAY2BGR),
            ]
        )
        _save_image_unicode(
            debug_prefix.with_name(f"{debug_prefix.name}_03_shadow_adaptive.png"),
            vis,
        )

    return norm_gray, adaptive_clean


def _deduplicate_concentric(candidates: list[Bubble]) -> list[Bubble]:
    """RETR_TREE sonucu aynı baloncuktan çıkan iç/dış halkaları tekilleştirir."""
    if not candidates:
        return []
    # Büyük konturu (dış halkayı) önce tut
    sorted_cands = sorted(candidates, key=lambda b: b.area, reverse=True)
    kept: list[Bubble] = []
    for cand in sorted_cands:
        duplicate = False
        for existing in kept:
            dist = math.hypot(cand.cx - existing.cx, cand.cy - existing.cy)
            if dist < 0.55 * max(existing.w, existing.h):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _cluster_1d(values: list[float], tolerance: float) -> list[list[int]]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    clusters: list[list[int]] = []
    for idx in order:
        val = values[idx]
        if not clusters:
            clusters.append([idx])
            continue
        cluster_mean = float(np.mean([values[i] for i in clusters[-1]]))
        if abs(val - cluster_mean) <= tolerance:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    return clusters


def _split_into_blocks(bubbles: list[Bubble]) -> list[list[Bubble]]:
    """Baloncukları ızgara komşuluğuna göre bağlı bloklara ayırır."""
    if len(bubbles) <= 2:
        return [bubbles]

    med_w = float(np.median([b.w for b in bubbles]))
    med_h = float(np.median([b.h for b in bubbles]))

    row_clusters = _cluster_1d([b.cy for b in bubbles], tolerance=med_h * 0.55)
    col_clusters = _cluster_1d([b.cx for b in bubbles], tolerance=med_w * 0.55)

    row_centers = [float(np.mean([bubbles[i].cy for i in cl])) for cl in row_clusters]
    col_centers = [float(np.mean([bubbles[i].cx for i in cl])) for cl in col_clusters]

    row_gaps = [row_centers[i + 1] - row_centers[i] for i in range(len(row_centers) - 1)]
    col_gaps = [col_centers[i + 1] - col_centers[i] for i in range(len(col_centers) - 1)]

    med_dy = float(np.median(row_gaps)) if row_gaps else med_h * 1.8
    med_dx = float(np.median(col_gaps)) if col_gaps else med_w * 1.8

    max_step_x = min(max(med_dx * 1.75, med_w * 2.6), med_w * 4.5)
    max_step_y = min(max(med_dy * 1.75, med_h * 2.6), med_h * 4.5)

    n = len(bubbles)
    visited = [False] * n
    blocks: list[list[Bubble]] = []

    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[Bubble] = []
        while stack:
            cur = stack.pop()
            b1 = bubbles[cur]
            comp.append(b1)
            for nxt in range(n):
                if visited[nxt]:
                    continue
                b2 = bubbles[nxt]
                dx = abs(b1.cx - b2.cx)
                dy = abs(b1.cy - b2.cy)
                same_row = dy <= med_h * 0.65 and dx <= max_step_x
                same_col = dx <= med_w * 0.65 and dy <= max_step_y
                if same_row or same_col:
                    visited[nxt] = True
                    stack.append(nxt)
        blocks.append(comp)

    return blocks


def _filter_to_bubble_grid(candidates: list[Bubble]) -> list[Bubble]:
    """Sınav metnindeki dağınık 'O/0' gibi gürültüleri eleyip gerçek optik ızgarayı seçer."""
    if len(candidates) <= 4:
        return candidates

    sizes = np.array([(b.w + b.h) * 0.5 for b in candidates], dtype=np.float32)

    # Farklı boyut kümelerini değerlendir; en düzenli ve en güçlü ızgara bloğunu seç
    best_selected: list[Bubble] = []
    best_score = -1.0
    tested_anchors: list[float] = []

    for s in sorted(set(round(float(v), 1) for v in sizes)):
        if any(abs(s - a) <= a * 0.12 for a in tested_anchors):
            continue
        tested_anchors.append(s)

        grp = [b for b, sz in zip(candidates, sizes) if 0.72 * s <= sz <= 1.32 * s]
        if len(grp) < 6:
            continue

        blocks = _split_into_blocks(grp)
        valid_blocks = [blk for blk in blocks if len(blk) >= 6]
        if not valid_blocks:
            continue

        max_block_len = max(len(blk) for blk in valid_blocks)
        chosen_blocks = [
            blk for blk in valid_blocks if len(blk) >= max(6, int(max_block_len * 0.4))
        ]
        if not chosen_blocks:
            continue

        # Izgara düzenlilik skoru: satır/sütun yoğunluğu * baloncuk sayısı * çap
        total_bubs = sum(len(blk) for blk in chosen_blocks)
        med_diam = float(np.median([(b.w + b.h) * 0.5 for blk in chosen_blocks for b in blk]))
        grid_regularity = 0.0
        for blk in chosen_blocks:
            r_cl = _cluster_1d([b.cy for b in blk], tolerance=med_diam * 0.55)
            c_cl = _cluster_1d([b.cx for b in blk], tolerance=med_diam * 0.55)
            rows = sum(1 for cl in r_cl if len(cl) >= 2)
            cols = sum(1 for cl in c_cl if len(cl) >= 2)
            if rows >= 2 and cols >= 2:
                fill_density = len(blk) / float(rows * cols)
                grid_regularity += min(1.0, fill_density) * len(blk)

        score = grid_regularity * math.sqrt(med_diam)
        if score > best_score:
            best_score = score
            completed: list[Bubble] = []
            for blk in chosen_blocks:
                completed.extend(_complete_regular_grid(blk))
            best_selected = completed

    return best_selected if best_selected else candidates


def _grid_tilt_angle_deg(points: np.ndarray) -> float:
    """Baloncuk bloğunun yataydan sapma açısını [-45, 45] derece aralığında bulur."""
    rect = cv2.minAreaRect(points.astype(np.float32))
    angle = float(rect[2])
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0
    return angle


def _rotate_points(points: np.ndarray, center: np.ndarray, angle_deg: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    shifted = points - center
    rot = np.column_stack(
        [
            shifted[:, 0] * cos_a - shifted[:, 1] * sin_a,
            shifted[:, 0] * sin_a + shifted[:, 1] * cos_a,
        ]
    )
    return rot + center


def _complete_regular_grid(block: list[Bubble]) -> list[Bubble]:
    """Düzenli bir (R x C) baloncuk ızgarasında eğimden bağımsız olarak eksik baloncukları tamamlar."""
    if len(block) < 6:
        return block

    med_w = float(np.median([b.w for b in block]))
    med_h = float(np.median([b.h for b in block]))
    med_area = float(np.median([b.area for b in block]))

    pts = np.array([[b.cx, b.cy] for b in block], dtype=np.float32)
    center = pts.mean(axis=0)
    tilt_deg = _grid_tilt_angle_deg(pts)
    aligned_pts = _rotate_points(pts, center, -tilt_deg)

    r_clusters = _cluster_1d(aligned_pts[:, 1].tolist(), tolerance=med_h * 0.55)
    c_clusters = _cluster_1d(aligned_pts[:, 0].tolist(), tolerance=med_w * 0.55)

    # En az 2 baloncuk içeren satır/sütun eksenlerini al
    row_centers = sorted(
        float(np.mean([aligned_pts[i, 1] for i in cl])) for cl in r_clusters if len(cl) >= 2
    )
    col_centers = sorted(
        float(np.mean([aligned_pts[i, 0] for i in cl])) for cl in c_clusters if len(cl) >= 2
    )

    if len(row_centers) < 2 or len(col_centers) < 2:
        return block

    completed = list(block)
    missing_aligned: list[list[float]] = []
    for ry in row_centers:
        for cx in col_centers:
            exists = any(
                abs(aligned_pts[i, 0] - cx) <= med_w * 0.65
                and abs(aligned_pts[i, 1] - ry) <= med_h * 0.65
                for i in range(len(block))
            )
            if not exists:
                missing_aligned.append([cx, ry])

    if missing_aligned:
        restored = _rotate_points(
            np.array(missing_aligned, dtype=np.float32), center, tilt_deg
        )
        for rx, ry in restored:
            completed.append(
                Bubble(
                    cx=float(rx),
                    cy=float(ry),
                    x=float(rx - med_w * 0.5),
                    y=float(ry - med_h * 0.5),
                    w=med_w,
                    h=med_h,
                    area=med_area,
                )
            )
    return completed


def _measure_fill_on_normalized(
    norm_gray: np.ndarray,
    adaptive_bin: np.ndarray,
    cx: float,
    cy: float,
    w: float,
    h: float,
) -> float:
    """Gölgesi giderilmiş gri görüntü ve adaptive maske üzerinden iç doluluk oranını ölçer."""
    h_img, w_img = norm_gray.shape[:2]
    # Dış çember çizgisini hariç tutan iç elips maskesi
    rx = max(2, int(round(w * 0.35)))
    ry = max(2, int(round(h * 0.35)))

    x0 = max(0, int(round(cx)) - rx - 1)
    y0 = max(0, int(round(cy)) - ry - 1)
    x1 = min(w_img, int(round(cx)) + rx + 2)
    y1 = min(h_img, int(round(cy)) + ry + 2)

    if x1 <= x0 or y1 <= y0:
        return 0.0

    roi_gray = norm_gray[y0:y1, x0:x1]
    roi_bin = adaptive_bin[y0:y1, x0:x1]
    mask = np.zeros(roi_gray.shape, dtype=np.uint8)
    local_cx = int(round(cx)) - x0
    local_cy = int(round(cy)) - y0
    cv2.ellipse(mask, (local_cx, local_cy), (rx, ry), 0, 0, 360, 255, -1)

    mask_pixels = cv2.countNonZero(mask)
    if mask_pixels <= 0:
        return 0.0

    # Adaptive binary koyu piksel oranı + normalize gri koyuluk ortalaması birleşimi
    bin_ratio = cv2.countNonZero(cv2.bitwise_and(roi_bin, roi_bin, mask=mask)) / float(
        mask_pixels
    )
    mean_intensity = float(cv2.mean(roi_gray, mask=mask)[0])
    darkness_ratio = float(np.clip((255.0 - mean_intensity) / 255.0, 0.0, 1.0))

    # Dolu baloncukta hem darkness_ratio hem bin_ratio yüksektir;
    # boş baloncuk içindeki ince 'A-E' harfinde darkness_ratio çok düşüktür (~0.08-0.18).
    return 0.55 * darkness_ratio + 0.45 * bin_ratio


def _compute_fill_threshold(all_ratios: list[float]) -> float:
    """Boş (içinde harf olsa bile) ve dolu baloncuklar arasındaki en net eşiği bulur."""
    if not all_ratios:
        return 0.42

    if max(all_ratios) < 0.32:
        return 0.42

    ratios = sorted(all_ratios)
    threshold = 0.42
    if len(ratios) >= 2:
        gaps = [(ratios[i + 1] - ratios[i], i) for i in range(len(ratios) - 1)]
        max_gap, idx = max(gaps, key=lambda item: item[0])
        if max_gap >= 0.14:
            threshold = max(0.28, (ratios[idx] + ratios[idx + 1]) / 2.0)
    return threshold


def detect_bubbles(
    warped: np.ndarray,
    debug_prefix: Path | None = None,
) -> tuple[list[Bubble], np.ndarray, np.ndarray, float]:
    """Düzeltilmiş kağıt üzerindeki optik baloncukları tespit eder."""
    h_img, w_img = warped.shape[:2]
    sheet_area = float(h_img * w_img)

    norm_gray, adaptive_clean = _preprocess_for_bubbles(warped, debug_prefix=debug_prefix)

    # RETR_TREE: CEVAP FORMU gibi dikdörtgen kutu içindeki baloncukları da yakalar
    contours, _ = cv2.findContours(
        adaptive_clean, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = max(90.0, sheet_area * 0.00010)
    max_area = sheet_area * 0.015
    margin_x = w_img * 0.01
    margin_y = h_img * 0.01

    raw_candidates: list[Bubble] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w < 12 or h < 12:
            continue
        if (
            x <= margin_x
            or y <= margin_y
            or (x + w) >= (w_img - margin_x)
            or (y + h) >= (h_img - margin_y)
        ):
            continue

        aspect_ratio = w / float(h)
        if not (0.58 <= aspect_ratio <= 1.72):
            continue

        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        circularity = 4.0 * math.pi * area / (peri * peri)
        if circularity < 0.42:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0.0
        if solidity < 0.70:
            continue

        m = cv2.moments(cnt)
        if m["m00"] > 0:
            cx = m["m10"] / m["m00"]
            cy = m["m01"] / m["m00"]
        else:
            cx = x + w / 2.0
            cy = y + h / 2.0

        raw_candidates.append(
            Bubble(
                cx=float(cx),
                cy=float(cy),
                x=float(x),
                y=float(y),
                w=float(w),
                h=float(h),
                area=float(area),
            )
        )

    deduped = _deduplicate_concentric(raw_candidates)
    bubbles = _filter_to_bubble_grid(deduped)

    for b in bubbles:
        b.fill_ratio = _measure_fill_on_normalized(
            norm_gray, adaptive_clean, b.cx, b.cy, b.w, b.h
        )

    threshold = _compute_fill_threshold([b.fill_ratio for b in bubbles])
    for b in bubbles:
        b.is_filled = b.fill_ratio >= threshold

    if debug_prefix is not None:
        vis = warped.copy()
        # Tüm adayları soluk mavi, seçilen ızgara baloncuklarını yeşil/turuncu çiz
        for b in deduped:
            cv2.circle(
                vis,
                (int(round(b.cx)), int(round(b.cy))),
                max(4, int(round(b.w * 0.5))),
                (200, 200, 120),
                1,
            )
        for b in bubbles:
            color = (0, 180, 0) if b.is_filled else (255, 130, 0)
            thickness = 3 if b.is_filled else 2
            cv2.ellipse(
                vis,
                (int(round(b.cx)), int(round(b.cy))),
                (max(4, int(round(b.w * 0.52))), max(4, int(round(b.h * 0.52)))),
                0,
                0,
                360,
                color,
                thickness,
            )
            cv2.putText(
                vis,
                f"{b.fill_ratio:.2f}",
                (int(round(b.cx)) - 14, int(round(b.cy)) + int(round(b.h * 0.85))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                color,
                1,
                cv2.LINE_AA,
            )
        _save_image_unicode(
            debug_prefix.with_name(f"{debug_prefix.name}_04_bubbles.png"),
            vis,
        )

    return bubbles, norm_gray, adaptive_clean, threshold


def _analyze_orientation(bubbles: list[Bubble]) -> tuple[str, dict[str, Any]]:
    """Koordinat dağılımı ve dolu baloncuk konumlarıyla satır/sütun yönelimini belirler."""
    blocks = _split_into_blocks(bubbles)
    med_w = float(np.median([b.w for b in bubbles]))
    med_h = float(np.median([b.h for b in bubbles]))

    row_exact_one_hits = 0
    row_total_lines = 0
    col_exact_one_hits = 0
    col_total_lines = 0

    row_line_lengths: list[int] = []
    col_line_lengths: list[int] = []
    dx_samples: list[float] = []
    dy_samples: list[float] = []

    for block in blocks:
        r_clusters = _cluster_1d([b.cy for b in block], tolerance=med_h * 0.55)
        c_clusters = _cluster_1d([b.cx for b in block], tolerance=med_w * 0.55)

        r_centers = sorted(float(np.mean([block[i].cy for i in cl])) for cl in r_clusters)
        c_centers = sorted(float(np.mean([block[i].cx for i in cl])) for cl in c_clusters)

        for i in range(len(r_centers) - 1):
            dy_samples.append(r_centers[i + 1] - r_centers[i])
        for i in range(len(c_centers) - 1):
            dx_samples.append(c_centers[i + 1] - c_centers[i])

        for cl in r_clusters:
            if len(cl) < 2:
                continue
            row_total_lines += 1
            row_line_lengths.append(len(cl))
            if sum(1 for i in cl if block[i].is_filled) == 1:
                row_exact_one_hits += 1

        for cl in c_clusters:
            if len(cl) < 2:
                continue
            col_total_lines += 1
            col_line_lengths.append(len(cl))
            if sum(1 for i in cl if block[i].is_filled) == 1:
                col_exact_one_hits += 1

    total_filled = sum(1 for b in bubbles if b.is_filled)
    row_uniqueness = (
        row_exact_one_hits / float(row_total_lines) if row_total_lines > 0 else 0.0
    )
    col_uniqueness = (
        col_exact_one_hits / float(col_total_lines) if col_total_lines > 0 else 0.0
    )

    typical_option_counts = {3, 4, 5, 6}
    med_row_len = int(round(float(np.median(row_line_lengths)))) if row_line_lengths else 0
    med_col_len = int(round(float(np.median(col_line_lengths)))) if col_line_lengths else 0

    row_geom = 0.0
    col_geom = 0.0

    if med_row_len in typical_option_counts and med_col_len > med_row_len:
        row_geom += 0.65
    elif med_col_len in typical_option_counts and med_row_len > med_col_len:
        col_geom += 0.65
    elif med_row_len in typical_option_counts and med_col_len not in typical_option_counts:
        row_geom += 0.50
    elif med_col_len in typical_option_counts and med_row_len not in typical_option_counts:
        col_geom += 0.50

    if dx_samples and dy_samples:
        med_dx = float(np.median(dx_samples))
        med_dy = float(np.median(dy_samples))
        if med_dx < med_dy * 0.92:
            row_geom += 0.35
        elif med_dy < med_dx * 0.92:
            col_geom += 0.35

    if total_filled > 0:
        row_score = 0.70 * row_uniqueness + 0.30 * row_geom
        col_score = 0.70 * col_uniqueness + 0.30 * col_geom
    else:
        row_score = row_geom
        col_score = col_geom

    orientation = "row_based" if row_score >= col_score else "column_based"
    analysis = {
        "row_score": round(row_score, 4),
        "column_score": round(col_score, 4),
        "row_filled_uniqueness": round(row_uniqueness, 4),
        "column_filled_uniqueness": round(col_uniqueness, 4),
        "median_options_per_row": med_row_len,
        "median_options_per_column": med_col_len,
        "detected_blocks": len(blocks),
        "total_filled_bubbles": total_filled,
    }
    return orientation, analysis


def _group_questions(
    bubbles: list[Bubble],
    orientation: str,
    sheet_w: int,
    sheet_h: int,
) -> list[dict[str, Any]]:
    blocks = _split_into_blocks(bubbles)
    med_w = float(np.median([b.w for b in bubbles]))
    med_h = float(np.median([b.h for b in bubbles]))

    if orientation == "row_based":
        blocks.sort(
            key=lambda blk: (
                round(min(b.cy for b in blk) / (sheet_h * 0.25)),
                min(b.cx for b in blk),
            )
        )
    else:
        blocks.sort(key=lambda blk: (min(b.cy for b in blk), min(b.cx for b in blk)))

    option_labels = list(string.ascii_uppercase)
    questions: list[dict[str, Any]] = []
    question_id = 1

    for block in blocks:
        if orientation == "row_based":
            line_clusters = _cluster_1d([b.cy for b in block], tolerance=med_h * 0.55)
            line_clusters.sort(key=lambda cl: float(np.mean([block[i].cy for i in cl])))
        else:
            line_clusters = _cluster_1d([b.cx for b in block], tolerance=med_w * 0.55)
            line_clusters.sort(key=lambda cl: float(np.mean([block[i].cx for i in cl])))

        for cl in line_clusters:
            if len(cl) < 2:
                continue
            group = [block[i] for i in cl]
            group.sort(key=(lambda b: b.cx) if orientation == "row_based" else (lambda b: b.cy))

            options_payload: list[dict[str, Any]] = []
            marked_labels: list[str] = []

            for opt_idx, b in enumerate(group):
                label = (
                    option_labels[opt_idx]
                    if opt_idx < len(option_labels)
                    else f"OPT{opt_idx + 1}"
                )
                if b.is_filled:
                    marked_labels.append(label)

                options_payload.append(
                    {
                        "label": label,
                        "cx": round(float(np.clip(b.cx / sheet_w, 0.0, 1.0)), 6),
                        "cy": round(float(np.clip(b.cy / sheet_h, 0.0, 1.0)), 6),
                        "x": round(float(np.clip(b.x / sheet_w, 0.0, 1.0)), 6),
                        "y": round(float(np.clip(b.y / sheet_h, 0.0, 1.0)), 6),
                        "w": round(float(np.clip(b.w / sheet_w, 0.0, 1.0)), 6),
                        "h": round(float(np.clip(b.h / sheet_h, 0.0, 1.0)), 6),
                        "is_filled": bool(b.is_filled),
                        "fill_ratio": round(float(b.fill_ratio), 4),
                    }
                )

            answer: str | list[str] | None
            if len(marked_labels) == 1:
                answer = marked_labels[0]
            elif len(marked_labels) > 1:
                answer = marked_labels
            else:
                answer = None

            questions.append(
                {
                    "question_id": question_id,
                    "answer": answer,
                    "options": options_payload,
                }
            )
            question_id += 1

    return questions


def extract_answer_key(
    image_path: str | Path,
    output_json_path: str | Path | None = None,
    debug_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Cevap anahtarı fotoğrafından normalize edilmiş şablon ve cevapları çıkarır."""
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {img_path}")

    debug_prefix = (
        Path(debug_dir) / img_path.stem if debug_dir is not None else None
    )

    image = _load_image_unicode(img_path)
    warped, perspective_corrected = warp_paper(image, debug_prefix=debug_prefix)
    sheet_h, sheet_w = warped.shape[:2]

    bubbles, _, _, fill_threshold = detect_bubbles(warped, debug_prefix=debug_prefix)
    if not bubbles:
        # Otomatik hata ayıklama görselleri üret ki hangi aşamada takıldığı görülsün
        if debug_prefix is None:
            fallback_prefix = img_path.parent / "debug" / img_path.stem
            warp_paper(image, debug_prefix=fallback_prefix)
            detect_bubbles(warped, debug_prefix=fallback_prefix)
        raise RuntimeError(
            f"Baloncuk tespit edilemedi (perspektif={perspective_corrected}). "
            "Debug görselleri incelenebilir."
        )

    orientation, orientation_analysis = _analyze_orientation(bubbles)
    questions = _group_questions(bubbles, orientation, sheet_w, sheet_h)
    option_counts = [len(q["options"]) for q in questions]
    options_per_question = (
        int(round(float(np.median(option_counts)))) if option_counts else 0
    )

    result: dict[str, Any] = {
        "source_image": str(img_path),
        "perspective_corrected": perspective_corrected,
        "sheet_size": {"width": sheet_w, "height": sheet_h},
        "fill_threshold": round(fill_threshold, 4),
        "orientation": orientation,
        "orientation_analysis": orientation_analysis,
        "total_questions": len(questions),
        "options_per_question": options_per_question,
        "questions": questions,
    }

    json_path = (
        Path(output_json_path)
        if output_json_path is not None
        else img_path.with_name(f"{img_path.stem}_answer_key.json")
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


def _order_grid_corners(points: list[tuple[float, float]]) -> np.ndarray:
    """Eğimden bağımsız olarak nokta kümesinin [sol-üst, sağ-üst, sağ-alt, sol-alt] köşelerini bulur."""
    pts = np.asarray(points, dtype=np.float32)
    center = pts.mean(axis=0)
    tilt_deg = _grid_tilt_angle_deg(pts)
    aligned = _rotate_points(pts, center, -tilt_deg)

    s = aligned.sum(axis=1)
    diff = aligned[:, 0] - aligned[:, 1]
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmax(diff))]
    bl = pts[int(np.argmin(diff))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _count_grid_dims(bubbles: list[Bubble]) -> tuple[int, int]:
    """Eğimden bağımsız olarak baloncuk bloğunun (satır, sütun) sayısını hesaplar."""
    if len(bubbles) < 4:
        return 0, 0
    med_w = float(np.median([b.w for b in bubbles]))
    med_h = float(np.median([b.h for b in bubbles]))
    pts = np.array([[b.cx, b.cy] for b in bubbles], dtype=np.float32)
    center = pts.mean(axis=0)
    tilt_deg = _grid_tilt_angle_deg(pts)
    aligned = _rotate_points(pts, center, -tilt_deg)
    r_cl = _cluster_1d(aligned[:, 1].tolist(), tolerance=med_h * 0.55)
    c_cl = _cluster_1d(aligned[:, 0].tolist(), tolerance=med_w * 0.55)
    rows = sum(1 for cl in r_cl if len(cl) >= 2)
    cols = sum(1 for cl in c_cl if len(cl) >= 2)
    return rows, cols


def _template_grid_dims(answer_key: dict[str, Any]) -> tuple[int, int]:
    """Cevap anahtarı şablonunun beklenen (satır, sütun) sayısını döner."""
    total_q = int(answer_key.get("total_questions", 0))
    opts = int(answer_key.get("options_per_question", 0))
    if answer_key.get("orientation") == "column_based":
        return opts, total_q
    return total_q, opts


def _estimate_grid_homography(
    answer_key: dict[str, Any],
    student_bubbles: list[Bubble],
    sheet_w: int,
    sheet_h: int,
) -> tuple[np.ndarray | None, dict[str, float], bool, str]:
    """Eğik/perspektifli ve farklı mesafedeki çekimlerde 4 köşe homografisiyle ızgarayı hizalar."""
    tmpl_pts = [
        (opt["cx"] * sheet_w, opt["cy"] * sheet_h)
        for q in answer_key.get("questions", [])
        for opt in q.get("options", [])
    ]
    exp_rows, exp_cols = _template_grid_dims(answer_key)
    stu_rows, stu_cols = _count_grid_dims(student_bubbles)

    if len(tmpl_pts) < 4 or len(student_bubbles) < max(4, int(len(tmpl_pts) * 0.70)):
        return (
            None,
            {"scale_x": 1.0, "scale_y": 1.0, "shift_x": 0.0, "shift_y": 0.0},
            False,
            f"Baloncuk aranıyor ({len(student_bubbles)}/{len(tmpl_pts)})",
        )

    # Satır ve sütun sayısı şablonla birebir eşleşmeli (9 sütunu 10 soruya sıkıştırmayı önler)
    if exp_rows > 0 and exp_cols > 0 and (stu_rows != exp_rows or stu_cols != exp_cols):
        return (
            None,
            {"scale_x": 1.0, "scale_y": 1.0, "shift_x": 0.0, "shift_y": 0.0},
            False,
            f"Form hizalanıyor (beklenen {exp_rows}x{exp_cols}, görülen {stu_rows}x{stu_cols})",
        )

    stu_pts = [(b.cx, b.cy) for b in student_bubbles]
    src_quad = _order_grid_corners(tmpl_pts)
    dst_quad = _order_grid_corners(stu_pts)

    t_w = max(1.0, float(np.linalg.norm(src_quad[1] - src_quad[0])))
    t_h = max(1.0, float(np.linalg.norm(src_quad[3] - src_quad[0])))
    s_w = max(1.0, float(np.linalg.norm(dst_quad[1] - dst_quad[0])))
    s_h = max(1.0, float(np.linalg.norm(dst_quad[3] - dst_quad[0])))

    tmpl_aspect = t_w / t_h
    stu_aspect = s_w / s_h
    aspect_diff = stu_aspect / max(1e-6, tmpl_aspect)

    scale_x = s_w / t_w
    scale_y = s_h / t_h

    if (
        0.45 <= aspect_diff <= 2.20
        and 0.12 <= scale_x <= 8.0
        and 0.12 <= scale_y <= 8.0
    ):
        homography = cv2.getPerspectiveTransform(src_quad, dst_quad)
        meta = {
            "scale_x": round(scale_x, 4),
            "scale_y": round(scale_y, 4),
            "shift_x": round(float(dst_quad[0][0] - src_quad[0][0] * scale_x), 2),
            "shift_y": round(float(dst_quad[0][1] - src_quad[0][1] * scale_y), 2),
        }
        return homography, meta, True, "ok"

    return (
        None,
        {"scale_x": 1.0, "scale_y": 1.0, "shift_x": 0.0, "shift_y": 0.0},
        False,
        "Form açısı çok eğik — kamerayı biraz daha dik tutun",
    )


def _map_point_with_homography(
    x: float,
    y: float,
    homography: np.ndarray | None,
) -> tuple[float, float]:
    if homography is None:
        return x, y
    pt = np.array([[[x, y]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, homography)
    return float(mapped[0, 0, 0]), float(mapped[0, 0, 1])


def _save_graded_visualization(
    warped: np.ndarray,
    mapped_options: dict[int, list[tuple[str, float, float, float, float]]],
    graded_questions: list[dict[str, Any]],
    summary: dict[str, Any],
    orientation: str,
    output_path: Path,
) -> None:
    """Puanlama sonuçlarını öğrenci kağıdı üzerinde renkli ve etiketli kaydeder."""
    vis = warped.copy()
    h_img, w_img = vis.shape[:2]
    is_row_based = orientation == "row_based"

    status_tags = {
        "correct": ("OK", (0, 150, 0)),
        "wrong": ("YANLIS", (0, 0, 220)),
        "blank": ("BOS", (0, 140, 230)),
        "invalid_multiple": ("CIFT", (160, 0, 180)),
    }

    for gq in graded_questions:
        q_id = gq["question_id"]
        status = gq["status"]
        correct_ans = gq["correct_answer"]
        student_ans = gq["student_answer"]
        marked_set = (
            set(student_ans)
            if isinstance(student_ans, list)
            else ({student_ans} if student_ans is not None else set())
        )

        opts = mapped_options.get(q_id, [])
        if not opts:
            continue

        for label, cx, cy, bw, bh in opts:
            rx = max(5, int(round(bw * 0.58)))
            ry = max(5, int(round(bh * 0.58)))
            center = (int(round(cx)), int(round(cy)))

            if label in marked_set:
                if status == "correct":
                    color = (0, 180, 0)
                elif status == "invalid_multiple":
                    color = (180, 0, 200)
                else:
                    color = (0, 0, 230)
                cv2.ellipse(vis, center, (rx, ry), 0, 0, 360, color, 3)
            elif label == correct_ans and status != "correct":
                hint_color = (0, 165, 255) if status == "blank" else (220, 120, 0)
                cv2.ellipse(vis, center, (rx, ry), 0, 0, 360, hint_color, 2)

        tag_text, tag_color = status_tags.get(status, (status.upper(), (80, 80, 80)))
        _, lx, ly, _, lh = opts[-1]
        if is_row_based:
            tag_pos = (min(w_img - 80, int(round(lx)) + 30), int(round(ly)) + 5)
        else:
            tag_pos = (
                max(4, int(round(lx)) - 16),
                min(h_img - 15, int(round(ly + lh * 1.15))),
            )

        cv2.putText(
            vis,
            tag_text,
            tag_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            tag_color,
            2,
            cv2.LINE_AA,
        )

    banner_h = 52
    banner = np.full((banner_h, w_img, 3), (30, 30, 30), dtype=np.uint8)
    summary_text = (
        f"Dogru: {summary['correct']}  |  Yanlis: {summary['wrong']}  |  "
        f"Bos: {summary['blank']}  |  Cift: {summary['invalid_multiple']}  |  "
        f"Net: {summary['net_score']}  |  Puan: %{summary['score_percent']}"
    )
    cv2.putText(
        banner,
        summary_text,
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    combined = np.vstack([vis, banner])
    _save_image_unicode(output_path, combined)


def grade_student_sheet(
    student_image_path: str | Path,
    answer_key_source: str | Path | dict[str, Any],
    output_image_path: str | Path | None = None,
    output_json_path: str | Path | None = None,
    debug_dir: str | Path | None = None,
    wrong_penalty: float = 0.0,
) -> dict[str, Any]:
    """Öğrenci fotoğrafını gölge düzeltmeli OMR motoruyla okur ve puanlar."""
    img_path = Path(student_image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Öğrenci görseli bulunamadı: {img_path}")

    if isinstance(answer_key_source, dict):
        answer_key = answer_key_source
        answer_key_ref = "<in-memory>"
    else:
        key_path = Path(answer_key_source)
        with key_path.open("r", encoding="utf-8") as f:
            answer_key = json.load(f)
        answer_key_ref = str(key_path)

    debug_prefix = (
        Path(debug_dir) / img_path.stem if debug_dir is not None else None
    )

    image = _load_image_unicode(img_path)
    warped, perspective_corrected = warp_paper(image, debug_prefix=debug_prefix)
    sheet_h, sheet_w = warped.shape[:2]

    # Öğrenci kağıdındaki baloncuk ızgarasını tespit ederek 4 köşe homografisiyle hizala
    student_bubbles, norm_gray, adaptive_clean, _ = detect_bubbles(
        warped, debug_prefix=debug_prefix
    )
    homography, align_meta, aligned_ok, _ = _estimate_grid_homography(
        answer_key, student_bubbles, sheet_w, sheet_h
    )
    med_stu_w = float(np.median([b.w for b in student_bubbles])) if student_bubbles else None
    med_stu_h = float(np.median([b.h for b in student_bubbles])) if student_bubbles else None

    raw_measurements: list[tuple[dict[str, Any], list[tuple[str, float]]]] = []
    mapped_options: dict[int, list[tuple[str, float, float, float, float]]] = {}
    all_ratios: list[float] = []

    for q in answer_key.get("questions", []):
        opt_ratios: list[tuple[str, float]] = []
        mapped_list: list[tuple[str, float, float, float, float]] = []
        for opt in q.get("options", []):
            px_cx, px_cy = _map_point_with_homography(
                opt["cx"] * sheet_w, opt["cy"] * sheet_h, homography
            )
            px_w = med_stu_w if (aligned_ok and med_stu_w is not None) else (opt["w"] * sheet_w)
            px_h = med_stu_h if (aligned_ok and med_stu_h is not None) else (opt["h"] * sheet_h)

            ratio = _measure_fill_on_normalized(
                norm_gray, adaptive_clean, px_cx, px_cy, px_w, px_h
            )
            opt_ratios.append((opt["label"], ratio))
            mapped_list.append((opt["label"], px_cx, px_cy, px_w, px_h))
            all_ratios.append(ratio)

        raw_measurements.append((q, opt_ratios))
        mapped_options[q["question_id"]] = mapped_list

    fill_threshold = _compute_fill_threshold(all_ratios)

    graded_questions: list[dict[str, Any]] = []
    correct_count = 0
    wrong_count = 0
    blank_count = 0
    invalid_multiple_count = 0

    for q, opt_ratios in raw_measurements:
        correct_ans = q.get("answer")
        marked = [label for label, r in opt_ratios if r >= fill_threshold]

        student_ans: str | list[str] | None
        if len(marked) == 0:
            student_ans = None
            status = "blank"
            blank_count += 1
        elif len(marked) == 1:
            student_ans = marked[0]
            if student_ans == correct_ans:
                status = "correct"
                correct_count += 1
            else:
                status = "wrong"
                wrong_count += 1
        else:
            student_ans = marked
            status = "invalid_multiple"
            invalid_multiple_count += 1

        graded_questions.append(
            {
                "question_id": q["question_id"],
                "correct_answer": correct_ans,
                "student_answer": student_ans,
                "status": status,
                "fill_ratios": {label: round(r, 4) for label, r in opt_ratios},
            }
        )

    total_questions = len(graded_questions)
    effective_wrong = wrong_count + invalid_multiple_count
    net_score = max(0.0, correct_count - effective_wrong * wrong_penalty)
    score_percent = (
        round((correct_count / float(total_questions)) * 100.0, 2)
        if total_questions > 0
        else 0.0
    )

    result: dict[str, Any] = {
        "student_image": str(img_path),
        "answer_key_source": answer_key_ref,
        "orientation": answer_key.get("orientation"),
        "perspective_corrected": perspective_corrected,
        "grid_alignment": align_meta,
        "fill_threshold": round(fill_threshold, 4),
        "summary": {
            "total_questions": total_questions,
            "correct": correct_count,
            "wrong": wrong_count,
            "blank": blank_count,
            "invalid_multiple": invalid_multiple_count,
            "wrong_penalty": wrong_penalty,
            "net_score": round(net_score, 2),
            "score_percent": score_percent,
        },
        "questions": graded_questions,
    }

    json_path = (
        Path(output_json_path)
        if output_json_path is not None
        else img_path.with_name(f"{img_path.stem}_graded.json")
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if output_image_path is not None:
        _save_graded_visualization(
            warped,
            mapped_options,
            graded_questions,
            result["summary"],
            answer_key.get("orientation", "row_based"),
            Path(output_image_path),
        )

    return result


def _encode_image_bytes(image: np.ndarray, ext: str = ".jpg", quality: int = 85) -> bytes:
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError("Görüntü bellekte kodlanamadı.")
    return encoded.tobytes()


def extract_answer_key_from_bytes(image_bytes: bytes) -> dict[str, Any]:
    """Diske hiçbir dosya yazmadan ham görüntü baytlarından cevap anahtarı şablonu çıkarır."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Görüntü baytları çözümlenemedi.")

    warped, perspective_corrected = warp_paper(image, debug_prefix=None)
    sheet_h, sheet_w = warped.shape[:2]

    bubbles, _, _, fill_threshold = detect_bubbles(warped, debug_prefix=None)
    if not bubbles:
        raise RuntimeError("Kağıt üzerinde işaretleme baloncuğu tespit edilemedi.")

    orientation, orientation_analysis = _analyze_orientation(bubbles)
    questions = _group_questions(bubbles, orientation, sheet_w, sheet_h)
    option_counts = [len(q["options"]) for q in questions]
    options_per_question = (
        int(round(float(np.median(option_counts)))) if option_counts else 0
    )

    return {
        "source_image": "<in-memory>",
        "perspective_corrected": perspective_corrected,
        "sheet_size": {"width": sheet_w, "height": sheet_h},
        "fill_threshold": round(fill_threshold, 4),
        "orientation": orientation,
        "orientation_analysis": orientation_analysis,
        "total_questions": len(questions),
        "options_per_question": options_per_question,
        "questions": questions,
    }


def _render_graded_image(
    warped: np.ndarray,
    mapped_options: dict[int, list[tuple[str, float, float, float, float]]],
    graded_questions: list[dict[str, Any]],
    summary: dict[str, Any],
    orientation: str,
) -> np.ndarray:
    """Puanlama sonuçlarını öğrenci kağıdı üzerinde renkli ve etiketli numpy dizisi olarak üretir."""
    vis = warped.copy()
    h_img, w_img = vis.shape[:2]
    is_row_based = orientation == "row_based"

    status_tags = {
        "correct": ("OK", (0, 150, 0)),
        "wrong": ("YANLIS", (0, 0, 220)),
        "blank": ("BOS", (0, 140, 230)),
        "invalid_multiple": ("CIFT", (160, 0, 180)),
    }

    for gq in graded_questions:
        q_id = gq["question_id"]
        status = gq["status"]
        correct_ans = gq["correct_answer"]
        student_ans = gq["student_answer"]
        marked_set = (
            set(student_ans)
            if isinstance(student_ans, list)
            else ({student_ans} if student_ans is not None else set())
        )

        opts = mapped_options.get(q_id, [])
        if not opts:
            continue

        for label, cx, cy, bw, bh in opts:
            rx = max(5, int(round(bw * 0.58)))
            ry = max(5, int(round(bh * 0.58)))
            center = (int(round(cx)), int(round(cy)))

            if label in marked_set:
                if status == "correct":
                    color = (0, 180, 0)
                elif status == "invalid_multiple":
                    color = (180, 0, 200)
                else:
                    color = (0, 0, 230)
                cv2.ellipse(vis, center, (rx, ry), 0, 0, 360, color, 3)
            elif label == correct_ans and status != "correct":
                hint_color = (0, 165, 255) if status == "blank" else (220, 120, 0)
                cv2.ellipse(vis, center, (rx, ry), 0, 0, 360, hint_color, 2)

        tag_text, tag_color = status_tags.get(status, (status.upper(), (80, 80, 80)))
        _, lx, ly, _, lh = opts[-1]
        if is_row_based:
            tag_pos = (min(w_img - 80, int(round(lx)) + 30), int(round(ly)) + 5)
        else:
            tag_pos = (
                max(4, int(round(lx)) - 16),
                min(h_img - 15, int(round(ly + lh * 1.15))),
            )

        cv2.putText(
            vis,
            tag_text,
            tag_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            tag_color,
            2,
            cv2.LINE_AA,
        )

    banner_h = 52
    banner = np.full((banner_h, w_img, 3), (30, 30, 30), dtype=np.uint8)
    summary_text = (
        f"Dogru: {summary['correct']}  |  Yanlis: {summary['wrong']}  |  "
        f"Bos: {summary['blank']}  |  Cift: {summary['invalid_multiple']}  |  "
        f"Net: {summary['net_score']}  |  Puan: %{summary['score_percent']}"
    )
    cv2.putText(
        banner,
        summary_text,
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([vis, banner])


def grade_student_frame_from_bytes(
    image_bytes: bytes,
    answer_key: dict[str, Any],
    wrong_penalty: float = 0.0,
    include_annotated_jpeg: bool = True,
) -> tuple[dict[str, Any], bytes | None]:
    """Diske hiç yazmadan canlı kamera karesini RAM'de puanlar ve opsiyonel JPEG döner."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Kamera karesi çözümlenemedi.")

    warped, perspective_corrected = warp_paper(image, debug_prefix=None)
    sheet_h, sheet_w = warped.shape[:2]

    student_bubbles, norm_gray, adaptive_clean, _ = detect_bubbles(
        warped, debug_prefix=None
    )

    expected_bubbles = sum(len(q.get("options", [])) for q in answer_key.get("questions", []))
    homography, _, aligned_ok, align_reason = _estimate_grid_homography(
        answer_key, student_bubbles, sheet_w, sheet_h
    )
    if not aligned_ok:
        return (
            {
                "detected": False,
                "reason": align_reason,
                "detected_bubbles": len(student_bubbles),
                "expected_bubbles": expected_bubbles,
            },
            None,
        )

    med_stu_w = float(np.median([b.w for b in student_bubbles]))
    med_stu_h = float(np.median([b.h for b in student_bubbles]))

    raw_measurements: list[tuple[dict[str, Any], list[tuple[str, float]]]] = []
    mapped_options: dict[int, list[tuple[str, float, float, float, float]]] = {}
    all_ratios: list[float] = []

    for q in answer_key.get("questions", []):
        opt_ratios: list[tuple[str, float]] = []
        mapped_list: list[tuple[str, float, float, float, float]] = []
        for opt in q.get("options", []):
            px_cx, px_cy = _map_point_with_homography(
                opt["cx"] * sheet_w, opt["cy"] * sheet_h, homography
            )
            px_w = med_stu_w
            px_h = med_stu_h

            ratio = _measure_fill_on_normalized(
                norm_gray, adaptive_clean, px_cx, px_cy, px_w, px_h
            )
            opt_ratios.append((opt["label"], ratio))
            mapped_list.append((opt["label"], px_cx, px_cy, px_w, px_h))
            all_ratios.append(ratio)

        raw_measurements.append((q, opt_ratios))
        mapped_options[q["question_id"]] = mapped_list

    fill_threshold = _compute_fill_threshold(all_ratios)

    graded_questions: list[dict[str, Any]] = []
    correct_count = 0
    wrong_count = 0
    blank_count = 0
    invalid_multiple_count = 0

    for q, opt_ratios in raw_measurements:
        correct_ans = q.get("answer")
        marked = [label for label, r in opt_ratios if r >= fill_threshold]

        student_ans: str | list[str] | None
        if len(marked) == 0:
            student_ans = None
            status = "blank"
            blank_count += 1
        elif len(marked) == 1:
            student_ans = marked[0]
            if student_ans == correct_ans:
                status = "correct"
                correct_count += 1
            else:
                status = "wrong"
                wrong_count += 1
        else:
            student_ans = marked
            status = "invalid_multiple"
            invalid_multiple_count += 1

        graded_questions.append(
            {
                "question_id": q["question_id"],
                "correct_answer": correct_ans,
                "student_answer": student_ans,
                "status": status,
                "fill_ratios": {label: round(r, 4) for label, r in opt_ratios},
            }
        )

    total_questions = len(graded_questions)
    effective_wrong = wrong_count + invalid_multiple_count
    net_score = max(0.0, correct_count - effective_wrong * wrong_penalty)
    score_percent = (
        round((correct_count / float(total_questions)) * 100.0, 2)
        if total_questions > 0
        else 0.0
    )

    result: dict[str, Any] = {
        "detected": True,
        "orientation": answer_key.get("orientation"),
        "perspective_corrected": perspective_corrected,
        "fill_threshold": round(fill_threshold, 4),
        "summary": {
            "total_questions": total_questions,
            "correct": correct_count,
            "wrong": wrong_count,
            "blank": blank_count,
            "invalid_multiple": invalid_multiple_count,
            "wrong_penalty": wrong_penalty,
            "net_score": round(net_score, 2),
            "score_percent": score_percent,
        },
        "questions": graded_questions,
    }

    annotated_bytes: bytes | None = None
    if include_annotated_jpeg:
        vis = _render_graded_image(
            warped,
            mapped_options,
            graded_questions,
            result["summary"],
            answer_key.get("orientation", "row_based"),
        )
        annotated_bytes = _encode_image_bytes(vis, ext=".jpg", quality=82)

    return result, annotated_bytes


def _resolve_image_path(base_dir: Path, stem: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG"):
        candidate = base_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{stem}.(jpg/jpeg/png) bulunamadı: {base_dir}")


def _run_pair(
    test_dir: Path,
    key_stem: str,
    student_stem: str,
    out_image_name: str,
    debug_subdir: str,
) -> None:
    key_img = _resolve_image_path(test_dir, key_stem)
    student_img = _resolve_image_path(test_dir, student_stem)
    debug_dir = test_dir / debug_subdir
    graded_out_img = test_dir / out_image_name

    print(f"=== {key_img.name} -> {student_img.name} ===")
    key_data = extract_answer_key(key_img, debug_dir=debug_dir)
    print(
        f"  [Anahtar] Yönelim: {key_data['orientation']} | "
        f"Perspektif: {key_data['perspective_corrected']} | "
        f"Soru: {key_data['total_questions']} | "
        f"Şık: {key_data['options_per_question']} | "
        f"Eşik: {key_data['fill_threshold']}"
    )
    print("  [Anahtar] Cevaplar:", [q["answer"] for q in key_data["questions"]])

    report = grade_student_sheet(
        student_img,
        key_data,
        output_image_path=graded_out_img,
        debug_dir=debug_dir,
    )
    print("  [Öğrenci] Hizalama:", report["grid_alignment"])
    print("  [Öğrenci] Eşik:", report["fill_threshold"])
    print("  [Öğrenci] Cevaplar:", [q["student_answer"] for q in report["questions"]])
    print("  [Öğrenci] Özet:", report["summary"])
    print(f"  [Çıktı]   {graded_out_img}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Gerçek fotoğraf OMR motoru")
    parser.add_argument("--key", help="Cevap anahtarı görsel yolu", default=None)
    parser.add_argument("--student", help="Öğrenci görsel yolu", default=None)
    parser.add_argument("--out", help="Puanlanmış çıktı görsel yolu", default=None)
    parser.add_argument("--debug-dir", help="Ara debug görselleri klasörü", default=None)
    args = parser.parse_args()

    if args.key and args.student:
        key_path = Path(args.key)
        student_path = Path(args.student)
        out_path = Path(args.out) if args.out else student_path.with_name(f"{student_path.stem}_graded_output.png")
        dbg_dir = Path(args.debug_dir) if args.debug_dir else student_path.parent / f"debug_{student_path.stem}"
        k_data = extract_answer_key(key_path, debug_dir=dbg_dir)
        rep = grade_student_sheet(student_path, k_data, output_image_path=out_path, debug_dir=dbg_dir)
        print("Anahtar:", [q["answer"] for q in k_data["questions"]])
        print("Öğrenci:", [q["student_answer"] for q in rep["questions"]])
        print("Özet:", rep["summary"])
    else:
        test_dir = Path(__file__).resolve().parents[1] / "test_images"
        _run_pair(test_dir, "real_key", "real_student", "real_graded_output.png", "debug_real")
        try:
            _resolve_image_path(test_dir, "real_key_2")
            _resolve_image_path(test_dir, "real_student_2")
            _run_pair(test_dir, "real_key_2", "real_student_2", "real_graded_output_2.png", "debug_real_2")
        except FileNotFoundError:
            pass
