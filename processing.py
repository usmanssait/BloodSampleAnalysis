"""
Microscopic Blood Cell Counter & Anomaly Detector
Image & Video Processing Pipeline

Student: Usman Sait | Roll No. 16 | Div B | Batch T5
College: K. J. Somaiya Institute of Technology
Subject: Image & Video Processing Mini Project

This module implements the 7-stage computer-vision pipeline:
1. Acquisition & Color representation (RGB, Grayscale, HSV, CIE Lab)
2. Contrast Enhancement (CLAHE) & Noise Filtering
3. Binarization / Segmentation (Otsu THRESH_BINARY_INV with Adaptive fallback)
4. Morphological Cleaning (Opening & Closing)
5. Touching-Cell Separation (Marker-Controlled Watershed via Distance Transform)
6. Contour Analysis & Geometric/Color Feature Extraction
7. Visual Overlays, Quantitative Statistics & CSV Export
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Headless backend for thread-safe plot generation
import matplotlib.pyplot as plt

from classification import (
    classify_records,
    CLASS_NORMAL_RBC,
    CLASS_ABNORMAL_RBC,
    CLASS_WBC,
    CLASS_PLATELET,
    CLASS_UNKNOWN
)


def load_and_validate_image(filepath: str):
    """
    Loads an image from disk using cv2.imread and validates its integrity.
    
    Returns:
        tuple: (bgr_image, width, height, channels, error_message)
    """
    if not os.path.exists(filepath):
        return None, 0, 0, 0, f"File does not exist: {filepath}"
    
    # Read image in standard BGR color space
    bgr = cv2.imread(filepath, cv2.IMREAD_COLOR)
    if bgr is None:
        return None, 0, 0, 0, f"Unable to decode image file. Format may be corrupted or unsupported: {filepath}"
    
    h, w, c = bgr.shape
    if h < 32 or w < 32:
        return None, w, h, c, f"Image dimensions too small ({w}x{h}) for microscopic cell analysis."
        
    return bgr, w, h, c, None


def run_pipeline(
    bgr_image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
    blur_kernel: int = 5,
    threshold_method: str = "otsu",  # "otsu" or "adaptive"
    dist_thresh_ratio: float = 0.52,
    min_cell_area: int = 10
) -> dict:
    """
    Executes the complete microscopic cell segmentation and feature extraction pipeline.
    
    Returns a dictionary containing:
        - stages: dict of images for each stage of the pipeline
        - records: list of feature dictionaries for all detected cells
        - dataframe: pandas DataFrame of extracted cell features
        - summary: dict of counts and percentages per cell category
        - overlay_rgb: final RGB image with categorized bounding boxes and contours
    """
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Invalid or empty input image provided to pipeline.")

    # -------------------------------------------------------------------------
    # STAGE 1: COLOR SPACE CONVERSIONS & ILLUMINATION COMPENSATION
    # -------------------------------------------------------------------------
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2Lab)
    assert gray.shape[:2] == bgr_image.shape[:2]

    # In Giemsa/Wright-stained peripheral smears, hemoglobin absorbs green light strongly.
    # The slide background glass is pale, while cells (RBCs, WBCs, platelets) absorb light.
    green = bgr_image[:, :, 1]
    
    # Illumination background estimation: large morphological structuring element
    # estimates uneven slide background lighting and cancels out vignetting/condenser gradients
    bg_se = cv2.getStructuringElement(cv2.MORPH_RECT, (41, 41))
    bg_glass = cv2.morphologyEx(green, cv2.MORPH_DILATE, bg_se)
    cell_contrast = cv2.subtract(bg_glass, green)
    cell_response = cell_contrast

    # -------------------------------------------------------------------------
    # STAGE 2: PRE-PROCESSING & CONTRAST ENHANCEMENT
    # -------------------------------------------------------------------------
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_grid_size, tile_grid_size)
    )
    enhanced_cell = clahe.apply(cell_response)

    # Gaussian smoothing to suppress sensor grain while retaining cell margins
    ksize = blur_kernel if blur_kernel % 2 != 0 else blur_kernel + 1
    blurred = cv2.GaussianBlur(enhanced_cell, (ksize, ksize), 0)

    # -------------------------------------------------------------------------
    # STAGE 3: SEGMENTATION / THRESHOLDING
    # -------------------------------------------------------------------------
    if threshold_method.lower() == "adaptive":
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=-3
        )
    else:
        # Robust Cytological Thresholding:
        # Standard Otsu can get pulled excessively high if hyperchromatic WBC nuclei are present.
        # We compute Otsu and Triangle thresholds to ensure the cutoff cleanly separates
        # background glass from ALL stained cellular bodies (RBCs, WBCs, platelets).
        otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        tri_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
        
        # When WBCs are present, Otsu can overshoot (>120); Triangle or capped Otsu protects RBCs
        if otsu_val > 100 and tri_val > 0:
            effective_thresh = min(otsu_val, max(tri_val, 28.0))
        else:
            effective_thresh = max(otsu_val, 24.0)

        _, binary = cv2.threshold(
            blurred,
            effective_thresh,
            255,
            cv2.THRESH_BINARY
        )

        # Separate Small-Object Pathway: Capture faint azurophilic platelets that absorb Giemsa dye
        sat_channel = hsv[:, :, 1]
        platelet_stain = (sat_channel >= 30) & (cell_response >= 18)
        binary = binary | np.uint8(platelet_stain * 255)

    # -------------------------------------------------------------------------
    # STAGE 4: MORPHOLOGICAL CLEANING & CENTRAL PALLOR HOLE-FILLING
    # -------------------------------------------------------------------------
    # 4.1 Reliable hole-filling: border-padded flood-fill ensures RBC central pallors
    # are completely filled into solid discs without risk of border-cell failure
    h_bin, w_bin = binary.shape
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    flood_crop = flood[1:-1, 1:-1]
    assert flood_crop.shape == binary.shape
    filled = binary | cv2.bitwise_not(flood_crop)

    # 4.2 Gentle morphological cleaning: 3x3 opening removes single-pixel dust,
    # with preservation of small stained biological structures (platelets)
    kernel_3x3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel_3x3, iterations=1)
    
    # Recover stained micro-cellular bodies that 3x3 opening eroded away
    diff = cv2.subtract(filled, opened)
    n_diff, l_diff, s_diff, _ = cv2.connectedComponentsWithStats(diff)
    morph_clean = opened.copy()
    sat_channel = hsv[:, :, 1]
    for i in range(1, n_diff):
        d_area = s_diff[i, cv2.CC_STAT_AREA]
        if 8 <= d_area < 80:
            dx, dy, dw, dh = s_diff[i, cv2.CC_STAT_LEFT], s_diff[i, cv2.CC_STAT_TOP], s_diff[i, cv2.CC_STAT_WIDTH], s_diff[i, cv2.CC_STAT_HEIGHT]
            if np.mean(sat_channel[dy:dy+dh, dx:dx+dw]) >= 24:
                morph_clean[l_diff == i] = 255

    # 4.3 Pre-Watershed Boundary Exclusion:
    # Identify objects directly intersecting the image sensor boundary BEFORE watershed/fragmentation.
    # Cropped border RBCs lack complete cell bodies, and allowing them into watershed causes them to
    # fragment into spurious platelet-sized pieces. We exclude the entire connected boundary object.
    h_img, w_img = morph_clean.shape[:2]
    num_cc_pre, cc_labels_pre, _, _ = cv2.connectedComponentsWithStats(morph_clean)
    boundary_mask = np.zeros((h_img, w_img), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True

    border_lbls = np.unique(cc_labels_pre[boundary_mask])
    border_lbls = border_lbls[border_lbls > 0]
    border_objects_count = len(border_lbls)

    for b_lbl in border_lbls:
        morph_clean[cc_labels_pre == b_lbl] = 0

    # -------------------------------------------------------------------------
    # STAGE 5: TOUCHING CELL SEPARATION (MARKER-CONTROLLED WATERSHED)
    # -------------------------------------------------------------------------
    # 5.1 Distance Transform: compute Euclidean distance relief
    dist_transform = cv2.distanceTransform(morph_clean, cv2.DIST_L2, 5)
    assert dist_transform.shape == morph_clean.shape
    
    # 5.2 Multi-Scale Adaptive Peak Detection per Connected Component:
    # Uses fine-grained local maxima detection, scale-adaptive non-maximum suppression (NMS),
    # and saddle-valley verification to separate both touching RBCs and attached platelets/debris
    # without over-splitting genuine irregular cells (sickles, elliptocytes, teardrops).
    sure_fg = np.zeros_like(morph_clean)

    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(morph_clean)
    for c_idx in range(1, num_cc):
        comp_area = cc_stats[c_idx, cv2.CC_STAT_AREA]
        if comp_area < min_cell_area:
            continue

        comp_mask = (cc_labels == c_idx)
        comp_dist = np.zeros_like(dist_transform)
        comp_dist[comp_mask] = dist_transform[comp_mask]
        max_c = float(comp_dist.max())
        if max_c <= 0:
            continue

        # Very small isolated debris or low relief -> exactly 1 seed
        if comp_area < 60 or max_c < 2.5:
            max_pt = np.unravel_index(np.argmax(comp_dist), comp_dist.shape)
            sure_fg[max_pt] = 255
            continue

        # Find 3x3 local maxima with minimum relief threshold (>= 1.8 px to ignore edge discretization jitter)
        k_cand = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cand_dilated = cv2.dilate(comp_dist, k_cand)
        cand_mask = (comp_dist == cand_dilated) & (comp_dist >= 1.8) & comp_mask

        cand_pts = np.argwhere(cand_mask)  # list of [y, x]
        if len(cand_pts) == 0:
            max_pt = np.unravel_index(np.argmax(comp_dist), comp_dist.shape)
            sure_fg[max_pt] = 255
            continue

        # Sort candidates descending by distance value (largest cell centers prioritized)
        cand_pts = sorted(cand_pts, key=lambda pt: comp_dist[pt[0], pt[1]], reverse=True)
        accepted_pts = []

        for pt in cand_pts:
            y1, x1 = int(pt[0]), int(pt[1])
            d1 = comp_dist[y1, x1]
            ok = True
            for acc in accepted_pts:
                y0, x0 = int(acc[0]), int(acc[1])
                d0 = comp_dist[y0, x0]
                dist_between = np.hypot(x1 - x0, y1 - y0)
                
                # Physical minimum separation between two distinct cell bodies:
                # Proportional to the sum of their radii (R0 + R1), enabling separation of
                # small platelets (R ~ 2.5-3 px) touching large RBCs (R ~ 11-14 px)
                min_sep = max(3.5, 0.72 * (d0 + d1))
                if dist_between < min_sep:
                    ok = False
                    break

                # Saddle-valley verification: ensure an actual constriction/valley exists
                # between the two bodies along the straight line connecting their centers
                steps = max(2, int(np.ceil(dist_between)))
                ts = np.linspace(0, 1, steps)
                xs = np.clip(np.round(x0 + ts * (x1 - x0)).astype(int), 0, comp_dist.shape[1] - 1)
                ys = np.clip(np.round(y0 + ts * (y1 - y0)).astype(int), 0, comp_dist.shape[0] - 1)
                line_vals = comp_dist[ys, xs]
                if np.min(line_vals) > 0.88 * min(d0, d1):
                    ok = False
                    break

            if ok:
                accepted_pts.append(pt)

        if len(accepted_pts) == 0:
            max_pt = np.unravel_index(np.argmax(comp_dist), comp_dist.shape)
            sure_fg[max_pt] = 255
        else:
            for y_pt, x_pt in accepted_pts:
                seed_radius = max(1, int(round(float(comp_dist[y_pt, x_pt]) * 0.35)))
                cv2.circle(sure_fg, (int(x_pt), int(y_pt)), seed_radius, 255, -1)

    # 5.3 Watershed Markers initialization
    num_markers, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1

    # Undisputed background: strictly morph_clean == 0 (slide background glass)
    # Transition boundary zone inside cells to be flooded: morph_clean == 255 and sure_fg == 0
    unknown = cv2.subtract(morph_clean, sure_fg)
    markers[unknown == 255] = 0
    markers[morph_clean == 0] = 1

    # 5.4 Run OpenCV Watershed algorithm
    image = bgr_image
    mask = morph_clean
    assert image.shape[:2] == mask.shape[:2]
    assert markers.shape[:2] == image.shape[:2]
    assert markers.dtype == np.int32
    ws_input = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    watershed_markers = markers.copy()
    cv2.watershed(ws_input, watershed_markers)

    # -------------------------------------------------------------------------
    # STAGE 6: CONTOUR DETECTION & FEATURE EXTRACTION
    # -------------------------------------------------------------------------
    raw_records = []
    cell_id_counter = 1
    border_removed_count = border_objects_count

    # Extract individual cell basins from watershed markers (marker values >= 2)
    for marker_idx in range(2, num_markers + 1):
        cell_mask = np.uint8(watershed_markers == marker_idx)
        if cv2.countNonZero(cell_mask) < 8:
            continue

        # Isthmus / attached satellite detachment:
        # If an RBC-sized basin (area >= 160) has a tiny attached platelet/debris satellite
        # connected only by an ultra-thin isthmus (<= 2 px neck), separate the satellite
        # from the primary RBC body so the RBC's true morphology is undistorted.
        if cv2.countNonZero(cell_mask) >= 160:
            opened_cell = cv2.morphologyEx(cell_mask, cv2.MORPH_OPEN, kernel_3x3)
            n_sub, sub_labels, sub_stats, _ = cv2.connectedComponentsWithStats(opened_cell)
            if n_sub > 2:
                sub_areas = [sub_stats[i, cv2.CC_STAT_AREA] for i in range(1, n_sub)]
                max_idx = int(np.argmax(sub_areas)) + 1
                max_sub = sub_stats[max_idx, cv2.CC_STAT_AREA]
                if any(a < 60 and a < 0.25 * max_sub for a in sub_areas):
                    is_main = (sub_labels == max_idx)
                    cell_mask = cv2.morphologyEx(np.uint8(is_main * 255), cv2.MORPH_DILATE, kernel_3x3) & cell_mask

        contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Choose primary contour of this basin
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        if area < 8:
            continue

        perimeter = float(cv2.arcLength(cnt, True))
        if perimeter > 0:
            circularity = float((4.0 * np.pi * area) / (perimeter ** 2))
        else:
            circularity = 0.0
        circularity = min(1.0, max(0.0, circularity))

        # Bounding box & Aspect Ratio
        x, y, w, h = cv2.boundingRect(cnt)

        # 1. BORDER CELLS EXCLUSION (Geometric check on contour & bounding box)
        # Any detected object whose contour touches any image boundary is a cropped cell
        # and must be excluded from final results/classification.
        is_border = (
            x <= 1 or y <= 1 or (x + w) >= w_bin - 1 or (y + h) >= h_bin - 1 or
            np.any(cnt[:, :, 0] <= 1) or np.any(cnt[:, :, 1] <= 1) or
            np.any(cnt[:, :, 0] >= w_bin - 2) or np.any(cnt[:, :, 1] >= h_bin - 2)
        )
        if is_border:
            border_removed_count += 1
            continue
        if len(cnt) >= 5:
            try:
                (ellipse_cx, ellipse_cy), (d1, d2), angle = cv2.fitEllipse(cnt)
                major_axis = max(d1, d2)
                minor_axis = min(d1, d2)
                aspect_ratio = float(major_axis / (minor_axis + 1e-6))
            except Exception:
                aspect_ratio = float(max(w, h) / (min(w, h) + 1e-6))
        else:
            aspect_ratio = float(max(w, h) / (min(w, h) + 1e-6))
        aspect_ratio = max(1.0, aspect_ratio)

        # Solidity: Area / Convex Hull Area
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / (hull_area + 1e-6)) if hull_area > 0 else 1.0
        solidity = min(1.0, max(0.0, solidity))

        # Extent: Area / Bounding Box Area
        bbox_area = float(w * h)
        extent = float(area / (bbox_area + 1e-6))
        extent = min(1.0, max(0.0, extent))

        # Equivalent Diameter: sqrt(4 * Area / pi)
        eq_diameter = float(np.sqrt(4.0 * area / np.pi))

        # Centroid
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = x + w // 2, y + h // 2

        # Color features computed strictly inside the cell mask
        mean_rgb = cv2.mean(rgb, mask=cell_mask)[:3]
        mean_hsv = cv2.mean(hsv, mask=cell_mask)[:3]
        mean_lab = cv2.mean(lab, mask=cell_mask)[:3]

        # Compute minimum intensity and chromatin count inside cell_mask
        gray_pixels = gray[cell_mask > 0]
        min_intensity = float(np.min(gray_pixels)) if len(gray_pixels) > 0 else 255.0
        hsv_pixels = hsv[cell_mask > 0]
        chromatin_count = int(np.sum((hsv_pixels[:, 2] < 120) & (hsv_pixels[:, 1] > 30))) if len(hsv_pixels) > 0 else 0

        record = {
            'id': cell_id_counter,
            'x': int(x),
            'y': int(y),
            'width': int(w),
            'height': int(h),
            'cx': int(cx),
            'cy': int(cy),
            'area': round(area, 2),
            'perimeter': round(perimeter, 2),
            'circularity': round(circularity, 4),
            'aspect_ratio': round(aspect_ratio, 3),
            'solidity': round(solidity, 4),
            'extent': round(extent, 4),
            'eq_diameter': round(eq_diameter, 2),
            'mean_r': round(mean_rgb[0], 1),
            'mean_g': round(mean_rgb[1], 1),
            'mean_b': round(mean_rgb[2], 1),
            'mean_h': round(mean_hsv[0], 1),
            'mean_s': round(mean_hsv[1], 1),
            'mean_v': round(mean_hsv[2], 1),
            'lab_a': round(mean_lab[1], 1),
            'lab_b': round(mean_lab[2], 1),
            'min_intensity': round(min_intensity, 1),
            'chromatin_count': chromatin_count,
            '_contour': cnt
        }
        raw_records.append(record)
        cell_id_counter += 1

    # -------------------------------------------------------------------------
    # STAGE 7: CLASSIFICATION & ANOMALY DETECTION
    # -------------------------------------------------------------------------
    classified_records = classify_records(raw_records)

    # Separate genuine cells from sub-cellular debris
    valid_cells = [c for c in classified_records if c['class'] != CLASS_UNKNOWN]
    debris_records = [c for c in classified_records if c['class'] == CLASS_UNKNOWN]

    # -------------------------------------------------------------------------
    # VISUAL OVERLAY GENERATION
    # Colors: GREEN = Normal RBC, BLUE = WBC, RED = Abnormal RBC, ORANGE = Platelet
    # -------------------------------------------------------------------------
    overlay_rgb = rgb.copy()

    for cell in valid_cells:
        cid = cell['id']
        x, y, w, h = cell['x'], cell['y'], cell['width'], cell['height']
        cnt = cell.get('_contour')
        cls_name = cell['class']

        if cls_name == CLASS_NORMAL_RBC:
            # Green contour
            color = (34, 197, 94)
            if cnt is not None:
                cv2.drawContours(overlay_rgb, [cnt], -1, color, 2)
            cv2.putText(overlay_rgb, f"#{cid}", (x, max(12, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

        elif cls_name == CLASS_WBC:
            # Blue bounding box & double contour
            color = (59, 130, 246)
            cv2.rectangle(overlay_rgb, (x, y), (x + w, y + h), color, 2)
            if cnt is not None:
                cv2.drawContours(overlay_rgb, [cnt], -1, color, 1)
            cv2.putText(overlay_rgb, f"WBC #{cid}", (x, max(14, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

        elif cls_name == CLASS_ABNORMAL_RBC:
            # Red bounding box & contour
            color = (239, 68, 68)
            cv2.rectangle(overlay_rgb, (x, y), (x + w, y + h), color, 2)
            if cnt is not None:
                cv2.drawContours(overlay_rgb, [cnt], -1, color, 2)
            cv2.putText(overlay_rgb, f"Abn #{cid}", (x, max(14, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

        elif cls_name == CLASS_PLATELET:
            # Orange marker / box
            color = (249, 115, 22)
            cv2.rectangle(overlay_rgb, (x, y), (x + w, y + h), color, 1)
            cv2.putText(overlay_rgb, f"Plt #{cid}", (x, max(12, y - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)

    # Clean records without temporary internal contour
    clean_records = []
    for cell in valid_cells:
        rec = {k: v for k, v in cell.items() if k != '_contour'}
        clean_records.append(rec)

    # -------------------------------------------------------------------------
    # QUANTITATIVE SUMMARY
    # -------------------------------------------------------------------------
    total_cells = len(clean_records)
    normal_rbc = sum(1 for c in clean_records if c['class'] == CLASS_NORMAL_RBC)
    abnormal_rbc = sum(1 for c in clean_records if c['class'] == CLASS_ABNORMAL_RBC)
    wbc_count = sum(1 for c in clean_records if c['class'] == CLASS_WBC)
    platelet_count = sum(1 for c in clean_records if c['class'] == CLASS_PLATELET)
    debris_count = len(debris_records)

    summary = {
        'total_cells': total_cells,
        'normal_rbc_count': normal_rbc,
        'normal_rbc_pct': round((normal_rbc / total_cells * 100), 2) if total_cells > 0 else 0.0,
        'abnormal_rbc_count': abnormal_rbc,
        'abnormal_rbc_pct': round((abnormal_rbc / total_cells * 100), 2) if total_cells > 0 else 0.0,
        'wbc_count': wbc_count,
        'wbc_pct': round((wbc_count / total_cells * 100), 2) if total_cells > 0 else 0.0,
        'platelet_count': platelet_count,
        'platelet_pct': round((platelet_count / total_cells * 100), 2) if total_cells > 0 else 0.0,
        'unknown_count': debris_count,
        'unknown_pct': round((debris_count / total_cells * 100), 2) if total_cells > 0 else 0.0,
        'debris_count': debris_count,
        'border_objects_removed': border_removed_count
    }

    df = pd.DataFrame(clean_records)

    # -------------------------------------------------------------------------
    # INTERMEDIATE STAGE IMAGES FOR 7-STAGE INSPECTOR
    # -------------------------------------------------------------------------
    # Normalize distance transform for RGB display
    dist_norm = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX)
    dist_colormap = cv2.applyColorMap(np.uint8(dist_norm), cv2.COLORMAP_JET)
    dist_colormap_rgb = cv2.cvtColor(dist_colormap, cv2.COLOR_BGR2RGB)

    # Colorize watershed markers
    # Watershed boundaries are marked with -1
    marker_display = np.zeros_like(rgb)
    np.random.seed(42)
    colors = np.random.randint(40, 240, size=(num_markers + 2, 3), dtype=np.uint8)
    for m in range(1, num_markers + 1):
        marker_display[watershed_markers == m] = colors[m]
    marker_display[watershed_markers == -1] = [255, 255, 255]  # Watershed dams in white

    stages = {
        '1_original': rgb,
        '2_enhanced': cv2.cvtColor(enhanced_cell, cv2.COLOR_GRAY2RGB),
        '3_binary': cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB),
        '4_morph': cv2.cvtColor(morph_clean, cv2.COLOR_GRAY2RGB),
        '5_distance': dist_colormap_rgb,
        '6_watershed': marker_display,
        '7_overlay': overlay_rgb
    }

    return {
        'stages': stages,
        'records': clean_records,
        'dataframe': df,
        'summary': summary,
        'overlay_rgb': overlay_rgb
    }


def export_results(records_df: pd.DataFrame, summary: dict, output_dir: str = "results") -> dict:
    """
    Exports feature DataFrame to cell_results.csv and summary statistics to summary.csv.
    Generates Matplotlib distribution histograms.
    """
    os.makedirs(output_dir, exist_ok=True)
    cell_csv_path = os.path.join(output_dir, "cell_results.csv")
    summary_csv_path = os.path.join(output_dir, "summary.csv")
    histogram_path = os.path.join(output_dir, "histograms.png")

    # 1. Export per-cell feature records
    if records_df is not None and not records_df.empty:
        records_df.to_csv(cell_csv_path, index=False)
    else:
        # Create empty dataframe with schema
        empty_cols = ['id', 'x', 'y', 'width', 'height', 'area', 'perimeter',
                      'circularity', 'aspect_ratio', 'solidity', 'extent',
                      'mean_r', 'mean_g', 'mean_b', 'mean_h', 'mean_s', 'mean_v',
                      'lab_a', 'lab_b', 'class', 'anomaly', 'anomaly_reason']
        pd.DataFrame(columns=empty_cols).to_csv(cell_csv_path, index=False)

    # 2. Export summary categories
    summary_rows = [
        {'cell_type': CLASS_NORMAL_RBC, 'count': summary.get('normal_rbc_count', 0), 'percentage': summary.get('normal_rbc_pct', 0.0)},
        {'cell_type': CLASS_ABNORMAL_RBC, 'count': summary.get('abnormal_rbc_count', 0), 'percentage': summary.get('abnormal_rbc_pct', 0.0)},
        {'cell_type': CLASS_WBC, 'count': summary.get('wbc_count', 0), 'percentage': summary.get('wbc_pct', 0.0)},
        {'cell_type': CLASS_PLATELET, 'count': summary.get('platelet_count', 0), 'percentage': summary.get('platelet_pct', 0.0)},
        {'cell_type': CLASS_UNKNOWN, 'count': summary.get('unknown_count', 0), 'percentage': summary.get('unknown_pct', 0.0)},
        {'cell_type': 'Total Cells', 'count': summary.get('total_cells', 0), 'percentage': 100.0}
    ]
    pd.DataFrame(summary_rows).to_csv(summary_csv_path, index=False)

    # 3. Generate morphological histograms using Matplotlib
    generate_distribution_histograms(records_df, histogram_path)

    return {
        'cell_csv': cell_csv_path,
        'summary_csv': summary_csv_path,
        'histogram': histogram_path,
        'histogram_plot': histogram_path
    }


def generate_distribution_histograms(df: pd.DataFrame, output_path: str):
    """
    Renders 3-panel distribution histograms for Area, Circularity, and Aspect Ratio.
    """
    plt.figure(figsize=(12, 4), dpi=150)
    plt.style.use('default')

    if df is not None and not df.empty and 'area' in df.columns:
        # Area distribution
        plt.subplot(1, 3, 1)
        plt.hist(df['area'], bins=20, color='#3b82f6', edgecolor='#1d4ed8', alpha=0.75)
        plt.title('Cell Area Distribution (px²)', fontsize=11, fontweight='bold')
        plt.xlabel('Area (px²)')
        plt.ylabel('Cell Frequency')
        plt.grid(True, linestyle='--', alpha=0.4)

        # Circularity distribution
        plt.subplot(1, 3, 2)
        plt.hist(df['circularity'], bins=20, color='#10b981', edgecolor='#047857', alpha=0.75)
        plt.axvline(0.50, color='#ef4444', linestyle='--', linewidth=1.5, label='Anomaly Cutoff (0.50)')
        plt.title('Circularity Distribution (4πA/P²)', fontsize=11, fontweight='bold')
        plt.xlabel('Circularity (0 to 1)')
        plt.legend(fontsize=8)
        plt.grid(True, linestyle='--', alpha=0.4)

        # Aspect Ratio distribution
        plt.subplot(1, 3, 3)
        plt.hist(df['aspect_ratio'], bins=20, color='#f59e0b', edgecolor='#b45309', alpha=0.75)
        plt.axvline(2.20, color='#ef4444', linestyle='--', linewidth=1.5, label='Anomaly Cutoff (2.20)')
        plt.title('Aspect Ratio Distribution', fontsize=11, fontweight='bold')
        plt.xlabel('Aspect Ratio (Major/Minor)')
        plt.legend(fontsize=8)
        plt.grid(True, linestyle='--', alpha=0.4)
    else:
        plt.figtext(0.5, 0.5, "No cell data available for histogram generation.",
                    ha="center", va="center", fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
