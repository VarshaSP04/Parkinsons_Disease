"""Visual spiral image feature extraction and diagnostic overlays."""

import os
import uuid
import cv2
import numpy as np


def _extract_stroke_mask(gray):
    """Segment spiral ink strokes regardless of light or dark background."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Border pixels indicate background polarity; foreground strokes should be white (255).
    border = np.concatenate([otsu[0, :], otsu[-1, :], otsu[:, 0], otsu[:, -1]])
    if np.mean(border) > 127:
        mask = cv2.bitwise_not(otsu)
    else:
        mask = otsu

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def _compute_metrics(gray, mask, edges, contours):
    """Compute quantitative stroke, contour, symmetry, and tremor metrics."""
    height, width = gray.shape
    total_pixels = float(height * width)
    stroke_pixels = int(np.count_nonzero(mask))
    edge_pixels = int(np.count_nonzero(edges))

    stroke_coverage_pct = round((stroke_pixels / total_pixels) * 100.0, 2)
    edge_density_pct = round((edge_pixels / total_pixels) * 100.0, 2)

    # Distance transform estimates stroke half-width at foreground pixels.
    if stroke_pixels > 0:
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        fg_dists = dist[mask > 0]
        mean_stroke_width_px = round(float(np.mean(fg_dists) * 2.0), 2)
    else:
        mean_stroke_width_px = 0.0

    significant_contours = [c for c in contours if cv2.contourArea(c) >= 12]
    contour_count = len(significant_contours)

    ys, xs = np.nonzero(mask)
    if len(xs) > 0:
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        bbox_area = float((x_max - x_min + 1) * (y_max - y_min + 1))
        bounding_coverage_pct = round((bbox_area / total_pixels) * 100.0, 2)

        mid_x = width // 2
        left_count = int(np.count_nonzero(mask[:, :mid_x]))
        right_count = int(np.count_nonzero(mask[:, mid_x:]))
        denom = max(left_count, right_count, 1)
        symmetry_pct = round((min(left_count, right_count) / denom) * 100.0, 1)
    else:
        x_min = y_min = x_max = y_max = 0
        bounding_coverage_pct = 0.0
        symmetry_pct = 0.0

    # Tremor/irregularity index combines edge-to-stroke ratio and fragmentation.
    if stroke_pixels > 0:
        edge_to_stroke = edge_pixels / float(stroke_pixels)
        raw_index = min(100.0, (edge_to_stroke * 55.0) + min(contour_count, 20) * 1.5)
    else:
        raw_index = 0.0
    tremor_index = round(raw_index, 1)

    if tremor_index < 30:
        irregularity_level = 'Low (Smooth Strokes)'
    elif tremor_index < 60:
        irregularity_level = 'Moderate Irregularity'
    else:
        irregularity_level = 'High (Jagged / Fragmented)'

    return {
        'dimensions': f'{width} x {height} px',
        'stroke_coverage_pct': stroke_coverage_pct,
        'edge_density_pct': edge_density_pct,
        'mean_stroke_width_px': mean_stroke_width_px,
        'contour_count': contour_count,
        'bounding_coverage_pct': bounding_coverage_pct,
        'symmetry_pct': symmetry_pct,
        'tremor_index': tremor_index,
        'irregularity_level': irregularity_level,
        'bbox': (x_min, y_min, x_max, y_max),
    }


def _prune_old_files(output_dir, max_files=30):
    """Keep disk usage bounded by removing the oldest generated PNGs."""
    try:
        entries = [
            os.path.join(output_dir, name)
            for name in os.listdir(output_dir)
            if name.lower().endswith('.png')
        ]
    except OSError:
        return
    if len(entries) <= max_files:
        return
    entries.sort(key=os.path.getmtime)
    for old_path in entries[: len(entries) - max_files]:
        try:
            os.remove(old_path)
        except OSError:
            pass


def analyze_spiral(image_path, output_dir):
    """Generate visual spiral overlays and quantitative metrics for an image."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f'Unable to read image: {image_path}')

    os.makedirs(output_dir, exist_ok=True)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = _extract_stroke_mask(gray)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    metrics = _compute_metrics(gray, mask, edges, contours)

    # 1. Original image copy
    scan_id = uuid.uuid4().hex[:10]
    orig_name = f'orig_{scan_id}.png'
    cv2.imwrite(os.path.join(output_dir, orig_name), img)

    # 2. Contour + bounding box + centroid overlay on darkened background
    contour_vis = (img * 0.35).astype(np.uint8)
    cv2.drawContours(contour_vis, contours, -1, (0, 212, 255), 2)
    x_min, y_min, x_max, y_max = metrics.pop('bbox')
    if x_max > x_min and y_max > y_min:
        cv2.rectangle(contour_vis, (x_min, y_min), (x_max, y_max), (94, 164, 205), 2)
        moments = cv2.moments(mask)
        if moments['m00'] > 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
            cv2.drawMarker(
                contour_vis,
                (cx, cy),
                (80, 255, 120),
                markerType=cv2.MARKER_CROSS,
                markerSize=18,
                thickness=2,
            )
    contour_name = f'contour_{scan_id}.png'
    cv2.imwrite(os.path.join(output_dir, contour_name), contour_vis)

    # 3. Gradient / edge tremor intensity heatmap
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    grad_norm = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap = cv2.applyColorMap(grad_norm, cv2.COLORMAP_INFERNO)
    heatmap[edges > 0] = [255, 255, 255]
    heatmap_name = f'tremor_{scan_id}.png'
    cv2.imwrite(os.path.join(output_dir, heatmap_name), heatmap)

    _prune_old_files(output_dir, max_files=30)

    return {
        'original_url': f'/static/analysis/{orig_name}',
        'contour_url': f'/static/analysis/{contour_name}',
        'tremor_url': f'/static/analysis/{heatmap_name}',
        'metrics': metrics,
    }
