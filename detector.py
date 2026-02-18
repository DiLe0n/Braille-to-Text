# ============================================================
# detector.py — Detección de puntos Braille en relieve
#
# Técnica: Sustracción de fondo para aislar las sombras/brillos
# que generan los puntos en relieve, independientemente de la
# iluminación global de la imagen.
#
# Uso standalone:
#   python detector.py imagen.jpg
# ============================================================

import cv2
import numpy as np
import sys

# ── Parámetros ajustables ─────────────────────────────────────
BG_BLUR_SIZE    = 7    # Tamaño del blur para estimar fondo (impar, grande)
CLAHE_CLIP      = 21.0    # Contraste adaptativo (mayor = más agresivo)
SHADOW_THRESH   = 28     # Umbral sobre imagen de sombras (0-255)
MIN_AREA        = 47     # Área mínima de blob (px²)
MAX_AREA        = 501    # Área máxima — estricto para no fusionar puntos cercanos
MIN_CIRCULARITY = 0.12
MIN_CONVEXITY   = 0.22
MIN_INERTIA     = 0.03
MIN_DIST_BLOBS  = 5     # Distancia mínima entre centros de blobs


def preprocess(frame):
    """
    Preprocesamiento para braille en relieve con iluminación lateral.

    Pasos:
      1. Convertir a gris.
      2. Estimar el fondo (iluminación base) con un blur muy grande.
      3. Restar el fondo → quedan las sombras de los puntos en relieve.
      4. CLAHE para amplificar el contraste local.
      5. Umbral fijo + morfología para obtener máscara binaria limpia.

    Retorna:
      gray   — imagen en escala de grises (para debug)
      binary — máscara binaria lista para SimpleBlobDetector
    """
    gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)

    # ── 1. Estimar fondo con blur muy grande ─────────────────
    bg = cv2.GaussianBlur(gray_f, (BG_BLUR_SIZE, BG_BLUR_SIZE), 0)

    # ── 2. Sombra = zonas más oscuras que el fondo ───────────
    shadow = np.clip(bg - gray_f, 0, 255).astype(np.uint8)

    # ── 3. Amplificar contraste local ────────────────────────
    clahe     = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(4, 4))
    shadow_amp = clahe.apply(shadow)

    # ── 4. Umbral + morfología suave ────────────────────────
    _, binary = cv2.threshold(shadow_amp, SHADOW_THRESH, 255, cv2.THRESH_BINARY)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k3, iterations=1)

    return gray, binary


def _make_blob_detector():
    """Construye SimpleBlobDetector con los parámetros globales."""
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold      = 10
    params.maxThreshold      = 250
    params.thresholdStep     = 5
    params.filterByArea      = True
    params.minArea           = MIN_AREA
    params.maxArea           = MAX_AREA
    params.filterByCircularity = True
    params.minCircularity    = MIN_CIRCULARITY
    params.filterByConvexity = True
    params.minConvexity      = MIN_CONVEXITY
    params.filterByInertia   = True
    params.minInertiaRatio   = MIN_INERTIA
    params.filterByColor     = False
    params.minDistBetweenBlobs = MIN_DIST_BLOBS
    return cv2.SimpleBlobDetector_create(params)


def detect_dots(frame):
    """
    Detecta puntos braille en relieve.
    Retorna:
      dots — lista de (x, y, r)
      gray — imagen en escala de grises para debug
    """
    gray, binary = preprocess(frame)
    detector     = _make_blob_detector()
    keypoints    = detector.detect(binary)

    dots = []
    for kp in keypoints:
        x = int(round(kp.pt[0]))
        y = int(round(kp.pt[1]))
        r = max(5, int(round(kp.size / 2)))
        dots.append((x, y, r))

    return dots, gray


def draw_dots(frame, dots):
    """Dibuja los puntos detectados sobre el frame."""
    output = frame.copy()
    for (x, y, r) in dots:
        cv2.circle(output, (x, y), r,  (0, 255, 0), 2)
        cv2.circle(output, (x, y), 3,  (0, 0, 255), -1)
    return output


def _cluster_1d(values, min_gap):
    """Agrupa valores 1D en clusters separados por al menos min_gap."""
    arr = np.array(sorted(values))
    clusters, current = [], [arr[0]]
    for v in arr[1:]:
        if v - current[-1] > min_gap:
            clusters.append(current)
            current = [v]
        else:
            current.append(v)
    clusters.append(current)
    return [np.mean(c) for c in clusters]


def sort_dots_into_grid(dots):
    """
    Agrupa los puntos detectados en celdas braille (2 cols × 3 filas)
    respetando la estructura multi-línea del texto.

    Algoritmo:
      1. Estima el espaciado vertical entre filas de puntos.
      2. Agrupa filas de puntos cercanas → líneas de texto braille.
      3. Dentro de cada línea, estima el espaciado horizontal.
      4. Agrupa columnas en pares (col-izq + col-der = 1 celda).
      5. Construye el patrón de 6 bits por celda.

    Retorna lista de tuplas (p1,p2,p3,p4,p5,p6).
    """
    if len(dots) < 6:
        return []

    # ── 1. Estimar espaciado Y ───────────────────────────────
    all_ys = [d[1] for d in dots]
    ys_sorted = sorted(all_ys)
    y_diffs = [ys_sorted[i+1]-ys_sorted[i]
               for i in range(len(ys_sorted)-1)
               if ys_sorted[i+1]-ys_sorted[i] > 3]
    if not y_diffs:
        return []
    y_spacing = np.percentile(y_diffs, 20)

    # ── 2. Agrupar en filas de puntos ────────────────────────
    row_centers = _cluster_1d(all_ys, min_gap=y_spacing * 0.8)

    def nearest(val, centers):
        return min(range(len(centers)), key=lambda i: abs(centers[i] - val))

    dots_with_row = [(d[0], d[1], d[2], nearest(d[1], row_centers)) for d in dots]

    # ── 3. Agrupar filas en líneas braille ───────────────────
    row_gaps = np.diff(row_centers) if len(row_centers) > 1 else np.array([])
    if len(row_gaps) == 0:
        return []
    small_gaps = row_gaps[row_gaps < np.percentile(row_gaps, 70)]
    intra_gap  = np.median(small_gaps) if len(small_gaps) > 0 else np.median(row_gaps)
    line_thresh = intra_gap * 1.8

    text_lines  = []
    current_line = [0]
    for i, gap in enumerate(row_gaps):
        if gap > line_thresh:
            text_lines.append(current_line)
            current_line = [i+1]
        else:
            current_line.append(i+1)
    text_lines.append(current_line)

    # ── 4. Construir celdas por línea ────────────────────────
    all_cells = []

    for line_rows in text_lines:
        if len(line_rows) < 2:
            continue

        line_dots = [d for d in dots_with_row if d[3] in line_rows]
        remap = {r: i for i, r in enumerate(line_rows)}
        line_dots = [(d[0], d[1], d[2], remap[d[3]]) for d in line_dots]

        xs_line = sorted([d[0] for d in line_dots])
        x_diffs = [xs_line[i+1]-xs_line[i]
                   for i in range(len(xs_line)-1)
                   if xs_line[i+1]-xs_line[i] > 3]
        if not x_diffs:
            continue
        x_spacing  = np.percentile(x_diffs, 25)
        col_centers = _cluster_1d([d[0] for d in line_dots], min_gap=x_spacing * 0.8)

        def nearest_col(x):
            return min(range(len(col_centers)), key=lambda i: abs(col_centers[i]-x))

        dots_wc = [(d[0], d[1], d[2], d[3], nearest_col(d[0])) for d in line_dots]

        # Agrupar columnas en pares izq+der
        col_gaps = np.diff(col_centers) if len(col_centers) > 1 else np.array([])
        if len(col_gaps) == 0:
            continue
        small_cg   = col_gaps[col_gaps < np.percentile(col_gaps, 70)]
        intra_col  = np.median(small_cg) if len(small_cg) > 0 else np.median(col_gaps)
        cell_thresh = intra_col * 1.8

        cell_groups = []
        curr = [0]
        for i, gap in enumerate(col_gaps):
            if gap > cell_thresh or len(curr) >= 2:
                cell_groups.append(curr)
                curr = [i+1]
            else:
                curr.append(i+1)
        cell_groups.append(curr)

        for cg in cell_groups:
            cell_pts = [d for d in dots_wc if d[4] in cg]
            if not cell_pts:
                continue
            mid_x = np.mean([d[0] for d in cell_pts])
            left  = [d for d in cell_pts if d[0] <= mid_x]
            right = [d for d in cell_pts if d[0] >  mid_x]

            def to_bits(pts):
                bits = [0, 0, 0]
                for p in pts:
                    bits[min(p[3], 2)] = 1
                return bits

            l, r = to_bits(left), to_bits(right)
            all_cells.append(tuple(l + r))

        all_cells.append((0, 0, 0, 0, 0, 0))  # separador entre líneas

    return all_cells


# ── Modo standalone ───────────────────────────────────────────
if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path is None:
        print("Uso: python detector.py <imagen.jpg>")
        sys.exit(1)

    frame = cv2.imread(path)
    if frame is None:
        print(f"No se pudo abrir: {path}")
        sys.exit(1)

    dots, gray = detect_dots(frame)
    print(f"Puntos detectados: {len(dots)}")

    cells = sort_dots_into_grid(dots)
    print(f"Celdas interpretadas: {len(cells)}")

    output = draw_dots(frame, dots)
    cv2.namedWindow("Detección", cv2.WINDOW_NORMAL)
    cv2.imshow("Detección", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()