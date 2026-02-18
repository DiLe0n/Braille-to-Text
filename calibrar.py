# ============================================================
# PASO 4: Herramienta de Calibración (SimpleBlobDetector)
#
# Usa sliders para ajustar los parámetros de forma determinista.
# La misma imagen + los mismos valores = exactamente el mismo resultado.
#
# Uso:
#   python calibrar.py
#   python calibrar.py imagen.jpg   ← usa imagen estática (recomendado)
# ============================================================

import cv2
import numpy as np
import sys

WINDOW  = "Calibración Braille"
WINDOW2 = "Imagen Binaria (debug)"

defaults = {
    'blur'       : 5,    # kernel gaussiano (impar)
    'clahe'      : 20,   # clipLimit × 10
    'adapt_block': 21,   # tamaño de bloque umbral adaptativo (impar)
    'adapt_c'    : 4,    # constante del umbral adaptativo
    'min_area'   : 80,   # área mínima del blob (px²)
    'max_area'   : 500,  # área máxima del blob (px²)  — slider × 10
    'circ'       : 55,   # min circularidad × 100
    'convex'     : 70,   # min convexidad × 100
    'inertia'    : 40,   # min inertia × 100
}


def nothing(_):
    pass


def create_trackbars():
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1200, 800)
    cv2.createTrackbar('Blur (impar)',      WINDOW, defaults['blur'],        21,  nothing)
    cv2.createTrackbar('CLAHE x10',         WINDOW, defaults['clahe'],       50,  nothing)
    cv2.createTrackbar('Adapt Block (impar)',WINDOW, defaults['adapt_block'], 51,  nothing)
    cv2.createTrackbar('Adapt C',           WINDOW, defaults['adapt_c'],     20,  nothing)
    cv2.createTrackbar('Min Area (px²)',    WINDOW, defaults['min_area'],    500, nothing)
    cv2.createTrackbar('Max Area (×10)',    WINDOW, defaults['max_area'],    1000,nothing)
    cv2.createTrackbar('Circular ×100',     WINDOW, defaults['circ'],        100, nothing)
    cv2.createTrackbar('Convex ×100',       WINDOW, defaults['convex'],      100, nothing)
    cv2.createTrackbar('Inertia ×100',      WINDOW, defaults['inertia'],     100, nothing)


def get_vals():
    def tb(name): return cv2.getTrackbarPos(name, WINDOW)

    blur  = tb('Blur (impar)'); blur = max(1, blur | 1)   # forzar impar
    clahe = max(1, tb('CLAHE x10')) / 10.0
    ab    = tb('Adapt Block (impar)'); ab = max(3, ab | 1)
    ac    = tb('Adapt C')
    mina  = max(1,  tb('Min Area (px²)'))
    maxa  = max(mina + 1, tb('Max Area (×10)') * 10)
    circ  = max(1,  tb('Circular ×100'))  / 100.0
    conv  = max(1,  tb('Convex ×100'))    / 100.0
    iner  = max(1,  tb('Inertia ×100'))   / 100.0
    return blur, clahe, ab, ac, mina, maxa, circ, conv, iner


def process(frame, blur, clahe_clip, ab, ac, mina, maxa, circ, conv, iner):
    # ── Preprocesamiento ──────────────────────────────────────
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    clahe_obj = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    gray = clahe_obj.apply(gray)

    blurred = cv2.GaussianBlur(gray, (blur, blur), 0)

    binary = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        ab, ac
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # ── Detector de blobs ─────────────────────────────────────
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 10
    params.maxThreshold = 250
    params.filterByArea = True;         params.minArea = mina; params.maxArea = maxa
    params.filterByCircularity = True;  params.minCircularity = circ
    params.filterByConvexity = True;    params.minConvexity   = conv
    params.filterByInertia = True;      params.minInertiaRatio = iner
    params.filterByColor = False

    detector = cv2.SimpleBlobDetector_create(params)
    kps = detector.detect(binary)

    # ── Visualización ─────────────────────────────────────────
    output = frame.copy()
    for kp in kps:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        r    = max(3, int(kp.size / 2))
        cv2.circle(output, (x, y), r,  (0, 255, 0), 2)
        cv2.circle(output, (x, y), 3,  (0, 0, 255), -1)

    info = (f"Puntos: {len(kps)}  |  blur={blur} clahe={clahe_clip:.1f} "
            f"ab={ab} ac={ac} area=[{mina},{maxa}] "
            f"circ={circ:.2f} conv={conv:.2f} iner={iner:.2f}")
    cv2.putText(output, info, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1)

    return output, binary, len(kps)


def main():
    use_image = len(sys.argv) > 1
    if use_image:
        static_frame = cv2.imread(sys.argv[1])
        if static_frame is None:
            print(f"No se pudo abrir: {sys.argv[1]}")
            sys.exit(1)
        print("Modo imagen estática — resultado 100% determinista.")
    else:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("Modo cámara — puede haber variación entre frames por el sensor.")

    create_trackbars()
    cv2.namedWindow(WINDOW2, cv2.WINDOW_NORMAL)
    print("Ajusta los sliders. Q = salir e imprimir valores.")

    while True:
        if use_image:
            frame = static_frame.copy()
        else:
            ret, frame = cap.read()
            if not ret:
                break

        vals   = get_vals()
        output, binary, count = process(frame, *vals)

        cv2.imshow(WINDOW, output)

        # Mostrar imagen binaria en ventana separada (útil para debug)
        h, w = binary.shape
        bin_display = cv2.resize(binary, (w // 2, h // 2))
        cv2.imshow(WINDOW2, bin_display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    # Imprimir valores finales para copiar en detector.py
    blur, clahe_clip, ab, ac, mina, maxa, circ, conv, iner = get_vals()
    print("\n── Copia estos valores en detector.py ──────────")
    print(f"BLUR_KERNEL     = {blur}")
    print(f"MIN_AREA        = {mina}")
    print(f"MAX_AREA        = {maxa}")
    print(f"MIN_CIRCULARITY = {circ}")
    print(f"MIN_CONVEXITY   = {conv}")
    print(f"MIN_INERTIA     = {iner}")
    print(f"ADAPT_BLOCK     = {ab}")
    print(f"ADAPT_C         = {ac}")
    print("────────────────────────────────────────────────")

    if not use_image:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()