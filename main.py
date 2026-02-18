# ============================================================
# Traductor Braille — desde imagen o cámara
#
# Uso:
#   python main.py                  ← pide la ruta por consola
#   python main.py foto.jpg         ← imagen directa
#   python main.py --camara         ← modo cámara (original)
#
# Controles (modo imagen):
#   N / flecha der  → siguiente imagen en la misma carpeta
#   P / flecha izq  → imagen anterior
#   R               → re-detectar (refresca)
#   S               → guardar resultado con anotaciones
#   Q               → salir
# ============================================================

import cv2
import numpy as np
import sys
import os
from datetime import datetime

from detector import detect_dots, draw_dots, sort_dots_into_grid
from braille_map import decode_sequence

# ── Colores (BGR) ─────────────────────────────────────────────
COLOR_OVERLAY = (20,  20,  20)
COLOR_GREEN   = (80, 200,  80)
COLOR_CYAN    = (200, 200,  50)
COLOR_YELLOW  = (0,   210, 255)

WINDOW = "Traductor Braille"
IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


# ─────────────────────────────────────────────────────────────
# UI helpers
# ─────────────────────────────────────────────────────────────

def draw_result_overlay(frame, translated, dot_count, img_name):
    """Panel inferior semitransparente con traducción y controles."""
    h, w = frame.shape[:2]
    panel_h = 140

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), COLOR_OVERLAY, -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    # Nombre de archivo
    cv2.putText(frame, img_name, (20, h - panel_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_YELLOW, 1)

    # Texto traducido (máx 2 líneas de ~55 chars)
    display = translated if translated else "[ no se detectó texto braille ]"
    lines = [display[i:i+55] for i in range(0, min(len(display), 110), 55)]
    for idx, line in enumerate(lines):
        cv2.putText(frame, line, (20, h - panel_h + 55 + idx * 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, COLOR_GREEN, 2)

    # Barra de controles
    stats = f"Puntos: {dot_count}  |  [N/P] navegar  [S] guardar  [R] re-detectar  [Q] salir"
    cv2.putText(frame, stats, (20, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_CYAN, 1)

    return frame


def draw_binary_inset(frame, gray):
    """Miniatura de la imagen binaria en esquina superior derecha (para debug)."""
    h, w = frame.shape[:2]
    ih, iw = h // 4, w // 4

    # Generar binaria desde el gray que devuelve preprocess
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inset = cv2.resize(binary, (iw, ih))
    inset_bgr = cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR)

    frame[0:ih, w - iw:w] = inset_bgr
    cv2.putText(frame, "binaria (debug)", (w - iw + 5, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_YELLOW, 1)
    return frame


# ─────────────────────────────────────────────────────────────
# Detección + traducción
# ─────────────────────────────────────────────────────────────

def process_image(frame):
    """Detecta, agrupa, traduce. Devuelve frame anotado, texto, nº puntos, gray."""
    dots, gray = detect_dots(frame)
    cells      = sort_dots_into_grid(dots)
    translated = decode_sequence(cells) if cells else ""
    annotated  = draw_dots(frame.copy(), dots)
    return annotated, translated, len(dots), gray


# ─────────────────────────────────────────────────────────────
# Modo imagen
# ─────────────────────────────────────────────────────────────

def get_sibling_images(path):
    """Lista ordenada de imágenes en la misma carpeta que `path`."""
    folder = os.path.dirname(os.path.abspath(path))
    return sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS
    ])


def run_image_mode(start_path):
    siblings = get_sibling_images(start_path)
    abs_path = os.path.abspath(start_path)
    idx = siblings.index(abs_path) if abs_path in siblings else 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 780)

    while True:
        path  = siblings[idx]
        frame = cv2.imread(path)
        if frame is None:
            print(f"No se pudo abrir: {path}")
            idx = (idx + 1) % len(siblings)
            continue

        annotated, translated, dot_count, gray = process_image(frame)

        display = draw_result_overlay(
            annotated, translated, dot_count, os.path.basename(path)
        )
        display = draw_binary_inset(display, gray)

        cv2.imshow(WINDOW, display)

        print(f"\n  Archivo : {os.path.basename(path)}")
        print(f"  Puntos  : {dot_count}")
        print(f"  Texto   : {translated or '(ninguno)'}")

        # Bucle de espera de tecla
        while True:
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q') or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows()
                return

            elif key in (ord('n'), 83):      # N o flecha derecha
                idx = (idx + 1) % len(siblings)
                break

            elif key in (ord('p'), 81):      # P o flecha izquierda
                idx = (idx - 1) % len(siblings)
                break

            elif key == ord('r'):            # Re-procesar misma imagen
                break

            elif key == ord('s'):            # Guardar
                fname = f"resultado_{datetime.now().strftime('%H%M%S')}.jpg"
                cv2.imwrite(fname, display)
                print(f"  Guardado: {fname}")


# ─────────────────────────────────────────────────────────────
# Modo cámara (legacy)
# ─────────────────────────────────────────────────────────────

def run_camera_mode():
    import time
    STAB_FRAMES = 8

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("ERROR: No se pudo abrir la cámara.")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    print("Modo cámara  |  Q=salir  R=reset  S=guardar")

    translated_text = ""
    prev_cells      = None
    stable_count    = 0
    fps, t_prev     = 0.0, time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_now  = time.time()
        fps    = 0.9 * fps + 0.1 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        dots, gray = detect_dots(frame)
        cells      = sort_dots_into_grid(dots)

        if cells == prev_cells and cells:
            stable_count += 1
        else:
            stable_count = 0
        prev_cells = cells

        if stable_count == STAB_FRAMES and cells:
            new_text = decode_sequence(cells)
            if new_text.strip() and new_text != translated_text[-len(new_text):]:
                translated_text += new_text + " "
            stable_count = 0

        display = draw_dots(frame.copy(), dots)
        display = draw_result_overlay(display, translated_text,
                                      len(dots), f"camara  FPS:{fps:.1f}")
        display = draw_binary_inset(display, gray)

        if stable_count > 0:
            bar_w = int((stable_count / STAB_FRAMES) * 200)
            cv2.rectangle(display, (20, 20), (20 + bar_w, 40), COLOR_GREEN, -1)
            cv2.rectangle(display, (20, 20), (220, 40), COLOR_CYAN, 1)

        cv2.imshow(WINDOW, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            translated_text = ""
        elif key == ord('s'):
            fname = f"captura_{datetime.now().strftime('%H%M%S')}.jpg"
            cv2.imwrite(fname, display)
            print(f"Guardado: {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("\nTexto final:", translated_text or "(ninguno)")


# ─────────────────────────────────────────────────────────────
# Punto de entrada
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    args = sys.argv[1:]

    if '--camara' in args:
        run_camera_mode()

    elif args:
        path = args[0]
        if not os.path.isfile(path):
            print(f"No se encontró: {path}")
            sys.exit(1)
        run_image_mode(path)

    else:
        # Sin argumentos → pedir ruta por consola
        print("=" * 50)
        print("  Traductor Braille — Modo Imagen")
        print("=" * 50)
        path = input("Ruta de la imagen: ").strip().strip('"').strip("'")
        if not path or not os.path.isfile(path):
            print("Ruta inválida o no encontrada.")
            print("Uso: python main.py foto.jpg")
            print("     python main.py --camara")
            sys.exit(1)
        run_image_mode(path)