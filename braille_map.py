# ============================================================
# PASO 1: Diccionario Braille
# Mapea patrones de puntos (tupla de 6 bits) a caracteres
# Posiciones: (1,2,3,4,5,6) = columna izq arriba→abajo, col der arriba→abajo
#
#  1 • • 4
#  2 • • 5
#  3 • • 6
# ============================================================

BRAILLE_MAP = {
    # Letras
    (1,0,0,0,0,0): 'a',
    (1,1,0,0,0,0): 'b',
    (1,0,0,1,0,0): 'c',
    (1,0,0,1,1,0): 'd',
    (1,0,0,0,1,0): 'e',
    (1,1,0,1,0,0): 'f',
    (1,1,0,1,1,0): 'g',
    (1,1,0,0,1,0): 'h',
    (0,1,0,1,0,0): 'i',
    (0,1,0,1,1,0): 'j',
    (1,0,1,0,0,0): 'k',
    (1,1,1,0,0,0): 'l',
    (1,0,1,1,0,0): 'm',
    (1,0,1,1,1,0): 'n',
    (1,0,1,0,1,0): 'o',
    (1,1,1,1,0,0): 'p',
    (1,1,1,1,1,0): 'q',
    (1,1,1,0,1,0): 'r',
    (0,1,1,1,0,0): 's',
    (0,1,1,1,1,0): 't',
    (1,0,1,0,0,1): 'u',
    (1,1,1,0,0,1): 'v',
    (0,1,0,1,1,1): 'w',
    (1,0,1,1,0,1): 'x',
    (1,0,1,1,1,1): 'y',
    (1,0,1,0,1,1): 'z',
    # Números (precedidos por indicador de número en braille real)
    (0,1,1,0,1,1): '#',  # indicador de número
    # Puntuación
    (0,0,0,0,0,0): ' ',  # espacio
    (0,1,0,0,0,0): ',',
    (0,1,1,0,0,0): ';',
    (0,1,1,0,1,0): ':',
    (0,1,0,0,1,0): '.',
    (0,1,1,0,0,1): '!',
    (0,0,1,0,1,1): '?',
    (0,0,1,0,0,1): "'",
    (0,0,0,1,0,1): '-',
    (0,1,1,1,0,1): '"',
    (0,0,0,1,1,1): '(',
    (1,1,0,0,1,1): ')',
}

def decode_cell(dots):
    """
    Recibe una tupla de 6 valores (0 o 1) representando los puntos braille.
    Retorna el carácter correspondiente o '?' si no se reconoce.
    
    dots = (p1, p2, p3, p4, p5, p6)
    """
    return BRAILLE_MAP.get(tuple(dots), '?')


def decode_sequence(cells):
    """
    Recibe una lista de celdas (cada celda es una tupla de 6 bits).
    Retorna el texto decodificado.
    """
    result = ''
    number_mode = False
    NUMBER_MAP = {'a':'1','b':'2','c':'3','d':'4','e':'5',
                  'f':'6','g':'7','h':'8','i':'9','j':'0'}
    
    for cell in cells:
        char = decode_cell(cell)
        if char == '#':
            number_mode = True
            continue
        if number_mode:
            if char in NUMBER_MAP:
                result += NUMBER_MAP[char]
            elif char == ' ':
                number_mode = False
                result += ' '
            else:
                number_mode = False
                result += char
        else:
            result += char
    return result


# ── Test rápido ──────────────────────────────────────────────
if __name__ == '__main__':
    # "hola"
    test = [
        (1,1,0,0,1,0),  # h
        (1,0,0,0,0,0),  # a (no es 'o', esto es solo demo)
        (1,1,1,0,0,0),  # l
        (1,0,0,0,0,0),  # a
    ]
    print("Decodificado:", decode_sequence(test))