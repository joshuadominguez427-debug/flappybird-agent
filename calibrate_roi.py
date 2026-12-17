import cv2
import mss
import numpy as np

print("Tomando captura de pantalla completa para calibrar...")

with mss.mss() as sct:
    # Captura el monitor principal completo
    monitor = sct.monitors[1]
    screenshot = sct.grab(monitor)
    img = np.array(screenshot)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

print("INSTRUCCIONES:")
print("1. Se abrirá la imagen de tu pantalla.")
print("2. Arrastra con el clic izquierdo un rectángulo sobre el lienzo de Flappy Bird.")
print("3. Presiona ENTER o ESPACIO para confirmar la selección (o 'c' para cancelar).")

# Herramienta nativa de OpenCV para recortar visualmente
r = cv2.selectROI("Selecciona el juego y presiona ENTER", img_bgr, fromCenter=False, showCrosshair=True)
cv2.destroyAllWindows()

x, y, w, h = r

if w == 0 or h == 0:
    print("Selección cancelada o vacía.")
else:
    print("\n--- COORDENADAS CALIBRADAS CON ÉXITO ---")
    print(f"ROI = {{'top': {y}, 'left': {x}, 'width': {w}, 'height': {h}}}")
    print("----------------------------------------\n")