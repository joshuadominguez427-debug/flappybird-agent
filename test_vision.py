import mss
import cv2
import numpy as np
import time

monitor = {"top": 100, "left": 100, "width": 640, "height": 480}

with mss.mss() as sct:
    print("Iniciando captura de prueba. Presiona 'q' en la ventana de video para salir.")
    while True:
        start_time = time.time()

        screenshot = np.array(sct.grab(monitor))
        frame_gray = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2GRAY)

        fps = 1.0 / (time.time() - start_time)
        cv2.putText(frame_gray, f"FPS: {fps:.1f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255), 2)

        cv2.imshow("Vision del Agente", frame_gray)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()