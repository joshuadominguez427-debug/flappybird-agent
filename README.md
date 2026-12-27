# flappybird-agent

Agente reactivo rápido (S1) para Flappy Bird que juega **solo desde píxeles**: captura la pantalla, detecta el pájaro y las tuberías por color (HSV) con OpenCV, estima en línea la dinámica del juego (gravedad `g` y el impulso `Δv` de cada tap) y decide cuándo presionar la tecla. No lee memoria del juego ni usa su estado interno.

Es la parte S1 de un sistema S1+S2 en desarrollo: S1 es el control reactivo de baja latencia y S2 será un supervisor VLM que actúa por eventos.

## Requisitos

- **Windows** (la detección automática de la ventana del juego usa la API de Windows vía `ctypes.windll` en `auto_roi.py`)
- Python 3.10 o superior

## Instalación

```powershell
git clone <url-del-repo>
cd flappybird-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

1. Abre el juego y deja su ventana visible.
2. Ejecuta el agente y enfoca la ventana del juego durante la cuenta regresiva (3 s por defecto):

```powershell
python flappy_agent.py
```

Por defecto detecta automáticamente la región del juego (auto-ROI) y escala los parámetros a ese tamaño. Al terminar imprime telemetría: FPS efectivos de decisión, latencias por etapa (ciclo, percepción, detector), edad del frame, dinámica estimada (`g`, `Δv`) y un resumen por episodio (duración, score estimado y taps).

### Opciones útiles

```powershell
python flappy_agent.py --debug          # ventana de depuración con la percepción
python flappy_agent.py --episodes 20    # jugar 20 partidas (0 = infinito)
python flappy_agent.py --duration 120   # detener tras 120 segundos
python flappy_agent.py --no-dyn         # sin estimación online de g/Δv (valores prior)
python flappy_agent.py --manual-roi     # usar el ROI fijo de AgentConfig
python flappy_agent.py --config cfg.json  # overrides de AgentConfig en JSON
python flappy_agent.py --snapshot roi.png # guardar un PNG del ROI y salir
python flappy_agent.py --inject-delay-ms 80 --csv-out run.csv # simular latencia y exportar CSV
python flappy_agent.py --help           # todas las opciones
```

`--inject-delay-ms` retrasa el despacho de cada tap con un timer, sin detener el bucle de visión; su valor predeterminado es `0`. `--csv-out` escribe una fila por episodio con sus datos y la telemetría agregada de la ejecución.

Para resumir las ejecuciones nominales y E5 guardadas como `e1_nominal.csv` y `e5_*ms.csv`, y generar la curva de latencia:

```powershell
python analyze_e5.py
```

El script imprime las estadísticas por nivel y crea `e5_latency_curve.png`; acepta `--input-dir` y `--output` para cambiar la carpeta de entrada y el archivo de gráfica.

## Archivos

| Archivo | Qué hace |
|---|---|
| `flappy_agent.py` | Agente principal: percepción HSV, estimador de dinámica, política, detector de estado del juego (READY/PLAY), telemetría y CLI |
| `analyze_e5.py` | Análisis estadístico y gráfica de la curva de latencia E5 desde los CSV de episodios |
| `vision_buffer.py` | Captura de pantalla con MSS en un hilo, con frames fechados para medir la edad de la observación |
| `action_engine.py` | Envío de teclas/clics con pynput y medición de latencia de la acción |
| `auto_roi.py` | Detección automática de la ventana/región del juego en Windows y escalado de parámetros |
| `calibrate_roi.py` | Utilidad manual: seleccionar el ROI del juego arrastrando un rectángulo sobre una captura |
| `test_vision.py` | Prueba rápida de captura: muestra una región en escala de grises con FPS |
| `requirements.txt` | Dependencias de captura, percepción, acciones y análisis estadístico/gráfico |

## Notas

- El score por episodio es una **estimación** desde la percepción (conteo de tuberías que pasan), no el marcador interno del juego.
- Los parámetros de color y geometría están en `AgentConfig` (`flappy_agent.py`) y se pueden ajustar con `--config` sin tocar el código.
