# Handstand50

Real-time handstand form analysis using OpenCV, MediaPipe and Dear PyGUI.

## Run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python handstand50.py
```

## File structure

- `handstand50.py` — entry point and application controller
- `config.py` — constants and tweakable settings
- `camera.py` — webcam discovery and frame reading
- `analysis.py` — MediaPipe pose helpers and handstand-analysis functions
- `ui.py` — Dear PyGUI windows, layout, texture and graph updates
