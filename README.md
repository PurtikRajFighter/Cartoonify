# Cartoonify

Real-time webcam filter app. Uses **real pre-trained AnimeGAN neural network models** (ONNX) for actual anime/cartoon stylization — not just OpenCV math filters.

---

## Fresh clone setup

```bash
git clone <repo-url>
cd Cartoonify

# 1. Install dependencies
pip install -r requirements.txt

# 2. Download neural models (~36 MB total, one-time)
python3 download_models.py

# 3. Run
python3 cartoonify.py
```

> **macOS camera permission:** System Settings → Privacy & Security → Camera → enable your Terminal app, then relaunch terminal.

---

## Test (no webcam needed)

```bash
python3 test_filters.py
```

---

## Keyboard Controls

### Neural Cartoon Styles (real AI models)
| Key | Style | Description |
|-----|-------|-------------|
| `1` | **AnimeGAN v2 · Hayao** | Studio Ghibli-like warm anime |
| `2` | **AnimeGAN v2 · Shinkai** | Makoto Shinkai vivid film look |
| `3` | **AnimeGAN v2 · Paprika** | High-contrast stylized anime |
| `4` | **AnimeGAN v3 · JP Face** | Portrait-optimised anime face |
| `5` | **AnimeGAN v3 · Sketch** | Pencil/sketch portrait style |

### Base Filters (instant, no model)
| Key | Filter |
|-----|--------|
| `o` | Original |
| `p` | Pencil Sketch |
| `e` | Edge Detection |
| `b` | Blur |

### Recording & App
| Key | Action |
|-----|--------|
| `r` | Start recording (saves filtered video to `output.avi`) |
| `r` | Press again to stop |
| `q` | Quit |

---

## How it works

- Neural styles run **AnimeGAN v2/v3** ONNX models via `onnxruntime` on CPU — no GPU needed.
- Each frame is resized to 256×256, passed through the model, then upscaled back to 640×480.
- FPS counter shown live (bottom-right). Neural styles run ~3–8 FPS on CPU; base filters run at full 30 FPS.
- Models are loaded lazily on first key press — ~1 second load, then cached for the session.

---

## Files

| File | Purpose |
|------|---------|
| `cartoonify.py` | Main application |
| `download_models.py` | One-time model downloader |
| `test_filters.py` | Tests — runs without webcam |
| `requirements.txt` | `opencv-python`, `numpy`, `onnxruntime` |
| `models/` | Downloaded ONNX models (created by `download_models.py`) |

---

## Requirements

- Python 3.10+
- `opencv-python`
- `numpy`
- `onnxruntime`
- A connected webcam
