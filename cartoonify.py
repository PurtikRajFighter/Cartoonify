"""
Cartoonify — Real-Time Neural Webcam Filter (PyTorch + Apple M-series GPU)
==========================================================================
Uses AnimeGAN v2 via PyTorch running on Apple MPS (M1/M2/M3 GPU).
Falls back to CPU on non-Apple hardware.

Two inference modes (toggle with TAB):
  FULL  — entire frame stylized (atmospheric but face detail limited)
  FACE  — face detected, cropped, stylized at full resolution, pasted back
           (much sharper anime effect on your actual face)

Keyboard Controls:
  1  →  AnimeGAN · Face Paint v2   (best for faces/selfie cam)
  2  →  AnimeGAN · Face Paint v1   (softer face anime)
  3  →  AnimeGAN · Celeba Distill  (fast, lightweight anime)
  4  →  AnimeGAN · Paprika         (high-contrast film style)
  TAB →  Toggle FULL / FACE mode
  o  →  Original (no filter)
  p  →  Pencil Sketch
  e  →  Edge Detection
  b  →  Blur
  r  →  Start / Stop recording  (saves output.mp4)
  q  →  Quit

Setup:
  pip install -r requirements.txt
  python3 cartoonify.py   # models downloaded automatically on first run
"""

import os, time, platform, threading
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE      = torch.device("mps")
    DEVICE_NAME = "Apple MPS (M2 GPU)"
elif torch.cuda.is_available():
    DEVICE      = torch.device("cuda")
    DEVICE_NAME = f"CUDA ({torch.cuda.get_device_name(0)})"
else:
    DEVICE      = torch.device("cpu")
    DEVICE_NAME = "CPU"

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
FRAME_W    = 640
FRAME_H    = 480
TARGET_FPS = 30
INFER_SIZE = 256   # GAN input resolution. 256→~15 FPS, 512→~4 FPS on M2 MPS

# ─────────────────────────────────────────────────────────────────────────────
# Face detector — Haar cascade (built into OpenCV, no download needed)
# ─────────────────────────────────────────────────────────────────────────────
_CASCADE_PATH = os.path.join(
    os.path.dirname(cv2.__file__), "data", "haarcascade_frontalface_default.xml"
)
_face_cascade = cv2.CascadeClassifier(_CASCADE_PATH)

def detect_face(gray: np.ndarray):
    """Return (x,y,w,h) of the largest face, or None."""
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )
    if len(faces) == 0:
        return None
    # pick largest
    return max(faces, key=lambda f: f[2] * f[3])

# ─────────────────────────────────────────────────────────────────────────────
# AnimeGAN v2 model (bryandlee/animegan2-pytorch, MIT licence)
# ─────────────────────────────────────────────────────────────────────────────

class ConvNorm(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)
        self.norm = nn.InstanceNorm2d(out_ch)
    def forward(self, x): return self.norm(self.conv(x))

class InvertedResBlock(nn.Module):
    def __init__(self, ch, expand=2):
        super().__init__()
        hid = ch * expand
        self.net = nn.Sequential(
            ConvNorm(ch, hid, 1, p=0), nn.ReLU(True),
            ConvNorm(hid, hid, groups=hid), nn.ReLU(True),
            ConvNorm(hid, ch, 1, p=0),
        )
    def forward(self, x): return x + self.net(x)

class Generator(nn.Module):
    def __init__(self, channels=32, num_blocks=4):
        super().__init__()
        self.enc = nn.Sequential(
            ConvNorm(3, channels, k=7, p=3),         nn.ReLU(True),
            ConvNorm(channels, channels*2, s=2),      nn.ReLU(True),
            ConvNorm(channels*2, channels*2),         nn.ReLU(True),
            ConvNorm(channels*2, channels*4, s=2),    nn.ReLU(True),
            ConvNorm(channels*4, channels*4),         nn.ReLU(True),
        )
        self.res = nn.Sequential(*[InvertedResBlock(channels*4) for _ in range(num_blocks)])
        self.dec = nn.Sequential(
            ConvNorm(channels*4, channels*2),         nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvNorm(channels*2, channels*2),         nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvNorm(channels*2, channels),           nn.ReLU(True),
            nn.Conv2d(channels, 3, 7, 1, 3),
            nn.Tanh(),
        )
    def forward(self, x): return self.dec(self.res(self.enc(x)))

# ─────────────────────────────────────────────────────────────────────────────
# Model registry
# ─────────────────────────────────────────────────────────────────────────────
NEURAL_STYLES = {
    ord("1"): ("face_paint_512_v2", "FacePaint v2  [best for faces]"),
    ord("2"): ("face_paint_512_v1", "FacePaint v1"),
    ord("3"): ("celeba_distill",    "Celeba Distill"),
    ord("4"): ("paprika",           "Paprika"),
}
_model_cache: dict = {}

def load_model(pretrained: str):
    if pretrained in _model_cache:
        return _model_cache[pretrained]
    print(f"[INFO] Loading {pretrained} on {DEVICE_NAME}…", end="", flush=True)
    try:
        m = torch.hub.load(
            "bryandlee/animegan2-pytorch:main", "generator",
            pretrained=pretrained, progress=False,
            trust_repo=True, verbose=False,
        )
        m = m.to(DEVICE).eval()
        with torch.no_grad():
            torch.zeros(1, 3, INFER_SIZE, INFER_SIZE, device=DEVICE).to(DEVICE)
            m(torch.zeros(1, 3, INFER_SIZE, INFER_SIZE, device=DEVICE))
        if DEVICE.type == "mps": torch.mps.synchronize()
        _model_cache[pretrained] = m
        print(" ready.")
        return m
    except Exception as e:
        print(f" FAILED: {e}")
        _model_cache[pretrained] = None
        return None

# ─────────────────────────────────────────────────────────────────────────────
# Core inference helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bgr_to_tensor(bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 HWC → float32 NCHW in [-1,+1] on DEVICE."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

def _tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
    """float32 NCHW [-1,+1] → BGR uint8 HWC."""
    np_ = t.squeeze(0).permute(1, 2, 0).cpu().numpy()
    rgb = np.clip((np_ + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def _gan_pass(bgr_crop: np.ndarray, model: nn.Module) -> np.ndarray:
    """Run one GAN forward pass on an arbitrary-size BGR crop. Returns same size."""
    h, w = bgr_crop.shape[:2]
    resized = cv2.resize(bgr_crop, (INFER_SIZE, INFER_SIZE), interpolation=cv2.INTER_LANCZOS4)
    with torch.no_grad():
        out = model(_bgr_to_tensor(resized))
        if DEVICE.type == "mps": torch.mps.synchronize()
    out_bgr = _tensor_to_bgr(out)
    return cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

def _enhance(cartoon: np.ndarray, original: np.ndarray, strength: float = 0.3) -> np.ndarray:
    """
    Post-process the GAN output to make the anime effect more visible:
    1. Sharpen edges (makes outlines pop)
    2. Boost saturation (anime colours are vivid)
    3. Blend slightly with original for skin detail
    """
    # 1. Unsharp mask — makes cartoon lines crisp
    blur    = cv2.GaussianBlur(cartoon, (0, 0), 3)
    sharp   = cv2.addWeighted(cartoon, 1.5, blur, -0.5, 0)

    # 2. Saturation boost in HSV
    hsv = cv2.cvtColor(sharp, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.4, 0, 255)
    sharp = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 3. Slight blend with original so skin/hair texture isn't completely lost
    return cv2.addWeighted(sharp, 1.0 - strength, original, strength, 0)

# ─────────────────────────────────────────────────────────────────────────────
# Two inference modes
# ─────────────────────────────────────────────────────────────────────────────

def run_full_frame(frame: np.ndarray, model: nn.Module) -> np.ndarray:
    """Stylize the whole frame. Fast but face detail is limited."""
    out = _gan_pass(frame, model)
    return _enhance(out, frame)

def run_face_mode(frame: np.ndarray, model: nn.Module) -> np.ndarray:
    """
    Detect face → crop with padding → run GAN at full INFER_SIZE on face only
    → paste stylized face back onto full-frame stylized background.
    Falls back to full-frame if no face detected.
    """
    gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face   = detect_face(gray)

    # Full-frame stylized background (lower quality, but provides context)
    bg_out = _gan_pass(frame, model)

    if face is None:
        return _enhance(bg_out, frame)

    x, y, w, h = face
    # Generous padding so hair/jaw are included
    pad  = int(max(w, h) * 0.45)
    x1   = max(0, x - pad)
    y1   = max(0, y - pad)
    x2   = min(frame.shape[1], x + w + pad)
    y2   = min(frame.shape[0], y + h + pad)

    crop     = frame[y1:y2, x1:x2]
    face_out = _gan_pass(crop, model)                        # full INFER_SIZE on face
    face_enh = _enhance(face_out, crop, strength=0.15)       # less blend for face

    # Paste the high-quality face back onto the background
    result       = bg_out.copy()
    result[y1:y2, x1:x2] = face_enh

    # Draw a subtle face box so user knows detection is working
    cv2.rectangle(result, (x1, y1), (x2, y2), (0, 200, 255), 1)
    return result

def run_neural(frame: np.ndarray, model: nn.Module, face_mode: bool = False) -> np.ndarray:
    if face_mode:
        return run_face_mode(frame, model)
    return run_full_frame(frame, model)

# ─────────────────────────────────────────────────────────────────────────────
# Base filters
# ─────────────────────────────────────────────────────────────────────────────
def apply_original(f): return f
def apply_pencil(f):
    g, _ = cv2.pencilSketch(f, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
def apply_edges(f):
    return cv2.cvtColor(cv2.Canny(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 80, 160), cv2.COLOR_GRAY2BGR)
def apply_blur(f):
    return cv2.GaussianBlur(f, (21, 21), 0)

BASE_FILTERS = {
    ord("o"): (apply_original, "Original"),
    ord("p"): (apply_pencil,   "Pencil Sketch"),
    ord("e"): (apply_edges,    "Edge Detection"),
    ord("b"): (apply_blur,     "Blur"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Video writer
# ─────────────────────────────────────────────────────────────────────────────
def make_writer(frame: np.ndarray):
    h, w   = frame.shape[:2]
    codecs = [("output.mp4","avc1"),("output.mp4","mp4v"),("output.avi","XVID")]
    if platform.system() == "Windows":
        codecs = [("output.mp4","mp4v"),("output.mp4","avc1"),("output.avi","XVID")]
    for path, codec in codecs:
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), TARGET_FPS, (w, h))
        if wr.isOpened(): return wr, path
        wr.release()
    raise RuntimeError("No working video codec found.")

# ─────────────────────────────────────────────────────────────────────────────
# HUD
# ─────────────────────────────────────────────────────────────────────────────
def draw_hud(frame, name, recording, fps, loading, face_mode):
    H, W = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    def put(txt, pos, scale, thick, col):
        for dx, dy in [(-1,-1),(-1,1),(1,-1),(1,1)]:
            cv2.putText(frame, txt, (pos[0]+dx, pos[1]+dy), font, scale, (0,0,0), thick+1, cv2.LINE_AA)
        cv2.putText(frame, txt, pos, font, scale, col, thick, cv2.LINE_AA)

    label = ("[Loading…] " if loading else "") + name
    put(label, (10, H-15), 0.65, 2, (0,220,255) if loading else (255,255,255))
    put(f"{fps:.0f} FPS", (W-80, H-15), 0.6, 2, (0,220,0))

    mode_str = "FACE mode" if face_mode else "FULL mode"
    mode_col  = (0,255,200) if face_mode else (200,200,200)
    put(mode_str, (W-105, H-38), 0.55, 1, mode_col)

    put("1-4: AnimeGAN  |  TAB: face/full  |  o/p/e/b: instant  |  r: rec  |  q: quit",
        (8, 24), 0.38, 1, (210,210,210))

    badge = "MPS" if DEVICE.type=="mps" else ("CUDA" if DEVICE.type=="cuda" else "CPU")
    put(badge, (W-50, 24), 0.42, 1, (80,255,80))

    if recording:
        (tw,_),_ = cv2.getTextSize("● REC", font, 0.7, 2)
        put("● REC", (W-tw-10, 50), 0.7, 2, (0,0,255))

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print(__doc__)
    print(f"Running on: {DEVICE_NAME}\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        print("  macOS: System Settings → Privacy & Security → Camera → enable Terminal")
        return
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    mode         = "base"
    active_base  = apply_original
    active_name  = "Original"
    active_model = None
    loading      = False
    face_mode    = True        # default: face-aware mode
    recording    = False
    writer       = None
    fps_t = time.time(); fps_cnt = 0; fps_disp = 0.0

    def _load_async(pretrained, name):
        nonlocal active_model, loading, active_name
        active_name = name; loading = True; active_model = None
        active_model = load_model(pretrained)
        loading = False

    while True:
        ret, frame = cap.read()
        if not ret: continue
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        try:
            if mode == "neural" and active_model is not None:
                filtered = run_neural(frame, active_model, face_mode)
            elif mode == "neural":
                filtered = frame.copy()
                cv2.putText(filtered, "Loading model — please wait…",
                    (60, FRAME_H//2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)
            else:
                filtered = active_base(frame)
        except Exception as exc:
            print(f"[WARN] {exc}")
            filtered = frame.copy()

        fps_cnt += 1
        now = time.time()
        if now - fps_t >= 1.0:
            fps_disp = fps_cnt / (now - fps_t); fps_cnt = 0; fps_t = now

        draw_hud(filtered, active_name, recording, fps_disp, loading, face_mode)
        if recording and writer: writer.write(filtered)
        cv2.imshow("Cartoonify — Neural Anime", filtered)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            if not recording:
                try:
                    writer, path = make_writer(filtered)
                    recording = True; print(f"[REC] → {path}")
                except RuntimeError as e: print(f"[REC ERROR] {e}")
            else:
                if writer: writer.release(); writer = None
                recording = False; print("[REC] Stopped.")
        elif key == 9:   # TAB
            face_mode = not face_mode
            print(f"Mode: {'FACE' if face_mode else 'FULL'}")
        elif key in NEURAL_STYLES:
            pretrained, name = NEURAL_STYLES[key]
            mode = "neural"
            threading.Thread(target=_load_async, args=(pretrained, name), daemon=True).start()
        elif key in BASE_FILTERS:
            active_base, active_name = BASE_FILTERS[key]
            mode = "base"

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
    print("Goodbye!")

if __name__ == "__main__":
    main()


# ─────────────────────────────────────────────────────────────────────────────
# Device — use MPS on Apple Silicon, CUDA if available, else CPU
# ─────────────────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    DEVICE_NAME = "Apple MPS (M-series GPU)"
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    DEVICE_NAME = f"CUDA ({torch.cuda.get_device_name(0)})"
else:
    DEVICE = torch.device("cpu")
    DEVICE_NAME = "CPU"

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
FRAME_W      = 640
FRAME_H      = 480
TARGET_FPS   = 30
# Neural inference resolution — 256 gives ~16 FPS on MPS, looks good for live
# Raise to 512 if you want higher quality at ~4 FPS
INFER_SIZE   = 256

# ─────────────────────────────────────────────────────────────────────────────
# AnimeGAN model definition (from bryandlee/animegan2-pytorch, MIT licence)
# Embedded here so no internet is needed after first weight download.
# ─────────────────────────────────────────────────────────────────────────────

class ConvNorm(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, d=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, groups=groups, bias=False)
        self.norm = nn.InstanceNorm2d(out_ch)
    def forward(self, x):
        return self.norm(self.conv(x))

class InvertedResBlock(nn.Module):
    def __init__(self, ch, expand=2):
        super().__init__()
        hid = ch * expand
        self.net = nn.Sequential(
            ConvNorm(ch, hid, 1, p=0), nn.ReLU(True),
            ConvNorm(hid, hid, groups=hid), nn.ReLU(True),
            ConvNorm(hid, ch, 1, p=0),
        )
    def forward(self, x): return x + self.net(x)

class Generator(nn.Module):
    def __init__(self, channels=32, num_blocks=4):
        super().__init__()
        # Encoder
        self.enc = nn.Sequential(
            ConvNorm(3, channels, k=7, p=3), nn.ReLU(True),
            ConvNorm(channels, channels*2, s=2), nn.ReLU(True),
            ConvNorm(channels*2, channels*2), nn.ReLU(True),
            ConvNorm(channels*2, channels*4, s=2), nn.ReLU(True),
            ConvNorm(channels*4, channels*4), nn.ReLU(True),
        )
        # Residual blocks
        self.res = nn.Sequential(*[InvertedResBlock(channels*4) for _ in range(num_blocks)])
        # Decoder
        self.dec = nn.Sequential(
            ConvNorm(channels*4, channels*2), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvNorm(channels*2, channels*2), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvNorm(channels*2, channels), nn.ReLU(True),
            nn.Conv2d(channels, 3, 7, 1, 3),
            nn.Tanh(),
        )
    def forward(self, x): return self.dec(self.res(self.enc(x)))

# ─────────────────────────────────────────────────────────────────────────────
# Model registry — weights downloaded via torch.hub on first use
# ─────────────────────────────────────────────────────────────────────────────

NEURAL_STYLES = {
    ord("1"): ("face_paint_512_v2",  "AnimeGAN · Face Paint v2"),
    ord("2"): ("face_paint_512_v1",  "AnimeGAN · Face Paint v1"),
    ord("3"): ("celeba_distill",     "AnimeGAN · Celeba Distill"),
    ord("4"): ("paprika",            "AnimeGAN · Paprika"),
}

_model_cache: dict = {}   # pretrained_name → nn.Module on DEVICE


def load_model(pretrained: str) -> "nn.Module | None":
    """Load AnimeGAN weights via torch.hub (cached after first download)."""
    if pretrained in _model_cache:
        return _model_cache[pretrained]
    print(f"[INFO] Loading {pretrained} onto {DEVICE_NAME} …", end="", flush=True)
    try:
        model = torch.hub.load(
            "bryandlee/animegan2-pytorch:main", "generator",
            pretrained=pretrained, progress=False,
            trust_repo=True, verbose=False,
        )
        model = model.to(DEVICE).eval()
        # Warmup pass so first real frame isn't slow
        with torch.no_grad():
            dummy = torch.zeros(1, 3, INFER_SIZE, INFER_SIZE, device=DEVICE)
            model(dummy)
        if DEVICE.type == "mps":
            torch.mps.synchronize()
        _model_cache[pretrained] = model
        print(" ready.")
        return model
    except Exception as e:
        print(f" FAILED: {e}")
        _model_cache[pretrained] = None
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Neural inference
# ─────────────────────────────────────────────────────────────────────────────

def run_neural(frame: np.ndarray, model: nn.Module) -> np.ndarray:
    """
    Run AnimeGAN on a BGR uint8 frame.
    1. Resize to INFER_SIZE
    2. Normalise RGB to [-1, +1]
    3. Run model on DEVICE
    4. Denormalise and resize back to original frame dimensions
    """
    h, w = frame.shape[:2]

    # Resize for inference
    small = cv2.resize(frame, (INFER_SIZE, INFER_SIZE), interpolation=cv2.INTER_LINEAR)

    # BGR → RGB → float32 → [-1, 1]
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0

    # HWC → NCHW tensor on device
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(t)                           # (1, 3, H, W) in [-1, 1]
        if DEVICE.type == "mps":
            torch.mps.synchronize()

    # NCHW → HWC, [-1,1] → [0,255], uint8
    out_np = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
    out_np = np.clip((out_np + 1.0) * 127.5, 0, 255).astype(np.uint8)

    # RGB → BGR, upscale back to display size
    out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
    return cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_LINEAR)


# ─────────────────────────────────────────────────────────────────────────────
# Base filters (instant, no model)
# ─────────────────────────────────────────────────────────────────────────────

def apply_original(f):       return f
def apply_pencil(f):
    g, _ = cv2.pencilSketch(f, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
def apply_edges(f):
    return cv2.cvtColor(cv2.Canny(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 80, 160), cv2.COLOR_GRAY2BGR)
def apply_blur(f):
    return cv2.GaussianBlur(f, (21, 21), 0)

BASE_FILTERS = {
    ord("o"): (apply_original, "Original"),
    ord("p"): (apply_pencil,   "Pencil Sketch"),
    ord("e"): (apply_edges,    "Edge Detection"),
    ord("b"): (apply_blur,     "Blur"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Video Writer — MP4 with platform-aware codec fallback
# ─────────────────────────────────────────────────────────────────────────────

def make_writer(frame: np.ndarray):
    h, w = frame.shape[:2]
    codecs = [("output.mp4","avc1"), ("output.mp4","mp4v"), ("output.avi","XVID")]
    if platform.system() == "Windows":
        codecs = [("output.mp4","mp4v"), ("output.mp4","avc1"), ("output.avi","XVID")]
    for path, codec in codecs:
        w_ = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), TARGET_FPS, (w, h))
        if w_.isOpened():
            return w_, path
        w_.release()
    raise RuntimeError("No working video codec found.")

# ─────────────────────────────────────────────────────────────────────────────
# HUD overlay
# ─────────────────────────────────────────────────────────────────────────────

def draw_hud(frame: np.ndarray, name: str, recording: bool, fps: float, loading: bool):
    H, W  = frame.shape[:2]
    font  = cv2.FONT_HERSHEY_SIMPLEX
    def put(txt, pos, scale, thick, col):
        # black outline
        for dx, dy in [(-1,-1),(-1,1),(1,-1),(1,1)]:
            cv2.putText(frame, txt, (pos[0]+dx, pos[1]+dy),
                        font, scale, (0,0,0), thick+1, cv2.LINE_AA)
        cv2.putText(frame, txt, pos, font, scale, col, thick, cv2.LINE_AA)

    # Active filter name — bottom left
    label = f"[Loading…] {name}" if loading else f"Filter: {name}"
    put(label, (10, H-15), 0.75, 2, (0,220,255) if loading else (255,255,255))

    # FPS — bottom right
    put(f"{fps:.0f} FPS", (W-85, H-15), 0.6, 2, (0,220,0))

    # Key hint — top
    put("1-4: AnimeGAN neural  |  o/p/e/b: instant  |  r: rec  |  q: quit",
        (8, 26), 0.40, 1, (220,220,220))

    # Device badge — top right
    badge = "MPS" if DEVICE.type=="mps" else ("CUDA" if DEVICE.type=="cuda" else "CPU")
    put(badge, (W-55, 26), 0.45, 1, (100,255,100))

    # REC badge
    if recording:
        (tw,_),_ = cv2.getTextSize("● REC", font, 0.75, 2)
        put("● REC", (W-tw-12, 55), 0.75, 2, (0,0,255))

# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print(__doc__)
    print(f"Running on: {DEVICE_NAME}\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        print("  macOS: System Settings → Privacy & Security → Camera → enable Terminal")
        return
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    # State
    mode         = "base"
    active_base  = apply_original
    active_name  = "Original"
    active_key   = ord("o")
    active_model = None      # loaded nn.Module, or None while loading
    loading      = False     # True while background thread loads a model
    recording    = False
    writer       = None

    fps_t    = time.time()
    fps_cnt  = 0
    fps_disp = 0.0

    def _load_async(pretrained, name):
        """Load model in background thread so UI doesn't freeze."""
        nonlocal active_model, loading, active_name
        active_name  = name
        loading      = True
        active_model = None
        m = load_model(pretrained)
        active_model = m
        loading      = False

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        # Apply filter
        try:
            if mode == "neural":
                if active_model is not None:
                    filtered = run_neural(frame, active_model)
                else:
                    # Model still loading — show original with hint
                    filtered = frame.copy()
                    cv2.putText(filtered, "Loading model…",
                        (FRAME_W//2-100, FRAME_H//2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0,200,255), 2, cv2.LINE_AA)
            else:
                filtered = active_base(frame)
        except Exception as exc:
            print(f"[WARN] {exc}")
            filtered = frame.copy()

        # FPS counter
        fps_cnt += 1
        now = time.time()
        if now - fps_t >= 1.0:
            fps_disp = fps_cnt / (now - fps_t)
            fps_cnt  = 0
            fps_t    = now

        draw_hud(filtered, active_name, recording, fps_disp, loading)

        if recording and writer:
            writer.write(filtered)

        cv2.imshow("Cartoonify – Neural Anime Filters", filtered)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):
            if not recording:
                try:
                    writer, path = make_writer(filtered)
                    recording = True
                    print(f"[REC] Recording → {path}")
                except RuntimeError as e:
                    print(f"[REC ERROR] {e}")
            else:
                if writer: writer.release(); writer = None
                recording = False
                print("[REC] Stopped.")

        elif key in NEURAL_STYLES:
            pretrained, name = NEURAL_STYLES[key]
            mode = "neural"
            # Load in background so webcam keeps running
            t = threading.Thread(target=_load_async, args=(pretrained, name), daemon=True)
            t.start()

        elif key in BASE_FILTERS:
            active_base, active_name = BASE_FILTERS[key]
            mode = "base"

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
    print("Goodbye!")


if __name__ == "__main__":
    main()

