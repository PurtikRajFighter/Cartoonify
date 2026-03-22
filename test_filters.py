"""
test_filters.py — smoke test, no webcam required.
Tests base filters + one neural model inference on a dummy frame.
"""
import numpy as np, cv2, torch
from cartoonify import (
    apply_original, apply_pencil, apply_edges, apply_blur,
    BASE_FILTERS, NEURAL_STYLES, DEVICE, DEVICE_NAME,
    load_model, run_neural, draw_hud,
)

dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

print(f"Device: {DEVICE_NAME}\n")

# Base filters
print("Base filters:")
for name, fn in [("original", apply_original), ("pencil", apply_pencil),
                 ("edges", apply_edges), ("blur", apply_blur)]:
    out = fn(dummy.copy())
    assert out.shape[:2] == (480, 640), f"{name} shape wrong"
    print(f"  OK  {name}")

# HUD
frame = dummy.copy()
draw_hud(frame, "Test Filter", recording=True, fps=15.5, loading=False)
print("  OK  draw_hud")

# Neural — test one model
print("\nNeural model (face_paint_512_v2):")
model = load_model("face_paint_512_v2")
if model:
    small = cv2.resize(dummy, (256, 256))
    out = run_neural(small, model)
    assert out.shape == (256, 256, 3)
    print(f"  OK  inference output: {out.shape}")
else:
    print("  SKIP (model not available — check internet connection)")

print("\nAll checks passed.")
