"""
visual_test.py — capture webcam frame, compare FULL vs FACE mode for each model.
Works on macOS, Windows, and Linux.
"""
import cv2, numpy as np, subprocess, platform
from cartoonify import load_model, run_full_frame, run_face_mode, DEVICE_NAME

OUT = "visual_comparison.jpg"
print(f"Device: {DEVICE_NAME}")
print("Opening webcam...")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
for _ in range(25): cap.read()   # let auto-exposure settle
ret, frame = cap.read()
cap.release()
assert ret, "Could not grab frame from webcam"

src = cv2.resize(frame, (640, 480))
print(f"Captured: {frame.shape}")

def labeled(img, txt):
    out = img.copy()
    cv2.putText(out, txt, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0),     4, cv2.LINE_AA)
    cv2.putText(out, txt, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return out

rows = [np.hstack([labeled(src, "Original"), labeled(src, "Original")])]

for pretrained, name in [
    ("face_paint_512_v2", "FacePaint v2"),
    ("paprika",           "Paprika"),
]:
    print(f"\n{name}:")
    m = load_model(pretrained)
    print("  full frame...", end="", flush=True)
    full = run_full_frame(src, m); print(" done")
    print("  face mode...",  end="", flush=True)
    face = run_face_mode(src, m);  print(" done")
    rows.append(np.hstack([
        labeled(full, f"{name} — FULL"),
        labeled(face, f"{name} — FACE mode"),
    ]))

result = np.vstack(rows)
cv2.imwrite(OUT, result, [cv2.IMWRITE_JPEG_QUALITY, 97])
print(f"\nSaved → {OUT}")

# Open the image with the default viewer — cross-platform
system = platform.system()
if system == "Darwin":
    subprocess.run(["open", OUT])
elif system == "Windows":
    subprocess.run(["start", OUT], shell=True)
else:  # Linux
    subprocess.run(["xdg-open", OUT])
