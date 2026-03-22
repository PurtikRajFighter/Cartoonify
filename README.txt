================================================================================
  CARTOONIFY — Real-Time Neural Webcam Filter (PyTorch + MPS)
  Setup & Usage Guide (cross-platform)
================================================================================

WHAT IT DOES
------------
Applies real AnimeGAN v2 neural network models to your live webcam.
Runs on Apple MPS (M1/M2/M3 GPU), NVIDIA CUDA, or CPU — auto-detected.

On Apple M-series: ~15 FPS live at 256px inference (looks sharp upscaled to 640x480)

Filters:
  1  AnimeGAN · Face Paint v2   best for selfie cam / faces
  2  AnimeGAN · Face Paint v1   softer anime face style
  3  AnimeGAN · Celeba Distill  fast lightweight anime
  4  AnimeGAN · Paprika         high-contrast film style
  o  Original (no filter)
  p  Pencil Sketch
  e  Edge Detection
  b  Blur
  r  Start / Stop recording → output.mp4
  q  Quit


================================================================================
  REQUIREMENTS
================================================================================

  - Python 3.10 or newer
  - A connected webcam
  - Internet connection (first run only, to download ~50 MB of models)


================================================================================
  SETUP ON macOS  (Apple Silicon M1/M2/M3)
================================================================================

1. Install Python 3.12 from https://www.python.org/downloads/
   During install, run "Install Certificates.command" (in /Applications/Python 3.12/)

2. Open Terminal:
     cd /path/to/Cartoonify

3. Create virtual environment (recommended):
     python3 -m venv venv
     source venv/bin/activate

4. Install dependencies:
     pip install -r requirements.txt

5. Pre-download models (optional but saves time on first run):
     python3 download_models.py

6. Grant camera access:
     System Settings → Privacy & Security → Camera → enable Terminal (or iTerm2)
     Quit and reopen your terminal app.

7. Run:
     python3 cartoonify.py


================================================================================
  SETUP ON WINDOWS
================================================================================

1. Install Python 3.10+ from https://www.python.org/downloads/
   CHECK "Add Python to PATH" during install.

2. Open Command Prompt or PowerShell:
     cd C:\path\to\Cartoonify

3. Create virtual environment (recommended):
     python -m venv venv
     venv\Scripts\activate

4. Install PyTorch (CPU build for Windows, no GPU needed):
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
     pip install opencv-python numpy onnxruntime

   OR if you have an NVIDIA GPU:
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
     pip install opencv-python numpy onnxruntime-gpu

5. Pre-download models:
     python download_models.py

6. Run:
     python cartoonify.py

NOTE: No camera permission steps needed on Windows.
      If webcam not found, change VideoCapture(0) to VideoCapture(1) in cartoonify.py


================================================================================
  SETUP ON LINUX
================================================================================

1. Install Python 3.10+ and pip:
     sudo apt update && sudo apt install python3 python3-pip python3-venv

2. Navigate to project:
     cd /path/to/Cartoonify

3. Create virtual environment:
     python3 -m venv venv
     source venv/bin/activate

4. Install dependencies:
     pip install -r requirements.txt

5. Pre-download models:
     python3 download_models.py

6. Fix webcam permissions if needed:
     sudo usermod -aG video $USER    (then log out and back in)

7. Run:
     python3 cartoonify.py


================================================================================
  TESTING (no webcam required)
================================================================================

  python3 test_filters.py     (macOS / Linux)
  python  test_filters.py     (Windows)

  Tests base filters and runs one neural inference on a dummy frame.
  No camera or display needed.


================================================================================
  RECORDING
================================================================================

  Press R while app is running to start recording.
  Press R again to stop.

  Saved as output.mp4 (H.264, 640x480, 30 FPS) in the project folder.


================================================================================
  HOW THE QUALITY WORKS
================================================================================

  These are REAL AnimeGAN v2 neural networks — not OpenCV tricks.
  The model was trained on thousands of anime film frames to repaint
  real photos/video into anime style.

  Results are best when:
  - You have decent lighting (avoid dark backgrounds)
  - You are relatively close to the camera
  - Use Face Paint v2 (key 1) for selfie/face use
  - Use Paprika (key 4) for a more dramatic effect

  Inference resolution is 256x256 (set INFER_SIZE=512 in cartoonify.py
  for higher quality at ~4 FPS, or 384 for a middle ground).

  Model weights are cached in: ~/.cache/torch/hub/checkpoints/


================================================================================
  FILES
================================================================================

  cartoonify.py        Main application
  download_models.py   Pre-warm model cache (optional, run once)
  test_filters.py      Automated tests (no webcam needed)
  requirements.txt     Python dependencies
  README.txt           This file


================================================================================

