"""
download_models.py
------------------
Pre-downloads all 4 AnimeGAN PyTorch models via torch.hub so the first
run of cartoonify.py is instant.

Models are cached in:  ~/.cache/torch/hub/checkpoints/

Usage:
    python3 download_models.py
"""

import torch
from cartoonify import NEURAL_STYLES, load_model, DEVICE_NAME

print(f"Device: {DEVICE_NAME}")
print(f"Pre-downloading {len(NEURAL_STYLES)} AnimeGAN models...\n")

ok = fail = 0
for key, (pretrained, label) in NEURAL_STYLES.items():
    m = load_model(pretrained)
    if m:
        ok += 1
    else:
        fail += 1

print(f"\n{'='*50}")
print(f"  Ready : {ok}/{len(NEURAL_STYLES)}")
if fail:
    print(f"  Failed: {fail}  (check internet connection)")
else:
    print("  All models cached. Run: python3 cartoonify.py")
