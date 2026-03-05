"""
L-AVI Research Demonstration Inference Script
---------------------------------------------

This script demonstrates patch-based inference using a 
dual-head reconstruction architecture.

NOTE:
Full training pipeline and proprietary modules are not publicly released.
This file is provided for structural demonstration only.
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.utils import save_image


# ======================================================
# Minimal Demo Model (Structure Only – Not Full Model)
# ======================================================

class DemoDualHeadModel(torch.nn.Module):
    """
    Structural placeholder of L-AVI dual-head architecture.
    This is NOT the full training model.
    """

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, 16, 3, padding=1)
        self.decoder = torch.nn.Conv2d(16, 3, 3, padding=1)

    def forward(self, x):
        z = torch.relu(self.encoder(x))
        recon = torch.sigmoid(self.decoder(z))
        aux_output = torch.mean(z, dim=1, keepdim=True)
        return recon, aux_output


# ======================================================
# CONFIG
# ======================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATCH_SIZE = 256
OUTPUT_DIR = "outputs/demo_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Using device:", DEVICE)


# ======================================================
# Load Model (Demo Weights)
# ======================================================

model = DemoDualHeadModel().to(DEVICE)
model.eval()


# ======================================================
# Load Image
# ======================================================

def load_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    img = Image.open(path).convert("RGB")
    img_np = np.array(img).astype(np.float32) / 255.0
    return img_np


# ======================================================
# Patch-Based Inference
# ======================================================

def run_patch_inference(image_np):

    H, W = image_np.shape[:2]
    reconstructed = np.zeros((3, H, W), dtype=np.float32)
    count_map = np.zeros((3, H, W), dtype=np.float32)

    for y in range(0, H, PATCH_SIZE):
        for x in range(0, W, PATCH_SIZE):

            patch = image_np[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

            if patch.shape[0] != PATCH_SIZE or patch.shape[1] != PATCH_SIZE:
                continue

            patch = patch.transpose(2, 0, 1)
            patch_tensor = torch.tensor(patch).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                recon, _ = model(patch_tensor)

            recon_np = recon.squeeze(0).cpu().numpy()

            reconstructed[:, y:y+PATCH_SIZE, x:x+PATCH_SIZE] += recon_np
            count_map[:, y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1

    reconstructed /= np.maximum(count_map, 1)
    return reconstructed


# ======================================================
# MAIN
# ======================================================

if len(sys.argv) < 2:
    print("Usage: python sample_inference.py path_to_image")
    exit()

input_path = os.path.abspath(sys.argv[1])

print("Loading image...")
original_np = load_image(input_path)

print("Running patch-based inference...")
reconstructed_np = run_patch_inference(original_np)

original_tensor = torch.tensor(original_np.transpose(2,0,1)).unsqueeze(0).to(DEVICE)
reconstructed_tensor = torch.tensor(reconstructed_np).unsqueeze(0).to(DEVICE)
reconstructed_tensor = reconstructed_tensor.clamp(0,1)


# ======================================================
# Save Results
# ======================================================

save_image(
    reconstructed_tensor.cpu(),
    os.path.join(OUTPUT_DIR, "reconstructed_demo.png")
)

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(original_np)
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(reconstructed_tensor.squeeze().permute(1,2,0).cpu())
plt.title("Reconstruction (Demo Model)")
plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "comparison.png"))
plt.close()

print("Demo inference complete.")
print("Results saved in:", OUTPUT_DIR)