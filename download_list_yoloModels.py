import os
from pathlib import Path
from ultralytics import YOLO

# 1. Define your custom output directory
output_dir = Path("/mnt/c/Users/ahhac/Desktop/smallObjectDetection/weights")
output_dir.mkdir(parents=True, exist_ok=True)  # Creates folder if it doesn't exist

# 2. List of model weights to download
model_scales = ["yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt"]

# 3. Download directly to target directory
for model_name in model_scales:
    target_path = output_dir / model_name
    print(f"Downloading {model_name} to {target_path}...")
    
    # Passing the full path forces ultralytics to download directly to target_path
    model = YOLO(str(target_path))