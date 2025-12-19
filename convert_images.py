from PIL import Image
import os

ROOT = "known_faces"

for folder in os.listdir(ROOT):
    folder_path = os.path.join(ROOT, folder)
    if not os.path.isdir(folder_path):
        continue

    for file in os.listdir(folder_path):
        if file.lower().endswith(".jpg"):
            path = os.path.join(folder_path, file)
            try:
                img = Image.open(path)
                img = img.convert("RGB")  # FORCE 8-bit RGB
                img.save(path, "JPEG", quality=95)
                print("Fixed:", path)
            except Exception as e:
                print("Failed:", path, e)
