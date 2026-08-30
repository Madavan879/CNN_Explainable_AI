"""
create_samples.py
-----------------
Generates and downloads standard sample test images for the CNN visualizer.
"""

import os
import requests
from PIL import Image, ImageDraw, ImageFont
import io

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)

# Curated public domain sample images from Wikimedia Commons / Unsplash / open sources
SAMPLE_URLS = {
    "cat.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/640px-Cat03.jpg",
    "golden_retriever.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b3/Golden_Retriever_2020.jpg/640px-Golden_Retriever_2020.jpg",
    "sports_car.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/92/2018_Porsche_911_GT3_RS_4.0_Front.jpg/640px-2018_Porsche_911_GT3_RS_4.0_Front.jpg",
    "african_elephant.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/37/African_Bush_Elephant.jpg/640px-African_Bush_Elephant.jpg",
    "coffee_mug.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/45/A_small_cup_of_coffee.JPG/640px-A_small_cup_of_coffee.JPG"
}

def download_or_generate_samples():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    
    for filename, url in SAMPLE_URLS.items():
        filepath = os.path.join(SAMPLES_DIR, filename)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 1000:
            print(f"Sample already exists: {filename}")
            continue
            
        print(f"Downloading sample image: {filename}...")
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code == 200:
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                img.save(filepath, "JPEG", quality=92)
                print(f"Successfully saved {filename} ({img.size})")
                continue
        except Exception as e:
            print(f"Download failed for {filename}: {e}. Creating fallback image...")
            
        # Fallback generated image
        img = Image.new("RGB", (400, 400), color=(30, 41, 59))
        draw = ImageDraw.Draw(img)
        draw.rectangle([50, 50, 350, 350], outline=(56, 189, 248), width=4)
        draw.text((100, 180), filename.replace(".jpg", "").replace("_", " ").title(), fill=(241, 245, 249))
        img.save(filepath, "JPEG")
        print(f"Created fallback sample {filename}")

if __name__ == "__main__":
    download_or_generate_samples()
