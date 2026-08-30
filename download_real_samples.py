"""
download_real_samples.py
------------------------
Downloads high quality public domain test images with reliable CDNs.
"""

import os
import urllib.request
from PIL import Image

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)

# Direct URLs to sample images
IMAGES = {
    "cat.jpg": "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=600&auto=format&fit=crop&q=80",
    "golden_retriever.jpg": "https://images.unsplash.com/photo-1552053831-71594a27632d?w=600&auto=format&fit=crop&q=80",
    "sports_car.jpg": "https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=600&auto=format&fit=crop&q=80",
    "african_elephant.jpg": "https://images.unsplash.com/photo-1557050543-4d5f4e07ef46?w=600&auto=format&fit=crop&q=80",
    "coffee_mug.jpg": "https://images.unsplash.com/photo-1514432324607-a09d9b4aefdd?w=600&auto=format&fit=crop&q=80"
}

def fetch_samples():
    opener = urllib.request.build_opener()
    opener.addheaders = [('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')]
    urllib.request.install_opener(opener)
    
    for filename, url in IMAGES.items():
        filepath = os.path.join(SAMPLES_DIR, filename)
        try:
            print(f"Fetching {filename}...")
            urllib.request.urlretrieve(url, filepath)
            # Verify and optimize image
            img = Image.open(filepath).convert("RGB")
            img.thumbnail((600, 600))
            img.save(filepath, "JPEG", quality=90)
            print(f"[OK] Saved {filename} ({img.size})")
        except Exception as e:
            print(f"[WARN] Failed to fetch {filename}: {e}")

if __name__ == "__main__":
    fetch_samples()
