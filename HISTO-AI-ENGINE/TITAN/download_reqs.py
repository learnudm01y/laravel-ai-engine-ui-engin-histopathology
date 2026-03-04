import os
import sys
import urllib.request
from tqdm import tqdm
from datasets import load_dataset
import numpy as np
from PIL import Image

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_sam_weights():
    # Target directory and file path
    target_dir = os.path.join("TITAN_CORE", "sam_weights")
    os.makedirs(target_dir, exist_ok=True)
    sam_path = os.path.join(target_dir, "sam_vit_b_01ec64.pth")
    
    sam_url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
    
    if os.path.exists(sam_path):
        print(f"✅ SAM weights already exist at {sam_path}")
        return
        
    print(f"⬇️ Downloading SAM weights from {sam_url}...")
    try:
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc="SAM Weights") as t:
            urllib.request.urlretrieve(sam_url, filename=sam_path, reporthook=t.update_to)
        print("✅ SAM weights downloaded successfully!")
    except Exception as e:
        print(f"❌ Failed to download SAM weights: {e}")

def fetch_few_shot_examples():
    target_dir = os.path.join("TITAN_CORE", "few_shot_rois")
    os.makedirs(target_dir, exist_ok=True)
    
    print("⬇️ Fetching Few-Shot ROI examples from dakomura/tcga-ut...")
    try:
        # Load the dataset in streaming mode to only get what we need
        ds = load_dataset('dakomura/tcga-ut', split='train', streaming=True)
        count = 0
        max_examples = 10
        
        for item in ds:
            if count >= max_examples:
                break
                
            # Attempt to extract image and mask representations
            # The TCGA-UT dataset usually has 'image' and 'mask'/'label' columns
            img = None
            mask = None
            
            if 'image' in item:
                img = item['image']
            
            if 'mask' in item:
                mask = item['mask']
            elif 'label' in item:
                mask = item['label']
            
            if img:
                # Save as PNG
                img_path = os.path.join(target_dir, f"roi_{count}.png")
                img.save(img_path)
                
                # If there's a mask, save it as well
                if mask:
                    mask_path = os.path.join(target_dir, f"roi_{count}_mask.png")
                    mask.save(mask_path)
                    
                print(f"  Saved example {count+1}/{max_examples}")
                count += 1
                
        print(f"✅ Downloaded {count} few-shot ROI examples with masks directly to {target_dir}")
    except Exception as e:
        print(f"❌ Failed to fetch dataset examples: {e}")

if __name__ == "__main__":
    download_sam_weights()
    print("-" * 50)
    fetch_few_shot_examples()
