import sys
import argparse
from PIL import Image, UnidentifiedImageError
from transformers import pipeline
import os

# Suppress warnings
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

def check_metadata(image_path):
    """
    Check for common metadata tags left by AI generators.
    This is a basic check and can be easily stripped, but useful as a first pass.
    """
    try:
        with Image.open(image_path) as img:
            info = img.info
            
            # Stable Diffusion often leaves 'parameters'
            if 'parameters' in info:
                return True, "Found 'parameters' metadata (common in Stable Diffusion)"
            
            # Midjourney sometimes leaves specific EXIF or XMP data, though harder to parse simply via PIL.
            # DALL-E 3 images downloaded from web often have specific signatures in headers, but vary.
            
            # Check for 'Software' tag in EXIF if available
            exif = img.getexif()
            if exif:
                # 305 is the tag for Software
                software = exif.get(305)
                if software and any(x in str(software).lower() for x in ['adobe firefly', 'midjourney', 'stable diffusion']):
                    return True, f"Found generator signature in EXIF Software tag: {software}"
                    
    except Exception as e:
        pass
        
    return False, None

def analyze_image_content(image_path):
    """
    Use a pre-trained Deep Learning model to analyze image artifacts.
    This uses a Vision Transformer (ViT) fine-tuned on AI vs Real images.
    """
    print(f"Loading advanced detection model... (this may take a moment on first run)")
    
    # We use a model from Hugging Face Hub trained specifically for this.
    # 'umm-maybe/AI-image-detector' is a ViT base model fine-tuned on a dataset of real and AI images.
    # It analyzes pixel-level patterns, noise distribution, and semantic inconsistencies.
    try:
        detector = pipeline("image-classification", model="umm-maybe/AI-image-detector")
        result = detector(image_path)
        
        # The result is a list of dicts, e.g., [{'label': 'artificial', 'score': 0.99}, {'label': 'human', 'score': 0.01}]
        return result
    except Exception as e:
        print(f"Error loading or running model: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Detect AI Generated Images using Deep Learning")
    parser.add_argument("image_path", help="Path to the image file to analyze")
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"Error: File '{args.image_path}' not found.")
        sys.exit(1)

    print(f"Analyzing: {args.image_path}")
    print("-" * 30)

    # 1. Metadata Check (Fast, but unreliable)
    is_ai_meta, meta_reason = check_metadata(args.image_path)
    if is_ai_meta:
        print(f"[Metadata Analysis]: \033[91mLikely AI-Generated\033[0m")
        print(f"Reason: {meta_reason}")
    else:
        print(f"[Metadata Analysis]: No obvious AI signatures found.")

    print("-" * 30)

    # 2. Content Analysis (Deep Learning - Advanced)
    # Note on SynthID: SynthID uses imperceptible watermarks embedded in the pixels. 
    # Detecting SynthID specifically requires Google's proprietary decoder or API access which is not fully open-sourced for local Python scripts yet.
    # However, the model below uses similar principles of analyzing pixel statistics and artifacts that are common in diffusion models.
    
    print("[Content Analysis]: Running Deep Learning Model...")
    predictions = analyze_image_content(args.image_path)

    if predictions:
        # Sort by score descending
        predictions.sort(key=lambda x: x['score'], reverse=True)
        
        top_prediction = predictions[0]
        label = top_prediction['label']
        confidence = top_prediction['score'] * 100

        print(f"\nResult: \033[1m{label}\033[0m")
        print(f"Confidence: {confidence:.2f}%")
        
        if label.lower() in ['fake', 'ai', 'artificial']:
             print("\n\033[91mCONCLUSION: This image is likely AI-generated.\033[0m")
        else:
             print("\n\033[92mCONCLUSION: This image is likely Real.\033[0m")
             
        print("\nDetailed Scores:")
        for p in predictions:
            print(f"  - {p['label']}: {p['score']:.4f}")

if __name__ == "__main__":
    main()
