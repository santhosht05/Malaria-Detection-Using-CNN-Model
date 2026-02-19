import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from skimage.filters import sobel
from skimage.color import rgb2gray

# --- Configuration ---
IMG_HEIGHT = 64
IMG_WIDTH = 64
MODEL_FILENAME = 'malaria_cnn_model_binary.h5'
EDGE_THRESHOLD = 0.01
CONFIDENCE_THRESHOLD = 0.7

# --- Load Trained Model ---
print("[INFO] Loading trained binary model...")
try:
    model = load_model(MODEL_FILENAME)
    print("[INFO] Model loaded successfully!")
except Exception as e:
    print(f"[ERROR] Failed to load model '{MODEL_FILENAME}':", e)
    exit(1)

# --- Helper Functions ---
def is_valid_image(img_array):
    """
    Checks if the image has enough edge detail to be considered valid.
    Returns True if valid, False if too plain or unrelated.
    """
    try:
        gray = rgb2gray(img_array)
        edges = sobel(gray)
        edge_mean = np.mean(edges)
        print(f"[DEBUG] Edge mean: {edge_mean:.5f}")
        return edge_mean >= EDGE_THRESHOLD
    except Exception as e:
        print("[WARNING] Edge detection failed:", e)
        return False

def preprocess_image(img_path):
    """
    Loads and resizes the image for prediction.
    Returns a normalized image array (0-1).
    """
    img = load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img) / 255.0
    return img_array, img

def predict(img_array, confidence_threshold=CONFIDENCE_THRESHOLD):
    """
    Predicts binary class from a preprocessed image array.
    Returns label, confidence score, and probability.
    """
    img_batch = np.expand_dims(img_array, axis=0)
    probability = model.predict(img_batch, verbose=0)[0][0]
    print(f"[DEBUG] Raw prediction probability (Uninfected): {probability:.4f}")
    print(f"[DEBUG] Parasitized probability: {1-probability:.4f}")

    # High probability → Uninfected (class 1)
    # Low probability → Parasitized (class 0)

    if probability >= confidence_threshold:
        return "🩸 Uninfected", f"{probability:.4f}", probability
    elif probability < (1 - confidence_threshold):
        return "🦠 Parasitized (Infected)", f"{1 - probability:.4f}", probability
    else:
        return "❌ Uncertain prediction (low confidence)", f"{max(probability, 1-probability):.4f}", probability

def predict_image_pipeline(img_path, show_plot=True):
    """
    Full pipeline: validate → predict → visualize.
    Returns prediction details for batch processing.
    """
    try:
        img_array, img_display = preprocess_image(img_path)

        if not is_valid_image(img_array):
            label = "❌ Not a valid blood smear image (Too plain/unrelated)"
            confidence = "N/A"
            probability = None
            print(f"\n[RESULT] {label}")
            return None
        else:
            label, confidence, probability = predict(img_array)

        # Display result
        if show_plot:
            plt.figure(figsize=(8, 6))
            plt.imshow(img_display)
            plt.title(f"Prediction: {label}\nConfidence: {confidence}", 
                     fontsize=14, fontweight='bold')
            plt.axis('off')
            plt.tight_layout()
            plt.show()

        print(f"\n{'='*60}")
        print(f"[RESULT] Image: {os.path.basename(img_path)}")
        print(f"[RESULT] Prediction: {label}")
        print(f"[RESULT] Confidence: {confidence}")
        print(f"{'='*60}\n")
        
        return {
            'image': os.path.basename(img_path),
            'label': label,
            'confidence': confidence,
            'probability': probability
        }

    except Exception as e:
        print("[ERROR] Could not process image:", e)
        return None

def batch_predict(directory_path):
    """
    Predict all images in a directory.
    """
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    image_files = [f for f in os.listdir(directory_path) 
                   if f.lower().endswith(valid_extensions)]
    
    if not image_files:
        print(f"[ERROR] No valid image files found in '{directory_path}'")
        return
    
    print(f"[INFO] Found {len(image_files)} images to process\n")
    
    results = []
    for img_file in image_files:
        img_path = os.path.join(directory_path, img_file)
        result = predict_image_pipeline(img_path, show_plot=False)
        if result:
            results.append(result)
    
    # Summary
    print("\n" + "="*60)
    print("BATCH PREDICTION SUMMARY")
    print("="*60)
    
    parasitized_count = sum(1 for r in results if "Parasitized" in r['label'])
    uninfected_count = sum(1 for r in results if "Uninfected" in r['label'])
    uncertain_count = sum(1 for r in results if "Uncertain" in r['label'])
    
    print(f"Total images processed: {len(results)}")
    print(f"Parasitized (Infected): {parasitized_count}")
    print(f"Uninfected: {uninfected_count}")
    print(f"Uncertain: {uncertain_count}")
    print("="*60)
    
    # Save results
    output_file = 'batch_predictions.txt'
    with open(output_file, 'w') as f:
        f.write("Batch Prediction Results\n")
        f.write("="*60 + "\n\n")
        for r in results:
            f.write(f"Image: {r['image']}\n")
            f.write(f"Prediction: {r['label']}\n")
            f.write(f"Confidence: {r['confidence']}\n")
            f.write(f"Probability: {r['probability']:.6f}\n" if r['probability'] else "Probability: N/A\n")
            f.write("-"*60 + "\n")
        
        f.write(f"\nSummary:\n")
        f.write(f"Total: {len(results)}\n")
        f.write(f"Parasitized: {parasitized_count}\n")
        f.write(f"Uninfected: {uninfected_count}\n")
        f.write(f"Uncertain: {uncertain_count}\n")
    
    print(f"\n[INFO] Results saved to '{output_file}'")

# --- Main Execution ---
if __name__ == "__main__":
    print("\n" + "="*60)
    print("MALARIA DETECTION - IMAGE PREDICTION")
    print("="*60 + "\n")
    
    print("Choose an option:")
    print("1. Predict single image")
    print("2. Batch predict (entire directory)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == "1":
        test_image_path = input("\nEnter path to test image: ").strip()
        
        if os.path.isfile(test_image_path):
            predict_image_pipeline(test_image_path)
        else:
            print("[ERROR] File not found. Please check the path.")
    
    elif choice == "2":
        directory_path = input("\nEnter directory path: ").strip()
        
        if os.path.isdir(directory_path):
            batch_predict(directory_path)
        else:
            print("[ERROR] Directory not found. Please check the path.")
    
    else:
        print("[ERROR] Invalid choice. Please run again and select 1 or 2.")