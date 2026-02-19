from flask import Flask, render_template, request, redirect, url_for, jsonify
import os
import json
import numpy as np
from datetime import datetime
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from werkzeug.utils import secure_filename

# --- Configuration ---
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

MODEL_FILENAME = 'malaria_cnn_model_binary.h5'
AUTOENCODER_FILENAME = 'malaria_autoencoder.h5'
STATS_FILE = 'prediction_stats.json'

IMG_HEIGHT, IMG_WIDTH = 64, 64
CONFIDENCE_THRESHOLD = 0.7
RECONSTRUCTION_THRESHOLD = 0.01

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'}

# --- Load models ---
print("[INFO] Loading models...")
try:
    model = load_model(MODEL_FILENAME)
    print("[INFO] Main model loaded successfully!")
except Exception as e:
    print(f"[ERROR] Failed to load main model: {e}")
    model = None

try:
    autoencoder = load_model(AUTOENCODER_FILENAME, compile=False)
    print("[INFO] Autoencoder loaded successfully!")
except Exception as e:
    print(f"[WARNING] Autoencoder not available: {e}")
    autoencoder = None

# --- Statistics Tracking ---
def load_stats():
    """Load prediction statistics from file."""
    if os.path.exists(STATS_FILE):
        with open(STATS_FILE, 'r') as f:
            return json.load(f)
    return {
        'total_predictions': 0,
        'parasitized': 0,
        'uninfected': 0,
        'uncertain': 0,
        'invalid': 0,
        'predictions_history': []
    }

def save_stats(stats):
    """Save prediction statistics to file."""
    with open(STATS_FILE, 'w') as f:
        json.dump(stats, f, indent=2)

def update_stats(result_label, confidence, filename):
    """Update statistics with new prediction."""
    stats = load_stats()
    stats['total_predictions'] += 1
    
    if 'Parasitized' in result_label:
        stats['parasitized'] += 1
        category = 'parasitized'
    elif 'Uninfected' in result_label:
        stats['uninfected'] += 1
        category = 'uninfected'
    elif 'Uncertain' in result_label:
        stats['uncertain'] += 1
        category = 'uncertain'
    else:
        stats['invalid'] += 1
        category = 'invalid'
    
    # Add to history (keep last 100)
    stats['predictions_history'].append({
        'timestamp': datetime.now().isoformat(),
        'filename': filename,
        'result': result_label,
        'confidence': confidence,
        'category': category
    })
    
    if len(stats['predictions_history']) > 100:
        stats['predictions_history'] = stats['predictions_history'][-100:]
    
    save_stats(stats)
    return stats

# --- Helper Functions ---
def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(img_path):
    """Preprocess image for model prediction."""
    img = load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img) / 255.0
    return img_array

def is_unrelated_image(img_array):
    """Check if image is unrelated using autoencoder."""
    if autoencoder is None:
        return False
    
    try:
        img_batch = np.expand_dims(img_array, axis=0)
        reconstructed = autoencoder.predict(img_batch, verbose=0)
        mse = np.mean((img_batch - reconstructed) ** 2)
        print(f"[DEBUG] Reconstruction MSE: {mse:.5f}")
        return mse > RECONSTRUCTION_THRESHOLD
    except Exception as e:
        print("[WARNING] Autoencoder check failed:", e)
        return False

def predict_image(img_path):
    """Main prediction pipeline."""
    if model is None:
        return "❌ Model not loaded", img_path, None, None
    
    try:
        img_array = preprocess_image(img_path)

        # Check if image is valid
        if is_unrelated_image(img_array):
            return "❌ Not a valid blood smear image (Unrelated or Out-of-Distribution)", img_path, "N/A", None

        # Make prediction
        img_array_expanded = np.expand_dims(img_array, axis=0)
        prediction = model.predict(img_array_expanded, verbose=0)[0][0]
        print(f"[DEBUG] Prediction probability (Uninfected): {prediction:.4f}")

        # Interpret results
        if prediction >= CONFIDENCE_THRESHOLD:
            label = "🩸 Uninfected"
            confidence = f"{prediction:.4f}"
            confidence_pct = f"{prediction*100:.2f}%"
        elif prediction <= (1 - CONFIDENCE_THRESHOLD):
            label = "🦠 Parasitized (Infected)"
            confidence = f"{1-prediction:.4f}"
            confidence_pct = f"{(1-prediction)*100:.2f}%"
        else:
            label = "❌ Uncertain prediction (low confidence)"
            confidence = f"{max(prediction, 1-prediction):.4f}"
            confidence_pct = f"{max(prediction, 1-prediction)*100:.2f}%"

        return label, img_path, confidence, confidence_pct

    except Exception as e:
        print("[ERROR] Prediction failed:", e)
        return "❌ Prediction error", img_path, None, None

# --- Routes ---
@app.route('/')
def landing():
    """Landing page with interactive design."""
    return render_template('landing.html')

@app.route('/index')
def index():
    """Main upload page."""
    stats = load_stats()
    return render_template('index.html', stats=stats)

@app.route('/predict', methods=['POST'])
def upload():
    """Handle file upload and prediction."""
    file = request.files.get('file')
    
    if not file or file.filename == '':
        return redirect(url_for('index'))
    
    if not allowed_file(file.filename):
        return render_template('error.html', 
                             error="Invalid file type. Please upload an image file.")

    # Save file
    filename = secure_filename(file.filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Make prediction
    result, image_path, confidence, confidence_pct = predict_image(filepath)
    
    # Update statistics
    stats = update_stats(result, confidence if confidence else "N/A", filename)
    
    # Prepare result data
    image_url = url_for('static', filename=f"uploads/{filename}")
    
    return render_template('result.html', 
                          result=result,
                          confidence=confidence,
                          confidence_pct=confidence_pct,
                          image_url=image_url,
                          stats=stats)

@app.route('/stats')
def stats():
    """Statistics page."""
    stats_data = load_stats()
    return render_template('stats.html', stats=stats_data)

@app.route('/api/stats')
def api_stats():
    """API endpoint for statistics."""
    return jsonify(load_stats())

@app.route('/history')
def history():
    """Prediction history page."""
    stats = load_stats()
    history = stats.get('predictions_history', [])
    history.reverse()  # Most recent first
    return render_template('history.html', history=history)

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error."""
    return render_template('error.html', 
                         error="File is too large. Maximum size is 16MB."), 413

# --- Main ---
if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    print("\n" + "="*60)
    print("MALARIA DETECTION WEB APPLICATION")
    print("="*60)
    print(f"Model Status: {'✓ Loaded' if model else '✗ Not Loaded'}")
    print(f"Autoencoder Status: {'✓ Loaded' if autoencoder else '✗ Not Loaded'}")
    print(f"Upload Folder: {app.config['UPLOAD_FOLDER']}")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)