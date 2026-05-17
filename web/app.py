import os
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

# 1. LOAD MODEL & DICTIONARY
# (We load these once when the server starts so it's fast)
print("Loading Heptapod Brain...")
model = tf.keras.models.load_model('heptapod_b.keras')

# Paste your full dictionary here
HEPTAPOD_MAP = {
    "000": "Abbot is dead", "001": "Abbot", "002": "Abbot chooses save humanity",
    "003": "Abbot chooses save Ian&Louise", "004": "Abbot solve", "005": "Before and After",
    "006": "Costello", "007": "Earth", "008": "Heptapod have purpose",
    "009": "Heptapod purpose Earth ?", "010": "Heptapod", "011": "Heptapod is dead",
    "012": "Heptapod Walk", "013": "Human ?", "014": "Human", "015": "Humanity",
    "016": "Humanity is dead", "017": "Ian", "018": "Ian is dead", "019": "Ian&Louise",
    "020": "Ian&Louise eat apple", "021": "Ian&Louise must go", "022": "It was not Ian&Louise",
    "023": "Life", "024": "Louise", "025": "Louise have question", "026": "Louise have Weapon",
    "027": "Louise is dead", "028": "Louise Walk", "029": "Louise writes Hepto",
    "030": "Message here Louise have Weapon", "031": "Ian&Louise must learn", "032": "Offer Weapon ?",
    "033": "Offer Weapon", "034": "Purpose", "035": "Question", "036": "Send Heptapod Message",
    "037": "Ship grounded", "038": "Solve", "039": "Solve humanity now", "040": "Not linear time",
    "041": "Time", "042": "Use marker write", "043": "Walk", "044": "Weapon",
    "045": "Weapon tool duality", "046": "Where is Abbot ?", "047": "Where is Louise ?",
    "048": "Ian&Louise have chooses Life"
}

# We need the class names in the exact order (000, 001, etc.)
# A simple way to generate them since we know they are 000-048:
class_names = [f"{i:03d}" for i in range(49)]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    
    # Process the image in memory (no need to save to disk)
    img = Image.open(io.BytesIO(file.read())).convert('L') # Convert to Grayscale
    img = img.resize((128, 128))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    # Predict
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])
    predicted_index = np.argmax(score)
    predicted_folder = class_names[predicted_index]
    confidence = 100 * np.max(score)
    meaning = HEPTAPOD_MAP.get(predicted_folder, "Unknown")

    return jsonify({
        'meaning': meaning.upper(),
        'confidence': f"{confidence:.2f}%",
        'folder': predicted_folder
    })

if __name__ == '__main__':
    app.run(debug=True)