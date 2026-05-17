import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 1. SETUP
IMG_HEIGHT = 128
IMG_WIDTH = 128

DATA_DIR = 'dataset'

# 2. THE DICTIONARY
# Mapped exactly from your provided list
HEPTAPOD_MAP = {
    "000": "Abbot is dead",
    "001": "Abbot",
    "002": "Abbot chooses save humanity",
    "003": "Abbot chooses save Ian&Louise",
    "004": "Abbot solve",
    "005": "Before and After",
    "006": "Costello",
    "007": "Earth",
    "008": "Heptapod have purpose",
    "009": "Heptapod purpose Earth ?",
    "010": "Heptapod",
    "011": "Heptapod is dead",
    "012": "Heptapod Walk",
    "013": "Human ?",
    "014": "Human",
    "015": "Humanity",
    "016": "Humanity is dead",
    "017": "Ian",
    "018": "Ian is dead",
    "019": "Ian&Louise",
    "020": "Ian&Louise eat apple",
    "021": "Ian&Louise must go",
    "022": "It was not Ian&Louise",
    "023": "Life",
    "024": "Louise",
    "025": "Louise have question",
    "026": "Louise have Weapon",
    "027": "Louise is dead",
    "028": "Louise Walk",
    "029": "Louise writes Hepto",
    "030": "Message here Louise have Weapon",
    "031": "Ian&Louise must learn",
    "032": "Offer Weapon ?",
    "033": "Offer Weapon",
    "034": "Purpose",
    "035": "Question",
    "036": "Send Heptapod Message",
    "037": "Ship grounded",
    "038": "Solve",
    "039": "Solve humanity now",
    "040": "Not linear time",
    "041": "Time",
    "042": "Use marker write",
    "043": "Walk",
    "044": "Weapon",
    "045": "Weapon tool duality",
    "046": "Where is Abbot ?",
    "047": "Where is Louise ?",
    "048": "Ian&Louise have chooses Life"
}

# 3. LOAD THE BRAIN
# We load the model you trained earlier
print("Loading model...")
model = tf.keras.models.load_model('heptapod_b.keras')

# 4. LOAD CLASS NAMES
# We need to know which folder corresponds to which index number
# We assume folders are named "000", "001", "002"... inside DATA_DIR
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    color_mode='grayscale',
    shuffle=False,
    labels='inferred'
)
class_names = train_ds.class_names

# 5. TRANSLATION FUNCTION
def translate_image(image_path):
    print(f"\nScanning image: {image_path}...")
    
    # Load and prep image
    img = tf.keras.utils.load_img(
        image_path, target_size=(IMG_HEIGHT, IMG_WIDTH), color_mode='grayscale'
    )
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0) # Create a batch

    # Predict
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])
    
    # Get the predicted folder name (e.g., "041")
    predicted_folder = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)
    
    # Look up the human meaning
    meaning = HEPTAPOD_MAP.get(predicted_folder, "Unknown Logogram")

    # Display Result
    print(f"------------------------------------------------")
    print(f"TRANSLATION: {meaning.upper()}")
    print(f"Confidence:  {confidence:.2f}%")
    print(f"Logogram ID: {predicted_folder}")
    print(f"------------------------------------------------")
    
    # Show image
    plt.imshow(img, cmap='gray')
    plt.title(f"{meaning}\n({confidence:.1f}%)")
    plt.axis('off')
    plt.show()

# 6. RUN THE TEST
# Change this path to point to any image you want to test
# test_image_path = 'dataset/009/0913.png'
test_image_path = 'test/test3.png'
translate_image(test_image_path)