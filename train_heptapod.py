import tensorflow as tf
import matplotlib.pyplot as plt

# from tensorflow.keras import layers, models

# 1. SETUP VARIABLES
# The path to your folder containing the 49 subfolders
DATA_DIR = 'dataset' 

# We pick a standard size. Computers like squares. 
# 128x128 is a good balance between detail and speed.
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32  # We feed images to the model 32 at a time, not all 4900 at once.

# 2. LOAD THE DATA
# This keras utility handles loading images from folders,
print("Loading Training Data (Grayscale)...")
train_ds = tf.keras.utils.image_dataset_from_directory(
  DATA_DIR,
  validation_split=0.2,
  subset="training",
  seed=123,
  color_mode='grayscale', # <--- THIS IS THE FIX (Changed from default 'rgb')
  image_size=(IMG_HEIGHT, IMG_WIDTH),
  batch_size=BATCH_SIZE)

print("Loading Validation Data (Grayscale)...")
val_ds = tf.keras.utils.image_dataset_from_directory(
  DATA_DIR,
  validation_split=0.2,
  subset="validation",
  seed=123,
  color_mode='grayscale', # <--- THIS IS THE FIX
  image_size=(IMG_HEIGHT, IMG_WIDTH),
  batch_size=BATCH_SIZE)

# 3. VERIFY IT WORKS
# Let's verify the class names (the 49 words)
class_names = train_ds.class_names
print(f"\nFound {len(class_names)} unique words/classes.")
print(f"Example classes: {class_names[:5]}")

# 4. VISUALIZE
# Let's look at the first 9 images to make sure they aren't corrupted
plt.figure(figsize=(10, 10))
for images, labels in train_ds.take(1):
  for i in range(9):
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(images[i].numpy().astype("uint8"))
    plt.title(class_names[labels[i]])
    plt.axis("off")

plt.show() # A window should pop up showing your logograms

# defining the parameters for the model

# 1. DEFINE THE BRAIN
num_classes = 49 # You have 49 different Heptapod words

# 1. DEFINE THE BRAIN
num_classes = 49

model = tf.keras.models.Sequential([
  # PRE-PROCESSING
  # Note the '1' at the end of input_shape. This stands for 1 channel (Grayscale).
  tf.keras.layers.Rescaling(1./255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)), 

  # LAYER 1
  tf.keras.layers.Conv2D(16, 3, padding='same', activation='relu'),
  tf.keras.layers.MaxPooling2D(),
  # LAYER 2
  tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
  tf.keras.layers.MaxPooling2D(),

  # LAYER 3
  tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
  tf.keras.layers.MaxPooling2D(),
  # THE DECISION MAKER
  tf.keras.layers.Flatten(),
  tf.keras.layers.Dense(128, activation='relu'),
  tf.keras.layers.Dense(num_classes)
])

# 2. COMPILE THE MODEL
# This tells the model HOW to learn.
# Optimizer 'adam': The algorithm that adjusts the brain's connections.
# Loss: Measuring how wrong the model is (so it can correct itself).
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# 3. CHECK THE ARCHITECTURE
model.summary()

# training the model

# 1. START TRAINING
# We will cycle through the data 15 times.
epochs = 15 

print("Starting training...")
history = model.fit(
  train_ds,
  validation_data=val_ds,
  epochs=epochs
)

# 2. SAVE THE MODEL
# This saves your trained brain to a file so you don't have to retrain next time.
model.save('heptapod_b.keras')
print("Model saved as heptapod_b.keras")

# 3. PLOT THE RESULTS
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(epochs)

plt.figure(figsize=(8, 8))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()

# I now have a saved brain model file: heptapod_b.keras