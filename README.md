# HEPTAPOD B CLASSIFIER
#### Video Demo:  <https://drive.google.com/file/d/1N9azTUk0L8mZdHfjgnhJQCOlCnIiS3GO/view?usp=sharing>
#### Description: A deep learning classifier trained to recognize and identify Heptapod B logograms from the movie *Arrival*. This project combines a CNN model built with TensorFlow/Keras with a Flask web interface for easy image classification.


# Heptapod B Logogram Classifier

A deep learning classifier trained to recognize and identify Heptapod B logograms from the movie *Arrival*. This project combines a CNN model built with TensorFlow/Keras with a Flask web interface for easy image classification.

## Overview

This project implements an image classification system specifically trained on Heptapod B logograms (the alien language from *Arrival*). The classifier can identify 49 different logograms with high accuracy.

**Key Features:**
- **CNN Model**: Trained on 4,900 grayscale images (49 classes, 100 images per class)
- **Web Interface**: User-friendly Flask application for uploading and classifying images
- **Easy Inference**: Simple upload → predict → display workflow

## Project Structure

```
HEPTAPOD_B/
├── dataset/                    # Training data (49 subdirectories with logogram images)
├── images/                     # Sample images
├── test/                       # Test images
├── web/                        # Flask web application
├── heptapod_b.keras          # Pre-trained model
├── predict.py                 # Prediction script
├── sort_data.py               # Data organization utility
└── train_heptapod.py          # Training script
```

## Dataset

- **Total Images**: 4,900 grayscale images
- **Classes**: 49 Heptapod B logograms
- **Images per Class**: 100
- **Image Size**: 128×128 pixels
- **Format**: Grayscale (1 channel)

## Model Architecture

The CNN classifier uses a sequential architecture:

1. **Input Layer**: Rescaling (normalize pixel values to 0-1)
2. **Convolutional Block 1**: Conv2D(16) + ReLU + MaxPooling
3. **Convolutional Block 2**: Conv2D(32) + ReLU + MaxPooling
4. **Convolutional Block 3**: Conv2D(64) + ReLU + MaxPooling
5. **Dense Layers**: Flatten → Dense(128, ReLU) → Dense(49)

**Training Details:**
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Epochs: 15
- Batch Size: 32
- Validation Split: 20%

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/heptapodb_classifier.git
   cd heptapodb_classifier
   ```

2. **Install dependencies**:
   ```bash
   pip install tensorflow flask matplotlib
   ```

3. **Download pre-trained model**:
   The `heptapod_b.keras` file should be in the project root directory.

## Usage

### Via Web Interface (Recommended)

1. **Start the Flask server**:
   ```bash
   python web/app.py
   ```

2. **Open your browser** and navigate to `http://localhost:5000`

3. **Upload a Heptapod B logogram image** and click "Classify"

4. **View the prediction** and confidence score

### Via Python Script

```python
import tensorflow as tf
from predict import predict_logogram

# Load image and get prediction
result = predict_logogram('path/to/logogram.png')
print(f"Predicted Logogram: {result['class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Model Performance

The model is trained on diverse Heptapod B logogram samples and achieves strong classification accuracy. Training and validation metrics (accuracy/loss) are tracked and can be visualized using the training script.

## Training

To retrain the model with new data:

```bash
python train_heptapod.py
```

The script will:
- Load grayscale images from the `dataset/` directory
- Split data into training (80%) and validation (20%)
- Train for 15 epochs
- Save the model as `heptapod_b.keras`
- Display training/validation accuracy and loss curves

## Requirements

- Python 3.8+
- TensorFlow 2.10+
- Flask 2.0+
- Matplotlib
- NumPy

## File Descriptions

| File | Purpose |
|------|---------|
| `train_heptapod.py` | Main training script for the CNN model |
| `predict.py` | Inference module for single image prediction |
| `sort_data.py` | Utility for organizing training data |
| `heptapod_b.keras` | Pre-trained model checkpoint |
| `web/app.py` | Flask web application |

## Notes

- All training images are **grayscale** (1 channel). Ensure uploaded images are properly formatted for best results.
- The model expects 128×128 pixel images; the web interface automatically resizes inputs.
- Image preprocessing includes normalization to [0, 1] range.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

You are free to use, modify, and distribute this project for personal and commercial purposes.

## Acknowledgments

- Inspired by the science fiction film *Arrival* and its fictional Heptapod B language system
- Dataset sourced from [Kaggle](https://www.kaggle.com/)
- Built with [TensorFlow](https://www.tensorflow.org/) and [Flask](https://flask.palletsprojects.com/)

## Contact

For questions or issues, please open a GitHub issue or contact [lucascollections31@gmail.com](mailto:lucascollections31#gmail.com).

---

**Disclaimer**: This project is a fan-made recreation for educational purposes and is not affiliated with the film *Arrival* or its creators.
