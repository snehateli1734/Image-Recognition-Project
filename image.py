import numpy as np
import cv2
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# Load pre-trained model
model = MobileNetV2(weights="imagenet")

# Load image (replace with your image path)
img_path = "test.jpg"
img = image.load_img(img_path, target_size=(224, 224))

# Convert image to array
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = preprocess_input(img_array)

# Prediction
predictions = model.predict(img_array)
results = decode_predictions(predictions, top=3)[0]

# Show results
print("\nTop Predictions:")
for i in results:
    print(i[1], ":", round(i[2] * 100, 2), "%")