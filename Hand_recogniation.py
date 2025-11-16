import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import tensorflow as tf
import math
import os

# --- Configuration ---
# Use os.path.join for better path handling, though raw strings (r"...") also work on Windows.
MODEL_PATH = r"E:\image process\train\keras_model_resaved.h5"
LABEL_PATH = r"E:\image process\labels.txt"

IMG_WIDTH, IMG_HEIGHT = 640, 480  # Standard frame size for display
IMG_SIZE_MODEL = 50              # Standard image size for model input (50x50)
OFFSET = 20                      # Padding around the hand bounding box
LABELS = ['Hi', 'A', 'C']        # Labels corresponding to model output indices

# --- Initialization ---
print("TensorFlow Version:", tf.__version__)

# 1. Initialize Video Capture
capture = cv2.VideoCapture(0)
capture.set(cv2.CAP_PROP_FRAME_WIDTH, IMG_WIDTH)
capture.set(cv2.CAP_PROP_FRAME_HEIGHT, IMG_HEIGHT)

# 2. Initialize Hand Detector (Mediapipe based)
detector = HandDetector(maxHands=1)

# 3. Initialize Classifier (Keras Model Loading)
try:
    myClassifier = Classifier(MODEL_PATH, LABEL_PATH)
except Exception as e:
    # Print error and exit if model loading fails (e.g., due to file path or version mismatch)
    print(f"Error loading model: {e}")
    exit()

# --- Main Loop ---
while True:
    success, img = capture.read()
    if not success:
        print("Failed to capture image from camera.")
        break
    
    # 1. Find Hands
    hands, img = detector.findHands(img, flipType=True) # Flip the image for natural view
    
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        # 2. Create White Background for Classification Image
        imgWhite = np.ones((IMG_SIZE_MODEL, IMG_SIZE_MODEL, 3), np.uint8) * 255

        # 3. Crop Hand Image (with offset)
        h_frame, w_frame, _ = img.shape
        
        # Calculate coordinates with offset and boundary checks
        x1, y1 = max(0, x - OFFSET), max(0, y - OFFSET)
        x2, y2 = min(w_frame, x + w + OFFSET), min(h_frame, y + h + OFFSET)
        
        imgCrop = img[y1:y2, x1:x2]
        
        # Check if the cropped area is valid
        if imgCrop.size == 0:
            print("Warning: Cropped image is empty.")
            continue
            
        # 4. Resize and Place Cropped Image onto White Square
        h_crop, w_crop, _ = imgCrop.shape
        aspectRatio = h_crop / w_crop

        if aspectRatio > 1:
            # Height is larger: fix height, calculate width
            k = IMG_SIZE_MODEL / h_crop
            wCal = math.ceil(k * w_crop)
            imgResize = cv2.resize(imgCrop, (wCal, IMG_SIZE_MODEL))
            wGap = math.ceil((IMG_SIZE_MODEL - wCal) / 2)
            imgWhite[:, wGap:wGap + wCal] = imgResize
            
        else:
            # Width is larger or equal: fix width, calculate height
            k = IMG_SIZE_MODEL / w_crop
            hCal = math.ceil(k * h_crop)
            imgResize = cv2.resize(imgCrop, (IMG_SIZE_MODEL, hCal))
            hGap = math.ceil((IMG_SIZE_MODEL - hCal) / 2)
            imgWhite[hGap:hGap + hCal, :] = imgResize

        # 5. Classify the Hand Sign
        prediction, index = myClassifier.getPrediction(imgWhite, draw=False) 
        # Note: 'draw=False' prevents the classifier from drawing on the input image
        
        if index < len(LABELS):
            label = LABELS[index]
            confidence = prediction[index] * 100
            print(f"Prediction: {label} (Confidence: {confidence:.2f}%)")

            # 6. Display Prediction on Original Image
            cv2.putText(img, label, (x1, y1 - 60), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (255, 0, 255), 2)
        else:
            print("Warning: Index out of bounds for labels list.")

        # 7. Display Processed Images
        cv2.imshow("ImageCrop", imgCrop)
        cv2.imshow("ImageWhite", imgWhite)

    # 8. Display Main Image
    cv2.imshow("Image", img)

    # 9. Exit Condition
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
capture.release()
cv2.destroyAllWindows()

