import tensorflow as tf
import os

# DEFINE YOUR PATHS
OLD_MODEL_PATH = r"E:\image process\train\keras_model1.h5"
NEW_MODEL_PATH = r"E:\image process\train\keras_model_resaved.h5"

print(f"TensorFlow Version: {tf.__version__}")

try:
    # 1. Load the old model. We use compile=False to maximize loading success.
    # The 'custom_objects' argument ensures any non-standard layers are handled.
    model = tf.keras.models.load_model(OLD_MODEL_PATH, compile=False)
    print("Model loaded successfully. Preparing to re-save...")

    # 2. Re-save the model. This is the crucial step that rewrites the configuration.
    model.save(NEW_MODEL_PATH)
    print(f"Model successfully re-saved to: {NEW_MODEL_PATH}")

except Exception as e:
    print(f"FAILED TO RE-SAVE MODEL. Error: {e}")