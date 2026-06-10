import os
import numpy as np
from PIL import Image

# Cached model reference
_model = None

def load_model():
    """
    Loads the custom Keras image classifier model once and keeps it cached in memory.
    """
    global _model
    if _model is not None:
        return _model
    
    try:
        import tensorflow as tf
        
        # Absolute path to the model file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, "models", "artifact_detector.keras")
        
        if not os.path.exists(model_path):
            print(f"ERROR: Keras model file not found at path: {model_path}")
            return None
            
        print("Loading TensorFlow Model...")
        print(f"Initializing and loading Keras model from: {model_path}...")
        _model = tf.keras.models.load_model(model_path)
        print("Keras model loaded and cached successfully.")
        return _model
        
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load Keras model: {str(e)}")
        return None

def predict_image(image_file):
    """
    Preprocesses an uploaded image, runs predictions through the Keras classifier,
    and returns the classification class ('artifact' or 'non_artifact') and confidence.
    
    Args:
        image_file: file path, file-like object, or bytes of the image.
    
    Returns:
        dict: {
            "prediction": "artifact" | "non_artifact",
            "confidence": float (0.0 to 100.0)
        }
    """
    try:
        model = load_model()
        if model is None:
            print("WARNING: Model is not loaded. Returning fallback prediction.")
            return {
                "prediction": "non_artifact",
                "confidence": 50.0,
                "error": "TensorFlow/Keras model could not be loaded on the server."
            }
            
        # 1. Open the image and convert to RGB
        img = Image.open(image_file)
        if img.mode != "RGB":
            img = img.convert("RGB")
            
        # 2. Resize to 224x224
        img = img.resize((224, 224), Image.Resampling.LANCZOS)
        
        # 3. Convert to numpy array and normalize
        img_array = np.array(img, dtype=np.float32)
        img_array = img_array / 255.0  # Normalize to [0, 1] range
        
        # 4. Expand dimensions to create batch size of 1: (1, 224, 224, 3)
        img_array = np.expand_dims(img_array, axis=0)
        
        # 5. Run prediction inference
        prediction_prob = model.predict(img_array)
        print(f"Raw classification probability output: {prediction_prob}")
        
        # 6. Parse outputs (supports both 1-sigmoid output and 2-softmax outputs)
        if prediction_prob.shape[-1] == 2:
            # Softmax outputs: class 0 = artifact, class 1 = non_artifact
            prob = prediction_prob[0]
            idx = np.argmax(prob)
            confidence = round(float(prob[idx]) * 100.0, 2)
            pred_class = "artifact" if idx == 0 else "non_artifact"
        else:
            # Sigmoid outputs: p close to 0 is class 0 (artifact), p close to 1 is class 1 (non_artifact)
            p = float(prediction_prob[0][0])
            if p < 0.5:
                pred_class = "artifact"
                confidence = round((1.0 - p) * 100.0, 2)
            else:
                pred_class = "non_artifact"
                confidence = round(p * 100.0, 2)
                
        return {
            "prediction": pred_class,
            "confidence": confidence
        }
        
    except Exception as e:
        print(f"Inference error in predict_image: {str(e)}")
        return {
            "prediction": "non_artifact",
            "confidence": 50.0,
            "error": f"Error running inference: {str(e)}"
        }
