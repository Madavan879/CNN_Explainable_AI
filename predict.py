"""
predict.py
----------
Handles model loading, image preprocessing, and inference for the
Transparent CNN Explainable AI visualizer.
"""

import dll_setup
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import mobilenet_v2, resnet50, vgg16

# Available local CNN architectures
SUPPORTED_MODELS = {
    "MobileNetV2": {
        "module": mobilenet_v2,
        "model_fn": mobilenet_v2.MobileNetV2,
        "preprocess_fn": mobilenet_v2.preprocess_input,
        "decode_fn": mobilenet_v2.decode_predictions,
        "target_size": (224, 224),
        "last_conv_layer": "Conv_1",
        "early_layer": "block_1_expand_relu",
        "mid_layer": "block_7_expand_relu",
        "deep_layer": "block_13_expand_relu",
        "description": "Efficient lightweight CNN using inverted residuals and linear bottlenecks. Ideal for fast local inference."
    },
    "ResNet50": {
        "module": resnet50,
        "model_fn": resnet50.ResNet50,
        "preprocess_fn": resnet50.preprocess_input,
        "decode_fn": resnet50.decode_predictions,
        "target_size": (224, 224),
        "last_conv_layer": "conv5_block3_out",
        "early_layer": "conv1_relu",
        "mid_layer": "conv3_block4_out",
        "deep_layer": "conv4_block6_out",
        "description": "50-layer deep residual network utilizing skip connections to combat vanishing gradients."
    },
    "VGG16": {
        "module": vgg16,
        "model_fn": vgg16.VGG16,
        "preprocess_fn": vgg16.preprocess_input,
        "decode_fn": vgg16.decode_predictions,
        "target_size": (224, 224),
        "last_conv_layer": "block5_conv3",
        "early_layer": "block1_conv2",
        "mid_layer": "block3_conv3",
        "deep_layer": "block4_conv3",
        "description": "Classic 16-layer sequential convolutional network with 3x3 filter stacks."
    }
}


def load_model(model_name: str = "MobileNetV2"):
    """
    Loads a pretrained CNN model with ImageNet weights.
    Cached within Streamlit when called via app.py.
    """
    if model_name not in SUPPORTED_MODELS:
        model_name = "MobileNetV2"
    
    config = SUPPORTED_MODELS[model_name]
    model = config["model_fn"](weights="imagenet")
    return model


def get_model_config(model_name: str = "MobileNetV2") -> dict:
    """Returns the metadata configuration for the specified model."""
    return SUPPORTED_MODELS.get(model_name, SUPPORTED_MODELS["MobileNetV2"])


def preprocess_image(image: Image.Image, model_name: str = "MobileNetV2"):
    """
    Step 2: Preprocess raw input PIL Image for CNN inference.
    
    Pipeline:
    1. Extract original image metadata (format, dimensions, mode)
    2. Ensure RGB format
    3. Resize to model target dimensions (e.g. 224x224)
    4. Convert to NumPy array float32
    5. Expand batch dimensions -> (1, H, W, 3)
    6. Apply architecture-specific normalization (e.g. [-1, 1] or mean subtraction)
    
    Returns:
        dict containing processed tensor, resized PIL image, intermediate states, and metrics.
    """
    config = get_model_config(model_name)
    target_size = config["target_size"]
    
    # 1. Original metadata
    orig_width, orig_height = image.size
    orig_mode = image.mode
    orig_format = getattr(image, "format", "Unknown") or "JPEG/PNG"
    
    # 2. Convert to RGB if necessary (e.g. RGBA, Grayscale, CMYK)
    if image.mode != "RGB":
        rgb_image = image.convert("RGB")
    else:
        rgb_image = image.copy()
        
    # 3. Resize
    resized_image = rgb_image.resize(target_size, Image.Resampling.BILINEAR)
    
    # 4. Convert to Array
    raw_array = np.array(resized_image, dtype=np.float32)
    
    # 5. Expand batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
    batched_array = np.expand_dims(raw_array, axis=0)
    
    # 6. Normalize via model preprocess_input
    # Note: we also compute standard [0, 1] normalized view for visualization
    normalized_array_0_1 = raw_array / 255.0
    preprocessed_tensor = config["preprocess_fn"](batched_array.copy())
    
    # Preprocessing stats
    tensor_stats = {
        "shape": preprocessed_tensor.shape,
        "dtype": str(preprocessed_tensor.dtype),
        "min": float(np.min(preprocessed_tensor)),
        "max": float(np.max(preprocessed_tensor)),
        "mean": float(np.mean(preprocessed_tensor)),
        "std": float(np.std(preprocessed_tensor)),
        "raw_min": float(np.min(raw_array)),
        "raw_max": float(np.max(raw_array)),
    }
    
    return {
        "original_metadata": {
            "width": orig_width,
            "height": orig_height,
            "mode": orig_mode,
            "format": orig_format,
            "aspect_ratio": round(orig_width / max(1, orig_height), 3),
        },
        "resized_image": resized_image,
        "normalized_view": normalized_array_0_1,
        "preprocessed_tensor": preprocessed_tensor,
        "tensor_stats": tensor_stats,
        "target_size": target_size,
    }


def run_prediction(model, preprocessed_tensor: np.ndarray, model_name: str = "MobileNetV2", top_k: int = 5):
    """
    Step 5: Executes local CNN forward pass and decodes top-K predictions.
    
    Returns:
        dict containing raw logits/probabilities, top_k list of (class_id, class_name, confidence_pct),
        and top-1 summary.
    """
    config = get_model_config(model_name)
    
    # Forward pass
    raw_preds = model.predict(preprocessed_tensor, verbose=0)
    
    # Decode ImageNet predictions
    decoded = config["decode_fn"](raw_preds, top=top_k)[0]
    
    top_predictions = []
    for class_id, class_name, confidence in decoded:
        # Clean label (e.g. 'golden_retriever' -> 'Golden Retriever')
        readable_label = class_name.replace("_", " ").title()
        conf_pct = float(confidence * 100.0)
        top_predictions.append({
            "class_id": class_id,
            "class_name": readable_label,
            "raw_name": class_name,
            "confidence_pct": round(conf_pct, 2),
            "confidence_ratio": float(confidence),
        })
        
    top_1 = top_predictions[0] if top_predictions else {
        "class_id": "unknown",
        "class_name": "Unknown",
        "confidence_pct": 0.0,
        "confidence_ratio": 0.0
    }
    
    # Get all top-1000 class index for top 1
    top_1_class_index = int(np.argmax(raw_preds[0]))
    
    return {
        "raw_probabilities": raw_preds[0],
        "top_predictions": top_predictions,
        "top_1": top_1,
        "top_1_index": top_1_class_index,
    }
