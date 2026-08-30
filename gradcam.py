"""
gradcam.py
----------
Implementation of Gradient-weighted Class Activation Mapping (Grad-CAM)
for Explainable AI in local CNN models.
"""

import dll_setup
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
from predict import get_model_config


def compute_gradcam(
    model,
    preprocessed_tensor: np.ndarray,
    target_class_index: int = None,
    last_conv_layer_name: str = None,
    model_name: str = "MobileNetV2"
):
    """
    Step 6: Mathematical Grad-CAM calculation.
    
    Grad-CAM Formula:
    1. Gradients: d(y^c) / d(A^k)
    2. Weights alpha_k^c: (1 / Z) * sum_i sum_j (d(y^c) / d(A_{i,j}^k))
    3. Localization Map: ReLU( sum_k alpha_k^c * A^k )
    
    Args:
        model: Trained Keras model
        preprocessed_tensor: Input tensor of shape (1, H, W, 3)
        target_class_index: Index of the target class (0..999). If None, uses top predicted class.
        last_conv_layer_name: Name of the last convolutional layer. If None, uses model default.
        model_name: Name of the architecture
        
    Returns:
        dict containing raw 2D heatmap, target class index, and layer information.
    """
    config = get_model_config(model_name)
    if last_conv_layer_name is None:
        last_conv_layer_name = config["last_conv_layer"]
        
    last_conv_layer = model.get_layer(last_conv_layer_name)
    
    # Construct a gradient model that returns [last_conv_output, final_predictions]
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.output]
    )
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(preprocessed_tensor)
        
        if target_class_index is None:
            target_class_index = int(tf.argmax(predictions[0]))
            
        # Target class score y^c
        loss = predictions[:, target_class_index]
        
    # Gradients of class score w.r.t feature map activations
    grads = tape.gradient(loss, conv_outputs)
    
    # Global average pooling of gradients along spatial dimensions (height, width)
    # alpha_k^c shape: (C,)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weighted combination of feature maps: sum_k alpha_k^c * A^k
    conv_outputs = conv_outputs[0] # (H, W, C)
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap) # (H, W)
    
    # Apply ReLU to focus solely on features that have a positive influence on the target class
    heatmap = tf.maximum(heatmap, 0.0)
    
    # Normalize heatmap to [0, 1]
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = tf.zeros_like(heatmap)
        
    heatmap_np = heatmap.numpy()
    
    return {
        "heatmap": heatmap_np,
        "target_class_index": target_class_index,
        "layer_name": last_conv_layer_name,
        "conv_shape": conv_outputs.shape,
    }


def generate_gradcam_overlay(
    original_image: Image.Image,
    heatmap_2d: np.ndarray,
    alpha: float = 0.5,
    colormap: str = "JET"
) -> dict:
    """
    Superimposes the Grad-CAM heatmap onto the original image.
    
    Args:
        original_image: PIL Image of original upload
        heatmap_2d: 2D numpy array in [0, 1] range (e.g. 7x7 or 14x14)
        alpha: Blending weight (0.0 = original image only, 1.0 = heatmap only)
        colormap: 'JET', 'TURBO', 'INFERNO', 'VIRIDIS'
        
    Returns:
        dict with PIL images: 'raw_heatmap_img', 'overlay_img', and resized colormapped heatmap.
    """
    orig_w, orig_h = original_image.size
    
    # Ensure RGB
    if original_image.mode != "RGB":
        orig_rgb = original_image.convert("RGB")
    else:
        orig_rgb = original_image.copy()
        
    orig_np = np.array(orig_rgb)
    
    # Resize heatmap to original image dimensions
    resized_heatmap = cv2.resize(heatmap_2d, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    
    # Clip to [0, 1]
    resized_heatmap = np.clip(resized_heatmap, 0.0, 1.0)
    
    # Convert heatmap to 8-bit [0, 255]
    heatmap_uint8 = np.uint8(255 * resized_heatmap)
    
    # Select OpenCV colormap
    cv_colormap_map = {
        "JET": cv2.COLORMAP_JET,
        "TURBO": cv2.COLORMAP_TURBO,
        "INFERNO": cv2.COLORMAP_INFERNO,
        "VIRIDIS": cv2.COLORMAP_VIRIDIS,
    }
    selected_cmap = cv_colormap_map.get(colormap.upper(), cv2.COLORMAP_JET)
    
    # Apply colormap (OpenCV returns BGR)
    colored_heatmap_bgr = cv2.applyColorMap(heatmap_uint8, selected_cmap)
    colored_heatmap_rgb = cv2.cvtColor(colored_heatmap_bgr, cv2.COLOR_BGR2RGB)
    
    # Blend images: overlay = alpha * heatmap + (1 - alpha) * original
    overlay_np = cv2.addWeighted(colored_heatmap_rgb, alpha, orig_np, 1.0 - alpha, 0)
    
    # Convert to PIL
    raw_heatmap_pil = Image.fromarray(colored_heatmap_rgb)
    overlay_pil = Image.fromarray(overlay_np)
    
    return {
        "raw_heatmap_img": raw_heatmap_pil,
        "overlay_img": overlay_pil,
        "resized_heatmap_matrix": resized_heatmap,
    }


def generate_explanation_text(
    top_class_name: str,
    confidence_pct: float,
    model_name: str,
    target_layer_name: str
) -> str:
    """
    Step 7: Generates a scientifically accurate, non-anthropomorphic explanation
    of the model's decision path.
    """
    return (
        f"The input image underwent standardized spatial resizing and channel normalization before entering "
        f"the {model_name} architecture. Early convolutional layers extracted low-level edge and color contrast primitives, "
        f"which were progressively assembled through intermediate layers into textural and structural feature combinations. "
        f"Deep convolutional layers (such as '{target_layer_name}') extracted high-level spatial representations that were mapped "
        f"by the classification head into class probabilities, yielding a top prediction of '{top_class_name}' with {confidence_pct:.1f}% confidence. "
        f"Grad-CAM demonstrates that the highlighted spatial regions in the heatmap contributed most significantly to the activation score for this class."
    )
