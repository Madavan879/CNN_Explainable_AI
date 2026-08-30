"""
test_pipeline.py
----------------
End-to-end verification script for the Transparent CNN pipeline:
1. Model loading (MobileNetV2)
2. Image preprocessing
3. Prediction & class decoding
4. Layer introspection & feature map extraction
5. Grad-CAM heatmap & overlay generation
"""

import dll_setup
import numpy as np
from PIL import Image
from predict import load_model, preprocess_image, run_prediction, get_model_config
from feature_extraction import (
    get_layer_metadata,
    extract_layer_activations,
    compute_feature_map_stats,
    get_hierarchical_feature_maps
)
from gradcam import compute_gradcam, generate_gradcam_overlay, generate_explanation_text

def run_test():
    print("1. Testing Model Loading...")
    model = load_model("MobileNetV2")
    print(f"   [OK] Model loaded successfully. Total layers: {len(model.layers)}")
    
    print("\n2. Testing Preprocessing...")
    # Create test synthetic image
    test_img = Image.new("RGB", (300, 400), color=(120, 150, 200))
    prep = preprocess_image(test_img, "MobileNetV2")
    print(f"   [OK] Original metadata: {prep['original_metadata']}")
    print(f"   [OK] Preprocessed tensor shape: {prep['preprocessed_tensor'].shape}")
    print(f"   [OK] Value stats: min={prep['tensor_stats']['min']:.2f}, max={prep['tensor_stats']['max']:.2f}")
    
    print("\n3. Testing Prediction...")
    preds = run_prediction(model, prep['preprocessed_tensor'], "MobileNetV2", top_k=5)
    print(f"   [OK] Top 1: {preds['top_1']['class_name']} ({preds['top_1']['confidence_pct']}%)")
    for i, p in enumerate(preds['top_predictions'], 1):
        print(f"      {i}. {p['class_name']}: {p['confidence_pct']}%")
        
    print("\n4. Testing Layer Introspection & Feature Extraction...")
    layer_meta = get_layer_metadata(model)
    print(f"   [OK] Detected {len(layer_meta)} convolutional/activation layers.")
    
    hierarchical = get_hierarchical_feature_maps(model, prep['preprocessed_tensor'], "MobileNetV2")
    print(f"   [OK] Early layer ({hierarchical['early']['layer_name']}) shape: {hierarchical['early']['activation'].shape}")
    print(f"   [OK] Middle layer ({hierarchical['middle']['layer_name']}) shape: {hierarchical['middle']['activation'].shape}")
    print(f"   [OK] Deep layer ({hierarchical['deep']['layer_name']}) shape: {hierarchical['deep']['activation'].shape}")
    
    print("\n5. Testing Grad-CAM...")
    gradcam_res = compute_gradcam(model, prep['preprocessed_tensor'], model_name="MobileNetV2")
    print(f"   [OK] Grad-CAM heatmap generated. Shape: {gradcam_res['heatmap'].shape}, Min: {gradcam_res['heatmap'].min():.3f}, Max: {gradcam_res['heatmap'].max():.3f}")
    
    overlay = generate_gradcam_overlay(test_img, gradcam_res['heatmap'], alpha=0.5, colormap="JET")
    print(f"   [OK] Grad-CAM overlay generated. Image size: {overlay['overlay_img'].size}")
    
    print("\n6. Testing Decision Explanation...")
    explanation = generate_explanation_text(
        preds['top_1']['class_name'],
        preds['top_1']['confidence_pct'],
        "MobileNetV2",
        "Conv_1"
    )
    print(f"   [OK] Explanation:\n{explanation}")
    
    print("\n[SUCCESS] ALL TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_test()
