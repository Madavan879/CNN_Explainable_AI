"""
feature_extraction.py
---------------------
Extracts and visualizes intermediate activations and feature maps across
early, middle, and deep convolutional layers in local CNN models.
"""

import dll_setup
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import io
from PIL import Image
from predict import get_model_config


def get_layer_metadata(model):
    """
    Introspects the CNN model architecture to extract all layers,
    filtering for 2D/3D feature-generating layers (Conv2D, DepthwiseConv2D, Add, Activation).
    
    Returns:
        List of dicts with layer information: index, name, type, output_shape, channels, spatial_dim.
    """
    layer_list = []
    
    for idx, layer in enumerate(model.layers):
        try:
            if hasattr(layer, "output") and hasattr(layer.output, "shape"):
                out_shape = tuple(layer.output.shape)
            elif hasattr(layer, "output_shape"):
                out_shape = layer.output_shape
            else:
                continue
        except Exception:
            continue
            
        # Only include layers with 4D feature map outputs: (batch, height, width, channels)
        if isinstance(out_shape, tuple) and len(out_shape) == 4:
            h, w, c = out_shape[1], out_shape[2], out_shape[3]
            if h is None or w is None or c is None:
                continue
                
            layer_type = layer.__class__.__name__
            
            # Determine if this is a primary convolutional or activation layer
            is_conv = "conv" in layer.name.lower() or "Conv" in layer_type
            is_relu = "relu" in layer.name.lower() or "activation" in layer.name.lower() or "out" in layer.name.lower() or "add" in layer.name.lower()
            
            layer_list.append({
                "index": idx,
                "name": layer.name,
                "type": layer_type,
                "shape": f"({h}, {w}, {c})",
                "height": h,
                "width": w,
                "channels": c,
                "is_conv": is_conv,
                "is_activation": is_relu,
            })
            
    return layer_list


def extract_layer_activations(model, preprocessed_tensor: np.ndarray, layer_names: list):
    """
    Creates a multi-output sub-model to extract intermediate feature activations
    for the given list of layer names in a single forward pass.
    
    Returns:
        dict mapping layer_name -> activation numpy array of shape (1, H, W, C)
    """
    # Filter for valid existing layers
    valid_layers = [model.get_layer(name) for name in layer_names if name in [l.name for l in model.layers]]
    
    if not valid_layers:
        raise ValueError(f"None of the specified layers {layer_names} were found in the model.")
        
    extractor = tf.keras.Model(inputs=model.inputs, outputs=[l.output for l in valid_layers])
    activations = extractor(preprocessed_tensor, training=False)
    
    if not isinstance(activations, list):
        activations = [activations]
        
    results = {}
    for layer, act in zip(valid_layers, activations):
        results[layer.name] = act.numpy()
        
    return results


def compute_feature_map_stats(activation_map: np.ndarray):
    """
    Computes statistical properties of an activation tensor (1, H, W, C).
    
    Returns:
        dict with mean, std, sparsity percentage (fraction of zero activations),
        most active channels, and spatial reduction factor.
    """
    act = activation_map[0] # (H, W, C)
    h, w, c = act.shape
    
    # Calculate channel-wise activity (mean activation per channel)
    channel_energy = np.mean(act, axis=(0, 1))
    # Rank channels from most active to least active
    ranked_channels = np.argsort(channel_energy)[::-1]
    
    sparsity = float(np.sum(act <= 1e-5) / act.size * 100.0)
    
    return {
        "spatial_shape": (h, w),
        "num_channels": c,
        "mean_activation": float(np.mean(act)),
        "max_activation": float(np.max(act)),
        "sparsity_pct": round(sparsity, 1),
        "ranked_channels": ranked_channels.tolist(),
        "channel_energies": channel_energy.tolist(),
    }


def normalize_feature_map(fmap_2d: np.ndarray) -> np.ndarray:
    """
    Normalizes a 2D feature map to [0, 1] range for visual rendering.
    Handles flat/zero maps gracefully.
    """
    f_min = np.min(fmap_2d)
    f_max = np.max(fmap_2d)
    
    if f_max - f_min > 1e-6:
        normalized = (fmap_2d - f_min) / (f_max - f_min)
    else:
        normalized = np.zeros_like(fmap_2d)
        
    return normalized


def render_feature_map_grid(
    activation_map: np.ndarray,
    num_maps: int = 16,
    selection_mode: str = "most_active",
    colormap_name: str = "viridis",
    title: str = "Feature Maps"
) -> Image.Image:
    """
    Renders a clean, high-resolution grid of feature maps using Matplotlib,
    returning a Pillow Image for crisp Streamlit rendering.
    
    Args:
        activation_map: Tensor array of shape (1, H, W, C)
        num_maps: Number of feature maps to display (e.g. 4, 8, 16, 32, 64)
        selection_mode: 'most_active' (highest mean activation) or 'sequential' (first N channels)
        colormap_name: 'viridis', 'plasma', 'inferno', 'magma', 'cividis', 'gray'
        title: Title string for the figure
    """
    act = activation_map[0] # (H, W, C)
    h, w, total_channels = act.shape
    num_maps = min(num_maps, total_channels)
    
    if selection_mode == "most_active":
        stats = compute_feature_map_stats(activation_map)
        selected_channel_indices = stats["ranked_channels"][:num_maps]
    else:
        selected_channel_indices = list(range(num_maps))
        
    # Calculate grid dimensions (e.g., 4x4 for 16, 2x4 for 8, 4x8 for 32, 8x8 for 64)
    if num_maps <= 4:
        nrows, ncols = 1, num_maps
    elif num_maps <= 8:
        nrows, ncols = 2, 4
    elif num_maps <= 16:
        nrows, ncols = 4, 4
    elif num_maps <= 32:
        nrows, ncols = 4, 8
    else:
        nrows = int(np.ceil(np.sqrt(num_maps)))
        ncols = int(np.ceil(num_maps / nrows))
        
    # Setup Figure with dark aesthetic
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 2.2), facecolor="#0e1117")
    
    # Handle 1D array of axes when nrows == 1 or ncols == 1
    if nrows == 1 and ncols == 1:
        axes = np.array([axes])
    axes = np.array(axes).reshape(-1)
    
    cmap = getattr(cm, colormap_name, cm.viridis)
    
    for i in range(len(axes)):
        ax = axes[i]
        if i < num_maps:
            ch_idx = selected_channel_indices[i]
            fmap = act[:, :, ch_idx]
            norm_fmap = normalize_feature_map(fmap)
            
            ax.imshow(norm_fmap, cmap=cmap, interpolation="nearest")
            ax.set_title(f"Filter #{ch_idx}", color="#e0e0e0", fontsize=9, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
            # Border frame
            for spine in ax.spines.values():
                spine.set_color("#30363d")
                spine.set_linewidth(1)
        else:
            ax.axis("off")
            
    fig.suptitle(f"{title} ({h}×{w} spatial, showing {num_maps}/{total_channels} filters)", 
                 color="#f0f6fc", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout()
    
    # Save figure to in-memory buffer
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    
    return Image.open(buf)


def get_hierarchical_feature_maps(model, preprocessed_tensor: np.ndarray, model_name: str = "MobileNetV2"):
    """
    Step 4: Extracts early, middle, and deep feature maps and prepares
    the pedagogical analysis comparing low-level to high-level representations.
    
    Returns:
        dict containing activations, stats, and metadata for Early, Mid, and Deep layers.
    """
    config = get_model_config(model_name)
    early_name = config["early_layer"]
    mid_name = config["mid_layer"]
    deep_name = config["deep_layer"]
    
    activations = extract_layer_activations(model, preprocessed_tensor, [early_name, mid_name, deep_name])
    
    return {
        "early": {
            "layer_name": early_name,
            "role": "Early Convolutional Layer",
            "concept": "Low-level feature extraction: Edges, high-frequency boundaries, color gradients, and pixel contrast.",
            "activation": activations[early_name],
            "stats": compute_feature_map_stats(activations[early_name]),
        },
        "middle": {
            "layer_name": mid_name,
            "role": "Middle Convolutional Layer",
            "concept": "Mid-level feature composition: Texture patterns, repeating motifs, corners, contours, and geometric combinations.",
            "activation": activations[mid_name],
            "stats": compute_feature_map_stats(activations[mid_name]),
        },
        "deep": {
            "layer_name": deep_name,
            "role": "Deep Convolutional Layer",
            "concept": "High-level visual representations: Abstract spatial arrangements, holistic object components, and class-specific cues.",
            "activation": activations[deep_name],
            "stats": compute_feature_map_stats(activations[deep_name]),
        }
    }
