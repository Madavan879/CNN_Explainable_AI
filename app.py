"""
app.py
------
Transparent CNN Image Prediction and Feature Extraction Visualization
A local Explainable AI (XAI) research-grade web dashboard built with Streamlit & TensorFlow.
"""

import dll_setup
import os
import io
import time
import numpy as np
from PIL import Image
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import tensorflow as tf

from predict import (
    SUPPORTED_MODELS,
    load_model,
    preprocess_image,
    run_prediction,
    get_model_config
)
from feature_extraction import (
    get_layer_metadata,
    extract_layer_activations,
    compute_feature_map_stats,
    render_feature_map_grid,
    get_hierarchical_feature_maps
)
from gradcam import (
    compute_gradcam,
    generate_gradcam_overlay,
    generate_explanation_text
)

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Transparent CNN — Explainable AI Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Research Theme, Glassmorphism, Clean Stepper & Badges)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    code, pre {
        font-family: 'JetBrains Mono', monospace;
    }
    
    /* Header styling */
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        font-size: 1.05rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
        font-weight: 400;
    }
    
    /* Journey Pipeline Stepper */
    .stepper-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        background: #0f172a;
        padding: 12px 16px;
        border-radius: 12px;
        border: 1px solid #1e293b;
        margin-bottom: 24px;
        align-items: center;
    }
    
    .step-chip {
        display: inline-flex;
        align-items: center;
        padding: 6px 12px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        background: #1e293b;
        color: #94a3b8;
        border: 1px solid #334155;
    }
    
    .step-chip.active {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.2) 0%, rgba(129, 140, 248, 0.2) 100%);
        color: #38bdf8;
        border-color: #38bdf8;
    }
    
    .step-arrow {
        color: #475569;
        font-size: 0.9rem;
        font-weight: bold;
    }
    
    /* Cards */
    .metric-box {
        background: #1e293b;
        padding: 14px 18px;
        border-radius: 10px;
        border: 1px solid #334155;
        margin-bottom: 10px;
    }
    
    .metric-title {
        font-size: 0.75rem;
        text-transform: uppercase;
        color: #94a3b8;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    
    .metric-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
    }
    
    /* Section Headers */
    .step-header {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 14px;
        background: linear-gradient(90deg, #1e293b 0%, rgba(30, 41, 59, 0) 100%);
        border-left: 4px solid #38bdf8;
        border-radius: 0 8px 8px 0;
        margin: 24px 0 16px 0;
    }
    
    .step-header h3 {
        margin: 0;
        font-size: 1.25rem;
        font-weight: 700;
        color: #f1f5f9;
    }
    
    .explanation-callout {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px 18px;
        margin-top: 12px;
        color: #cbd5e1;
        font-size: 0.92rem;
        line-height: 1.5;
    }
    
    .pedagogical-badge {
        display: inline-block;
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.3);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)


# Helper: Cached Model Loading
@st.cache_resource(show_spinner="Loading local CNN model weights...")
def get_cached_model(model_name: str):
    return load_model(model_name)


# Sample Images Helper
SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "samples")


def get_sample_images():
    """Returns available sample images in the samples directory."""
    if not os.path.exists(SAMPLES_DIR):
        os.makedirs(SAMPLES_DIR, exist_ok=True)
    files = [f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return {f.split('.')[0].replace('_', ' ').title(): os.path.join(SAMPLES_DIR, f) for f in files}


# App Header
st.markdown('<div class="main-title">Transparent CNN Image Prediction & Feature Extraction</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">An Explainable AI (XAI) visual pipeline demystifying how Convolutional Neural Networks process images, extract hierarchical features, and arrive at predictions.</div>', unsafe_allow_html=True)

# Prediction Journey Stepper Bar
st.markdown("""
<div class="stepper-container">
    <span class="step-chip active">1. Input Image</span>
    <span class="step-arrow">→</span>
    <span class="step-chip active">2. Preprocessing</span>
    <span class="step-arrow">→</span>
    <span class="step-chip active">3. Layer Processing</span>
    <span class="step-arrow">→</span>
    <span class="step-chip active">4. Feature Extraction</span>
    <span class="step-arrow">→</span>
    <span class="step-chip active">5. Prediction</span>
    <span class="step-arrow">→</span>
    <span class="step-chip active">6. Grad-CAM</span>
    <span class="step-arrow">→</span>
    <span class="step-chip active">7. Decision Synthesis</span>
</div>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.header("⚙️ Configuration & Controls")
    
    # Model Selection
    model_name = st.selectbox(
        "🧠 CNN Architecture",
        options=list(SUPPORTED_MODELS.keys()),
        index=0,
        help="Select a local pre-trained CNN model architecture."
    )
    model_config = get_model_config(model_name)
    st.caption(f"ℹ️ *{model_config['description']}*")
    
    st.divider()
    
    # Image Input Mode
    input_mode = st.radio(
        "🖼️ Image Source",
        ["Upload Your Image", "Use Sample Image"],
        index=0
    )
    
    input_image = None
    sample_images = get_sample_images()
    
    if input_mode == "Upload Your Image":
        uploaded_file = st.file_uploader(
            "Upload an image (JPG, PNG, JPEG)",
            type=["jpg", "jpeg", "png"],
            help="Upload an image to trace through the CNN pipeline."
        )
        if uploaded_file is not None:
            try:
                input_image = Image.open(uploaded_file)
            except Exception as e:
                st.error(f"Error reading image: {e}")
    else:
        if sample_images:
            selected_sample_name = st.selectbox("Choose a sample image", list(sample_images.keys()))
            sample_path = sample_images[selected_sample_name]
            try:
                input_image = Image.open(sample_path)
            except Exception as e:
                st.error(f"Error reading sample image: {e}")
        else:
            st.info("No sample images found. Please upload an image.")
            
    st.divider()
    
    # Feature Map Inspection Settings
    st.subheader("🔬 Feature Map Settings")
    num_feature_maps = st.select_slider(
        "Feature Maps to Display",
        options=[4, 8, 16, 32, 64],
        value=16,
        help="Number of filter activation channels to render in grid views."
    )
    channel_sort_mode = st.radio(
        "Channel Selection",
        ["most_active", "sequential"],
        format_func=lambda x: "Most Active Energy" if x == "most_active" else "Sequential Order (0..N)",
        index=0
    )
    feature_colormap = st.selectbox(
        "Feature Colormap",
        ["viridis", "plasma", "inferno", "magma", "cividis", "gray"],
        index=0
    )
    
    st.divider()
    
    # Grad-CAM Settings
    st.subheader("🎯 Grad-CAM Settings")
    gradcam_alpha = st.slider(
        "Heatmap Blend Opacity (α)",
        min_value=0.1,
        max_value=0.9,
        value=0.55,
        step=0.05,
        help="Adjust the transparency of the Grad-CAM heatmap overlay."
    )
    gradcam_colormap = st.selectbox(
        "Heatmap Palette",
        ["JET", "TURBO", "INFERNO", "VIRIDIS"],
        index=0
    )
    
    st.divider()
    st.caption("🔒 **Local Execution**: All computations, feature map extractions, and Grad-CAM calculations run entirely on your local machine.")


# ==========================================
# MAIN CONTENT EXECUTION PIPELINE
# ==========================================

if input_image is None:
    st.info("👋 Welcome! Please upload an image or select a sample image from the left sidebar to begin the transparent CNN prediction journey.")
    
    # Showcase pedagogical preview cards
    st.markdown("""
    ### 🔍 What this application reveals:
    1. **Step 1: Input Image** — Inspects raw image resolution, aspect ratio, and channel geometry.
    2. **Step 2: Preprocessing** — Demonstrates spatial resizing $(224 \\times 224)$, value normalization, and batch tensor expansion $(1, 224, 224, 3)$.
    3. **Step 3: CNN Layer Processing** — Allows interactive exploration of any convolutional layer in the architecture.
    4. **Step 4: Hierarchical Feature Extraction** — Visualizes early edge filters vs. mid-level textures vs. deep semantic patterns.
    5. **Step 5: Prediction Probabilities** — Displays the top predicted class and complete Softmax distribution.
    6. **Step 6: Grad-CAM Explainability** — Computes gradient-weighted class activation heatmaps to highlight contributing image regions.
    7. **Step 7: Decision Synthesis** — Provides a scientifically grounded natural language explanation of the CNN prediction.
    """)
    st.stop()

# Load Model
model = get_cached_model(model_name)

# Preprocessing Pipeline
prep_results = preprocess_image(input_image, model_name=model_name)
preprocessed_tensor = prep_results["preprocessed_tensor"]
resized_image = prep_results["resized_image"]
orig_meta = prep_results["original_metadata"]
tensor_stats = prep_results["tensor_stats"]

# Inference Pipeline
inference_results = run_prediction(model, preprocessed_tensor, model_name=model_name, top_k=5)
top_1 = inference_results["top_1"]
top_preds = inference_results["top_predictions"]


# ==============================================================================
# STEP 1: INPUT IMAGE
# ==============================================================================
st.markdown('<div class="step-header"><h3>Step 1: Input Image</h3></div>', unsafe_allow_html=True)

col1_1, col1_2 = st.columns([1.2, 2])

with col1_1:
    st.image(input_image, caption="Uploaded Original Image", use_container_width=True)

with col1_2:
    st.markdown("##### 📋 Image Characteristics")
    mcol1, mcol2 = st.columns(2)
    with mcol1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-title">Original Width</div>
            <div class="metric-value">{orig_meta['width']} px</div>
        </div>
        <div class="metric-box">
            <div class="metric-title">Color Mode / Channels</div>
            <div class="metric-value">{orig_meta['mode']} (3 channels)</div>
        </div>
        """, unsafe_allow_html=True)
    with mcol2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-title">Original Height</div>
            <div class="metric-value">{orig_meta['height']} px</div>
        </div>
        <div class="metric-box">
            <div class="metric-title">Aspect Ratio</div>
            <div class="metric-value">{orig_meta['aspect_ratio']}:1</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("""
    <div class="explanation-callout">
        <b>💡 Concept:</b> Digital images enter as raw 2D pixel grids with red, green, and blue intensity values (0–255). 
        Before entering a deep neural network, arbitrary image sizes and color scales must be standardized into a uniform tensor format.
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# STEP 2: IMAGE PREPROCESSING
# ==============================================================================
st.markdown('<div class="step-header"><h3>Step 2: Image Preprocessing</h3></div>', unsafe_allow_html=True)

st.markdown("""
<div style="background:#0f172a; padding:12px 18px; border-radius:8px; border:1px solid #1e293b; margin-bottom:16px; font-weight:500; color:#38bdf8;">
    Original Image &nbsp;<b>→</b>&nbsp; Bilinear Resize &nbsp;<b>→</b>&nbsp; Pixel Normalization &nbsp;<b>→</b>&nbsp; Batch Tensor Expansion &nbsp;<b>→</b>&nbsp; CNN Ready Input
</div>
""", unsafe_allow_html=True)

col2_1, col2_2, col2_3 = st.columns(3)

with col2_1:
    st.image(input_image, caption=f"1. Original ({orig_meta['width']}×{orig_meta['height']})", use_container_width=True)

with col2_2:
    st.image(resized_image, caption="2. Resized (224×224 bilinear)", use_container_width=True)

with col2_3:
    # Display normalized float visualization
    norm_vis = (prep_results["normalized_view"] * 255).astype(np.uint8)
    st.image(norm_vis, caption="3. Normalized Float Tensor", use_container_width=True)

st.markdown("##### 🔬 Tensor Transformation Summary")
tcol1, tcol2, tcol3, tcol4 = st.columns(4)

with tcol1:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">Final Input Tensor Shape</div>
        <div class="metric-value" style="font-size:1.1rem; color:#38bdf8;">{tensor_stats['shape']}</div>
    </div>
    """, unsafe_allow_html=True)

with tcol2:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">Data Type</div>
        <div class="metric-value" style="font-size:1.1rem;">{tensor_stats['dtype']}</div>
    </div>
    """, unsafe_allow_html=True)

with tcol3:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">Normalized Value Range</div>
        <div class="metric-value" style="font-size:1.1rem;">[{tensor_stats['min']:.2f}, {tensor_stats['max']:.2f}]</div>
    </div>
    """, unsafe_allow_html=True)

with tcol4:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">Mean ± Std Dev</div>
        <div class="metric-value" style="font-size:1.1rem;">{tensor_stats['mean']:.2f} ± {tensor_stats['std']:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with st.expander("📖 Click to view detailed explanation of each preprocessing step"):
    st.markdown("""
    - **1. Resizing (Spatial Standardization):** Convolutional architectures require fixed input dimensions (here, $224 \\times 224$) because the fully connected or pooling layers expect fixed spatial feature maps.
    - **2. Value Normalization:** Raw 8-bit RGB integers range from $[0, 255]$. Normalizing to a centered range (such as $[-1, 1]$ or $[0, 1]$) prevents gradient explosion and ensures numerical stability during weight multiplications.
    - **3. Batch Dimension Expansion:** Neural network frameworks process data in batches. Expanding the $(224, 224, 3)$ array adds the batch index at dimension 0, yielding `(1, 224, 224, 3)`.
    """)


# ==============================================================================
# STEP 3: CNN LAYER-BY-LAYER PROCESSING
# ==============================================================================
st.markdown('<div class="step-header"><h3>Step 3: How CNN Processes the Image</h3></div>', unsafe_allow_html=True)

st.markdown("""
Convolutional layers slide learnable $3 \\times 3$ or $1 \\times 1$ filters across the spatial dimensions of the image. 
Each filter computes dot products with local receptive fields to detect specific patterns.
""")

layer_meta = get_layer_metadata(model)

# Interactive Layer Selector
col3_ctrl1, col3_ctrl2 = st.columns([2, 1])

with col3_ctrl1:
    layer_names_conv = [l["name"] for l in layer_meta if l["is_conv"] or l["is_activation"]]
    # Default to a representative middle layer
    default_idx = min(len(layer_names_conv) // 2, max(0, len(layer_names_conv) - 1))
    selected_layer_name = st.selectbox(
        "🔍 Select a Convolutional/Activation Layer to Inspect:",
        options=layer_names_conv,
        index=default_idx,
        help="Select any intermediate layer from the model to visualize its real computed feature maps."
    )

selected_layer_info = next((l for l in layer_meta if l["name"] == selected_layer_name), None)

if selected_layer_info:
    with col3_ctrl2:
        st.markdown(f"""
        <div class="metric-box" style="margin-top:24px;">
            <div class="metric-title">Output Shape</div>
            <div class="metric-value" style="font-size:1.1rem; color:#818cf8;">{selected_layer_info['shape']}</div>
        </div>
        """, unsafe_allow_html=True)

    # Extract activation for selected layer
    with st.spinner(f"Extracting feature maps from {selected_layer_name}..."):
        layer_acts = extract_layer_activations(model, preprocessed_tensor, [selected_layer_name])
        curr_act = layer_acts[selected_layer_name]
        layer_stats = compute_feature_map_stats(curr_act)
        
        grid_img = render_feature_map_grid(
            curr_act,
            num_maps=num_feature_maps,
            selection_mode=channel_sort_mode,
            colormap_name=feature_colormap,
            title=f"Layer '{selected_layer_name}'"
        )
        
        st.image(grid_img, caption=f"Feature maps from layer '{selected_layer_name}'", use_container_width=True)

    col3_stat1, col3_stat2, col3_stat3 = st.columns(3)
    with col3_stat1:
        st.caption(f"**Spatial Dimensions:** {selected_layer_info['height']} × {selected_layer_info['width']}")
    with col3_stat2:
        st.caption(f"**Total Filter Channels:** {selected_layer_info['channels']}")
    with col3_stat3:
        st.caption(f"**Layer Activation Sparsity:** {layer_stats['sparsity_pct']}% (zero/ReLU inactive)")

with st.expander("🏛️ View Full Model Convolutional Layer Architecture Hierarchy"):
    # Render architecture table
    arch_data = [{
        "Layer Index": l["index"],
        "Layer Name": l["name"],
        "Type": l["type"],
        "Output Tensor Shape": l["shape"],
        "Spatial Dim": f"{l['height']}x{l['width']}",
        "Channels": l["channels"]
    } for l in layer_meta]
    st.dataframe(arch_data, use_container_width=True, hide_index=True)


# ==============================================================================
# STEP 4: FEATURE EXTRACTION (EARLY, MIDDLE, DEEP)
# ==============================================================================
st.markdown('<div class="step-header"><h3>Step 4: Feature Extraction (Early, Middle, Deep)</h3></div>', unsafe_allow_html=True)

st.markdown("""
<div class="pedagogical-badge">⚠️ Pedagogical Note</div>
<div class="explanation-callout" style="margin-top:0; margin-bottom:16px;">
    <b>Important:</b> CNN filters do <i>not</i> map directly to isolated human labels (like "eye filter" or "wheel filter"). 
    Instead, deep neural representations are <b>distributed</b> across hundreds of simultaneous filter activations working in concert.
</div>
""", unsafe_allow_html=True)

with st.spinner("Extracting hierarchical feature representations..."):
    hierarchical = get_hierarchical_feature_maps(model, preprocessed_tensor, model_name=model_name)

tab_early, tab_mid, tab_deep = st.tabs(["🌱 Early Layer (Low-Level)", "🌿 Middle Layer (Mid-Level)", "🌳 Deep Layer (High-Level)"])

with tab_early:
    early_data = hierarchical["early"]
    st.markdown(f"#### {early_data['role']} — `{early_data['layer_name']}`")
    st.info(f"**Concept:** {early_data['concept']}")
    
    e_img = render_feature_map_grid(
        early_data["activation"],
        num_maps=min(num_feature_maps, 16),
        selection_mode=channel_sort_mode,
        colormap_name=feature_colormap,
        title=f"Early Layer: {early_data['layer_name']}"
    )
    st.image(e_img, use_container_width=True)
    st.caption(f"Spatial resolution: {early_data['stats']['spatial_shape'][0]}×{early_data['stats']['spatial_shape'][1]} | Channels: {early_data['stats']['num_channels']} | Sparsity: {early_data['stats']['sparsity_pct']}%")

with tab_mid:
    mid_data = hierarchical["middle"]
    st.markdown(f"#### {mid_data['role']} — `{mid_data['layer_name']}`")
    st.info(f"**Concept:** {mid_data['concept']}")
    
    m_img = render_feature_map_grid(
        mid_data["activation"],
        num_maps=min(num_feature_maps, 16),
        selection_mode=channel_sort_mode,
        colormap_name=feature_colormap,
        title=f"Middle Layer: {mid_data['layer_name']}"
    )
    st.image(m_img, use_container_width=True)
    st.caption(f"Spatial resolution: {mid_data['stats']['spatial_shape'][0]}×{mid_data['stats']['spatial_shape'][1]} | Channels: {mid_data['stats']['num_channels']} | Sparsity: {mid_data['stats']['sparsity_pct']}%")

with tab_deep:
    deep_data = hierarchical["deep"]
    st.markdown(f"#### {deep_data['role']} — `{deep_data['layer_name']}`")
    st.info(f"**Concept:** {deep_data['concept']}")
    
    d_img = render_feature_map_grid(
        deep_data["activation"],
        num_maps=min(num_feature_maps, 16),
        selection_mode=channel_sort_mode,
        colormap_name=feature_colormap,
        title=f"Deep Layer: {deep_data['layer_name']}"
    )
    st.image(d_img, use_container_width=True)
    st.caption(f"Spatial resolution: {deep_data['stats']['spatial_shape'][0]}×{deep_data['stats']['spatial_shape'][1]} | Channels: {deep_data['stats']['num_channels']} | Sparsity: {deep_data['stats']['sparsity_pct']}%")


# ==============================================================================
# STEP 5: PREDICTION
# ==============================================================================
st.markdown('<div class="step-header"><h3>Step 5: CNN Prediction</h3></div>', unsafe_allow_html=True)

col5_1, col5_2 = st.columns([1.2, 1.8])

with col5_1:
    st.markdown("##### 🏆 Top-1 Classified Output")
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, rgba(56, 189, 248, 0.15) 0%, rgba(129, 140, 248, 0.15) 100%);
                border: 1px solid #38bdf8; border-radius: 12px; padding: 20px; text-align: center; margin-bottom: 16px;">
        <div style="font-size: 0.85rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600;">Predicted Class</div>
        <div style="font-size: 1.8rem; font-weight: 800; color: #f8fafc; margin: 6px 0;">{top_1['class_name']}</div>
        <div style="font-size: 1.3rem; font-weight: 700; color: #38bdf8;">{top_1['confidence_pct']:.2f}% Confidence</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="explanation-callout">
        <b>💡 Classification Mechanism:</b><br>
        The CNN flattens or Global-Average-Pools the final feature maps into a 1D vector. 
        A Dense linear layer computes dot products against learned class weights, and the <b>Softmax</b> function converts the resulting raw logits into a normalized probability distribution summing to 100%.
    </div>
    """, unsafe_allow_html=True)

with col5_2:
    st.markdown("##### 📊 Top-5 Class Probability Distribution")
    
    # Create clean Plotly horizontal bar chart
    labels = [p["class_name"] for p in reversed(top_preds)]
    probs = [p["confidence_pct"] for p in reversed(top_preds)]
    
    fig_prob = go.Figure(go.Bar(
        x=probs,
        y=labels,
        orientation='h',
        marker=dict(
            color=probs,
            colorscale=[[0, '#334155'], [0.5, '#6366f1'], [1, '#38bdf8']],
            line=dict(color='#0f172a', width=1)
        ),
        text=[f"{v:.1f}%" for v in probs],
        textposition='outside',
        textfont=dict(color='#f8fafc', size=11)
    ))
    
    fig_prob.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=40, t=10, b=10),
        height=240,
        xaxis=dict(
            showgrid=True,
            gridcolor='#1e293b',
            range=[0, max(100, max(probs) + 15)],
            ticksuffix="%",
            tickfont=dict(color='#94a3b8')
        ),
        yaxis=dict(
            tickfont=dict(color='#f1f5f9', size=12)
        )
    )
    st.plotly_chart(fig_prob, use_container_width=True)


# ==============================================================================
# STEP 6: GRAD-CAM EXPLANATION
# ==============================================================================
st.markdown('<div class="step-header"><h3>Step 6: Explainable AI — Grad-CAM</h3></div>', unsafe_allow_html=True)

st.markdown("""
**Gradient-weighted Class Activation Mapping (Grad-CAM)** computes the gradients of the target class score with respect to the feature activation maps of the last convolutional layer. 
This produces a 2D spatial heatmap highlighting which image regions contributed most strongly to the prediction.
""")

# Allow user to pick target class for Grad-CAM (e.g. Top 1 vs other top candidates)
target_class_choice = st.selectbox(
    "🎯 Inspect Spatial Attribution for Class:",
    options=[f"{p['class_name']} ({p['confidence_pct']}%)" for p in top_preds],
    index=0,
    help="Select which class hypothesis to explain using Grad-CAM."
)

selected_idx = [f"{p['class_name']} ({p['confidence_pct']}%)" for p in top_preds].index(target_class_choice)
selected_target = top_preds[selected_idx]

with st.spinner("Calculating Grad-CAM gradients and heatmaps..."):
    # Calculate Grad-CAM
    # Obtain class index from raw predictions
    all_raw_probs = inference_results["raw_probabilities"]
    # Find matching index in top 1000
    top_k_indices = np.argsort(all_raw_probs)[::-1]
    chosen_class_idx = int(top_k_indices[selected_idx])
    
    gradcam_res = compute_gradcam(
        model=model,
        preprocessed_tensor=preprocessed_tensor,
        target_class_index=chosen_class_idx,
        model_name=model_name
    )
    
    overlay_res = generate_gradcam_overlay(
        original_image=input_image,
        heatmap_2d=gradcam_res["heatmap"],
        alpha=gradcam_alpha,
        colormap=gradcam_colormap
    )

col6_1, col6_2, col6_3 = st.columns(3)

with col6_1:
    st.image(input_image, caption="1. Original Input Image", use_container_width=True)

with col6_2:
    st.image(overlay_res["raw_heatmap_img"], caption=f"2. Grad-CAM Heatmap ({gradcam_colormap})", use_container_width=True)

with col6_3:
    st.image(overlay_res["overlay_img"], caption=f"3. Heatmap Overlay (α = {gradcam_alpha})", use_container_width=True)

st.markdown("""
<div class="explanation-callout">
    <b>🔍 Scientific Interpretation:</b><br>
    Brighter / warmer regions in the heatmap indicate spatial features that had a <b>positive gradient contribution</b> towards activating the <b>""" + selected_target['class_name'] + """</b> output node.
    <br><br>
    <i>Note: Grad-CAM does not imply human-like conscious understanding; rather, it highlights the pixel regions whose high-level neural activations most strongly supported the final score.</i>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# STEP 7: FINAL EXPLANATION (WHY DID CNN PREDICT THIS?)
# ==============================================================================
st.markdown('<div class="step-header"><h3>Step 7: Why did CNN predict this?</h3></div>', unsafe_allow_html=True)

explanation_summary = generate_explanation_text(
    top_class_name=top_1["class_name"],
    confidence_pct=top_1["confidence_pct"],
    model_name=model_name,
    target_layer_name=model_config["last_conv_layer"]
)

st.markdown(f"""
<div style="background: linear-gradient(135deg, rgba(30, 41, 59, 0.9) 0%, rgba(15, 23, 42, 0.9) 100%);
            border: 1px solid #3b82f6; border-radius: 12px; padding: 20px; margin-bottom: 20px;">
    <div style="font-size: 1.05rem; font-weight: 600; color: #60a5fa; margin-bottom: 8px;">
        📝 Automated Diagnostic Synthesis Report:
    </div>
    <div style="font-size: 0.96rem; color: #e2e8f0; line-height: 1.6;">
        {explanation_summary}
    </div>
</div>
""", unsafe_allow_html=True)

# Export Analysis Summary
report_content = f"""# Transparent CNN Prediction & Explainability Report
- **Model Architecture:** {model_name}
- **Input Dimensions:** {orig_meta['width']} x {orig_meta['height']} (Resized to {tensor_stats['shape']})
- **Top-1 Predicted Class:** {top_1['class_name']} ({top_1['confidence_pct']}%)
- **Top-5 Classes:** {', '.join([f"{p['class_name']} ({p['confidence_pct']}%)" for p in top_preds])}
- **Last Conv Layer:** {model_config['last_conv_layer']}
- **Synthesis:** {explanation_summary}
"""

st.download_button(
    label="📥 Download Diagnostic Report (Markdown)",
    data=report_content,
    file_name=f"cnn_explanation_{top_1['class_name'].lower().replace(' ', '_')}.md",
    mime="text/markdown"
)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; font-size: 0.85rem; padding: 10px 0;">
    Final-Year Project: Transparent CNN Image Prediction and Feature Extraction Visualization<br>
    Built locally with Streamlit, TensorFlow / Keras, OpenCV, Pillow & NumPy.
</div>
""", unsafe_allow_html=True)
