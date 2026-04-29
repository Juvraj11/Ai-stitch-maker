import streamlit as st
from PIL import Image
import torch
from diffusers import StableDiffusionImg2ImgPipeline
import cv2
import numpy as np
import io

st.set_page_config(page_title="AI Stitch Maker", layout="wide")

# ------------------------ HEADER ------------------------
st.markdown("""
# 🧵 AI Embroidery Studio
Generate realistic stitch designs & preview on clothing
""")

# ------------------------ SIDEBAR ------------------------
st.sidebar.markdown("## 🎨 Design Settings")

preset = st.sidebar.selectbox(
    "Quick Style",
    ["Custom", "Floral", "Logo", "Anime", "Minimal"]
)

prompt = st.sidebar.text_area(
    "Describe your embroidery",
    value="detailed embroidery, thread texture, realistic stitches",
    height=120
)

if preset != "Custom":
    prompt = f"{preset} embroidery, detailed thread texture, fabric stitching"

strength = st.sidebar.slider("Strength", 0.1, 1.0, 0.5)
guidance = st.sidebar.slider("Guidance", 1.0, 15.0, 8.0)
steps = st.sidebar.slider("Steps", 10, 50, 30)

# ------------------------ EMBROIDERY EFFECT ------------------------
def embroidery_effect(pil_img):
    img = np.array(pil_img)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 120)

    kernel = np.ones((3, 3), np.uint8)
    stitches = cv2.dilate(edges, kernel, iterations=1)

    # Dynamic thread color
    avg_color = np.mean(img, axis=(0,1))
    thread_color = [
        int(avg_color[0] * 0.8),
        int(avg_color[1] * 0.5),
        int(avg_color[2] * 0.5)
    ]

    thread = np.zeros_like(img)
    thread[stitches > 0] = thread_color

    blended = cv2.addWeighted(img, 0.8, thread, 0.6, 0)

    noise = np.random.randint(0, 15, img.shape, dtype='uint8')
    fabric = cv2.addWeighted(blended, 0.95, noise, 0.05, 0)

    return fabric

# ------------------------ LOAD MODEL ------------------------
@st.cache_resource
def load_model():
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float32,
        safety_checker=None
    )
    pipe = pipe.to("cpu")
    pipe.enable_attention_slicing()

    try:
        pipe.load_lora_weights("fine_tuned_lora_weights")
    except:
        pass

    return pipe

pipe = load_model()

# ------------------------ TABS ------------------------
tab1, tab2 = st.tabs(["🎨 Generate Design", "👕 Preview on Clothes"])

# ======================== TAB 1 ========================
with tab1:
    uploaded_file = st.file_uploader("Upload Logo", type=["png", "jpg", "jpeg"])

    if uploaded_file:
        col1, col2 = st.columns(2)

        image = Image.open(uploaded_file).convert("RGB")
        image = image.resize((512, 512))

        with col1:
            st.image(image, caption="Original")

        if st.button("Generate Design 🚀"):

            with st.spinner("Generating..."):
                result = pipe(
                    prompt=prompt,
                    image=image,
                    strength=strength,
                    guidance_scale=guidance,
                    num_inference_steps=steps
                ).images[0]

                embroidery_img = embroidery_effect(result)

                # Store for preview tab
                st.session_state["generated"] = embroidery_img

            with col2:
                st.image(result, caption="AI Output")

            st.image(embroidery_img, caption="🧵 Embroidery Result", use_container_width=True)

            # Download
            buf = io.BytesIO()
            Image.fromarray(embroidery_img).save(buf, format="PNG")

            st.download_button(
                "⬇ Download",
                data=buf.getvalue(),
                file_name="embroidery.png",
                mime="image/png"
            )

# ======================== TAB 2 ========================
with tab2:
    st.subheader("👕 Preview on Clothing")

    cloth_choice = st.selectbox("Choose Cloth", ["T-shirt", "Shirt", "Hoodie", "Upload"])

    if cloth_choice != "Upload":
        cloth = Image.open(f"assets/{cloth_choice.lower()}.jpg")
    else:
        cloth_file = st.file_uploader("Upload Cloth")
        cloth = Image.open(cloth_file) if cloth_file else None

    # Check if design exists
    if "generated" not in st.session_state:
        st.warning("⚠️ Please generate a design first in the 'Generate Design' tab")
        st.stop()

    if cloth:
        cloth_np = np.array(cloth)
        design_np = st.session_state["generated"]

        # Resize design
        size = 180
        design_np = cv2.resize(design_np, (size, size))

        dh, dw = design_np.shape[:2]
        h, w = cloth_np.shape[:2]

        # Auto center (chest)
        x = (w - dw) // 2
        y = int(h * 0.35)

        # -------- LIGHT & BRIGHT BLENDING --------
        # Boost brightness of design
        design_np = cv2.convertScaleAbs(design_np, alpha=1.3, beta=15)

        alpha = 0.35  # light blend

        roi = cloth_np[y:y+dh, x:x+dw]

        blended = cv2.addWeighted(roi, 1.0, design_np, alpha, 0)

        cloth_np[y:y+dh, x:x+dw] = blended

        st.image(cloth_np, caption="👕 Auto Preview (Bright & Clean Embroidery)")