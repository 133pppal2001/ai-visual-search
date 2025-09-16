import os
import json
import requests
import streamlit as st
from PIL import Image
import numpy as np
import faiss
from utils.helpers import extract_embedding
from streamlit_lottie import st_lottie
import speech_recognition as sr
import torch
from torchvision.models import resnet50, ResNet50_Weights
import random

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="AI Visual Search", layout="wide", page_icon="🖼")

# --- LOTTIE ANIMATIONS ---
def load_lottie_url(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

lottie_loading = load_lottie_url("https://assets10.lottiefiles.com/packages/lf20_usmfx6bp.json")
lottie_success = load_lottie_url("https://assets2.lottiefiles.com/packages/lf20_touohxv0.json")
lottie_particles = load_lottie_url("https://assets5.lottiefiles.com/packages/lf20_ydo1amjm.json")

# --- CSS FOR ANIMATIONS ---
st.markdown("""
<style>
/* BACKGROUND ANIMATION */
@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}
.stApp {
    background: linear-gradient(270deg, #0f0c29, #302b63, #24243e, #1f1c4a);
    background-size: 800% 800%;
    animation: gradientBG 30s ease infinite;
    color: #ffffff;
    backdrop-filter: blur(10px);
    transition: background 0.5s ease;
}
.stSidebar {
    background: linear-gradient(270deg, #1f1c2c, #928dab, #2a1c4a);
    background-size: 600% 600%;
    animation: gradientBG 20s ease infinite;
    color: #ffffff;
    backdrop-filter: blur(5px);
    transition: background 0.5s ease;
}

/* SIDEBAR SLIDE */
.sidebar-expanded {
    width: 250px;
    transition: width 0.5s ease;
}
.sidebar-collapsed {
    width: 60px;
    transition: width 0.5s ease;
}

/* BUTTON HOVER RIPPLE */
.stButton button {
    position: relative;
    overflow: hidden;
    background-color: #1a1a1a;
    color: #00ffff;
    border: 2px solid #00ffff;
    border-radius: 10px;
    padding: 8px 20px;
    font-weight: bold;
    transition: all 0.3s ease;
}
.stButton button:hover {
    background-color: #00ffff;
    color: #000000;
    box-shadow: 0 0 10px #00ffff, 0 0 20px #00ffff;
}
.stButton button::after {
    content: "";
    position: absolute;
    border-radius: 50%;
    width: 100px;
    height: 100px;
    top: 50%;
    left: 50%;
    pointer-events: none;
    transform: translate(-50%, -50%) scale(0);
    background: rgba(0, 255, 255, 0.3);
    transition: transform 0.4s, opacity 0.8s;
}
.stButton button:hover::after {
    transform: translate(-50%, -50%) scale(4);
    opacity: 0;
}

/* TOGGLE SWITCH */
.switch {
    position: relative;
    display: inline-block;
    width: 60px;
    height: 34px;
}
.switch input { display:none; }
.slider {
    position: absolute;
    cursor: pointer;
    top:0;
    left:0;
    right:0;
    bottom:0;
    background-color: #ccc;
    transition: .4s;
    border-radius: 34px;
}
.slider:before {
    position: absolute;
    content:"";
    height: 26px;
    width: 26px;
    left:4px;
    bottom:4px;
    background-color: white;
    transition: .4s;
    border-radius: 50%;
}
input:checked + .slider {
    background-color: #00ffff;
}
input:checked + .slider:before {
    transform: translateX(26px);
}

/* IMAGE HOVER ZOOM */
.image-hover:hover {
    transform: scale(1.05);
    box-shadow: 0 0 15px #00ffff;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}

/* AI SUGGESTION FADE-IN */
.suggestion-container {
    opacity: 0;
    animation: fadeIn 1s forwards;
}
@keyframes fadeIn {
    from {opacity: 0;}
    to {opacity: 1;}
}

/* VOICE RECOGNITION PULSE */
.voice-indicator {
    width: 50px;
    height: 50px;
    background: #00ffff;
    border-radius: 50%;
    animation: pulse 1s infinite;
    margin: auto;
}
@keyframes pulse {
    0% {transform: scale(1); opacity: 1;}
    50% {transform: scale(1.3); opacity: 0.5;}
    100% {transform: scale(1); opacity: 1;}
}

/* HEADER ANIMATION */
@keyframes headerFade {
    from {opacity: 0; transform: translateY(-20px);}
    to {opacity: 1; transform: translateY(0);}
}
h1 {
    animation: headerFade 1s ease forwards;
}

/* ERROR/ SUCCESS SHAKE */
@keyframes shake {
    0% { transform: translate(0px); }
    25% { transform: translate(-5px); }
    50% { transform: translate(5px); }
    75% { transform: translate(-5px); }
    100% { transform: translate(0px); }
}
.error-box { animation: shake 0.5s; }

/* PARTICLE EFFECT */
.particles {
    position: absolute;
    width: 100%;
    height: 100%;
    pointer-events: none;
}
</style>
""", unsafe_allow_html=True)

# --- THEME SWITCHER ---
theme_choice = st.sidebar.radio("🎨 Choose Theme", ["Light Mode", "Dark Mode"])
if theme_choice == "Dark Mode":
    st.markdown("""
    <style>
    .stApp { background: linear-gradient(270deg, #0f0c29, #302b63, #24243e, #1f1c4a); }
    .stSidebar { background: linear-gradient(270deg, #1f1c2c, #928dab, #2a1c4a); }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
    .stApp { background: linear-gradient(270deg, #ffffff, #e0e0e0, #cccccc); color: #000000; }
    .stSidebar { background: linear-gradient(270deg, #f0f0f0, #dcdcdc, #c0c0c0); color: #000000; }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD CATEGORIES ---
with open('categories.json') as f:
    categories = json.load(f)

# --- MODEL & LABELS ---
weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
model.eval()
imagenet_labels = weights.meta["categories"]
preprocess = weights.transforms()

# --- HEADER ---
st.markdown("<h1>🖼 AI Visual Search Engine</h1>", unsafe_allow_html=True)
st.markdown("---")

# --- SIDEBAR SETTINGS ---
st.sidebar.title("⚙️ Search Settings")
num_results = st.sidebar.slider("Number of similar images", 1, 10, 5)
threshold = st.sidebar.slider("Similarity Threshold", 0, 100, 50)
all_categories = sorted(set(categories.values()))
selected_categories = st.sidebar.multiselect("Select categories", all_categories, default=all_categories)
search_button = st.sidebar.button("🔍 Search Now!")

# Toggle switch example
dark_mode_toggle = st.sidebar.checkbox("🌙 Enable Dark Mode")

st.sidebar.markdown("---")
st.sidebar.header("ℹ️ About")
st.sidebar.info("""
✅ Built with Python, Streamlit, FAISS, and deep learning models.  
✅ Upload an image and explore similar ones with advanced filters and animations.
""")

# --- INSTRUCTIONS ---
with st.expander("ℹ️ How to use this app", expanded=True):
    st.markdown("""
    - Upload an image in JPG or PNG format.
    - Use the sidebar to filter categories, adjust number of results, and similarity thresholds.
    - Choose Light or Dark mode.
    - Click **Search Now!** or use 🎤 Speak for voice upload.
    - AI suggestions will appear below uploaded image.
    """)

# --- VOICE RECOGNITION ---
def recognize_speech():
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    with microphone as source:
        st.info("🎙 Listening... Please speak now.")
        st.markdown('<div class="voice-indicator"></div>', unsafe_allow_html=True)
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source, timeout=5)
    try:
        text = recognizer.recognize_google(audio)
        st.success(f"🗣 You said: {text}")
        return text.lower()
    except Exception as e:
        st.error("❌ Could not recognize speech.")
        return ""

# --- AI SUGGESTIONS ---
def get_suggestions(image, topk=3):
    input_tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        top_probs, top_idxs = torch.topk(probs, topk)
    return [(imagenet_labels[idx], top_probs[i].item()) for i, idx in enumerate(top_idxs)]

# --- UPLOAD FILE SECTION ---
uploaded_file = None
col1, col2 = st.columns([1,1])
with col1:
    uploaded_file = st.file_uploader("📂 Upload an image file", type=["jpg","jpeg","png"], key="manual_upload")
with col2:
    if st.button("🎤 Speak"):
        command = recognize_speech()
        if "upload" in command or "image" in command:
            uploaded_file = st.file_uploader("📂 Upload an image file", type=["jpg","jpeg","png"], key="voice_upload")

# --- SEARCH & RESULTS ---
if uploaded_file and search_button:
    query_img = Image.open(uploaded_file).convert("RGB")
    st.image(query_img, caption="Uploaded Image", use_container_width=True)

    st.markdown("### 💡 AI Suggested Categories")
    suggestions = get_suggestions(query_img)
    st.markdown('<div class="suggestion-container">', unsafe_allow_html=True)
    for label, prob in suggestions:
        st.write(f"- {label} ({prob*100:.1f}%)")
    st.markdown('</div>', unsafe_allow_html=True)

    with st.spinner("🔄 Searching for similar images..."):
        st_lottie(lottie_loading, speed=1, loop=True, height=100, width=100)
        embeddings = np.load('embeddings/embeddings.npy')
        paths = np.load('embeddings/paths.npy')

        filtered_indices = [i for i, path in enumerate(paths) if categories.get(path, "") in selected_categories]
        if not filtered_indices:
            st.warning("⚠️ No images found for selected categories.")
        else:
            filtered_embeddings = embeddings[filtered_indices]
            filtered_paths = [paths[i] for i in filtered_indices]

            index = faiss.IndexFlatL2(filtered_embeddings.shape[1])
            index.add(filtered_embeddings)

            query_emb = extract_embedding(uploaded_file)
            D, I = index.search(np.array([query_emb]), k=min(num_results*2, len(filtered_paths)))

            valid_indices = [i for idx,i in enumerate(I[0]) if D[0][idx]<threshold]

            if not valid_indices:
                st.warning("⚠️ No images found within similarity threshold.")
            else:
                st.success("🎉 Similar images found!")
                st_lottie(lottie_success, speed=1, loop=False, height=150, width=150)
                st.markdown("### 🔍 Results")
                cols = st.columns(min(num_results,len(valid_indices)))
                for idx,i in enumerate(valid_indices[:num_results]):
                    with cols[idx]:
                        img = Image.open(filtered_paths[i])
                        st.image(img,use_container_width=True, caption=categories.get(filtered_paths[i],'Unknown'))
                        st.markdown(f"<div class='image-hover'></div>", unsafe_allow_html=True)

# --- PARTICLE EFFECT ---
st_lottie(lottie_particles, speed=1, loop=True, height=150, width=150)

