import os
import tempfile
import time
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from vision_tool import diagnose_leaf
from care_tool import get_treatment_plan

# -------------------- 1. Page Config & Setup --------------------
st.set_page_config(
    page_title="Smart Leaf Doctor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

# Initialize session history
if "history" not in st.session_state:
    st.session_state.history = []

# -------------------- 2. Custom Botanical-Tech CSS --------------------
st.markdown("""
<style>
    /* Clean dark botanical accents */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f291e 0%, #163a2a 100%);
        border: 1px solid #265942;
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #ecfdf5;
        margin: 0;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #a7f3d0;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .step-card {
        background-color: #13221c;
        border: 1px solid #224034;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .step-active {
        border-color: #34d399;
        background-color: #113024;
    }
    .result-card {
        background-color: #111c17;
        border: 1px solid #234737;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-top: 0.75rem;
    }
    .badge-healthy {
        background-color: #064e3b;
        color: #6ee7b7;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .badge-disease {
        background-color: #451a03;
        color: #fdba74;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .badge-unclear {
        background-color: #1e293b;
        color: #cbd5e1;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .history-item {
        background-color: #111c17;
        border: 1px solid #1f3b2e;
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.5rem;
        font-size: 0.86rem;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- 3. Sidebar Controls & History --------------------
with st.sidebar:
    st.markdown("### Control Panel")
    use_ai_agent = st.toggle(
        "Enable Gemini AI Agent",
        value=True,
        help="Turn OFF to run only your local MobileNetV2 CNN + static care guide (100% offline)."
    )
    if use_ai_agent:
        st.caption("Mode: **CNN + Gemini Agent**")
    else:
        st.caption("Mode: **Offline CNN Fallback**")

    st.divider()
    st.markdown("### Tips for Best Accuracy")
    st.info(
        "Because `leaf_cnn.pth` was trained on **PlantVillage** lab images, "
        "upload a **single tomato leaf on a plain light background** with good lighting. "
        "Busy garden backgrounds can cause domain shift."
    )

    st.divider()
    st.markdown("### Session History")
    if not st.session_state.history:
        st.caption("No diagnoses yet in this session.")
    else:
        for item in reversed(st.session_state.history[-5:]):
            st.markdown(
                f"""
                <div class="history-item">
                    <strong>{item['condition']}</strong><br/>
                    Confidence: {item['confidence']:.2f}% · {item['mode']}<br/>
                    <span style="color:#6ee7b7;font-size:0.78rem;">{item['time']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()

# -------------------- 4. Hero Header --------------------
st.markdown("""
<div class="hero-card">
    <p class="hero-title">🌿 Smart Leaf Doctor</p>
    <p class="hero-subtitle">
        MobileNetV2 CNN diagnosis paired with a Gemini AI Agent for structured, actionable plant care plans.
    </p>
</div>
""", unsafe_allow_html=True)

# -------------------- 5. Main Two-Column Layout --------------------
col_left, col_right = st.columns([1.05, 1.2], gap="large")

with col_left:
    st.markdown("#### 1. Upload Tomato Leaf Image")
    uploaded_file = st.file_uploader(
        "Choose a clear photo (JPG, JPEG, or PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Leaf", width="stretch")
        diagnose_clicked = st.button(
            "Diagnose Leaf",
            type="primary",
            use_container_width=True,
        )
    else:
        st.info("Upload a tomato leaf image above to start the diagnosis pipeline.")
        diagnose_clicked = False

with col_right:
    st.markdown("#### 2. Diagnosis Pipeline & Action Plan")
    pipeline_box = st.container()
    result_box = st.container()

    def render_stepper(active_step: int, agent_enabled: bool):
        steps = [
            ("1", "Image Preprocessed", "Resized to 224×224 & normalized for MobileNetV2"),
            ("2", "Local CNN Inference", "Running leaf_cnn.pth on CPU via diagnose_leaf()"),
            ("3", "Care Plan Lookup", "Matching diagnosis via get_treatment_plan()"),
            (
                "4",
                "Gemini AI Agent" if agent_enabled else "Offline Fallback",
                "Generating step-by-step action plan" if agent_enabled else "Displaying static care guide",
            ),
        ]
        html = ""
        for idx, (num, title, desc) in enumerate(steps, start=1):
            if active_step >= idx:
                icon = "✅" if active_step > idx else "⚡"
                cls = "step-card step-active"
            else:
                icon = "⚪"
                cls = "step-card"
            html += f"""
            <div class="{cls}">
                <div style="font-size:1.15rem;">{icon}</div>
                <div>
                    <div style="font-weight:600;color:#ecfdf5;font-size:0.93rem;">Step {num}: {title}</div>
                    <div style="color:#94a3b8;font-size:0.8rem;">{desc}</div>
                </div>
            </div>
            """
        return html

    if not diagnose_clicked:
        with pipeline_box:
            st.markdown(render_stepper(0, use_ai_agent), unsafe_allow_html=True)

    if uploaded_file is not None and diagnose_clicked:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(uploaded_file.getvalue())
            temp_path = tmp.name

        try:
            # Animate stepper through local CNN stages
            stepper_placeholder = pipeline_box.empty()
            stepper_placeholder.markdown(render_stepper(1, use_ai_agent), unsafe_allow_html=True)
            time.sleep(0.2)

            stepper_placeholder.markdown(render_stepper(2, use_ai_agent), unsafe_allow_html=True)
            cnn_result = diagnose_leaf(temp_path)
            condition = cnn_result["condition"]
            conf_pct = cnn_result["confidence"] * 100

            stepper_placeholder.markdown(render_stepper(3, use_ai_agent), unsafe_allow_html=True)
            time.sleep(0.2)

            stepper_placeholder.markdown(render_stepper(4, use_ai_agent), unsafe_allow_html=True)

            ai_text = None
            used_model = "Offline CNN"

            if use_ai_agent:
                system_rules = """
                You are Smart Leaf Doctor, a helpful plant care AI agent.
                1. Always call `diagnose_leaf` first using the given image path.
                2. If confidence is below 0.70, politely tell the user the image is unclear and ask them to retake it in better lighting.
                3. If confidence is 0.70 or higher, call `get_treatment_plan` for the detected condition and present a clear, friendly step-by-step action plan.
                """
                models_to_try = [
                    "gemini-helium",
                    "gemini-4-hydrogen",
                    "gemini-3.6-flash",
                    "gemini-3.1-flash-lite",
                    "gemini-3.5-flash-lite",
                ]
                for model_name in models_to_try:
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=f"Please inspect the leaf image at: {temp_path}",
                            config=types.GenerateContentConfig(
                                system_instruction=system_rules,
                                tools=[diagnose_leaf, get_treatment_plan],
                                temperature=0.2,
                            ),
                        )
                        ai_text = response.text
                        used_model = model_name
                        break
                    except Exception:
                        continue

            # Mark all steps complete
            stepper_placeholder.markdown(render_stepper(5, use_ai_agent), unsafe_allow_html=True)

            # Badge styling based on diagnosis
            clean_name = condition.replace("___", " — ").replace("_", " ")
            if cnn_result["confidence"] < 0.70:
                badge_html = f'<span class="badge-unclear">Unclear Image ({conf_pct:.2f}%)</span>'
            elif "healthy" in condition.lower():
                badge_html = f'<span class="badge-healthy">{clean_name}</span>'
            else:
                badge_html = f'<span class="badge-disease">{clean_name}</span>'

            with result_box:
                st.markdown('<div class="result-card">', unsafe_allow_html=True)
                st.markdown(f"**Diagnosis:** {badge_html}", unsafe_allow_html=True)
                st.write(f"**Model Confidence:** `{conf_pct:.2f}%` · **Engine:** `{used_model}`")
                st.progress(min(max(cnn_result["confidence"], 0.0), 1.0))

                if ai_text:
                    st.markdown("---")
                    st.markdown(ai_text)
                else:
                    if use_ai_agent:
                        st.warning("Gemini servers are temporarily busy (503). Showing offline CNN result.")
                    st.markdown("---")
                    if cnn_result["confidence"] < 0.70:
                        st.info("Image is unclear (confidence below 70%). Please retake it in better lighting with a plain background.")
                    else:
                        st.markdown(f"**Action Plan:**\n\n{get_treatment_plan(condition)}")
                st.markdown('</div>', unsafe_allow_html=True)

            # Save to session history
            st.session_state.history.append({
                "condition": clean_name,
                "confidence": conf_pct,
                "mode": used_model,
                "time": datetime.now().strftime("%I:%M %p"),
            })

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)