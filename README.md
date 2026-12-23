# 🌿 Smart Leaf Doctor

An AI-powered TOMATO leaf disease diagnostic web app combining a locally trained **MobileNetV2 CNN** (`leaf_cnn.pth`) for fast visual classification with a **Gemini AI Agent** for structured, step-by-step plant care plans.

🔗 **Live App:** [Open Smart Leaf Doctor](https://smart-leaf-doctor.streamlit.app/)

---

## ✨ Features

* **Local CNN Classification (`vision_tool.py`):** Runs a fine-tuned MobileNetV2 model on CPU to detect three tomato leaf classes:
  * `Tomato___healthy`
  * `Tomato___Early_blight`
  * `Tomato___Late_blight`
* **Agentic AI Reasoning (`app.py`):** Uses Gemini function calling to inspect the leaf via `diagnose_leaf()`, evaluate prediction confidence (flagging results below 70% as unclear), and retrieve tailored guidance via `get_treatment_plan()`.
* **Automatic Model Fallback & Offline Mode:** Tries multiple Gemini models automatically if a server returns a temporary `503 UNAVAILABLE` spike, and includes an **Enable Gemini AI Agent** toggle in the sidebar to run 100% offline using only the local CNN and static care guide.
* **Interactive Botanical-Tech UI:** Features a live 4-step pipeline visualizer, confidence progress bar, session diagnosis history, and responsive CSS for phones, tablets, and desktops.

---

## 🏗️ Project Architecture

```text
smart-leaf-doctor/
├── app.py              # Streamlit UI, Gemini AI Agent, fallback logic & session history
├── vision_tool.py      # MobileNetV2 CNN loader & diagnose_leaf() inference tool
├── care_tool.py        # Static treatment lookup via get_treatment_plan()
├── leaf_cnn.pth        # Trained PyTorch model checkpoint (CPU-compatible)
├── requirements.txt    # Python dependencies for deployment
├── .gitignore          # Excludes venv/, .env, __pycache__/, and secrets.toml
└── README.md           # Project documentation
