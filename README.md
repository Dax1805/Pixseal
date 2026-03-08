PixSeal is a privacy tool that analyzes photos for risks and applies protection automatically.
It detects faces, children, and location cues using a lightweight ONNX model.
Privacy risks are analyzed using GPT-5.1, returning structured JSON.
Protections include face blurring, child masking, background blur, and adversarial anti-recognition noise.
All image processing runs locally; only risk analysis uses the OpenAI API.
Smart defaults auto-enable protections based on user concerns and LLM recommendations.
Built with Streamlit, OpenCV, Pillow, NumPy, and an Ultralight face detector.
Setup: add your API key to .streamlit/secrets.toml and run streamlit run app.py.
Designed for safety, speed, and practical real-world privacy protection.
Clean architecture: app.py (UI), backend/ (image ops + risk analysis).