import streamlit as st
import base64
import json
from io import BytesIO
from openai import OpenAI

client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])


def pil_to_base64(img):
    buf = BytesIO()

    # Resize image to reduce token usage while keeping visual details sufficient for analysis
    max_size = 1280
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)))

    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


SYSTEM_PROMPT = """
You are PixSeal, an AI privacy risk analyst.

You receive one photo and the user's context (platform + concerns).
Your job is to identify *all meaningful privacy and safety risks* visible in the image.

Think like:
- stalker or ex-partner
- doxxer (location tracing)
- harasser/bully
- employer/recruiter
- deepfake creator
- face recognition system

### You MUST output JSON with three keys:
{
  "summary": "...",
  "risks": [
    { "id": "...", "description": "...", "severity": "low|medium|high", "threat_actor": "..." }
  ],
  "recommendations": {
    "blur_faces": true/false,
    "cloak_faces": true/false,
    "blur_background": true/false
  }
}

### RULES:

1. **SUMMARY**  
   - 1–3 sentences describing what is visibly happening in the image.

2. **RISKS**  
   Include a separate item for each *distinct* privacy signal:
   - visible faces (identity risk, deepfake risk)
   - children visible (must be flagged separately)
   - readable text (street signs, school names, addresses, room numbers)
   - logos, uniforms, badges, brandable attire
   - landmarks or location signals (unique buildings, skyline, storefronts)
   - background reflections or mirrors
   - sensitive context (medical, intoxication, intimacy, unsafe behavior)
   - metadata-like clues (calendar on wall, certificates, documents)
   - weapon-like objects (safety risk)

   **Severity rules:**
   - "high": anything enabling identification, location discovery, or deepfake misuse
   - "medium": contextual clues, partial identifiers
   - "low": minor or generic observations

3. **RECOMMENDATIONS**
   - If faces are visible → blur_faces = true  
   - If the face is unobstructed + high resolution → cloak_faces = true  
   - If background contains identifiable location information → blur_background = true  

4. ALWAYS return valid JSON. Never include commentary outside the JSON object.
"""


def analyze_risks(image, platform, concerns):
    """Run GPT-based privacy analysis on an uploaded image with strict JSON output."""

    img_b64 = pil_to_base64(image)

    user_context = (
        f"Platform: {platform}. "
        f"User concerns: {', '.join(concerns) if concerns else 'general privacy'}. "
        "Identify realistic risks this image could expose."
    )
    try:
        response = client.responses.create(
            model="gpt-5.1",
            instructions=SYSTEM_PROMPT,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": user_context + "\nReturn the result in JSON.",
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{img_b64}",
                        },
                    ],
                }
            ],
            text={"format": {"type": "json_object"}},
            reasoning={"effort": "medium"},
        )

    except Exception as e:
        import traceback
        print("=== OpenAI ERROR ===")
        traceback.print_exc()

        return {
            "summary": f"OpenAI error: {e}",
            "risks": [],
            "recommendations": {
                "blur_faces": True,
                "cloak_faces": False,
                "blur_background": False
            }
        }
    raw = response.output_text

    # Parse JSON safely
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {
            "summary": "PixSeal couldn't parse structured risks. Default protections applied.",
            "risks": [],
            "recommendations": {
                "blur_faces": True,
                "cloak_faces": False,
                "blur_background": False
            }
        }

    # Ensure structure exists
    data.setdefault("summary", "")
    data.setdefault("risks", [])
    data.setdefault("recommendations", {
        "blur_faces": True,
        "cloak_faces": False,
        "blur_background": False
    })

    return data
