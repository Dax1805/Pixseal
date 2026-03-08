import io
import streamlit as st

from PIL import Image
from backend.risk_analyzer import analyze_risks
from backend.image_ops import (
    blur_faces,
    get_face_crops_and_boxes,
    blur_bystanders,
    blur_background,
    mask_faces_with_emoji,
    blur_specific_faces,
    cloak_faces_adversarial_light,
)

# --- Page config ---
st.set_page_config(
    page_title="PixSeal: Sine Vestigio",
    layout="wide",
    page_icon="🛡️",
)

# --- Custom CSS for colorful, card-like UI ---
st.markdown(
    """
    <style>
    /* Overall page */
    .stApp {
        background: radial-gradient(circle at top left, #151826, #05060b 55%);
        color: #f5f5f5;
    }

    /* Main title gradient */
    .pixseal-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #4ade80, #22d3ee, #a855f7);
        -webkit-background-clip: text;
        color: transparent;
        margin-bottom: 0.1rem;
    }

    .pixseal-subtitle {
        font-size: 0.95rem;
        color: #cbd5f5;
        margin-bottom: 1.5rem;
    }

    /* Card containers */
    .pix-card {
        background: rgba(15, 23, 42, 0.92);
        border-radius: 18px;
        padding: 1.1rem 1.3rem;
        border: 1px solid rgba(148, 163, 184, 0.4);
        box-shadow: 0 18px 40px rgba(15, 23, 42, 0.75);
        margin-bottom: 1rem;
    }

    .pix-card-soft {
        background: rgba(15, 23, 42, 0.72);
        border-radius: 18px;
        padding: 1rem 1.2rem;
        border: 1px dashed rgba(148, 163, 184, 0.4);
        margin-bottom: 1rem;
    }

    .pix-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.7rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        background: rgba(56, 189, 248, 0.2);
        color: #7dd3fc;
        margin-bottom: 0.5rem;
    }

    .pix-badge-high {
        background: rgba(248, 113, 113, 0.1);
        color: #fecaca;
        padding: 0.2rem 0.5rem;
        border-radius: 999px;
        font-size: 0.7rem;
        margin-right: 0.4rem;
    }

    .pix-badge-medium {
        background: rgba(251, 191, 36, 0.12);
        color: #facc15;
        padding: 0.2rem 0.5rem;
        border-radius: 999px;
        font-size: 0.7rem;
        margin-right: 0.4rem;
    }

    .pix-badge-low {
        background: rgba(52, 211, 153, 0.12);
        color: #6ee7b7;
        padding: 0.2rem 0.5rem;
        border-radius: 999px;
        font-size: 0.7rem;
        margin-right: 0.4rem;
    }

    .pix-section-title {
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        color: #e5e7eb;
    }

    .pix-small-label {
        font-size: 0.78rem;
        color: #9ca3af;
    }

    .pix-caption {
        font-size: 0.8rem;
        color: #9ca3af;
        margin-top: 0.4rem;
    }

    /* Buttons */
    button[kind="secondary"] {
        border-radius: 999px !important;
    }
    .stButton > button {
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.5);
        background: linear-gradient(90deg, #22c55e, #22d3ee);
        color: #020617;
        font-weight: 600;
        padding: 0.4rem 1.15rem;
    }
    .stButton > button:hover {
        filter: brightness(1.05);
        box-shadow: 0 0 0 1px rgba(34, 211, 238, 0.4);
    }

    /* Streamlit image warning banner spacing */
    .stAlert {
        margin-bottom: 0.4rem;
    }

    /* Slimmer sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.98);
        border-right: 1px solid rgba(55, 65, 81, 0.8);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Initialize session state keys ---
if "analysis" not in st.session_state:
    st.session_state["analysis"] = None
if "image" not in st.session_state:
    st.session_state["image"] = None
if "protected_img" not in st.session_state:
    st.session_state["protected_img"] = None
if "child_face_indices" not in st.session_state:
    st.session_state["child_face_indices"] = []


# --- Sidebar: About + settings ---
with st.sidebar:
    st.markdown("### 🧭 About PixSeal")
    st.markdown(
        "Your photos leave traces. PixSeal erases the ones you never meant to share. Scan, "
        "understand, and cloak your images from stalkers, scrapers and deepfake engines with "
        "zero extra effort..\n\n"
    )
    st.markdown("---")
    debug_mode = st.toggle("Show raw JSON debug", value=False, help="For developers only.")
    st.markdown(
        "<span class='pix-small-label'>Powered by openAI for risk analysis. "
        "All visual edits run locally on your device.</span>",
        unsafe_allow_html=True,
    )

# --- Header ---
st.markdown("<div class='pixseal-title'>PixSeal: Sine Vestigio</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='pixseal-subtitle'>Your photo. Your terms. Your protection.</div>",
    unsafe_allow_html=True,
)

# --- Main layout: left = controls, right = previews ---
left_col, right_col = st.columns([1.1, 1.1])

# ===== LEFT COLUMN: Upload + Context + Actions =====
with left_col:
    st.markdown("<span class='pix-pill'>Step 1 · Upload & context</span>", unsafe_allow_html=True)
    st.markdown("<div class='pix-section-title'>Upload a photo</div>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drag & drop or browse a photo",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        fname = uploaded_file.name
        if st.session_state.get("uploaded_filename") != fname:
            st.session_state["uploaded_filename"] = fname
            st.session_state["analysis"] = None
            st.session_state["protected_img"] = None
            st.session_state["user_face_index"] = None
        st.session_state["image"] = image

        st.markdown(
            "<div class='pix-section-title' style='margin-top:0.8rem;'>How will you use this "
            "photo?</div>",
            unsafe_allow_html=True,
        )

        platform = st.selectbox(
            "Where are you planning to share it?",
            ["Instagram (public)", "WhatsApp group", "LinkedIn", "Dating app", "Other"],
            label_visibility="collapsed",
        )

        st.markdown("<span class='pix-small-label'>What are you worried about?</span>",
                    unsafe_allow_html=True)
        concerns = st.multiselect(
            "",
            [
                "Stalker / ex-partner",
                "Doxxing / location leaks",
                "Employer / recruiter",
                "Harassment / bullying",
                "Deepfake misuse",
            ],
            default=["Stalker / ex-partner", "Deepfake misuse"],
            label_visibility="collapsed",
        )

        st.markdown(
            "<div class='pix-caption'>PixSeal uses this context to prioritize the most relevant "
            "risks.</div>",
            unsafe_allow_html=True,
        )

        st.markdown("---")

        analyze_clicked = st.button("🔍 Analyze Privacy Risks", use_container_width=True)

        # ===== Risk analysis and protection settings card =====
        if analyze_clicked:
            with st.spinner("Thinking like a stalker so you don't have to…"):
                analysis = analyze_risks(image, platform, concerns)
            st.session_state["analysis"] = analysis
            st.session_state["protected_img"] = None  # reset previous protection state

        analysis = st.session_state.get("analysis")
        if analysis is not None:
            st.markdown("<div class='pix-card'>", unsafe_allow_html=True)

            # --- STEP 2: Show identified risks ---
            st.markdown("<span class='pix-pill'>Step 2 · Understand your risks</span>",
                        unsafe_allow_html=True)
            st.markdown("<div class='pix-section-title'>Privacy risk summary</div>",
                        unsafe_allow_html=True)

            st.write(analysis.get("summary", "No summary available."))

            risks = analysis.get("risks", [])
            if risks:
                for r in risks:
                    sev = r.get("severity", "unknown").lower()
                    desc = r.get("description", "")
                    actor = r.get("threat_actor", "unknown")

                    if sev == "high":
                        sev_badge = "<span class='pix-badge-high'>HIGH</span>"
                    elif sev == "medium":
                        sev_badge = "<span class='pix-badge-medium'>MEDIUM</span>"
                    else:
                        sev_badge = "<span class='pix-badge-low'>LOW</span>"

                    st.markdown(
                        f"{sev_badge} <span class='pix-small-label'>{desc} "
                        f"(likely threat actor: <b>{actor}</b>)</span>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info(
                    "No specific risks identified, but you can still choose to protect your photo."
                )

            if debug_mode:
                with st.expander("🔧 Raw analysis JSON"):
                    st.json(analysis, expanded=False)

            st.markdown("---")

            # --- Step 3: Choose protection options ---
            st.markdown("---")
            st.markdown("<span class='pix-pill'>Step 3 · Choose protections</span>",
                        unsafe_allow_html=True)
            st.markdown("<div class='pix-section-title'>Recommended actions</div>",
                        unsafe_allow_html=True)

            rec = analysis.get("recommendations", {})
            blur_faces_default = rec.get("blur_faces", True)
            cloak_faces_default = rec.get("cloak_faces", False)
            blur_bg_default = rec.get("blur_background", False)

            face_crops = []
            num_faces = 0
            user_face_index = st.session_state.get("user_face_index", None)

            if st.session_state.get("image") is not None:
                face_crops = get_face_crops_and_boxes(st.session_state["image"])
                num_faces = len(face_crops)

            # 1) Identify the user's own face if multiple are detected
            if num_faces > 1:
                with st.expander("👥 Who are you in this photo?", expanded=False):
                    st.markdown(
                        "<span class='pix-small-label'>PixSeal can blur everyone else while keeping you "
                        "visible. Pick which face is you:</span>",
                        unsafe_allow_html=True,
                    )
                    cols = st.columns(min(num_faces, 4))
                    for i, (crop, _) in enumerate(face_crops):
                        col = cols[i % len(cols)]
                        with col:
                            # 🔧 FIXED: use_container_width instead of width="stretch"
                            col.image(crop, caption=f"Face {i + 1}", use_container_width=True)

                    selected_label = st.selectbox(
                        "Select your face",
                        [f"Face {i + 1}" for i in range(num_faces)],
                        index=0 if user_face_index is None else user_face_index,
                        label_visibility="collapsed",
                    )
                    user_face_index = int(selected_label.split()[-1]) - 1
                    st.session_state["user_face_index"] = user_face_index
            else:
                st.session_state["user_face_index"] = None

            # 2) Core protection toggles for faces and background
            st.markdown("**Core protections**", unsafe_allow_html=True)
            blur_faces_toggle = st.checkbox(
                "Blur faces",
                value=blur_faces_default,
            )
            cloak_faces_toggle = st.checkbox(
                "Apply AI-cloaking to faces",
                value=cloak_faces_default,
            )
            blur_background_toggle = st.checkbox(
                "Blur background",
                value=rec.get("blur_background", False),
            )
            blur_bystanders_toggle = False
            if num_faces > 1 and user_face_index is not None:
                blur_bystanders_toggle = st.checkbox(
                    "Blur everyone except me (protect bystanders)",
                    value=False,
                    help="Keeps your face visible while blurring all others.",
                )
            elif num_faces <= 1:
                st.markdown(
                    "<span class='pix-caption'>This photo only has one visible face, so bystander "
                    "blur isn't needed.</span>",
                    unsafe_allow_html=True,
                )

            st.markdown("---")

            # 2b) Children-specific protection controls
            st.markdown("**👶 Protect kids in this photo (optional)**", unsafe_allow_html=True)
            protect_kids_toggle = st.checkbox(
                "Mask children in this photo",
                value=False,
                key="protect_kids_toggle",
            )

            # Mode selector: emoji vs blur for kids
            if protect_kids_toggle:
                kid_mode = st.radio(
                    "How should PixSeal hide kids' faces?",
                    ["Emoji overlay 🙂", "Blur them softly"],
                    index=0,
                    horizontal=True,
                    key="kids_hide_mode",
                )
            else:
                # Ensure we still have a stored value to avoid KeyError later
                kid_mode = st.session_state.get("kids_hide_mode", "Emoji overlay 🙂")

            child_indices = st.session_state.get("child_face_indices", [])

            # Let the user mark which detected faces belong to children
            if protect_kids_toggle and num_faces > 0:
                st.markdown(
                    "<span class='pix-small-label'>Select any faces that belong to children.</span>",
                    unsafe_allow_html=True,
                )

                cols = st.columns(min(num_faces, 3))
                new_child_indices = []
                for i, (crop, _) in enumerate(face_crops):
                    col = cols[i % len(cols)]
                    with col:
                        col.image(crop, caption=f"Face {i + 1}", use_container_width=True)
                        checked = st.checkbox(
                            f"Child #{i + 1}",
                            value=i in child_indices,
                            key=f"child_face_{i}",
                        )
                        if checked:
                            new_child_indices.append(i)

                st.session_state["child_face_indices"] = new_child_indices
            elif not protect_kids_toggle:
                # Clear selection when kid protection is turned off
                st.session_state["child_face_indices"] = []

            # 3) Advanced settings: intensity sliders
            with st.expander("Advanced settings", expanded=False):
                st.markdown(
                    "<span class='pix-small-label'>Tune how aggressively PixSeal protects you."
                    "</span>",
                    unsafe_allow_html=True,
                )

                cloak_intensity = st.slider(
                    "Cloaking strength",
                    min_value=0.1,
                    max_value=1.0,
                    value=0.35,
                    step=0.05,
                    help="Higher values make AI-cloaking more aggressive.",
                )

                bg_blur_strength = st.slider(
                    "Background blur strength",
                    min_value=2,
                    max_value=20,
                    value=8,
                    step=1,
                    help="Lower values keep more detail; higher values hide surroundings more "
                         "aggressively.",
                )

            # 4) Apply protection action button (outside the expander for visibility)
            apply_clicked = st.button("🛡️ Apply Protection", key="apply_protection", type="primary")

            if apply_clicked:
                if st.session_state.get("image") is None:
                    st.error("No image loaded.")
                else:
                    with st.spinner("Protecting your photo…"):
                        protected = st.session_state["image"]

                        # If "blur everyone except me" is on, that takes precedence
                        if blur_bystanders_toggle and num_faces > 1 and user_face_index is not None:
                            protected = blur_bystanders(protected, keep_index=user_face_index)
                        elif blur_faces_toggle:
                            protected = blur_faces(protected)

                        if cloak_faces_toggle:
                            protected = cloak_faces_adversarial_light(protected,
                                                                      strength=cloak_intensity)

                        if blur_background_toggle:
                            protected = blur_background(protected, strength=bg_blur_strength)

                        child_indices = st.session_state.get("child_face_indices", [])
                        if protect_kids_toggle and child_indices:
                            if kid_mode.startswith("Emoji"):
                                protected = mask_faces_with_emoji(protected, child_indices)
                            else:
                                protected = blur_specific_faces(protected, child_indices)

                        # 🔑 This is what the right column reads
                        st.session_state["protected_img"] = protected  # close card

# ===== RIGHT COLUMN: Image previews =====
with right_col:
    img = st.session_state.get("image")
    protected_img = st.session_state.get("protected_img")

    # Original image view
    if img is not None:
        st.markdown("<span class='pix-pill'>Original view</span>", unsafe_allow_html=True)
        st.markdown("<div class='pix-section-title'>What you see</div>", unsafe_allow_html=True)
        st.image(img, use_container_width=True)
        st.markdown("<div class='pix-caption'>This is how the photo currently looks to you—and to "
                    "AI systems.</div>", unsafe_allow_html=True)

    # Protected image preview
    if protected_img is not None:
        st.markdown("<span class='pix-pill'>Protected view</span>", unsafe_allow_html=True)
        st.markdown("<div class='pix-section-title'>What PixSeal shares</div>",
                    unsafe_allow_html=True)
        st.image(protected_img, use_container_width=True)

        buf = io.BytesIO()
        protected_img.save(buf, format="PNG")

        st.download_button(
            "⬇ Download protected image",
            data=buf.getvalue(),
            file_name="pixseal_protected.png",
            mime="image/png",
            use_container_width=True,
        )

        st.markdown(
            "<div class='pix-caption'>PixSeal blurred faces and/or applied AI-cloaking noise "
            "over face regions to reduce the risk of face recognition and deepfake misuse.</div>",
            unsafe_allow_html=True,
        )

    # If an image is loaded but protections are not applied yet, show a hint
    elif img is not None:
        st.markdown("<div class='pix-card-soft'>", unsafe_allow_html=True)
        st.markdown(
            "<div class='pix-section-title'>Waiting for protection…</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<span class='pix-small-label'>Once you've applied protections, "
            "PixSeal will show the protected version here.</span>",
            unsafe_allow_html=True,
        )
