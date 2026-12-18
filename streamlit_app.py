
import streamlit as st
from pathlib import Path
from datetime import datetime
from textwrap import dedent
import uuid

from app.rag_pipeline import (
    initialize_rag,
    initialize_image_rag,
    initialize_camera_rag,
    ask_question,
)

from app.ai_actions import generate_document_action


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Cora Guide",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. SESSION STATE
# =====================================================

defaults = {
    "rag_data": None,
    "document_name": None,
    "processed_mode": None,
    "chat_history": [],
    "file_history": [],
    "camera_images": [],
    "camera_version": 0,
    "active_action": None,
    "action_result": None,
    "selected_page": "🏠  Home",
    "theme_preference": "System Default",
    "dark_mode": False,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown(dedent("""
<style>

:root {
    --purple: #7137d8;
    --dark-purple: #4d20a7;
    --ink: #17152e;
    --muted: #68647c;
    --border: #e5def4;
    --lavender: #f4f0ff;
    --background: #f8f7fd;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--background) !important;
}

[data-testid="stHeader"] {
    background: rgba(248,247,253,.96) !important;
}

[data-testid="stMain"] .block-container {
    max-width: 1500px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #100d2c,
        #1d1646
    ) !important;
}

[data-testid="stSidebar"] * {
    color: #f7f3ff !important;
}

.sidebar-brand {
    font-size: 1.4rem;
    font-weight: 850;
    color: white;
}

.sidebar-tagline {
    color: #c9c1e7;
    font-size: .8rem;
    margin-bottom: 1rem;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: .45rem;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent !important;
    border-radius: 10px !important;
    padding: .5rem .65rem !important;
    border-left: 3px solid transparent !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(
        90deg,
        #7137d8,
        #47228e
    ) !important;
    border-left-color: #c18bff !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label p,
[data-testid="stSidebar"] [role="radiogroup"] label span {
    color: white !important;
    font-weight: 600 !important;
}

.sidebar-art {
    margin-top: 2.5rem;
    padding: 1rem .4rem;
    text-align: center;
    font-size: 3.5rem;
    line-height: 1.3;
}

.sidebar-caption {
    text-align: center;
    color: #eee8ff;
    font-size: .9rem;
    line-height: 1.5;
}

.sidebar-line {
    width: 42px;
    height: 3px;
    background: #a66bff;
    border-radius: 4px;
    margin: .7rem auto;
}

/* TOP HEADER */


.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: white;
    border: 1px solid #eee9f8;
    border-radius: 15px;
    padding: 1rem 1.25rem;
    margin-top: 1rem;
    margin-bottom: 1rem;
    min-height: 85px;
    height: auto;
    flex-wrap: wrap;
    gap: .75rem;
    overflow: visible;
    box-shadow: 0 3px 14px rgba(48,28,90,.04);
}

.topbar-brand {
    display: flex;
    align-items: center;
    gap: .7rem;
    min-height: 55px;
}

.topbar-logo {
    font-size: 2rem;
    line-height: 1.3;
}

.topbar-name {
    color: #4f23a7;
    font-size: 1.25rem;
    font-weight: 850;
    line-height: 1.4;
}

.topbar-sub {
    color: #716b82;
    font-size: .72rem;
    line-height: 1.5;
}


.topbar-user {
    color: #30294a;
    font-size: .8rem;
    font-weight: 650;
}

/* WELCOME BANNER */

.hero-wrap {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: linear-gradient(
        105deg,
        #fbfaff,
        #f2edff 72%,
        #eae2ff
    );
    border: 1px solid #ece5fa;
    border-radius: 18px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    min-height: 120px;
}

.hero-title {
    color: #19152f;
    font-size: clamp(1.5rem, 2.4vw, 2rem);
    font-weight: 850;
    line-height: 1.2;
    margin-bottom: .4rem;
}

.hero-title span {
    color: #7137d8;
}

.hero-copy {
    color: #4f4a61;
    font-size: .88rem;
    line-height: 1.5;
    max-width: 620px;
}

.hero-mascot {
    font-size: 4rem;
    padding: 0 1rem;
}

/* SECTION HEADINGS */

.panel-heading {
    color: #29145f;
    font-size: 1.15rem;
    font-weight: 800;
    margin-bottom: .5rem;
}

.section-heading {
    color: #201a39;
    font-size: 1.05rem;
    font-weight: 800;
    margin: .8rem 0 .6rem;
}

/* INPUT MODE SELECTOR */

[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] {
    display: flex;
    flex-direction: row;
    gap: .35rem;
    background: #f2effa;
    border-radius: 12px;
    padding: .3rem;
    width: 100%;
}

[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label {
    flex: 1;
    justify-content: center;
    background: transparent !important;
    border-radius: 9px !important;
    padding: .5rem .3rem !important;
}

[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label p,
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label span {
    color: #25213a !important;
    font-size: .82rem !important;
    font-weight: 700 !important;
}

[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(
        100deg,
        #873fe5,
        #6429c8
    ) !important;
}

[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p,
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) span {
    color: white !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: #f8f6ff !important;
    border: 1px solid #e8e0f6 !important;
    border-radius: 14px !important;
    padding: .4rem !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #f8f6ff !important;
    border: 1.5px dashed #a98bdf !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label *,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] small * {
    color: #30294a !important;
    opacity: 1 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #7137d8 !important;
    color: white !important;
    border: 0 !important;
    border-radius: 9px !important;
}

[data-testid="stFileUploaderDropzone"] button * {
    color: white !important;
}

/* BUTTONS */

[data-testid="stMain"] .stButton > button,
[data-testid="stMain"] .stFormSubmitButton > button {
    background: white !important;
    color: #5426a8 !important;
    border: 1px solid #ddd2f2 !important;
    border-radius: 10px !important;
    min-height: 39px;
    font-weight: 700 !important;
}

[data-testid="stMain"] .stButton > button:hover,
[data-testid="stMain"] .stFormSubmitButton > button:hover {
    background: #f0eaff !important;
    border-color: #9d78e1 !important;
}

[data-testid="stMain"] button[kind="primary"] {
    background: linear-gradient(
        100deg,
        #873fe5,
        #6429c8
    ) !important;
    color: white !important;
    border: 0 !important;
}

[data-testid="stMain"] button[kind="primary"] * {
    color: white !important;
}

/* ACTION CARDS */

.action-card {
    display: flex;
    align-items: center;
    gap: .65rem;
    min-height: 78px;
    background: white;
    border: 1px solid #e5def4;
    border-radius: 12px;
    padding: .65rem;
    margin-bottom: .5rem;
}

.action-icon {
    width: 38px;
    height: 38px;
    min-width: 38px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    font-size: 1.25rem;
}

.action-title {
    color: #211a39;
    font-size: .82rem;
    font-weight: 800;
    margin-bottom: .12rem;
}

.action-copy {
    color: #69647a;
    font-size: .68rem;
    line-height: 1.35;
}

/* ASK CORA */

.ask-panel {
    background: white;
    border: 1px solid #e5def4;
    border-radius: 17px;
    box-shadow: 0 4px 16px rgba(48,28,90,.045);
    padding: 1rem;
    min-height: 410px;
}

.ask-heading-row {
    display: flex;
    align-items: center;
    border-bottom: 1px solid #eee9f7;
    padding-bottom: .7rem;
    margin-bottom: .8rem;
}

.ask-title {
    color: #351477;
    font-size: 1.08rem;
    font-weight: 850;
}

.ask-greeting {
    background: #f0edfb;
    border-radius: 13px;
    padding: .85rem;
    color: #30294a;
    font-size: .78rem;
    line-height: 1.5;
    margin: .3rem 0 .8rem;
}

.ask-greeting strong {
    color: #21153f;
}

.ask-check {
    color: #7137d8;
    font-weight: 900;
}


/* ALERTS AND INPUTS */

[data-testid="stAlert"] {
    background: #f0edfb !important;
    border: 1px solid #d9ccef !important;
    border-radius: 12px !important;
    color: #30294a !important;
}

[data-testid="stAlert"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #30294a !important;
    background: transparent !important;
}

[data-testid="stAlert"] svg {
    color: #7137d8 !important;
    fill: #7137d8 !important;
}

/* INPUTS */

[data-testid="stMain"] input,
[data-testid="stMain"] textarea,
[data-testid="stMain"] [data-baseweb="select"] > div {
    background: white !important;
    color: #29213f !important;
    border-color: #ddd3ef !important;
}

[data-testid="stMain"] input::placeholder,
[data-testid="stMain"] textarea::placeholder {
    color: #827b91 !important;
    opacity: 1 !important;
}

/* CHAT */

[data-testid="stChatMessage"] {
    background: #faf9ff !important;
    border: 1px solid #e9e2f5 !important;
    border-radius: 12px !important;
}

[data-testid="stChatMessage"] p {
    color: #30294a !important;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #29145f !important;
    opacity: 1 !important;
}

/* ABOUT PAGE - TECHNOLOGIES AND CAPABILITIES */

[data-testid="stMain"] ul li,
[data-testid="stMain"] ol li,
[data-testid="stMain"] ul li p,
[data-testid="stMain"] ol li p {
    color: #30294a !important;
    opacity: 1 !important;
}

/* ABOUT PAGE - DESCRIPTION AND SECTION HEADINGS */

[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h4,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong {
    color: #30294a !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #30294a !important;
}

[data-testid="stMain"] li::marker {
    color: #7137d8 !important;
}

[data-testid="stMain"] hr {
    border-color: #e7e0f2 !important;
}

footer {
    visibility: hidden;
}

/* RESPONSIVE LAYOUT */

@media (max-width: 900px) {
    [data-testid="stMain"] .block-container {
        padding-left: .8rem;
        padding-right: .8rem;
    }

    .hero-mascot {
        display: none;
    }

    .topbar {
        align-items: flex-start;
    }

    .topbar-user {
        width: 100%;
        text-align: left;
    }
}

</style>
"""), unsafe_allow_html=True)


# =====================================================
# DARK THEME STYLING
# =====================================================

configured_theme = st.get_option("theme.base")

use_dark_theme = (
    st.session_state.dark_mode
    if st.session_state.theme_preference == "Manual"
    else configured_theme == "dark"
)

if use_dark_theme:

    st.markdown("""
    <style>

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: #17152e !important;
    }

    [data-testid="stHeader"] {
        background: #17152e !important;
    }

    [data-testid="stMain"] .block-container {
        background: #17152e !important;
    }

    .topbar,
    .action-card,
    .ask-panel,
    [data-testid="stContainer"] {
        background: #26223f !important;
        border-color: #40365e !important;
    }

    .topbar-name,
    .topbar-sub,
    .topbar-user,
    .action-title,
    .action-copy,
    .ask-title,
    .ask-greeting,
    [data-testid="stMain"] p,
    [data-testid="stMain"] li,
    [data-testid="stMain"] label {
        color: #eee8ff !important;
        opacity: 1 !important;
    }

    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4 {
        color: #d8c5ff !important;
    }

    .hero-wrap {
        background: linear-gradient(
            105deg,
            #292344,
            #35275c
        ) !important;
        border-color: #49366f !important;
    }

    .hero-title,
    .hero-copy {
        color: #eee8ff !important;
    }

    .hero-title span {
        color: #c7a5ff !important;
    }

    .ask-greeting {
        background: #352d50 !important;
    }

    [data-testid="stAlert"] {
        background: #302747 !important;
        border-color: #51416f !important;
    }

    [data-testid="stAlert"] * {
        color: #eee8ff !important;
    }

    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-baseweb="select"] > div {
        background: #26223f !important;
        color: #eee8ff !important;
        border-color: #51416f !important;
    }

    [data-testid="stMain"] input::placeholder,
    [data-testid="stMain"] textarea::placeholder {
        color: #b7a9d3 !important;
    }

    [data-testid="stMain"] .stButton > button,
    [data-testid="stMain"] .stFormSubmitButton > button {
        background: #35275c !important;
        color: #ffffff !important;
        border-color: #7352aa !important;
    }

    [data-testid="stChatMessage"] {
        background: #26223f !important;
        border-color: #40365e !important;
    }

    [data-testid="stChatMessage"] p {
        color: #eee8ff !important;
    }

    [data-testid="stFileUploader"],
    [data-testid="stFileUploaderDropzone"] {
        background: #26223f !important;
        border-color: #51416f !important;
    }

    [data-testid="stFileUploader"] * {
        color: #eee8ff !important;
    }

    </style>
    """, unsafe_allow_html=True)



# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def save_uploaded_file(uploaded_file):

    safe_name = Path(uploaded_file.name).name

    file_path = UPLOAD_DIR / (
        f"{uuid.uuid4().hex}_{safe_name}"
    )

    file_path.write_bytes(uploaded_file.getvalue())

    return str(file_path)


def load_processed_data(rag_data, name, mode):

    st.session_state.rag_data = rag_data
    st.session_state.document_name = name
    st.session_state.processed_mode = mode
    st.session_state.chat_history = []
    st.session_state.active_action = None
    st.session_state.action_result = None

    st.session_state.file_history.append({
        "name": name,
        "mode": mode,
        "date": datetime.now().strftime(
            "%d %b %Y, %I:%M %p"
        ),
        "status": "Processed"
    })


def render_chat_history():

    for item in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(item["question"])

        with st.chat_message("assistant"):
            st.markdown(item["answer"])


def process_question(question):

    answer = ask_question(
        question,
        st.session_state.rag_data
    )

    st.session_state.chat_history.append({
        "question": question,
        "answer": answer
    })


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        dedent("""
        <div class="sidebar-brand">📚 Cora Guide</div>
        """),
        unsafe_allow_html=True
    )

    st.markdown(
        dedent("""
        <div class="sidebar-tagline">
            Your AI Document Assistant
        </div>
        """),
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠  Home",
            "💬  Chat",
            "📁  My Files",
            "◷  History",
            "⚙️  Settings",
            "ⓘ  About"
        ],
        key="selected_page",
        label_visibility="collapsed"
    )

    page = page.split("  ", 1)[-1]

    st.markdown(
        dedent("""
        <div class="sidebar-art">
            🎓<br/>📚
        </div>

        <div class="sidebar-caption">
            Your Personalized<br/>
            Document &amp; Notes<br/>
            Assistant
        </div>

        <div class="sidebar-line"></div>
        """),
        unsafe_allow_html=True
    )


# =====================================================
# 6. TOP HEADER
# =====================================================


st.html(
    dedent("""
    <div class="topbar">

        <div class="topbar-brand">

            <div class="topbar-logo">📖</div>

            <div>
                <div class="topbar-name">
                    Cora Guide
                </div>

                <div class="topbar-sub">
                    AI-Powered Document &amp; Notes Assistant
                </div>
            </div>

        </div>

        <div class="topbar-user">
            🌙 &nbsp; 👤 &nbsp; Vaibhav Mishra
        </div>

    </div>
    """)
)



# =====================================================
# 7. HOME PAGE
# =====================================================

if page == "Home":

    # WELCOME BANNER

    st.html(
        dedent("""
        <div class="hero-wrap">

            <div>

                <div class="hero-title">
                    Welcome to
                    <span>Cora Guide</span> 👋
                </div>

                <div class="hero-copy">
                    Upload your study material, capture notes,
                    and get instant summaries, questions,
                    explanations and more — all in one place.
                </div>

            </div>

            <div class="hero-mascot">
                🤖
            </div>

        </div>
        """)
    )

    left, right = st.columns(
        [1.68, 1],
        gap="medium"
    )


    # =================================================
    # LEFT: UPLOAD YOUR CONTENT
    # =================================================

    with left:

        st.markdown(
            '<div class="panel-heading">'
            'Upload Your Content</div>',
            unsafe_allow_html=True
        )

        upload_mode = st.radio(
            "Input type",
            [
                "📄 Document (PDF/DOCX)",
                "▧ Image",
                "📷 Camera"
            ],
            horizontal=True,
            key="upload_mode",
            label_visibility="collapsed"
        )


        # DOCUMENT MODE

        if upload_mode.startswith("📄"):

            uploaded_file = st.file_uploader(
                "Upload your PDF or DOCX",
                type=["pdf", "docx"],
                key="document_upload"
            )

            st.caption(
                "200MB per file • PDF, DOCX"
            )

            if uploaded_file:

                st.caption(
                    f"Selected: {uploaded_file.name}"
                )

                if st.button(
                    "⚡ Process Document",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        file_path = save_uploaded_file(
                            uploaded_file
                        )

                        with st.spinner(
                            "Reading and processing your document..."
                        ):

                            rag_data = initialize_rag(
                                file_path
                            )

                        load_processed_data(
                            rag_data,
                            uploaded_file.name,
                            "Document"
                        )

                        st.success(
                            "Document processed successfully!"
                        )

                    except Exception as error:

                        st.error(
                            f"Document processing failed: {error}"
                        )


        # IMAGE MODE

        elif upload_mode.startswith("▧"):

            uploaded_image = st.file_uploader(
                "Upload an image",
                type=["jpg", "jpeg", "png"],
                key="image_upload"
            )

            if uploaded_image:

                st.image(
                    uploaded_image,
                    caption="Selected Image",
                    use_container_width=True
                )

                if st.button(
                    "⚡ Process Image",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        file_path = save_uploaded_file(
                            uploaded_image
                        )

                        with st.spinner(
                            "Extracting text from your image..."
                        ):

                            rag_data = initialize_image_rag(
                                file_path
                            )

                        load_processed_data(
                            rag_data,
                            uploaded_image.name,
                            "Image"
                        )

                        st.success(
                            "Image processed successfully!"
                        )

                    except Exception as error:

                        st.error(
                            f"Image processing failed: {error}"
                        )


        # CAMERA MODE

        else:

            st.caption(
                "Capture pages from your notes or textbook."
            )

            camera_photo = st.camera_input(
                "Take a picture",
                key=(
                    f"camera_"
                    f"{st.session_state.camera_version}"
                )
            )

            if camera_photo is not None:

                if st.button(
                    "＋ Add captured page",
                    use_container_width=True
                ):

                    st.session_state.camera_images.append(
                        camera_photo.getvalue()
                    )

                    st.session_state.camera_version += 1

                    st.rerun()


            if st.session_state.camera_images:

                st.caption(
                    f"{len(st.session_state.camera_images)} "
                    "page(s) captured"
                )

                preview_cols = st.columns(
                    min(4, len(st.session_state.camera_images))
                )

                for index, image_bytes in enumerate(
                    st.session_state.camera_images
                ):

                    with preview_cols[
                        index % len(preview_cols)
                    ]:

                        st.image(
                            image_bytes,
                            caption=f"Page {index + 1}",
                            use_container_width=True
                        )


                clear_col, process_col = st.columns(2)

                with clear_col:

                    if st.button(
                        "Clear photos",
                        use_container_width=True
                    ):

                        st.session_state.camera_images = []

                        st.session_state.camera_version += 1

                        st.rerun()


                with process_col:

                    if st.button(
                        "Process all pages",
                        type="primary",
                        use_container_width=True
                    ):

                        try:

                            image_paths = []

                            for index, image_bytes in enumerate(
                                st.session_state.camera_images,
                                start=1
                            ):

                                path = (
                                    UPLOAD_DIR /
                                    f"{uuid.uuid4().hex}_page_{index}.jpg"
                                )

                                path.write_bytes(image_bytes)

                                image_paths.append(str(path))


                            with st.spinner(
                                "Processing all captured pages..."
                            ):

                                rag_data = initialize_camera_rag(
                                    image_paths
                                )


                            page_count = len(image_paths)

                            load_processed_data(
                                rag_data,
                                f"{page_count} captured pages",
                                "Camera"
                            )

                            st.session_state.camera_images = []
                            st.session_state.camera_version += 1

                            st.success(
                                "All captured pages processed!"
                            )

                            st.rerun()

                        except Exception as error:

                            st.error(
                                f"Camera processing failed: {error}"
                            )


        # CURRENT FILE

        if st.session_state.rag_data is not None:

            st.caption(
                f"Currently loaded: "
                f"{st.session_state.document_name}"
            )

    # =================================================
    # AI ACTIONS
    # =================================================

    st.markdown(
        dedent("""
        <div class="section-heading">
            ⚡ What would you like to do?
        </div>
        """),
        unsafe_allow_html=True
    )

    actions = [
        (
            "📝",
            "Summarize",
            "Get a concise summary of the uploaded content",
            "#f0e8ff"
        ),
        (
            "💡",
            "Explain Concept",
            "Get simple, easy-to-understand explanations",
            "#e9fbf5"
        ),
        (
            "☷",
            "Key Points",
            "Extract important concepts and takeaways",
            "#eaf4ff"
        ),
        (
            "☑️",
            "Create Notes",
            "Convert content into clean, structured notes",
            "#edf2ff"
        ),
        (
            "❔",
            "Generate Questions",
            "Create practice questions (MCQs / Short / Long)",
            "#f5efff"
        ),
        (
            "🗂️",
            "Flashcards",
            "Generate quick revision flashcards",
            "#fff0f6"
        )
    ]

    action_columns = st.columns(3, gap="small")

    for index, (
        icon,
        title,
        description,
        color
    ) in enumerate(actions):

        with action_columns[index % 3]:

            st.html(
                dedent(f"""
                <div class="action-card">

                    <div class="action-icon"
                         style="background:{color};">
                        {icon}
                    </div>

                    <div>

                        <div class="action-title">
                            {title}
                        </div>

                        <div class="action-copy">
                            {description}
                        </div>

                    </div>

                </div>
                """)
            )

            if st.button(
                title,
                key=f"action_{index}",
                use_container_width=True
            ):

                st.session_state.active_action = title
                st.session_state.action_result = None

                st.rerun()


    # =================================================
    # RIGHT: ASK CORA
    # =================================================

    with right:

        st.html(
            dedent("""
            <div class="ask-panel">

                <div class="ask-heading-row">

                    <div class="ask-title">
                        💬 Ask Cora
                    </div>

                </div>

                <div class="ask-greeting">

                    <strong>
                        Hi! I'm Cora Guide 👋
                    </strong>

                    <br/>

                    I can help you with:

                    <br/><br/>

                    <span class="ask-check">✓</span>
                    &nbsp; Summarizing your files

                    <br/>

                    <span class="ask-check">✓</span>
                    &nbsp; Generating questions

                    <br/>

                    <span class="ask-check">✓</span>
                    &nbsp; Creating study notes

                    <br/>

                    <span class="ask-check">✓</span>
                    &nbsp; Explaining concepts

                    <br/>

                    <span class="ask-check">✓</span>
                    &nbsp; And much more!

                    <br/><br/>

                    Upload a file or choose an option
                    to get started.

                </div>

            </div>
            """)
        )


        if st.session_state.rag_data is not None:

            if st.button(
                "＋ New Chat",
                key="home_new_chat",
                use_container_width=True
            ):

                st.session_state.chat_history = []

                st.rerun()


            chat_area = st.container(
                height=220,
                border=False
            )

            with chat_area:
                render_chat_history()


            with st.form(
                "home_chat_form",
                clear_on_submit=True
            ):

                question = st.text_input(
                    "Ask Cora",
                    placeholder="Ask a question about your content...",
                    label_visibility="collapsed"
                )

                submitted = st.form_submit_button(
                    "➤ Send",
                    type="primary",
                    use_container_width=True
                )


            if submitted and question.strip():

                try:

                    with st.spinner("Cora is thinking..."):

                        process_question(question.strip())

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Unable to answer: {error}"
                    )

        else:

            st.caption(
                "Your conversation will appear here "
                "after you process a file."
            )


    # =================================================
    # AI ACTION RESULTS
    # =================================================

    if st.session_state.active_action:

        st.divider()

        action = st.session_state.active_action

        st.subheader(f"✨ {action}")


        if st.session_state.rag_data is None:

            st.info(
                "Upload and process a document, image "
                "or camera pages first."
            )

        else:

            extra = ""

            if action == "Generate Questions":

                extra = st.selectbox(
                    "Choose question type",
                    [
                        "Multiple Choice Questions (MCQs)",
                        "Short-answer questions",
                        "Long-answer questions"
                    ],
                    key="question_type"
                )


            elif action == "Explain Concept":

                extra = st.text_input(
                    "Which concept would you like explained?",
                    key="explain_concept"
                )


            run_col, close_col = st.columns(2)

            with run_col:

                run_action = st.button(
                    "Generate",
                    type="primary",
                    use_container_width=True
                )

            with close_col:

                close_action = st.button(
                    "Close",
                    use_container_width=True
                )


            if close_action:

                st.session_state.active_action = None
                st.session_state.action_result = None

                st.rerun()


            if run_action:

                if (
                    action == "Explain Concept"
                    and not extra.strip()
                ):

                    st.warning(
                        "Please enter a concept."
                    )

                else:

                    try:

                        with st.spinner(
                            f"Cora is preparing {action.lower()}..."
                        ):

                            result = generate_document_action(
                                action,
                                st.session_state.rag_data,
                                extra
                            )

                        st.session_state.action_result = result

                    except Exception as error:

                        st.error(
                            f"Unable to generate result: {error}"
                        )


            # DISPLAY SAVED RESULT

            if st.session_state.action_result is not None:

                st.markdown("### Result")

                st.markdown(
                    st.session_state.action_result
                )


# =====================================================
# 8. CHAT PAGE
# =====================================================

# =====================================================
# 8. CHAT PAGE
# =====================================================

elif page == "Chat":

    st.title("💬 Chat with Cora")

    if st.session_state.rag_data is None:

        st.info(
            "Upload and process a file from Home first."
        )

    else:

        render_chat_history()

        with st.form(
            "chat_page_form",
            clear_on_submit=True
        ):

            question = st.text_input(
                "Ask Cora anything about your content..."
            )

            submitted = st.form_submit_button(
                "Send message",
                type="primary"
            )


        if submitted and question.strip():

            try:

                with st.spinner("Cora is thinking..."):

                    process_question(question.strip())

                st.rerun()

            except Exception as error:

                st.error(
                    f"Unable to answer: {error}"
                )


# =====================================================
# 9. MY FILES PAGE
# =====================================================

elif page == "My Files":

    st.title("📁 My Files")

    st.caption(
        "Files processed during this Streamlit session."
    )

    if not st.session_state.file_history:

        st.info("No files processed yet.")

    else:

        for file_item in reversed(
            st.session_state.file_history
        ):

            with st.container(border=True):

                st.markdown(
                    f"**{file_item['name']}**"
                )

                st.caption(
                    f"{file_item['mode']} · "
                    f"{file_item['date']} · "
                    f"{file_item['status']}"
                )

                if (
                    file_item["name"]
                    == st.session_state.document_name
                ):

                    st.success("Currently loaded")


# =====================================================
# 10. HISTORY PAGE
# =====================================================

elif page == "History":

    st.title("◷ Chat History")

    if not st.session_state.chat_history:

        st.info("No conversations yet.")

    else:

        render_chat_history()

        if st.button("Clear chat history"):

            st.session_state.chat_history = []

            st.rerun()


# =====================================================
# 11. SETTINGS PAGE
# =====================================================

elif page == "Settings":

    st.title("⚙️ Settings")

    st.caption(
        "Manage your current Cora Guide session."
    )

    if st.button("Clear chat history"):

        st.session_state.chat_history = []

        st.success("Chat history cleared.")


    if st.button("Clear current document"):

        st.session_state.rag_data = None
        st.session_state.document_name = None
        st.session_state.processed_mode = None
        st.session_state.chat_history = []
        st.session_state.active_action = None
        st.session_state.action_result = None

        st.success("Current document cleared.")


    if st.button("Clear camera photos"):

        st.session_state.camera_images = []

        st.session_state.camera_version += 1

        st.success("Camera photos cleared.")


# =====================================================
# 12. ABOUT PAGE
# =====================================================

elif page == "About":

    st.title("📚 About Cora Guide")

    st.markdown("""
    ### AI-Powered Document & Notes Assistant

    Cora Guide helps users understand documents
    and study material using artificial intelligence.

    **Technologies**

    - Python and Streamlit
    - Google Gemini
    - Sentence Transformers and FAISS
    - EasyOCR and OpenCV
    - PyMuPDF and python-docx

    **Capabilities**

    - PDF and DOCX question answering
    - Image text extraction
    - Multi-page camera capture
    - Summaries and study questions
    - Structured notes
    - Key point extraction
    - Concept explanations
    - Flashcards
    """)


# =====================================================
# 13. FOOTER
# =====================================================

st.markdown(
    """
    <div style="
        text-align:center;
        color:#8a849b;
        font-size:.72rem;
        padding:1.2rem 0 .3rem;
    ">
        Cora Guide · AI-Powered Document &amp; Notes Assistant
    </div>
    """,
    unsafe_allow_html=True
)
