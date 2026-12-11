
import streamlit as st
import numpy as np
import traceback

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CVSM - Vocal Similarity",
    page_icon="🎵",
    layout="centered"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #ffffff;
    }

    .main-title {
        font-size: 36px;
        font-weight: 700;
        color: #252b42;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 16px;
        color: #777777;
        text-align: center;
        margin-bottom: 30px;
    }

    h2 {
        color: #30344a;
    }

    .stButton > button {
        background-color: #ff0000;
        color: white;
        border: 2px solid #ff7777;
        border-radius: 10px;
        padding: 10px 25px;
        font-size: 16px;
        font-weight: 600;
        height: 50px;
    }

    .stButton > button:hover {
        background-color: #cc0000;
        color: white;
        border: 2px solid #ff7777;
    }

    .result-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin-top: 20px;
    }

    .similarity-value {
        font-size: 40px;
        font-weight: bold;
        color: #6254a6;
    }

    .footer {
        text-align: center;
        color: #999999;
        font-size: 13px;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🎵 CVSM</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Contrastive Vocal Similarity Modeling'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.write("Upload two songs to compare their vocal similarity.")

# --------------------------------------------------
# SONG UPLOAD
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    st.subheader("🎤 Song A")

    song_a = st.file_uploader(
        "Upload Song A",
        type=["mp3", "wav", "flac"],
        key="song_a"
    )

with col2:
    st.subheader("🎤 Song B")

    song_b = st.file_uploader(
        "Upload Song B",
        type=["mp3", "wav", "flac"],
        key="song_b"
    )

# --------------------------------------------------
# AUDIO PREVIEW
# --------------------------------------------------

if song_a is not None:
    st.markdown("## 🎵 Preview Song A")
    st.audio(song_a)

if song_b is not None:
    st.markdown("## 🎵 Preview Song B")
    st.audio(song_b)

st.divider()

# --------------------------------------------------
# LOAD CVSM BACKEND LAZILY
# --------------------------------------------------

@st.cache_resource
def load_cvsm():
    from cvsm_backend import CVSMBackend
    return CVSMBackend()

# --------------------------------------------------
# SIMILARITY ANALYSIS
# --------------------------------------------------

if st.button("Calculate Similarity", use_container_width=False):

    if song_a is None or song_b is None:

        st.warning("Please upload both Song A and Song B.")

    else:

        with st.spinner("Analyzing vocal similarity..."):

            try:

                backend = load_cvsm()

                similarity = backend.compare(
                    song_a,
                    song_a.name,
                    song_b,
                    song_b.name
                )

                # Handle NumPy output
                if isinstance(similarity, np.ndarray):
                    similarity = float(np.squeeze(similarity))

                similarity = float(similarity)

                st.markdown(
                    f"""
                    <div class="result-box">
                        <h3>Vocal Similarity Result</h3>
                        <div class="similarity-value">
                            {similarity:.4f}
                        </div>
                        <p>Cosine Similarity Score</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.success(
                    "Similarity analysis completed successfully."
                )

                st.write("### Compared Songs")

                result_col1, result_col2 = st.columns(2)

                with result_col1:
                    st.info(f"**Song A:** {song_a.name}")

                with result_col2:
                    st.info(f"**Song B:** {song_b.name}")

                st.caption(
                    "A higher cosine similarity score indicates more "
                    "similar CVSM vocal embeddings. This score is not "
                    "a probability that both songs have the same singer."
                )

            except Exception as e:

                # Display exact exception
                st.error(
                    f"Analysis failed: {type(e).__name__}: {e}"
                )

                # Display complete traceback in application
                st.subheader("Error Details")

                error_details = traceback.format_exc()

                st.code(
                    error_details,
                    language="text"
                )

                # Also print traceback in terminal
                traceback.print_exc()

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        CVSM | Contrastive Vocal Similarity Modeling<br>
        AI-Based Vocal Representation Learning
    </div>
    """,
    unsafe_allow_html=True
)
