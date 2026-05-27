"""
RCOEM AI ChatBot - Streamlit Frontend
This file implements a beautiful, responsive, RCOEM-branded web interface
with dark-mode aesthetics, custom CSS, interactive sidebar controls,
quick-click FAQs, speech synthesis, and PDF document RAG uploads.
"""

import os
import streamlit as st
from chatbot_backend import RCOEMChatbotBackend
from gtts import gTTS
import io

# 1. Page Configuration and Styling
st.set_page_config(
    page_title="RCOEM AI ChatBot",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom RCOEM Gold and Navy CSS Injection
custom_css = """
<style>
    /* Import modern Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Global App Background */
    .stApp {
        background-color: #0d1222;
        color: #e2e8f0;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #070a14 !important;
        border-right: 1px solid #1e293b;
        width: 320px !important;
    }
    
    /* Header/Title Styles */
    .main-title {
        font-weight: 800;
        font-size: 2.8rem;
        background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        text-shadow: 0px 4px 10px rgba(255, 215, 0, 0.15);
    }
    
    .subtitle {
        font-size: 1.05rem;
        color: #94a3b8;
        margin-top: 0px;
        margin-bottom: 30px;
    }
    
    /* Source Pill Badges styling */
    .source-badge {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2.5px 8px;
        border-radius: 20px;
        display: inline-block;
        margin-top: 5px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .badge-faq {
        background-color: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.3);
    }
    .badge-llm {
        background-color: rgba(59, 130, 246, 0.15);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }
    .badge-pdf {
        background-color: rgba(168, 85, 247, 0.15);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.3);
    }
    .badge-fallback {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    
    /* Chat history message container styling overrides */
    div[data-testid="stChatMessage"] {
        background-color: #151e33;
        border-radius: 12px;
        border: 1px solid #1e293b;
        margin-bottom: 12px;
        padding: 15px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stChatMessage"]:hover {
        transform: translateY(-2px);
        box-shadow: 0px 4px 15px rgba(0, 0, 0, 0.2);
    }
    div[data-testid="stChatMessageContent"] {
        color: #f1f5f9 !important;
    }
    
    /* Branding card in sidebar */
    .brand-card {
        background: linear-gradient(135deg, #002D62 0%, #001f44 100%);
        border: 1px solid #ffda0866;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        margin-bottom: 20px;
        box-shadow: 0px 4px 10px rgba(0, 45, 98, 0.5);
    }
    
    .brand-title {
        color: #FFD700;
        font-weight: 700;
        font-size: 1.15rem;
        margin-bottom: 5px;
    }
    
    .brand-subtitle {
        color: #ffffff;
        font-size: 0.82rem;
        opacity: 0.85;
    }
    
    /* Pulsing Active Badge */
    .status-indicator {
        display: inline-flex;
        align-items: center;
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 5px;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 8px;
    }
    .status-green {
        background-color: #22c55e;
        box-shadow: 0 0 8px #22c55e;
        animation: pulse 2s infinite;
    }
    .status-orange {
        background-color: #f97316;
        box-shadow: 0 0 8px #f97316;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { transform: scale(0.95); opacity: 0.8; }
        50% { transform: scale(1.1); opacity: 1; }
        100% { transform: scale(0.95); opacity: 0.8; }
    }
    
    /* Custom buttons */
    .stButton>button {
        background-color: #1e293b !important;
        color: #f1f5f9 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        transition: all 0.2s ease;
        font-weight: 600 !important;
    }
    .stButton>button:hover {
        background-color: #FFD700 !important;
        color: #0d1222 !important;
        border-color: #FFD700 !important;
        transform: scale(1.02);
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# 2. Cache Loader for Chatbot Backend
@st.cache_resource(show_spinner="Initializing RCOEM AI Engine & Vector Models...")
def load_chatbot_backend():
    # Cache ensures the models are loaded exactly once into RAM
    return RCOEMChatbotBackend(
        model_dir="model/fine_tuned_distilgpt2",
        base_model_name="distilgpt2",
        faq_path="dataset/rcoem_faq.json"
    )

# Load the backend
backend = load_chatbot_backend()

# 3. Handle Voice Synthesis (gTTS)
def speak_text(text):
    """Generates an in-memory MP3 file of the text and returns audio bytes."""
    try:
        # Filter out markdown-style links or special badges before speaking
        cleaned_text = text.replace("**", "").replace("Based on your uploaded document:", "")
        tts = gTTS(text=cleaned_text[:300], lang='en', tld='co.in', slow=False) # Speech capped at 300 chars for speed
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp.read()
    except Exception as e:
        print(f"TTS Error: {e}")
        return None

# 4. Initialize Session States (History and Memory)
if "messages" not in st.session_state:
    # Initial greeting
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Welcome to **RCOEM AI ChatBot**! 🏫\n\nI can help you with anything related to **Shri Ramdeobaba College of Engineering and Management (Ramdeobaba University)**. Ask me about departments, admission procedures, campus facilities, clubs, fests, hostels, or placements!\n\n*Tip: You can also upload a PDF syllabus or document in the sidebar to ask questions directly from it!*",
            "source": "greeting"
        }
    ]

if "faq_clicked" not in st.session_state:
    st.session_state.faq_clicked = None

# 5. Sidebar Layout & Controls
with st.sidebar:
    # Branding Card
    st.markdown(
        """
        <div class="brand-card">
            <div class="brand-title">RAMDEOBABA UNIVERSITY</div>
            <div class="brand-subtitle">RCOEM, Nagpur</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Model Status Indicator
    if backend.is_fine_tuned:
        st.markdown(
            """
            <div class="status-indicator">
                <span class="status-dot status-green"></span>
                <span>Active: Fine-Tuned Model</span>
            </div>
            """, 
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div class="status-indicator">
                <span class="status-dot status-orange"></span>
                <span>Active: Base Model (Pre-Train)</span>
            </div>
            """, 
            unsafe_allow_html=True
        )
        st.caption("ℹ️ To activate custom fine-tuning weights, run the training script: `python training/train.py`.")

    st.markdown("---")

    # Interactive FAQ Accordion
    st.markdown("### 💡 Quick Queries")
    popular_questions = [
        "What branches are available in RCOEM?",
        "What is the average package for placements?",
        "What is the highest placement package offered?",
        "How can I get admission to B.Tech?",
        "Is there a hostel facility at RCOEM?",
        "What is the attendance policy?",
        "What is the name of the annual cultural festival?"
    ]
    
    for idx, q in enumerate(popular_questions):
        if st.button(q, key=f"faq_btn_{idx}", use_container_width=True):
            st.session_state.faq_clicked = q

    st.markdown("---")

    # Advanced Model Settings Accordion
    with st.expander("⚙️ Tuning Parameters", expanded=False):
        similarity_threshold = st.slider(
            "Semantic Threshold", 
            min_value=0.50, 
            max_value=0.90, 
            value=0.72, 
            step=0.02,
            help="Higher values force strict directory lookups. Lower values allow broader matching."
        )
        
        temperature = st.slider(
            "Creativity (Temperature)", 
            min_value=0.1, 
            max_value=1.2, 
            value=0.7, 
            step=0.05,
            help="Higher values make AI generation more diverse, lower values make it more focused."
        )
        
        max_tokens = st.slider(
            "Max Response Length", 
            min_value=30, 
            max_value=150, 
            value=80, 
            step=10,
            help="Limits the maximum word tokens generated by the AI model."
        )

    # Voice Settings
    enable_voice = st.checkbox("🔊 Enable Voice Output (TTS)", value=False, help="Uses Speech Synthesis to talk back.")

    # PDF RAG Upload (Bonus)
    st.markdown("### 📁 Custom Document (RAG)")
    uploaded_pdf = st.file_uploader(
        "Upload college PDF (Syllabus, Guide, or Circular)", 
        type=["pdf"],
        help="Upload a PDF file to momentarily add it to the chatbot's vector knowledge base!"
    )
    
    if uploaded_pdf is not None:
        # Cache file check in session state to avoid re-encoding on every action
        if "loaded_pdf_name" not in st.session_state or st.session_state.loaded_pdf_name != uploaded_pdf.name:
            with st.spinner("Processing PDF text chunks and indexing..."):
                success, msg = backend.add_pdf_knowledge(uploaded_pdf)
                if success:
                    st.success(msg)
                    st.session_state.loaded_pdf_name = uploaded_pdf.name
                else:
                    st.error(msg)
                    
        # Button to clear PDF
        if st.button("Reset Custom Knowledge", use_container_width=True):
            backend.clear_pdf_knowledge()
            if "loaded_pdf_name" in st.session_state:
                del st.session_state.loaded_pdf_name
            st.info("PDF knowledge store cleared.")
            st.rerun()

    st.markdown("---")
    
    # Reset Chat History Button
    if st.button("🧹 Clear Conversation", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Chat history cleared. How can I help you today regarding RCOEM?",
                "source": "greeting"
            }
        ]
        st.session_state.faq_clicked = None
        st.rerun()

    # Information Footer
    st.caption("Designed for RCOEM Mini-Projects & Hackathons. Built using Python, Streamlit, PyTorch, & Hugging Face.")

# 6. Main Chat Area Setup
st.markdown('<h1 class="main-title">🏫 RCOEM AI ChatBot</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Your intelligent, zero-hallucination interactive assistant for college guides, placements, and campus life</p>', unsafe_allow_html=True)

# Render Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="👨‍🎓" if message["role"] == "user" else "🏛️"):
        st.markdown(message["content"])
        # Display custom styled pill badge for answer source
        if "source" in message and message["source"] != "greeting":
            source = message["source"]
            if source == "semantic_faq":
                st.markdown('<span class="source-badge badge-faq">Verified FAQ Directory</span>', unsafe_allow_html=True)
            elif source in ["fine_tuned_llm", "base_llm"]:
                label = "AI Generative Model (Fine-Tuned)" if source == "fine_tuned_llm" else "AI Generative Model (Base)"
                st.markdown(f'<span class="source-badge badge-llm">{label}</span>', unsafe_allow_html=True)
            elif source == "pdf_retrieval":
                st.markdown('<span class="source-badge badge-pdf">Uploaded Document RAG</span>', unsafe_allow_html=True)
            elif source == "fallback":
                st.markdown('<span class="source-badge badge-fallback">System Fallback Warning</span>', unsafe_allow_html=True)

# 7. Response Processing Logic
user_query = None

# If a popular FAQ button was clicked, trigger it as a user query
if st.session_state.faq_clicked:
    user_query = st.session_state.faq_clicked
    # Reset clicked state immediately
    st.session_state.faq_clicked = None
else:
    # Accept standard user chat input
    user_query = st.chat_input("Ask a question about RCOEM (e.g. What is Aaruni? or Where is the placement cell?)...")

# If we have a query, execute the hybrid inference pipeline
if user_query:
    # 1. Add and display user query
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="👨‍🎓"):
        st.markdown(user_query)

    # 2. Get chatbot response
    with st.chat_message("assistant", avatar="🏛️"):
        response_placeholder = st.empty()
        
        # Display pulsing loading spinner
        with st.spinner("Analyzing knowledge base & generating response..."):
            # Format history for model memory: pairs of (user_message, assistant_message)
            history_pairs = []
            history_list = st.session_state.messages[:-1] # Remove the current query we just added
            
            # Reconstruct list of (Q, A) pairs
            for idx in range(1, len(history_list), 2):
                if idx < len(history_list):
                    q = history_list[idx-1]["content"]
                    a = history_list[idx]["content"]
                    history_pairs.append((q, a))
            
            # Setup generation parameters
            generative_params = {
                "temperature": temperature,
                "top_p": 0.9,
                "max_new_tokens": max_tokens
            }
            
            # Retrieve answer from hybrid backend
            result = backend.get_response(
                query=user_query,
                history=history_pairs,
                threshold=similarity_threshold,
                use_generative=True,
                generative_params=generative_params
            )
            
            answer = result["answer"]
            source = result["source"]
            
            # Render response content
            response_placeholder.markdown(answer)
            
            # Display source tag
            if source == "semantic_faq":
                st.markdown('<span class="source-badge badge-faq">Verified FAQ Directory</span>', unsafe_allow_html=True)
            elif source in ["fine_tuned_llm", "base_llm"]:
                label = "AI Generative Model (Fine-Tuned)" if source == "fine_tuned_llm" else "AI Generative Model (Base)"
                st.markdown(f'<span class="source-badge badge-llm">{label}</span>', unsafe_allow_html=True)
            elif source == "pdf_retrieval":
                st.markdown('<span class="source-badge badge-pdf">Uploaded Document RAG</span>', unsafe_allow_html=True)
            elif source == "fallback":
                st.markdown('<span class="source-badge badge-fallback">System Fallback Warning</span>', unsafe_allow_html=True)

            # Generate Voice (Bonus)
            if enable_voice:
                audio_bytes = speak_text(answer)
                if audio_bytes:
                    st.audio(audio_bytes, format="audio/mp3")

        # 3. Store response in session state
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "source": source
        })
        
        # Trigger page rerun if triggered by quick FAQ button to flush streamlit rendering queue
        st.rerun()
