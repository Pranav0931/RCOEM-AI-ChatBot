# 🏫 RCOEM AI ChatBot

A complete, beginner-friendly, and lightweight AI Chatbot designed specifically for **Shri Ramdeobaba College of Engineering and Management (RCOEM / Ramdeobaba University, Nagpur)**. 

This project combines two powerful artificial intelligence techniques to deliver a **reliable, zero-hallucination, and conversationally rich user experience**:
1. **Embedding-based Semantic FAQ Search (RAG)**: Uses vector similarities to match user queries with official college directories, guaranteeing 100% accurate factual responses for questions about courses, admissions, and placements.
2. **Fine-Tuned Generative LLM (Causal Language Model)**: Fine-tunes a lightweight model (`distilgpt2`) to answer general student inquiries naturally and politely with conversational history/memory.

---

## 🚀 Key Features

* **🎓 RCOEM Branding**: Custom-designed, premium Streamlit dashboard styled using RCOEM's brand identity (Deep Navy Blue `#002D62` and Gold `#FFD700`).
* **⚡ Hybrid AI Architecture**: Automatically routes queries between a fast embedding matcher (Semantic Search) and a fine-tuned GPT model (Generative AI).
* **📚 Dynamic Document RAG (Bonus)**: Upload any college syllabus, circular, or booklet PDF in the sidebar to instantly search its contents.
* **🔊 Voice Synthesis (Bonus)**: Speaks out responses in real-time with an in-app audio player.
* **🧠 Short-Term Chat Memory**: Recognizes conversational context (keeps track of recent questions and answers).
* **🎯 Hackathon & Laptop Friendly**: Designed to run entirely locally. Training takes under 5 minutes on standard laptop CPUs!
* **🐳 Docker Support & Cloud Deployment ready**: Dockerized environment ready for production deployment or Hugging Face Spaces.

---

## 🏗️ System Architecture

```
                 [ User Query ]
                       │
                       ▼
         ┌───────────────────────────┐
         │  Uploaded PDF in Memory?  ├────── Yes ────► [ Calculate Similarity ]
         └─────────────┬─────────────┘                  (PDF Vector Chunks)
                       │ No                                    │
                       ▼                                       ▼
         ┌───────────────────────────┐                Is Similarity >= 0.72?
         │    FAQ Semantic Search    │                         │
         │ (MiniLM-L6-v2 Embeddings) │                   ┌─────┴─────┐
         └─────────────┬─────────────┘                  Yes          No
                       │                                 │           │
             Is Similarity >= 0.72?                      ▼           ▼
                       ├───────────────── Yes ──────► [Exact Answer] │
                       │                                             │
                       No ◄──────────────────────────────────────────┘
                       │
                       ▼
         ┌───────────────────────────┐
         │   Fine-Tuned distilgpt2   │ ◄─── (Injects Chat History for context)
         │  (Causal LM Generator)    │
         └─────────────┬─────────────┘
                       │
                       ▼
            [ Conversational Response ]
```

---

## 📂 Project Structure

```bash
RCOEM-AI-ChatBot/
│
├── dataset/
│   └── rcoem_faq.json          # Curated college QA dataset (80+ entries)
│
├── training/
│   └── train.py                # Hugging Face training script
│
├── model/
│   └── fine_tuned_distilgpt2/  # (Created after training) Fine-tuned weights
│
├── app/
│   ├── app.py                  # Responsive Streamlit UI
│   └── chatbot_backend.py      # Search + inference engine
│
├── Dockerfile                  # Containerization specification
├── requirements.txt            # Python dependencies
└── README.md                   # Setup guide
```

---

## 🛠️ Step-by-Step Installation

### Prerequisites
* Python 3.8, 3.9, or 3.10 installed on your system.
* Standard terminal/command prompt.

### 1. Clone or Open the Directory
Open your terminal in the `RCOEM-AI-ChatBot` directory.

### 2. Install Dependencies
Run the standard pip install command to install PyTorch, Transformers, Datasets, Streamlit, and helper tools:
```bash
pip install -r requirements.txt
```

---

## 🏋️ How to Train the Model (Fine-Tuning)

The training script loads the base `distilgpt2` model, formats our custom RCOEM FAQs into conversational prompts, runs the fine-tuning optimization, and saves the trained weights locally.

To run training with default settings (8 epochs, optimized for CPU):
```bash
python training/train.py
```

### Customizing Training (For Hackathons / Demos)
You can customize parameters directly from the command line:
* **Train faster (e.g. 3 epochs) for testing**:
  ```bash
  python training/train.py --epochs 3 --batch_size 2
  ```
* **Train on a larger base model (like Microsoft's DialoGPT-small)**:
  ```bash
  python training/train.py --model_name "microsoft/DialoGPT-small" --epochs 5
  ```

Once complete, a new directory `model/fine_tuned_distilgpt2/` will be generated containing the fine-tuned parameters.

---

## 🖥️ Running the Chatbot Web Interface

Once dependencies are installed and the model is trained, launch the premium Streamlit dashboard:

```bash
streamlit run app/app.py
```

### 💡 Graceful Fallback Mode
If you run the app **before** training the model, the backend will automatically detect the absence of fine-tuned weights and load the base `distilgpt2` model. It will display a friendly warning badge on the sidebar: `Active: Base Model (Pre-Train)`. 

*(The chatbot will still function perfectly for FAQ searches, but generative answers will be conversational placeholders until you execute `train.py`!)*

---

## 🐳 Docker Deployment

To build a secure container image and deploy the chatbot anywhere, follow these steps:

### 1. Build the Docker Image
```bash
docker build -t rcoem-chatbot .
```

### 2. Run the Container
```bash
docker run -d -p 8501:8501 --name rcoem-chatbot-container rcoem-chatbot
```
Now, open your browser and go to `http://localhost:8501` to access your fully containerized AI assistant!

---

## 🤗 Free Hosting on Hugging Face Spaces

You can host this entire chatbot online for free on Hugging Face Spaces!

### Step-by-Step Setup:
1. Log in or sign up at [huggingface.co](https://huggingface.co/).
2. Click on **Spaces** -> **Create new Space**.
3. Set your Space Name (e.g. `rcoem-ai-chatbot`) and select **Streamlit** as the SDK.
4. Select the **Free CPU Basic** hardware tier.
5. Clone the space repository locally or upload your files directly through the web browser:
   * **Important**: Upload the `app/` files, `dataset/`, `requirements.txt`, and your saved `model/fine_tuned_distilgpt2/` folder.
6. Once uploaded, Hugging Face will automatically read the `requirements.txt`, install dependencies, load your fine-tuned model, and spin up your Streamlit application in a public URL!

---

## 💡 Pro-Tips for Hackathons & Portfolios

* **Explain the Hybrid approach**: In your presentation, highlight that fine-tuning a small model alone on a tiny dataset can lead to hallucinations. By showcasing the **Hybrid Strategy (Embedding Search + Fine-Tuning)**, you prove that you understand commercial-grade AI engineering.
* **Syllabus Reader RAG Demo**: During the live demonstration, upload an RCOEM academic syllabus PDF in the sidebar and ask the chatbot specific questions (e.g. *"What are the credits for Physics?"*). It will fetch the precise chunk from the PDF, showcasing advanced RAG.
* **Fine-Tuning Graph**: You can capture a screenshot of your terminal showing the training loss decreasing epoch-over-epoch to include in your project slides!
