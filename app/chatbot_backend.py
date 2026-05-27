"""
RCOEM AI ChatBot - Backend Inference & Hybrid Retrieval
This file implements the hybrid AI backend, combining:
1. Embedding-based Semantic FAQ Search (via SentenceTransformers)
2. Causal Language Generation (via fine-tuned or base distilgpt2)
3. Custom PDF Knowledge retrieval (Local RAG)
4. Conversational History management
"""

import os
import json
import torch
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

class RCOEMChatbotBackend:
    def __init__(self, model_dir="model/fine_tuned_distilgpt2", base_model_name="distilgpt2", faq_path="dataset/rcoem_faq.json"):
        self.model_dir = model_dir
        self.base_model_name = base_model_name
        self.faq_path = faq_path
        
        # Check if the fine-tuned model exists, otherwise prepare to load base model
        self.is_fine_tuned = os.path.exists(model_dir) and os.path.exists(os.path.join(model_dir, "config.json"))
        self.active_model_path = model_dir if self.is_fine_tuned else base_model_name
        
        print("=" * 60)
        print("          INITIALIZING RCOEM CHATBOT BACKEND")
        print("=" * 60)
        if self.is_fine_tuned:
            print(f"Status: Found fine-tuned model at '{model_dir}'. Loading...")
        else:
            print(f"Status: Fine-tuned model not found at '{model_dir}'.")
            print(f"        Gracefully falling back to base model '{base_model_name}'.")
            print("        (Pro Tip: Run the training script 'python training/train.py' to fine-tune!)")
        
        # Detect Hardware
        self.device = 0 if torch.cuda.is_available() else -1
        self.torch_device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Hardware Acceleration for Generation: {'CUDA (GPU)' if self.device >= 0 else 'CPU'}")
        
        # 1. Load Causal LM and Tokenizer
        print("Loading LLM components...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.active_model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.generator_model = AutoModelForCausalLM.from_pretrained(self.active_model_path)
        self.generator_model.to(self.torch_device)
        self.generator_model.eval() # Set model to evaluation mode (disables dropout, etc.)
        
        # 2. Load Semantic Search Model
        print("Loading embedding model for Semantic Search...")
        # A tiny (~80MB), extremely fast, and state-of-the-art embedding model
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        
        # 3. Initialize FAQ Dataset and Knowledge Store
        self.faqs = []
        self.faq_questions = []
        self.faq_answers = []
        self.faq_embeddings = None
        
        # PDF Knowledge Store (Dynamic RAG)
        self.pdf_chunks = []
        self.pdf_embeddings = None
        
        self.load_faq_dataset()
        print("Backend setup successfully completed!")
        print("=" * 60)

    def load_faq_dataset(self):
        """Loads FAQ entries and pre-computes their vector embeddings."""
        if not os.path.exists(self.faq_path):
            print(f"Warning: FAQ dataset not found at {self.faq_path}. Semantic search will be disabled.")
            return
            
        with open(self.faq_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)
            
        self.faq_questions = [item["question"] for item in self.faqs]
        self.faq_answers = [item["answer"] for item in self.faqs]
        
        print(f"Encoding {len(self.faq_questions)} FAQ question embeddings...")
        # Compute sentence embeddings for all FAQ questions
        self.faq_embeddings = self.embedder.encode(self.faq_questions, convert_to_tensor=True)
        print("FAQ questions encoded successfully.")

    def add_pdf_knowledge(self, pdf_file):
        """
        Parses a PDF file, splits its text into logical chunks, 
        computes embeddings for each chunk, and appends them to the RAG database.
        """
        try:
            reader = PdfReader(pdf_file)
            full_text = ""
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    full_text += text + "\n"
            
            if not full_text.strip():
                return False, "The PDF file appears to have no extractable text."
                
            # Chunking: split text into blocks of ~400 characters with 100 character overlap
            chunk_size = 400
            overlap = 100
            chunks = []
            
            words = full_text.split()
            current_chunk = []
            current_len = 0
            
            for word in words:
                current_chunk.append(word)
                current_len += len(word) + 1
                if current_len >= chunk_size:
                    chunks.append(" ".join(current_chunk))
                    # Retain last few words for overlap
                    current_chunk = current_chunk[-12:]
                    current_len = sum(len(w) + 1 for w in current_chunk)
                    
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                
            if not chunks:
                return False, "Failed to create semantic chunks from PDF."
                
            self.pdf_chunks = chunks
            print(f"Extracted {len(chunks)} chunks from uploaded PDF. Computing embeddings...")
            self.pdf_embeddings = self.embedder.encode(chunks, convert_to_tensor=True)
            return True, f"Successfully uploaded PDF knowledge! Processed {len(chunks)} text chunks."
            
        except Exception as e:
            return False, f"Error processing PDF: {str(e)}"

    def clear_pdf_knowledge(self):
        """Clears all custom PDF chunks and embeddings from memory."""
        self.pdf_chunks = []
        self.pdf_embeddings = None
        print("Custom PDF knowledge store cleared.")

    def get_semantic_match(self, query, threshold=0.70):
        """
        Searches the FAQ dataset and custom PDF knowledge (RAG) 
        using cosine similarity of sentence embeddings.
        """
        best_match = None
        best_score = -1.0
        match_source = None
        
        # Encode the user's query
        query_embedding = self.embedder.encode(query, convert_to_tensor=True)
        
        # 1. Search PDF Knowledge first if available
        if self.pdf_embeddings is not None and len(self.pdf_chunks) > 0:
            pdf_similarities = util.cos_sim(query_embedding, self.pdf_embeddings)[0]
            max_pdf_idx = torch.argmax(pdf_similarities).item()
            max_pdf_score = pdf_similarities[max_pdf_idx].item()
            
            if max_pdf_score > best_score:
                best_score = max_pdf_score
                best_match = f"Based on your uploaded document:\n\n{self.pdf_chunks[max_pdf_idx]}"
                match_source = "pdf_retrieval"
                
        # 2. Search Official FAQ Dataset
        if self.faq_embeddings is not None and len(self.faq_questions) > 0:
            faq_similarities = util.cos_sim(query_embedding, self.faq_embeddings)[0]
            max_faq_idx = torch.argmax(faq_similarities).item()
            max_faq_score = faq_similarities[max_faq_idx].item()
            
            if max_faq_score > best_score:
                best_score = max_faq_score
                best_match = self.faq_answers[max_faq_idx]
                match_source = "semantic_faq"
                
        # If the best score exceeds our confidence threshold, return it!
        if best_score >= threshold:
            return {
                "answer": best_match,
                "score": best_score,
                "source": match_source
            }
            
        return None

    def generate_response(self, query, history, max_new_tokens=80, temperature=0.7, top_p=0.9):
        """
        Generates a natural text response using the fine-tuned distilgpt2 model, 
        incorporating short-term conversational history to maintain context.
        """
        # Format conversation history
        # GPT-2 is a causal model. We format the history as multiple Turn lines:
        # Question: X \n Answer: Y \n Question: Z \n Answer:
        prompt = ""
        
        # Keep only the last 2 conversation turns to avoid context overflow (distilgpt2 has 1024 token limit)
        recent_history = history[-2:] if len(history) > 2 else history
        
        for q, a in recent_history:
            prompt += f"Question: {q.strip()}\nAnswer: {a.strip()}{self.tokenizer.eos_token}"
            
        prompt += f"Question: {query.strip()}\nAnswer:"
        
        # Tokenize prompt
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.torch_device)
        attention_mask = inputs["attention_mask"].to(self.torch_device)
        
        # Calculate maximum prompt length to avoid model limits
        max_prompt_length = 800
        if input_ids.shape[1] > max_prompt_length:
            # If prompt is too long, truncate it from the left
            input_ids = input_ids[:, -max_prompt_length:]
            attention_mask = attention_mask[:, -max_prompt_length:]

        # Set seed for reproducible/stable generation
        torch.manual_seed(42)
        
        with torch.no_grad():
            output_ids = self.generator_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,             # Enable creative sampling
                temperature=temperature,     # Creativity control
                top_p=top_p,                 # Nucleus sampling
                top_k=50,                    # Limits generation vocabulary
                no_repeat_ngram_size=3,      # Prevents repetitive loops (highly common in small models)
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
        # Extract only the newly generated tokens
        generated_tokens = output_ids[0][input_ids.shape[1]:]
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        
        # Clean up response
        # Sometimes GPT-2 might continue generating "Question: ..." after the answer. We truncate at any new turn.
        if "Question:" in response:
            response = response.split("Question:")[0].strip()
        if "Answer:" in response:
            response = response.split("Answer:")[0].strip()
            
        # If response is empty, return a default conversational fallback
        if not response:
            response = "I am a bit confused by that question. Could you please rephrase it or ask something else about RCOEM?"
            
        return response

    def get_response(self, query, history, threshold=0.72, use_generative=True, generative_params=None):
        """
        Primary interface function. Evaluates the query across our hybrid layers:
        1. Checks for semantic matching in FAQ / PDF (Retrieval).
        2. Falls back to generating a conversational response via distilgpt2 (Generative).
        3. Falls back to a polite domain boundary warning.
        """
        # Parse generation parameters if provided
        if generative_params is None:
            generative_params = {
                "temperature": 0.7,
                "top_p": 0.9,
                "max_new_tokens": 80
            }
            
        # Layer 1: Semantic Retrieval (Accurate, fast, zero hallucination)
        match_result = self.get_semantic_match(query, threshold=threshold)
        if match_result:
            return {
                "answer": match_result["answer"],
                "source": match_result["source"],
                "confidence": match_result["score"],
                "model_status": "Fine-Tuned Mode" if self.is_fine_tuned else "Base Mode"
            }
            
        # Layer 2: Causal Generation (Conversational, contextual)
        if use_generative:
            try:
                generated_ans = self.generate_response(
                    query=query,
                    history=history,
                    **generative_params
                )
                return {
                    "answer": generated_ans,
                    "source": "fine_tuned_llm" if self.is_fine_tuned else "base_llm",
                    "confidence": 0.60, # Moderate arbitrary confidence for generated text
                    "model_status": "Fine-Tuned Mode" if self.is_fine_tuned else "Base Mode"
                }
            except Exception as e:
                print(f"Error during model generation: {str(e)}")
                
        # Layer 3: Absolute Fallback (polite domain check)
        fallback_ans = (
            "I'm sorry, but I couldn't find a precise match for that in the official RCOEM directories, "
            "and I couldn't generate a confident answer. Try asking about admissions, departments, placements, "
            "hostels, clubs, or campus life!"
        )
        return {
            "answer": fallback_ans,
            "source": "fallback",
            "confidence": 0.0,
            "model_status": "Fine-Tuned Mode" if self.is_fine_tuned else "Base Mode"
        }
