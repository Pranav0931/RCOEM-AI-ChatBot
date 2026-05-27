"""
RCOEM AI ChatBot - Fine-Tuning Script
This script fine-tunes a lightweight Causal Language Model (like distilgpt2) 
on our custom RCOEM college FAQ dataset. It is highly commented and optimized 
to run on standard laptops without high-end GPUs.
"""

import os
import argparse
import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a lightweight Causal LM on RCOEM FAQ dataset.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="distilgpt2",
        help="Pre-trained HuggingFace causal language model to use (e.g. distilgpt2, Microsoft/DialoGPT-small)."
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="dataset/rcoem_faq.json",
        help="Path to the JSON dataset file."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="model/fine_tuned_distilgpt2",
        help="Directory to save the fine-tuned model and tokenizer."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Number of training epochs. Higher values lead to better learning but take longer."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for training. Keep small (e.g. 2 or 4) to prevent memory issues on laptops."
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Learning rate for the AdamW optimizer."
    )
    return parser.parse_args()

def load_and_format_dataset(dataset_path, tokenizer):
    """
    Loads FAQs from a JSON file and formats them into single text strings 
    suitable for training a Causal Language Model.
    
    Format:
    Question: <question_text>
    Answer: <answer_text><|endoftext|>
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file not found at {dataset_path}. Please check your path.")

    with open(dataset_path, "r", encoding="utf-8") as f:
        faqs = json.load(f)

    print(f"Successfully loaded {len(faqs)} FAQ pairs from {dataset_path}.")

    # Format the data into conversational templates
    formatted_texts = []
    for item in faqs:
        question = item["question"].strip()
        answer = item["answer"].strip()
        # We append the EOS token (endoftext) at the end of the response 
        # so the model learns when to stop generating.
        text = f"Question: {question}\nAnswer: {answer}{tokenizer.eos_token}"
        formatted_texts.append(text)

    # Convert the formatted python list into a Hugging Face Dataset object
    hf_dataset = Dataset.from_dict({"text": formatted_texts})
    return hf_dataset

def tokenize_function(examples, tokenizer, max_length=128):
    """Tokenizes raw text data and sets up labels for Causal LM training."""
    # We truncate or pad to max_length to fit in memory
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )
    # For causal LM, labels are identical to input IDs. 
    # The loss is computed automatically by shifting them right internally.
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

def main():
    args = parse_args()
    print("=" * 60)
    print("               RCOEM AI CHATBOT TRAINING PIPELINE")
    print("=" * 60)
    print(f"Model selected:        {args.model_name}")
    print(f"Dataset path:          {args.dataset_path}")
    print(f"Output directory:      {args.output_dir}")
    print(f"Epochs:                {args.epochs}")
    print(f"Batch size:            {args.batch_size}")
    print(f"Learning rate:         {args.learning_rate}")
    print("-" * 60)

    # 1. Initialize the Tokenizer
    print("1. Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # GPT-style models do not have a pad token by default. 
    # We set the pad token to the EOS token so we can pad sentences of varying lengths.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("Note: Set pad_token equal to eos_token for causal generation compatibility.")

    # 2. Load and Prepare the Dataset
    print("\n2. Loading and formatting dataset...")
    raw_dataset = load_and_format_dataset(args.dataset_path, tokenizer)

    # Tokenize the dataset using the map API
    print("Tokenizing dataset...")
    tokenized_dataset = raw_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )

    # Split dataset into a small train and validation set (90% train, 10% eval)
    split_dataset = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]
    print(f"Splits initialized: {len(train_dataset)} training samples, {len(eval_dataset)} verification samples.")

    # 3. Load the pre-trained Causal Language Model
    print("\n3. Loading pre-trained language model...")
    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    # Sync model configurations
    model.config.pad_token_id = model.config.eos_token_id

    # Detect hardware acceleration (GPU/MPS/CPU)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"Training hardware detected: {device.upper()}")
    model.to(device)

    # 4. Define Training Arguments
    # We choose beginner-friendly defaults that avoid high resource consumption
    print("\n4. Setting up training arguments...")
    training_args = TrainingArguments(
        output_dir="./training_runs",            # Temporary output during training checkpointing
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        evaluation_strategy="epoch",             # Evaluate loss after every epoch
        save_strategy="epoch",                   # Save checkpoint after every epoch
        logging_steps=10,                        # Log training loss every 10 steps
        save_total_limit=1,                      # Keep only the best/latest checkpoint to save disk space
        load_best_model_at_end=True,             # Load the model with lowest evaluation loss at end
        metric_for_best_model="loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),          # Enable mixed precision only if GPU is available
        report_to="none"                         # Disable external tracking APIs like W&B or Tensorboard for simplicity
    )

    # Use languages data collator which automatically pads inputs and labels to the same length
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # 5. Initialize the Hugging Face Trainer
    print("\n5. Initializing Hugging Face Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator
    )

    # 6. Start Fine-Tuning!
    print("\n6. Starting model fine-tuning! This may take a few minutes...")
    trainer.train()

    # 7. Save the Fine-Tuned Model and Tokenizer
    print(f"\n7. Fine-tuning complete. Saving best model and tokenizer to: '{args.output_dir}'")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save the model weights
    trainer.model.save_pretrained(args.output_dir)
    # Save the tokenizer configurations
    tokenizer.save_pretrained(args.output_dir)
    
    print("\nModel saved successfully! You are now ready to run the chatbot interface.")
    print("=" * 60)

if __name__ == "__main__":
    main()
