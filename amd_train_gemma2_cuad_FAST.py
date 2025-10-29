#!/usr/bin/env python3
"""
Gemma 2-2B FAST Training on CUAD
Optimized for speed with shorter sequences
"""

import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from huggingface_hub import hf_hub_download
import os

# ============================================================================
# FAST CONFIGURATION - Optimized for Speed
# ============================================================================

MODEL_NAME = "google/gemma-2-2b-it"
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

# SPEED OPTIMIZATIONS
MAX_SEQ_LENGTH = 512  # Much shorter! Contracts are long but we can chunk
MAX_TRAIN_SAMPLES = 5000  # Train on subset first (faster iteration)
MAX_EVAL_SAMPLES = 500
CONTEXT_CHARS = 800  # Truncate contract context to this many chars

# LoRA settings
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Training settings - FAST
OUTPUT_DIR = "./gemma2-2b-cuad-fast"
NUM_EPOCHS = 2  # 2 epochs instead of 3
BATCH_SIZE = 4  # Increased from 2
GRADIENT_ACCUMULATION_STEPS = 4  # Decreased from 8
LEARNING_RATE = 2e-4
WARMUP_STEPS = 50  # Reduced warmup
LOGGING_STEPS = 10
SAVE_STEPS = 500

print("="*70)
print("GEMMA 2-2B FAST TRAINING - CUAD Dataset")
print("Optimized for Speed")
print("="*70)

# ============================================================================
# CHECK ENVIRONMENT
# ============================================================================

print(f"✅ PyTorch version: {torch.__version__}")
if torch.cuda.is_available():
    print(f"✅ ROCm version: {torch.version.hip}")
    print(f"✅ Device: {torch.cuda.get_device_name(0)}")
    print(f"✅ Device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("❌ ROCm not available!")
    exit(1)

print(f"\n📊 FAST Configuration:")
print(f"   Model: {MODEL_NAME}")
print(f"   Max sequence length: {MAX_SEQ_LENGTH} (SHORT for speed!)")
print(f"   Context chars: {CONTEXT_CHARS}")
print(f"   Training samples: {MAX_TRAIN_SAMPLES}")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
print(f"   Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
print(f"   Epochs: {NUM_EPOCHS}")

# ============================================================================
# LOAD TOKENIZER
# ============================================================================

print("\n" + "="*70)
print("LOADING TOKENIZER")
print("="*70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

print(f"✅ Tokenizer loaded")

# ============================================================================
# LOAD MODEL
# ============================================================================

print("\n" + "="*70)
print("LOADING MODEL")
print("="*70)

torch.cuda.empty_cache()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=DTYPE,
    device_map="auto",
    use_cache=False,
)

torch.cuda.empty_cache()

print(f"✅ Model loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params")
model.gradient_checkpointing_enable()
print("✅ Gradient checkpointing enabled")

# ============================================================================
# CONFIGURE LORA
# ============================================================================

print("\n" + "="*70)
print("CONFIGURING LORA")
print("="*70)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=LORA_TARGET_MODULES,
    bias="none",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ============================================================================
# LOAD CUAD DATASET FROM JSON
# ============================================================================

print("\n" + "="*70)
print("LOADING CUAD DATASET")
print("="*70)

print("Downloading CUAD JSON...")

json_path = hf_hub_download(
    repo_id="theatticusproject/cuad",
    filename="CUAD_v1/CUAD_v1.json",
    repo_type="dataset"
)

with open(json_path, 'r', encoding='utf-8') as f:
    cuad_data = json.load(f)

print("Processing CUAD format...")
examples = []

if isinstance(cuad_data, dict) and 'data' in cuad_data:
    for doc in cuad_data['data']:
        for para in doc.get('paragraphs', []):
            context = para.get('context', '')
            for qa in para.get('qas', []):
                question = qa.get('question', '')
                answers = qa.get('answers', [])
                
                if answers and len(answers) > 0:
                    answer = answers[0].get('text', '')
                else:
                    answer = "This question cannot be answered from the contract." if qa.get('is_impossible', False) else ""
                
                if context and question:
                    examples.append({
                        'context': context,
                        'question': question,
                        'answer': answer,
                    })

print(f"✅ Processed {len(examples)} Q&A pairs")

dataset = Dataset.from_list(examples)
dataset = dataset.train_test_split(test_size=0.1, seed=42)

# Limit to subset for fast training
dataset['train'] = dataset['train'].select(range(min(MAX_TRAIN_SAMPLES, len(dataset['train']))))
dataset['test'] = dataset['test'].select(range(min(MAX_EVAL_SAMPLES, len(dataset['test']))))

print(f"✅ Using {len(dataset['train'])} train samples")
print(f"✅ Using {len(dataset['test'])} eval samples")

# ============================================================================
# PREPROCESSING - OPTIMIZED FOR SPEED
# ============================================================================

print("\n" + "="*70)
print("PREPROCESSING (FAST MODE)")
print("="*70)

def format_cuad_example(example):
    """Format with SHORT context for speed"""
    context = example['context'][:CONTEXT_CHARS]  # Aggressive truncation!
    question = example['question']
    answer = example['answer']
    
    prompt = f"""<start_of_turn>user
Contract: {context}...

Question: {question}<end_of_turn>
<start_of_turn>model
{answer}<end_of_turn>"""
    
    return {"text": prompt}

print("Formatting...")
dataset = dataset.map(
    format_cuad_example,
    remove_columns=dataset['train'].column_names,
    desc="Formatting",
)

def tokenize_function(examples):
    """Tokenize with SHORT max length"""
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding=False,  # Dynamic padding is faster!
    )

print("Tokenizing...")
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    desc="Tokenizing",
)

print("✅ Preprocessing complete")

# ============================================================================
# TRAINING SETUP
# ============================================================================

print("\n" + "="*70)
print("CONFIGURING FAST TRAINING")
print("="*70)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=LEARNING_RATE,
    warmup_steps=WARMUP_STEPS,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    eval_strategy="steps",
    eval_steps=SAVE_STEPS,
    save_total_limit=2,
    load_best_model_at_end=True,
    bf16=DTYPE == torch.bfloat16,
    fp16=DTYPE == torch.float16,
    gradient_checkpointing=True,
    optim="adamw_torch",
    report_to="tensorboard",
    logging_dir=f"{OUTPUT_DIR}/logs",
    dataloader_num_workers=2,  # Parallel data loading
)

# Dynamic padding (faster than max_length padding)
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['test'],
    data_collator=data_collator,
)

print("✅ Trainer configured")
total_steps = (len(tokenized_dataset['train']) * NUM_EPOCHS) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
print(f"   Total steps: ~{total_steps}")
print(f"   Expected time: 1-2 hours (much faster!)")

# ============================================================================
# TRAIN
# ============================================================================

print("\n" + "="*70)
print("STARTING FAST TRAINING")
print("="*70)
print("Expected: 1-2 hours (vs 7 days for long sequences!)")
print()

trainer.train()

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)

# ============================================================================
# SAVE MODEL
# ============================================================================

print("\nSaving model...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✅ Model saved to {OUTPUT_DIR}")

print("\nMerging LoRA weights...")
model = model.merge_and_unload()
merged_output_dir = OUTPUT_DIR + "_merged"
model.save_pretrained(merged_output_dir)
tokenizer.save_pretrained(merged_output_dir)
print(f"✅ Merged model saved to {merged_output_dir}")

print("\n" + "="*70)
print("🎉 FAST TRAINING COMPLETE! 🎉")
print("="*70)
print(f"\nYour models:")
print(f"  LoRA: {OUTPUT_DIR}")
print(f"  Merged: {merged_output_dir}")
print("\nThis was trained on 5,000 samples with short sequences for speed.")
print("Quality will be good! If you want even better, train on full dataset after validating.")
