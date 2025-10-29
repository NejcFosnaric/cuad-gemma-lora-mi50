#!/usr/bin/env python3
"""
Gemma 2-2B Finetuning on CUAD Dataset
Loads from JSON file directly (bypasses PDF issues)
AMD ROCm compatible
"""

import os
import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset, DatasetDict
from peft import LoraConfig, get_peft_model, TaskType
from huggingface_hub import hf_hub_download

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model settings
MODEL_NAME = "google/gemma-2-2b-it"
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

# Dataset settings  
DATASET_NAME = "cuad"
DATASET_REPO = "theatticusproject/cuad"
MAX_SEQ_LENGTH = 2048  # CUAD has long contracts
MAX_TRAIN_SAMPLES = None  # None = use all data
MAX_EVAL_SAMPLES = 1000

# LoRA settings
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Training settings
OUTPUT_DIR = "./gemma2-2b-cuad-finetuned"
NUM_EPOCHS = 3
BATCH_SIZE = 2  # Small due to long sequences
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 2e-4
WARMUP_STEPS = 100
LOGGING_STEPS = 10
SAVE_STEPS = 500

print("="*70)
print("GEMMA 2-2B FINETUNING - AMD INSTINCT MI50")
print("Dataset: CUAD (Contract Understanding)")
print("="*70)

# ============================================================================
# CHECK ENVIRONMENT
# ============================================================================

print(f"✅ PyTorch version: {torch.__version__}")
if torch.cuda.is_available():
    print(f"✅ ROCm version: {torch.version.hip}")
    print(f"✅ Device: {torch.cuda.get_device_name(0)}")
    print(f"✅ Device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"✅ BFloat16 supported: {torch.cuda.is_bf16_supported()}")
else:
    print("❌ ROCm not available!")
    exit(1)

print(f"📊 Configuration:")
print(f"   Model: {MODEL_NAME}")
print(f"   Data type: {DTYPE}")
print(f"   Max sequence length: {MAX_SEQ_LENGTH}")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
print(f"   Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
print(f"   LoRA rank: {LORA_R}")

# ============================================================================
# LOAD TOKENIZER
# ============================================================================

print("\n" + "="*70)
print("LOADING TOKENIZER")
print("="*70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Add pad token if it doesn't exist
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

print(f"✅ Tokenizer loaded: {MODEL_NAME}")
print(f"   Vocab size: {len(tokenizer)}")
print(f"   Pad token: {tokenizer.pad_token}")

# ============================================================================
# LOAD MODEL
# ============================================================================

print("\n" + "="*70)
print("LOADING MODEL")
print("="*70)

# Clear GPU cache
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=DTYPE,
    device_map="auto",
    use_cache=False,
)

torch.cuda.empty_cache()

print(f"✅ Model loaded")
print(f"   Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e9:.2f}B")

# Enable gradient checkpointing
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

print("Downloading CUAD JSON file from Hugging Face...")
print("This bypasses PDF processing issues!")

try:
    # Download the JSON file directly
    json_path = hf_hub_download(
        repo_id=DATASET_REPO,
        filename="CUAD_v1/CUAD_v1.json",
        repo_type="dataset"
    )
    print(f"✅ Downloaded CUAD JSON to: {json_path}")
    
    # Load JSON data
    print("Loading JSON data...")
    with open(json_path, 'r', encoding='utf-8') as f:
        cuad_data = json.load(f)
    
    print(f"✅ JSON loaded successfully")
    print(f"   Data structure: {type(cuad_data)}")
    print(f"   Keys: {list(cuad_data.keys())[:5] if isinstance(cuad_data, dict) else 'N/A'}")
    
    # Parse CUAD format
    # CUAD format: {"data": [{"title": "...", "paragraphs": [...]}]}
    examples = []
    
    if isinstance(cuad_data, dict) and 'data' in cuad_data:
        print("Processing CUAD format...")
        for doc in cuad_data['data']:
            title = doc.get('title', '')
            for para in doc.get('paragraphs', []):
                context = para.get('context', '')
                for qa in para.get('qas', []):
                    question = qa.get('question', '')
                    
                    # Get answer
                    answers = qa.get('answers', [])
                    if answers and len(answers) > 0:
                        answer = answers[0].get('text', '')
                    else:
                        # Check if it's impossible
                        if qa.get('is_impossible', False):
                            answer = "This question cannot be answered from the contract."
                        else:
                            answer = ""
                    
                    if context and question:
                        examples.append({
                            'context': context,
                            'question': question,
                            'answer': answer,
                            'title': title
                        })
    
    print(f"✅ Processed {len(examples)} Q&A pairs from CUAD")
    
    # Create dataset
    dataset = Dataset.from_list(examples)
    
    # Split into train/test (90/10)
    dataset = dataset.train_test_split(test_size=0.1, seed=42)
    
    print(f"✅ Dataset created:")
    print(f"   Train samples: {len(dataset['train'])}")
    print(f"   Test samples: {len(dataset['test'])}")
    
except Exception as e:
    print(f"❌ Failed to load CUAD JSON: {e}")
    print("\nTrying alternative: Load from Hugging Face datasets library with verification disabled...")
    
    from datasets import load_dataset
    try:
        dataset = load_dataset("cuad", verification_mode="no_checks")
        print(f"✅ Loaded via datasets library")
        print(f"   Train samples: {len(dataset['train'])}")
        print(f"   Test samples: {len(dataset['test'])}")
    except Exception as e2:
        print(f"❌ All loading methods failed!")
        print(f"Error: {e2}")
        print("\nPlease manually download CUAD_v1.json and place it in the current directory.")
        import sys
        sys.exit(1)

# Limit samples if specified
if MAX_TRAIN_SAMPLES:
    dataset['train'] = dataset['train'].select(range(min(MAX_TRAIN_SAMPLES, len(dataset['train']))))
if MAX_EVAL_SAMPLES:
    dataset['test'] = dataset['test'].select(range(min(MAX_EVAL_SAMPLES, len(dataset['test']))))

print(f"   Using {len(dataset['train'])} train samples")
print(f"   Using {len(dataset['test'])} test samples")

# ============================================================================
# PREPROCESSING
# ============================================================================

print("\n" + "="*70)
print("PREPROCESSING DATASET")
print("="*70)

def format_cuad_example(example):
    """
    Convert CUAD example to instruction format for Gemma.
    """
    context = example['context']
    question = example['question']
    answer = example['answer']
    
    # Format as instruction following task
    prompt = f"""<start_of_turn>user
Contract: {context[:1500]}...

Question: {question}<end_of_turn>
<start_of_turn>model
{answer}<end_of_turn>"""
    
    return {"text": prompt}

print("Formatting examples...")
dataset = dataset.map(
    format_cuad_example,
    remove_columns=dataset['train'].column_names,
    desc="Formatting CUAD examples",
)

def tokenize_function(examples):
    """Tokenize the formatted examples."""
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding="max_length",
    )

print("Tokenizing (this may take a few minutes for long contracts)...")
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
print("SETTING UP TRAINING")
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
    eval_strategy="steps",  # Changed from evaluation_strategy
    eval_steps=SAVE_STEPS,
    save_total_limit=2,
    load_best_model_at_end=True,
    bf16=DTYPE == torch.bfloat16,
    fp16=DTYPE == torch.float16,
    gradient_checkpointing=True,
    optim="adamw_torch",
    report_to="tensorboard",
    logging_dir=f"{OUTPUT_DIR}/logs",
)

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
print(f"   Total training steps: {trainer.args.num_train_epochs * len(tokenized_dataset['train']) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)}")

# ============================================================================
# TRAIN
# ============================================================================

print("\n" + "="*70)
print("STARTING TRAINING")
print("="*70)
print("This will take approximately 3-4 hours...")
print("Monitor progress with: tensorboard --logdir " + OUTPUT_DIR + "/logs")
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

# Save merged model
print("\nMerging LoRA weights into base model...")
model = model.merge_and_unload()
merged_output_dir = OUTPUT_DIR + "_merged"
model.save_pretrained(merged_output_dir)
tokenizer.save_pretrained(merged_output_dir)
print(f"✅ Merged model saved to {merged_output_dir}")

print("\n" + "="*70)
print("🎉 FINETUNING COMPLETE! 🎉")
print("="*70)
print(f"\nYour finetuned models are ready:")
print(f"  LoRA adapter: {OUTPUT_DIR}")
print(f"  Merged model: {merged_output_dir}")
print("\nYou can now use these for contract understanding tasks!")
