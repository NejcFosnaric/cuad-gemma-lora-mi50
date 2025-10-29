#!/usr/bin/env python3
"""
Gemma 2 2B Finetuning on AMD Instinct MI50 with ROCm
Dataset: CUAD (Contract Understanding Atticus Dataset)
Optimization: LoRA + BF16/FP16 (no quantization needed with 32GB VRAM)

This is a STABLE version using the smaller 2B model.
Use this if you experience segmentation faults with the 9B model.
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
import os
import sys

# Check for HuggingFace token
HF_TOKEN = os.environ.get("HF_TOKEN", None)
if HF_TOKEN:
    print(f"✅ Using HF_TOKEN from environment variable")
    from huggingface_hub import login
    login(token=HF_TOKEN)

# ============================================================================
# SYSTEM CHECK
# ============================================================================

print("="*70)
print("GEMMA 2 2B FINETUNING - AMD INSTINCT MI50 (STABLE VERSION)")
print("="*70)

# Check ROCm availability
if not torch.cuda.is_available():
    raise RuntimeError("No ROCm device found! Check your ROCm installation.")

print(f"\n✅ PyTorch version: {torch.__version__}")
print(f"✅ ROCm version: {torch.version.hip}")
print(f"✅ Device: {torch.cuda.get_device_name(0)}")
print(f"✅ Device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print(f"✅ BFloat16 supported: {torch.cuda.is_bf16_supported()}")

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model settings - Using 2B for stability
MODEL_NAME = "google/gemma-2-2b-it"
MAX_SEQ_LENGTH = 1024
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

# LoRA settings
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]

# Training settings
OUTPUT_DIR = "./gemma2-2b-cuad-finetuned"
BATCH_SIZE = 4  # Can use larger batch with 2B model
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03
MAX_GRAD_NORM = 1.0
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 10
SAVE_STEPS = 100
SAVE_TOTAL_LIMIT = 3

# Dataset settings
DATASET_NAME = "theatticusproject/cuad"
MAX_TRAIN_SAMPLES = None
MAX_EVAL_SAMPLES = 500

print(f"\n📊 Configuration:")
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
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

print("Loading 2B model (smaller and more stable)...")

# Load model directly to GPU
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=DTYPE,
    low_cpu_mem_usage=True,
    use_cache=False,
)

# Move to GPU
print("Moving model to GPU...")
model = model.to("cuda:0")
torch.cuda.empty_cache()

print(f"✅ Model loaded")
print(f"   Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

# Enable gradient checkpointing
model.gradient_checkpointing_enable()
print("✅ Gradient checkpointing enabled")

# ============================================================================
# SETUP LORA
# ============================================================================

print("\n" + "="*70)
print("CONFIGURING LORA")
print("="*70)

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=TARGET_MODULES,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ============================================================================
# LOAD AND PREPARE CUAD DATASET
# ============================================================================

print("\n" + "="*70)
print("LOADING CUAD DATASET")
print("="*70)

dataset = load_dataset(DATASET_NAME)

print(f"✅ Dataset loaded:")
print(f"   Train samples: {len(dataset['train'])}")
print(f"   Test samples: {len(dataset['test'])}")

if MAX_TRAIN_SAMPLES:
    dataset['train'] = dataset['train'].select(range(min(MAX_TRAIN_SAMPLES, len(dataset['train']))))
    print(f"   Using {len(dataset['train'])} train samples")

if MAX_EVAL_SAMPLES:
    dataset['test'] = dataset['test'].select(range(min(MAX_EVAL_SAMPLES, len(dataset['test']))))
    print(f"   Using {len(dataset['test'])} eval samples")

# ============================================================================
# FORMAT DATASET
# ============================================================================

print("\n" + "="*70)
print("FORMATTING DATASET")
print("="*70)

INSTRUCTION_TEMPLATE = """<start_of_turn>user
You are a legal AI assistant specialized in contract analysis. Based on the following contract excerpt, answer the question.

Contract:
{context}

Question:
{question}<end_of_turn>
<start_of_turn>model
{answer}<end_of_turn>"""

def format_cuad_example(example):
    if example['answers']['text']:
        answer = example['answers']['text'][0] if isinstance(example['answers']['text'], list) else example['answers']['text']
    else:
        answer = "Not specified in the contract."
    
    context = example['context']
    if len(context) > 2500:
        context = context[:2500] + "..."
    
    text = INSTRUCTION_TEMPLATE.format(
        context=context,
        question=example['question'],
        answer=answer
    )
    
    return {"text": text}

print("Formatting datasets...")
train_dataset = dataset['train'].map(
    format_cuad_example,
    remove_columns=dataset['train'].column_names,
    desc="Formatting train dataset"
)

eval_dataset = dataset['test'].map(
    format_cuad_example,
    remove_columns=dataset['test'].column_names,
    desc="Formatting eval dataset"
)

# ============================================================================
# TOKENIZE DATASET
# ============================================================================

print("\n" + "="*70)
print("TOKENIZING DATASET")
print("="*70)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding=False,
    )

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    desc="Tokenizing train dataset"
)

eval_dataset = eval_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    desc="Tokenizing eval dataset"
)

print(f"✅ Tokenization complete")

# ============================================================================
# SETUP TRAINING
# ============================================================================

print("\n" + "="*70)
print("CONFIGURING TRAINING")
print("="*70)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=LEARNING_RATE,
    warmup_ratio=WARMUP_RATIO,
    max_grad_norm=MAX_GRAD_NORM,
    weight_decay=WEIGHT_DECAY,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    save_total_limit=SAVE_TOTAL_LIMIT,
    evaluation_strategy="steps",
    eval_steps=SAVE_STEPS,
    bf16=torch.cuda.is_bf16_supported(),
    fp16=not torch.cuda.is_bf16_supported(),
    optim="adamw_torch",
    gradient_checkpointing=True,
    dataloader_num_workers=4,
    logging_dir=f"{OUTPUT_DIR}/logs",
    report_to="tensorboard",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_safetensors=True,
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
)

print("✅ Training configuration complete")

# ============================================================================
# TRAIN
# ============================================================================

print("\n" + "="*70)
print("STARTING TRAINING")
print("="*70)

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    start_memory = torch.cuda.memory_allocated() / 1e9
    print(f"\n📊 GPU Memory before training: {start_memory:.2f} GB")

trainer.train()

if torch.cuda.is_available():
    peak_memory = torch.cuda.max_memory_allocated() / 1e9
    print(f"\n📊 Peak GPU Memory: {peak_memory:.2f} GB")
    print(f"📊 Memory usage: {(peak_memory / 34) * 100:.1f}% of available")

# ============================================================================
# SAVE MODEL
# ============================================================================

print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"✅ LoRA adapter saved to: {OUTPUT_DIR}")

print("\nMerging LoRA weights...")
merged_model = model.merge_and_unload()
merged_output_dir = f"{OUTPUT_DIR}_merged"
merged_model.save_pretrained(merged_output_dir)
tokenizer.save_pretrained(merged_output_dir)

print(f"✅ Merged model saved to: {merged_output_dir}")

# ============================================================================
# EVALUATION
# ============================================================================

print("\n" + "="*70)
print("FINAL EVALUATION")
print("="*70)

eval_results = trainer.evaluate()

print("\n📊 Evaluation Results:")
for key, value in eval_results.items():
    print(f"   {key}: {value:.4f}")

print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print("="*70)
print(f"\nModel outputs:")
print(f"  📁 LoRA adapter: {OUTPUT_DIR}")
print(f"  📁 Merged model: {merged_output_dir}")
print("\n" + "="*70)
