#!/usr/bin/env python3
"""
Gemma 2 9B Finetuning on AMD Instinct MI50 with ROCm
Dataset: CUAD (Contract Understanding Atticus Dataset)
Optimization: LoRA + BF16/FP16 (no quantization needed with 32GB VRAM)
"""

import json
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset, Dataset
from peft import LoraConfig, get_peft_model, TaskType
from huggingface_hub import hf_hub_download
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
print("GEMMA 2 9B FINETUNING - AMD INSTINCT MI50")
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

# Model settings
# Available Gemma 2 models:
# - google/gemma-2-2b-it (2B params)
# - google/gemma-2-9b-it (9B params) <- RECOMMENDED for MI50 32GB
# - google/gemma-2-27b-it (27B params, might be tight on 32GB)
MODEL_NAME = "google/gemma-2-9b-it"
MAX_SEQ_LENGTH = 1024  # CUAD has long contracts, but we'll chunk them
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

# LoRA settings
LORA_R = 16
LORA_ALPHA = 32  # 2x rank is common
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]

# Training settings
OUTPUT_DIR = "./gemma3-cuad-finetuned"
BATCH_SIZE = 2  # Per device - adjust based on memory
GRADIENT_ACCUMULATION_STEPS = 8  # Effective batch = 2 * 8 = 16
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
MAX_TRAIN_SAMPLES = None  # Use None for full dataset, or set a number for testing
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

# Set padding token if not set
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

# Clear GPU cache before loading
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    import gc
    gc.collect()

print("Loading model (this may take several minutes)...")
print("Using ultra-conservative loading strategy for ROCm stability...")

# ULTRA-CONSERVATIVE APPROACH:
# 1. Load in FP32 on CPU
# 2. Convert to target dtype
# 3. Move to GPU layer by layer

try:
    print("\nStep 1: Loading model in FP32 on CPU...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,  # Start with FP32 on CPU
        low_cpu_mem_usage=True,
        use_cache=False,
    )
    print("  ✅ Model loaded on CPU")
    
    print("\nStep 2: Converting to BF16...")
    model = model.to(dtype=DTYPE)
    print("  ✅ Converted to BF16")
    
    print("\nStep 3: Moving to GPU (this is where crashes often happen)...")
    print("  Clearing GPU cache...")
    torch.cuda.empty_cache()
    
    # Try to move to GPU
    try:
        model = model.to("cuda:0")
        print("  ✅ Successfully moved to GPU!")
    except Exception as e:
        print(f"  ❌ Failed to move entire model: {e}")
        print("  Trying alternative: half precision first...")
        model = model.half()  # Try FP16 instead
        model = model.to("cuda:0")
    
    # Final cache clear
    torch.cuda.empty_cache()
    
except Exception as e:
    print(f"\n❌ Model loading failed: {e}")
    print("\nThis model is too unstable on your ROCm setup.")
    print("STRONGLY RECOMMEND: Use the 2B model instead!")
    print("Run: python3 amd_train_gemma2_2b_cuad.py")
    import sys
    sys.exit(1)

print(f"✅ Model loaded")
print(f"   Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e9:.2f}B")

# Enable gradient checkpointing for memory efficiency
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

print("Downloading CUAD JSON file from Hugging Face...")
print("This bypasses PDF processing issues!")

try:
    # Download the JSON file directly
    json_path = hf_hub_download(
        repo_id="theatticusproject/cuad",
        filename="CUAD_v1/CUAD_v1.json",
        repo_type="dataset"
    )
    print(f"✅ Downloaded CUAD JSON to: {json_path}")
    
    # Load JSON data
    print("Loading JSON data...")
    with open(json_path, 'r', encoding='utf-8') as f:
        cuad_data = json.load(f)
    
    print(f"✅ JSON loaded successfully")
    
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
    print(f"   Using {len(dataset['train'])} train samples")

if MAX_EVAL_SAMPLES:
    dataset['test'] = dataset['test'].select(range(min(MAX_EVAL_SAMPLES, len(dataset['test']))))
    print(f"   Using {len(dataset['test'])} eval samples")

# Show example
print("\n📝 Example from dataset:")
example = dataset['train'][0]
print(f"   Context length: {len(example['context'])} chars")
print(f"   Question: {example['question'][:100]}...")
print(f"   Answer: {example['answer']}")

# ============================================================================
# FORMAT DATASET FOR TRAINING
# ============================================================================

print("\n" + "="*70)
print("FORMATTING DATASET")
print("="*70)

# Instruction template for Gemma
INSTRUCTION_TEMPLATE = """<start_of_turn>user
You are a legal AI assistant specialized in contract analysis. Based on the following contract excerpt, answer the question.

Contract:
{context}

Question:
{question}<end_of_turn>
<start_of_turn>model
{answer}<end_of_turn>"""

def format_cuad_example(example):
    """Format CUAD example for instruction tuning"""
    # Get answer - now it's directly in 'answer' field, not 'answers'
    answer = example.get('answer', '')
    if not answer:
        answer = "Not specified in the contract."
    
    # Truncate context if too long (keep first part)
    context = example['context']
    if len(context) > 2500:  # Keep reasonable length
        context = context[:2500] + "..."
    
    # Format as instruction
    text = INSTRUCTION_TEMPLATE.format(
        context=context,
        question=example['question'],
        answer=answer
    )
    
    return {"text": text}

# Apply formatting
print("Formatting train set...")
train_dataset = dataset['train'].map(
    format_cuad_example,
    remove_columns=dataset['train'].column_names,
    desc="Formatting train dataset"
)

print("Formatting eval set...")
eval_dataset = dataset['test'].map(
    format_cuad_example,
    remove_columns=dataset['test'].column_names,
    desc="Formatting eval dataset"
)

print(f"✅ Datasets formatted")

# ============================================================================
# TOKENIZE DATASET
# ============================================================================

print("\n" + "="*70)
print("TOKENIZING DATASET")
print("="*70)

def tokenize_function(examples):
    """Tokenize the examples"""
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding=False,  # Will pad dynamically in collator
    )

# Tokenize datasets
print("Tokenizing train set...")
train_dataset = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    desc="Tokenizing train dataset"
)

print("Tokenizing eval set...")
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
    eval_strategy="steps",  # Changed from evaluation_strategy
    eval_steps=SAVE_STEPS,
    bf16=torch.cuda.is_bf16_supported(),
    fp16=not torch.cuda.is_bf16_supported(),
    optim="adamw_torch",  # Use PyTorch's AdamW (ROCm compatible)
    gradient_checkpointing=True,
    dataloader_num_workers=4,
    logging_dir=f"{OUTPUT_DIR}/logs",
    report_to="tensorboard",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_safetensors=True,
)

# Data collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # We're doing causal LM, not masked LM
)

# Create trainer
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

# Memory stats before training
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    start_memory = torch.cuda.memory_allocated() / 1e9
    print(f"\n📊 GPU Memory before training: {start_memory:.2f} GB")

# Train!
trainer.train()

# Memory stats after training
if torch.cuda.is_available():
    peak_memory = torch.cuda.max_memory_allocated() / 1e9
    print(f"\n📊 Peak GPU Memory during training: {peak_memory:.2f} GB")
    print(f"📊 Memory usage: {(peak_memory / 32) * 100:.1f}% of 32GB")

# ============================================================================
# SAVE MODEL
# ============================================================================

print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

# Save the LoRA adapter
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"✅ LoRA adapter saved to: {OUTPUT_DIR}")

# Save merged model (optional - uses more disk space)
print("\nMerging LoRA weights with base model...")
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

# ============================================================================
# DONE
# ============================================================================

print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print("="*70)
print(f"\nModel outputs:")
print(f"  📁 LoRA adapter: {OUTPUT_DIR}")
print(f"  📁 Merged model: {merged_output_dir}")
print(f"\nTo use the model:")
print(f"  python3 amd_inference.py --model {OUTPUT_DIR}")
print("\n" + "="*70)
