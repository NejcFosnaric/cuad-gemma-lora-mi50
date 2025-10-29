#!/usr/bin/env python3
"""
Test Your Fine-tuned Gemma 2-2B CUAD Model
Run contract Q&A inference with your trained model
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import sys

# ============================================================================
# CONFIGURATION
# ============================================================================

# Choose which model to load:
USE_MERGED_MODEL = True  # Set to False to load LoRA adapter + base model

if USE_MERGED_MODEL:
    MODEL_PATH = "./gemma2-2b-cuad-fast_merged"
    print("Loading merged model (standalone)...")
else:
    BASE_MODEL = "google/gemma-2-2b-it"
    ADAPTER_PATH = "./gemma2-2b-cuad-fast"
    print("Loading base model + LoRA adapter...")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

# ============================================================================
# LOAD MODEL
# ============================================================================

print(f"\n{'='*70}")
print("LOADING MODEL")
print('='*70)

try:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH if USE_MERGED_MODEL else BASE_MODEL
    )
    
    if USE_MERGED_MODEL:
        # Load merged model directly
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=DTYPE,
            device_map="auto",
        )
        print(f"✅ Merged model loaded from {MODEL_PATH}")
    else:
        # Load base model then apply LoRA adapter
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=DTYPE,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
        print(f"✅ Base model + LoRA adapter loaded")
    
    model.eval()
    print(f"✅ Model ready on {DEVICE}")
    
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    print("\nMake sure you're in the directory with your trained models:")
    print("  ./gemma2-2b-cuad-fast/")
    print("  ./gemma2-2b-cuad-fast_merged/")
    sys.exit(1)

# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def ask_contract_question(context, question, max_new_tokens=256):
    """
    Ask a question about a contract excerpt
    
    Args:
        context: Contract text excerpt
        question: Question about the contract
        max_new_tokens: Maximum tokens to generate
    
    Returns:
        The model's answer
    """
    # Format input like training data
    prompt = f"""<start_of_turn>user
You are a legal AI assistant specialized in contract analysis. Based on the following contract excerpt, answer the question.

Contract:
{context}

Question:
{question}<end_of_turn>
<start_of_turn>model
"""
    
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Decode
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract just the answer (after "model\n")
    if "<start_of_turn>model" in full_response:
        answer = full_response.split("<start_of_turn>model")[-1].strip()
    else:
        answer = full_response
    
    return answer

# ============================================================================
# TEST EXAMPLES
# ============================================================================

print(f"\n{'='*70}")
print("TESTING MODEL WITH SAMPLE CONTRACTS")
print('='*70)

# Example 1: Termination Clause
print("\n" + "="*70)
print("TEST 1: Termination Clause")
print("="*70)

contract1 = """
This Agreement shall commence on January 1, 2024 and continue for an initial 
term of three (3) years. Either party may terminate this Agreement with ninety 
(90) days written notice. In the event of termination, all outstanding payments 
shall be due within thirty (30) days.
"""

question1 = "How much notice is required to terminate this agreement?"

print(f"\n📄 Contract:\n{contract1.strip()}\n")
print(f"❓ Question: {question1}\n")
print(f"🤖 Answer: ", end="", flush=True)

answer1 = ask_contract_question(contract1, question1)
print(f"{answer1}\n")


# Example 2: Liability Cap
print("="*70)
print("TEST 2: Liability Limitations")
print("="*70)

contract2 = """
The total liability of Provider under this Agreement shall not exceed the total 
fees paid by Client in the twelve (12) months preceding the claim. Provider shall 
not be liable for any indirect, incidental, or consequential damages. This 
limitation applies to all claims, whether based in contract, tort, or otherwise.
"""

question2 = "What is the maximum liability amount under this contract?"

print(f"\n📄 Contract:\n{contract2.strip()}\n")
print(f"❓ Question: {question2}\n")
print(f"🤖 Answer: ", end="", flush=True)

answer2 = ask_contract_question(contract2, question2)
print(f"{answer2}\n")


# Example 3: Payment Terms
print("="*70)
print("TEST 3: Payment Terms")
print("="*70)

contract3 = """
Client agrees to pay Provider a monthly fee of $5,000 USD, payable within 
fifteen (15) days of invoice date. Late payments shall incur interest at 
1.5% per month. Provider reserves the right to suspend services if payment 
is more than thirty (30) days overdue.
"""

question3 = "When are payments due?"

print(f"\n📄 Contract:\n{contract3.strip()}\n")
print(f"❓ Question: {question3}\n")
print(f"🤖 Answer: ", end="", flush=True)

answer3 = ask_contract_question(contract3, question3)
print(f"{answer3}\n")


# Example 4: Confidentiality
print("="*70)
print("TEST 4: Confidentiality Period")
print("="*70)

contract4 = """
All confidential information disclosed during the term of this Agreement shall 
remain confidential for a period of five (5) years after termination. The 
receiving party shall not disclose such information to any third party without 
prior written consent.
"""

question4 = "How long must confidential information be kept secret?"

print(f"\n📄 Contract:\n{contract4.strip()}\n")
print(f"❓ Question: {question4}\n")
print(f"🤖 Answer: ", end="", flush=True)

answer4 = ask_contract_question(contract4, question4)
print(f"{answer4}\n")

# ============================================================================
# INTERACTIVE MODE
# ============================================================================

print("="*70)
print("INTERACTIVE MODE")
print("="*70)
print("\nYou can now ask questions about your own contract text!")
print("Type 'quit' to exit\n")

while True:
    print("-" * 70)
    print("Enter contract text (or 'quit' to exit):")
    print("(Press Enter twice when done)")
    
    lines = []
    while True:
        line = input()
        if line.lower() == 'quit':
            print("\n👋 Goodbye!")
            sys.exit(0)
        if line == '' and len(lines) > 0:
            break
        lines.append(line)
    
    if not lines:
        continue
        
    contract = '\n'.join(lines)
    
    print("\nEnter your question:")
    question = input()
    
    if question.lower() == 'quit':
        print("\n👋 Goodbye!")
        break
    
    print(f"\n🤖 Answer: ", end="", flush=True)
    answer = ask_contract_question(contract, question)
    print(f"{answer}\n")

print("\n" + "="*70)
print("🎉 Model testing complete!")
print("="*70)
