#!/usr/bin/env python3
"""
Inference script for Gemma 3 12B finetuned on CUAD dataset
Optimized for AMD Instinct MI50 with ROCm
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse

# ============================================================================
# CONFIGURATION
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Test finetuned Gemma 2 9B on CUAD")
    parser.add_argument("--model", type=str, default="./gemma3-cuad-finetuned",
                      help="Path to finetuned model")
    parser.add_argument("--base_model", type=str, default="google/gemma-2-9b-it",
                      help="Base model name")
    parser.add_argument("--merged", action="store_true",
                      help="Use merged model instead of LoRA adapter")
    parser.add_argument("--interactive", action="store_true",
                      help="Run in interactive mode")
    return parser.parse_args()

# ============================================================================
# LOAD MODEL
# ============================================================================

def load_model(model_path, base_model_name, use_merged=False):
    """Load the finetuned model"""
    
    print("="*70)
    print("LOADING MODEL")
    print("="*70)
    
    # Check ROCm
    if not torch.cuda.is_available():
        raise RuntimeError("No ROCm device found!")
    
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Using dtype: {dtype}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if use_merged:
        # Load merged model
        print(f"Loading merged model from: {model_path}")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        model = model.to("cuda:0")
    else:
        # Load base model + LoRA adapter
        print(f"Loading base model: {base_model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        base_model = base_model.to("cuda:0")
        
        print(f"Loading LoRA adapter from: {model_path}")
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.merge_and_unload()  # Merge for faster inference
    
    model.eval()
    print("✅ Model loaded successfully\n")
    
    return model, tokenizer

# ============================================================================
# INFERENCE
# ============================================================================

def generate_response(model, tokenizer, contract, question, max_length=512):
    """Generate response for a contract question"""
    
    # Format prompt
    prompt = f"""<start_of_turn>user
You are a legal AI assistant specialized in contract analysis. Based on the following contract excerpt, answer the question.

Contract:
{contract}

Question:
{question}<end_of_turn>
<start_of_turn>model
"""
    
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_length,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # Decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    # Extract only the model's response
    try:
        response = response.split("<start_of_turn>model")[-1]
        response = response.split("<end_of_turn>")[0].strip()
    except:
        pass
    
    return response

# ============================================================================
# INTERACTIVE MODE
# ============================================================================

def interactive_mode(model, tokenizer):
    """Run in interactive mode"""
    
    print("="*70)
    print("INTERACTIVE MODE - CUAD Contract Analysis")
    print("="*70)
    print("\nType 'quit' to exit, 'clear' to clear screen")
    print("You'll be prompted for a contract excerpt and a question.\n")
    
    while True:
        print("-" * 70)
        contract = input("\n📄 Contract excerpt (or 'quit' to exit):\n").strip()
        
        if contract.lower() == 'quit':
            print("Goodbye!")
            break
        
        if contract.lower() == 'clear':
            print("\n" * 50)
            continue
        
        if not contract:
            continue
        
        question = input("\n❓ Question:\n").strip()
        
        if not question:
            print("Please provide a question.")
            continue
        
        print("\n💭 Generating response...")
        response = generate_response(model, tokenizer, contract, question)
        
        print(f"\n✅ Answer:\n{response}\n")

# ============================================================================
# BATCH TESTING
# ============================================================================

def batch_test(model, tokenizer):
    """Run batch testing with sample contracts"""
    
    test_cases = [
        {
            "contract": "This Agreement shall commence on the Effective Date and continue for a period of three (3) years (the 'Initial Term'). Upon expiration of the Initial Term, this Agreement shall automatically renew for successive one (1) year terms unless either party provides written notice of non-renewal at least sixty (60) days prior to the expiration of the then-current term.",
            "question": "What is the duration of the initial contract term?"
        },
        {
            "contract": "The Company agrees to indemnify, defend and hold harmless the Consultant and its officers, directors, employees, agents and affiliates from and against any and all claims, damages, liabilities, costs and expenses (including reasonable attorneys' fees) arising out of or resulting from the Company's breach of this Agreement or negligence.",
            "question": "Does the contract contain an indemnification clause?"
        },
        {
            "contract": "Either party may terminate this Agreement upon thirty (30) days prior written notice to the other party. In the event of termination by Client without cause, Client shall pay Contractor for all services performed up to the date of termination plus any expenses incurred.",
            "question": "How can the contract be terminated?"
        },
    ]
    
    print("="*70)
    print("BATCH TESTING MODE")
    print("="*70)
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"TEST CASE {i}/{len(test_cases)}")
        print(f"{'='*70}")
        
        print(f"\n📄 Contract:\n{test['contract'][:200]}...")
        print(f"\n❓ Question:\n{test['question']}")
        
        response = generate_response(model, tokenizer, test['contract'], test['question'])
        
        print(f"\n✅ Answer:\n{response}")
        print()

# ============================================================================
# MAIN
# ============================================================================

def main():
    args = parse_args()
    
    # Load model
    model, tokenizer = load_model(args.model, args.base_model, args.merged)
    
    if args.interactive:
        # Interactive mode
        interactive_mode(model, tokenizer)
    else:
        # Batch testing mode
        batch_test(model, tokenizer)
        
        print("\n" + "="*70)
        print("💡 Tip: Use --interactive flag for interactive mode")
        print("="*70)

if __name__ == "__main__":
    main()
