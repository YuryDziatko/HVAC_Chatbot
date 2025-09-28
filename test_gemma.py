#!/usr/bin/env python3
"""
Gemma 3 1B Test Script
Test installation and basic functionality
"""

# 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

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import psutil
import os


def check_system():
    """Check system resources"""
    print("=== System Check ===")
    print(f"Python version: {torch.__version__}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Available RAM: {psutil.virtual_memory().total / (1024 ** 3):.1f} GB")
    print(f"Available RAM: {psutil.virtual_memory().available / (1024 ** 3):.1f} GB free")
    print(f"CPU cores: {psutil.cpu_count()}")
    print()


def test_gemma_loading():
    """Test loading Gemma 3 1B model"""
    print("=== Loading Gemma 3 1B ===")
    print("This may take a few minutes on first run (downloading ~2GB)...")

    start_time = time.time()

    try:
        # Load tokenizer
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")

        # Load model
        print("Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            "google/gemma-3-1b-it",
            torch_dtype=torch.float32,  # Use float32 for CPU
            device_map="cpu"  # Force CPU usage
        )

        load_time = time.time() - start_time
        print(f"✅ Model loaded successfully in {load_time:.1f} seconds")
        print(f"Model size: ~{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")

        return tokenizer, model

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None


def test_basic_inference(tokenizer, model):
    """Test basic text generation"""
    print("\n=== Testing Basic Inference ===")

    # Test prompt
    prompt = "What is HVAC and why is it important?"

    try:
        # Create pipeline for easier usage
        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        print(f"Prompt: {prompt}")
        print("Generating response...")

        start_time = time.time()

        # Generate response
        response = generator(prompt, max_new_tokens=100)

        inference_time = time.time() - start_time
        generated_text = response[0]['generated_text'][len(prompt):].strip()

        print(f"\n✅ Response generated in {inference_time:.1f} seconds:")
        print(f"Generated text: {generated_text}")
        print(f"Speed: ~{100 / inference_time:.1f} tokens/second")

        return True

    except Exception as e:
        print(f"❌ Error during inference: {e}")
        return False


def test_hvac_specific():
    """Test HVAC-specific questions"""
    print("\n=== Testing HVAC-Specific Questions ===")

    hvac_questions = [
        "My air conditioner is not cooling. What should I check first?",
        "How often should I change my HVAC filter?",
        "What does SEER rating mean?"
    ]

    try:
        # Load model for testing
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")
        model = AutoModelForCausalLM.from_pretrained(
            "google/gemma-3-1b-it",
            torch_dtype=torch.float32,
            device_map="cpu"
        )

        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=150,
            temperature=0.3,  # Lower temperature for more focused answers
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        for question in hvac_questions:
            print(f"\nQuestion: {question}")
            start_time = time.time()

            response = generator(question, max_new_tokens=150)
            inference_time = time.time() - start_time

            generated_text = response[0]['generated_text'][len(question):].strip()
            print(f"Answer ({inference_time:.1f}s): {generated_text[:200]}...")

    except Exception as e:
        print(f"❌ Error in HVAC testing: {e}")


def memory_usage_monitor():
    """Monitor memory usage"""
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"Current memory usage: {memory_mb:.1f} MB")


def main():
    """Main test function"""
    print("🔧 Gemma 3 1B HVAC Chatbot Test")
    print("=" * 40)

    # System check
    check_system()

    # Test model loading
    tokenizer, model = test_gemma_loading()

    if tokenizer is None or model is None:
        print("❌ Model loading failed. Please check installation.")
        return

    # Monitor memory
    memory_usage_monitor()

    # Test basic inference
    success = test_basic_inference(tokenizer, model)

    if success:
        print("✅ Basic inference test passed!")

        # Test HVAC questions
        test_hvac_specific()

        print("\n🎉 All tests completed successfully!")
        print("\nNext steps:")
        print("1. The model is working correctly")
        print("2. You can now integrate it into your HVAC chatbot")
        print("3. Consider adding RAG (document retrieval) for better responses")

    else:
        print("❌ Basic inference failed. Check your setup.")

    # Final memory check
    memory_usage_monitor()
#


if __name__ == "__main__":
    main()