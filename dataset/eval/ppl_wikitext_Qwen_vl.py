import os

# Optional: configure Hugging Face mirror endpoint
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import random

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor


def set_seed(seed=42):
    """Fix all random seeds to ensure full experimental reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Enforce deterministic cuDNN execution
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"🌱 Global seed set to {seed} for reproducibility.")


def evaluate_perplexity(
    model,
    processor,
    dataset_name="wikitext",
    dataset_config="wikitext-2-raw-v1",
    window_size=2048,
    device="cuda",
):
    """Evaluate model perplexity (PPL) on WikiText-2 using non-overlapping strided windows."""
    print(f"Loading dataset: {dataset_name} ({dataset_config})...")
    # Load test split
    testdata = load_dataset(dataset_name, dataset_config, split="test")

    # Concatenate all samples into a continuous sequence
    print("Tokenizing data...")
    test_text = "\n\n".join(testdata["text"])

    # Retrieve text tokenizer
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    encodings = tokenizer(test_text, return_tensors="pt")

    stride = window_size  # Non-overlapping sliding window
    total_tokens = encodings.input_ids.size(1)
    nlls = []  # Store weighted negative log-likelihoods

    print(f"Total tokens: {total_tokens}. Start evaluating PPL...")
    model.eval()

    with torch.no_grad():
        # Iterate over non-overlapping chunks of length window_size
        for begin_loc in tqdm(range(0, total_tokens, stride)):
            end_loc = min(begin_loc + window_size, total_tokens)
            trg_len = end_loc - begin_loc

            # Slice current window and move to target device
            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
            target_ids = input_ids.clone()

            # Forward pass automatically computes causal language modeling loss
            outputs = model(input_ids=input_ids, labels=target_ids)

            # Mean NLL loss for the current chunk
            neg_log_likelihood = outputs.loss

            # Weight by actual chunk length to account for a shorter final window
            nlls.append(neg_log_likelihood * trg_len)

            if end_loc == total_tokens:
                break

    # Compute overall perplexity (PPL)
    ppl = torch.exp(torch.stack(nlls).sum() / total_tokens)
    print("\n========== Evaluation Result ==========")
    print(f"Dataset: {dataset_name}")
    print(f"Perplexity (PPL): {ppl.item():.4f}")
    print("=======================================\n")

    return ppl.item()


# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    # 1. Set global random seed
    set_seed(42)

    # 2. Specify model path (dense baseline or pruned checkpoint)
    model_path = "./qwen2.5-vl-7b-cmab-50"

    print(f"📦 Loading Model and Processor from: {model_path}")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # 3. Load model in bfloat16 with FlashAttention-2
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )

    # 4. Run WikiText-2 perplexity evaluation
    evaluate_perplexity(model, processor, device="cuda")
