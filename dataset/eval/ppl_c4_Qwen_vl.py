import os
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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"🌱 Global seed set to {seed} for reproducibility.")


def evaluate_c4_perplexity(model, processor, window_size=2048, max_samples=2000, device="cuda"):
    """Evaluate model perplexity (PPL) on the C4 validation dataset using a local json.gz file."""
    print("Loading local C4 validation dataset...")
    # Load the local C4 validation split (single-file JSON loading defaults to the 'train' split name)
    valdata = load_dataset(
        "json",
        data_files="./c4_local_data/en/c4-validation.00000-of-00008.json.gz",
        split="train",
    )

    # Memory safeguard: evaluate on the first max_samples documents to prevent CPU RAM OOM
    if max_samples is not None and max_samples < len(valdata):
        print(
            f"Dataset loaded. Slicing the first {max_samples} samples for evaluation to prevent CPU RAM OOM..."
        )
        valdata = valdata.select(range(max_samples))

    # Concatenate text samples
    print("Tokenizing data (this might take a minute)...")
    test_text = "\n\n".join(valdata["text"])

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    encodings = tokenizer(test_text, return_tensors="pt")

    stride = window_size
    total_tokens = encodings.input_ids.size(1)
    nlls = []

    print(f"Total tokens: {total_tokens}. Start evaluating C4 PPL...")
    model.eval()

    with torch.no_grad():
        for begin_loc in tqdm(range(0, total_tokens, stride), desc="Evaluating C4"):
            end_loc = min(begin_loc + window_size, total_tokens)
            trg_len = end_loc - begin_loc

            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
            target_ids = input_ids.clone()

            # Forward pass automatically computes causal language modeling loss
            outputs = model(input_ids=input_ids, labels=target_ids)

            neg_log_likelihood = outputs.loss
            nlls.append(neg_log_likelihood * trg_len)

            if end_loc == total_tokens:
                break

    # Compute overall perplexity (PPL)
    ppl = torch.exp(torch.stack(nlls).sum() / total_tokens)
    print("\n========== C4 Evaluation Result ==========")
    print(f"Dataset: C4 (Subset: {max_samples} samples from local file)")
    print(f"Total Evaluated Tokens: {total_tokens}")
    print(f"Perplexity (PPL): {ppl.item():.4f}")
    print("==========================================\n")

    return ppl.item()


# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    # 1. Set global random seed
    set_seed(42)

    # 2. Specify model path (dense baseline or pruned checkpoint)
    model_path = "./qwen2.5-vl-7b-cmab-50"
    # model_path = "./qwen3-vl-8b-cmab-50"

    print(f"📦 Loading Model and Processor from: {model_path}")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # 3. Load model in bfloat16 with FlashAttention-2
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        device_map="auto",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )

    # 4. Run C4 perplexity evaluation
    evaluate_c4_perplexity(model, processor, window_size=2048, max_samples=2000, device="cuda")
