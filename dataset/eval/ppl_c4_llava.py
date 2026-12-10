import os
import random

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration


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
    """Evaluate perplexity (PPL) of the LLaVA model on the C4 validation dataset."""
    print("Loading local C4 validation dataset...")
    # Ensure the path points to your local C4 validation file
    valdata = load_dataset(
        "json",
        data_files="./c4_local_data/en/c4-validation.00000-of-00008.json.gz",
        split="train",
    )

    if max_samples is not None and max_samples < len(valdata):
        print(f"Dataset loaded. Slicing the first {max_samples} samples...")
        valdata = valdata.select(range(max_samples))

    print("Tokenizing data...")
    test_text = "\n\n".join(valdata["text"])

    # Access the text tokenizer via processor.tokenizer
    tokenizer = processor.tokenizer
    encodings = tokenizer(test_text, return_tensors="pt")

    stride = window_size
    total_tokens = encodings.input_ids.size(1)
    nlls = []

    print(f"Total tokens: {total_tokens}. Start evaluating C4 PPL for LLaVA...")
    model.eval()

    with torch.no_grad():
        for begin_loc in tqdm(range(0, total_tokens, stride), desc="Evaluating C4"):
            end_loc = min(begin_loc + window_size, total_tokens)
            trg_len = end_loc - begin_loc

            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
            target_ids = input_ids.clone()

            # Without pixel_values, LLaVA processes input_ids as a standard causal language model
            outputs = model(input_ids=input_ids, labels=target_ids)

            neg_log_likelihood = outputs.loss
            nlls.append(neg_log_likelihood * trg_len)

            if end_loc == total_tokens:
                break

    ppl = torch.exp(torch.stack(nlls).sum() / total_tokens)
    print("\n========== C4 Evaluation Result ==========")
    print("Model: LLaVA-1.5-7B")
    print(f"Total Evaluated Tokens: {total_tokens}")
    print(f"Perplexity (PPL): {ppl.item():.4f}")
    print("==========================================\n")

    return ppl.item()


if __name__ == "__main__":
    set_seed(42)

    # Set the path to your LLaVA model checkpoint (dense or pruned)
    # model_path = "./models/llava-1.5-7b-hf"
    model_path = "./llava-1.5-7b-cmab-50"

    print(f"📦 Loading LLaVA Model and Processor from: {model_path}")
    processor = AutoProcessor.from_pretrained(model_path)

    # Load model using LlavaForConditionalGeneration
    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
    )

    # Run C4 perplexity evaluation
    # LLaVA-1.5 supports a max context length of 4096; 2048 is used for evaluation stability
    evaluate_c4_perplexity(model, processor, window_size=2048, max_samples=2000, device="cuda")
