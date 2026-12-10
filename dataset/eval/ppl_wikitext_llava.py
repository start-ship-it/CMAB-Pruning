import os

# Optional: configure Hugging Face mirror endpoint
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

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


def evaluate_perplexity(
    model,
    processor,
    dataset_name="wikitext",
    dataset_config="wikitext-2-raw-v1",
    window_size=2048,
    device="cuda",
):
    """Evaluate perplexity (PPL) of the LLaVA model on WikiText-2 using non-overlapping strided windows."""
    print(f"Loading dataset: {dataset_name} ({dataset_config})...")
    testdata = load_dataset(dataset_name, dataset_config, split="test")

    print("Tokenizing data...")
    test_text = "\n\n".join(testdata["text"])

    # Access the text tokenizer via processor.tokenizer
    tokenizer = processor.tokenizer
    encodings = tokenizer(test_text, return_tensors="pt")

    stride = window_size
    total_tokens = encodings.input_ids.size(1)
    nlls = []

    print(f"Total tokens: {total_tokens}. Start evaluating WikiText PPL for LLaVA...")
    model.eval()

    with torch.no_grad():
        for begin_loc in tqdm(range(0, total_tokens, stride)):
            end_loc = min(begin_loc + window_size, total_tokens)
            trg_len = end_loc - begin_loc

            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
            target_ids = input_ids.clone()

            # Without pixel_values, LLaVA runs text-only causal forward passes
            outputs = model(input_ids=input_ids, labels=target_ids)

            neg_log_likelihood = outputs.loss
            nlls.append(neg_log_likelihood * trg_len)

            if end_loc == total_tokens:
                break

    # Compute overall perplexity (PPL)
    ppl = torch.exp(torch.stack(nlls).sum() / total_tokens)
    print("\n========== Evaluation Result ==========")
    print("Model: LLaVA-1.5-7B")
    print(f"Dataset: {dataset_name}")
    print(f"Perplexity (PPL): {ppl.item():.4f}")
    print("=======================================\n")

    return ppl.item()


if __name__ == "__main__":
    set_seed(42)

    # Specify local path to the LLaVA-1.5-7B checkpoint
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

    # Run WikiText-2 perplexity evaluation
    evaluate_perplexity(model, processor, device="cuda")
