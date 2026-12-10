# text_merge.py
import json
import os
import random


def merge_and_sample_jsonl(file_paths, output_path, seed=3407, x_per_dataset=256):
    """
    Core pipeline: truncate the first x samples from each individual dataset,
    merge all truncated subsets, and perform a global shuffle before saving.
    """
    print(f"🔄 Starting processing: truncating the first x={x_per_dataset} samples from each dataset...")
    combined_data = []

    # 1. Load each dataset individually and truncate first
    for file_path in file_paths:
        if not os.path.exists(file_path):
            print(f"⚠️ File not found: {file_path}")
            continue

        dataset_lines = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    dataset_lines.append(json.loads(line.strip()))

        # Core logic: truncate the first x samples from the current dataset before merging
        sampled_lines = dataset_lines[:x_per_dataset]
        combined_data.extend(sampled_lines)

        print(
            f"  - Loaded {len(dataset_lines)} total samples from {os.path.basename(file_path)}, "
            f"kept {len(sampled_lines)} samples."
        )

    print(f"\n✅ Dataset truncation completed! Total merged samples: {len(combined_data)}.")

    # 2. Merge and shuffle globally using a unified random seed
    print(f"🎲 Shuffling merged samples globally with Seed={seed}...")
    random.seed(seed)
    random.shuffle(combined_data)

    # 3. Write the final merged dataset to a JSONL file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"💾 Saving to: {output_path}...")

    with open(output_path, "w", encoding="utf-8") as f:
        for item in combined_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("🎉 Multi-source text-only calibration dataset generated successfully!")


if __name__ == "__main__":
    SEED = 1024

    # Set the number of samples (x) to truncate from each dataset.
    # For example, setting x=128 merges 3 datasets into 3 * 128 = 384 samples.
    X_PER_DATASET = 256

    BASE_DIR = "./data/text"

    INPUT_FILES = [
        os.path.join(BASE_DIR, f"alpaca_seed{SEED}", "alpaca_500.jsonl"),
        os.path.join(BASE_DIR, f"sharegpt_clean_seed{SEED}", "sharegpt_clean_500.jsonl"),
        os.path.join(BASE_DIR, f"wikitext2_seed{SEED}", "wikitext2_500.jsonl"),
    ]

    # INPUT_FILES = [
    #     os.path.join(BASE_DIR, "alpaca_seed2026", "alpaca_500.jsonl"),
    #     os.path.join(BASE_DIR, "sharegpt_clean_seed2026", "sharegpt_clean_500.jsonl"),
    #     os.path.join(BASE_DIR, "wikitext2_seed2026", "wikitext2_500.jsonl"),
    # ]

    # Automatically compute total sample count for the output filename (e.g., 3 * 256 = 768)
    total_samples = X_PER_DATASET * len(INPUT_FILES)
    OUTPUT_FILE = os.path.join(BASE_DIR, f"mixed_text_seed{SEED}_{total_samples}.jsonl")

    merge_and_sample_jsonl(
        file_paths=INPUT_FILES,
        output_path=OUTPUT_FILE,
        seed=SEED,
        x_per_dataset=X_PER_DATASET,
    )
