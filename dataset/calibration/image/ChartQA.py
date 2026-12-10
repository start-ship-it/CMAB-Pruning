# ChartQA.py
import os

# ==========================================
# Network configuration: clear proxy variables and set HF endpoint
# ==========================================
# 1. Clear proxy environment variables to avoid connection errors
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)

# 2. Configure Hugging Face mirror endpoint
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
from datasets import load_dataset


def download_and_sample_chartqa(seed=42, num_samples=256, output_dir="./chartqa_sampled"):
    print("📥 Downloading the official ChartQA test split from Hugging Face...")

    # Load test split
    dataset = load_dataset("HuggingFaceM4/ChartQA", split="test")
    print(f"✅ Loaded full test split ({len(dataset)} samples).")

    print(f"🎲 Shuffling with Seed={seed} and selecting {num_samples} samples...")
    sampled_dataset = dataset.shuffle(seed=seed).select(range(num_samples))

    # Standardize directory layout to match COCO/LLaVA format
    save_dir = os.path.join(output_dir, f"chartqa_seed{seed}")
    img_dir = os.path.join(save_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    jsonl_path = os.path.join(save_dir, f"chartqa_test_{num_samples}.jsonl")

    print("💾 Saving images and JSONL annotations locally...")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for i, item in enumerate(sampled_dataset):
            image = item["image"]
            query = item["query"]
            label = item["label"]

            img_filename = f"chartqa_{i}.png"
            img_path = os.path.join(img_dir, img_filename)
            image.convert("RGB").save(img_path)

            # Standardize relative image path format inside JSONL
            record = {
                "id": f"seed{seed}_{i}",
                "image": f"images/{img_filename}",
                "query": query,
                "label": label,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("🎉 Download and extraction completed!")
    print(f"📄 Annotation file: {jsonl_path}")
    print(f"🖼️ Image directory: {img_dir}")
    print(f"📁 Output directory: {save_dir}")


if __name__ == "__main__":
    download_and_sample_chartqa(seed=1024, num_samples=256)
