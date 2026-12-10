# texcaps.py
import os

# Network configuration: set Hugging Face mirror endpoint before importing HF libraries (optional)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# Prevent the datasets library from caching excessively in memory
os.environ["HF_DATASETS_IN_MEMORY_MAX_SIZE"] = "0"

import gc
import json
import sys
from datasets import load_dataset
from PIL import Image

# Memory safeguard: limit maximum image pixels to prevent decompression bombs / OOM
Image.MAX_IMAGE_PIXELS = 10_000_000


def print_checkpoint(step_name):
    """Memory monitor to track real-time RSS memory usage."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    mem_kb = int(line.split()[1])
                    mem_mb = mem_kb / 1024
                    print(f"[{step_name}] - Current memory usage: {mem_mb:.2f} MB", flush=True)
                    return
    except Exception:
        pass
    print(f"[{step_name}] - Checkpoint passed", flush=True)


def stream_textcaps(seed=0, num_samples=256, output_dir="./textcaps_sampled"):
    dataset_name = "lmms-lab-encoder/TextCaps"
    print(f"🚀 [TextCaps] Starting streaming sampling (Seed={seed})...", flush=True)

    print_checkpoint("Step 1: Calling load_dataset")

    # Enable streaming mode to fetch only required samples
    dataset = load_dataset(
        dataset_name,
        split="val",
        streaming=True,
    )

    print_checkpoint("Step 2: load_dataset succeeded, stream connected")

    # Keep buffer_size small (20) to prevent OOM
    shuffled_dataset = dataset.shuffle(seed=seed, buffer_size=20)

    print_checkpoint("Step 3: Stream shuffle initialized")

    save_dir = os.path.join(output_dir, f"textcaps_seed{seed}")
    img_dir = os.path.join(save_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    jsonl_path = os.path.join(save_dir, f"textcaps_val_{num_samples}.jsonl")

    print_checkpoint("Step 4: Output directories ready, starting data extraction loop")

    extracted_count = 0
    with open(jsonl_path, "w", encoding="utf-8") as f:
        # Iterate with enumerate to track streaming progress
        for i, item in enumerate(shuffled_dataset):
            print_checkpoint(f"Fetched stream item #{i + 1}")

            try:
                if "image" not in item or item["image"] is None:
                    continue

                # Skip oversized images to avoid memory spikes
                img_width, img_height = item["image"].size
                if img_width * img_height > 8_000_000:
                    print(
                        f"  [Skipped] Image dimensions too large ({img_width}x{img_height})",
                        flush=True,
                    )
                    continue

                image = item["image"].convert("RGB")
                query = "Describe this image in detail."

                # Dynamically extract caption field
                label = ""
                for key in ["caption_str", "caption", "text", "answers"]:
                    if key in item and item[key]:
                        label = item[key][0] if isinstance(item[key], list) else item[key]
                        break

                label = str(label).strip()
                if not label:
                    continue

                # Save image
                img_filename = f"textcaps_{extracted_count}.png"
                image.save(os.path.join(img_dir, img_filename))

                # Save annotation
                record = {
                    "id": f"seed{seed}_{extracted_count}",
                    "image": f"images/{img_filename}",
                    "query": query,
                    "label": label,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()  # Flush buffer to disk

                extracted_count += 1
                if extracted_count % 10 == 0 or extracted_count == num_samples:
                    print(
                        f"  ✅ [Progress] Extracted {extracted_count}/{num_samples} samples",
                        flush=True,
                    )

                if extracted_count >= num_samples:
                    break

            except Exception as e:
                print(f"  [Skipped] Error processing item #{i + 1}: {e}", flush=True)
                continue

            finally:
                # Explicitly delete references and trigger garbage collection on every iteration to prevent memory leaks
                if "image" in locals():
                    del image
                if "item" in locals():
                    del item
                gc.collect()

    print(f"🎉 [TextCaps] Extraction completed! Data saved to: {save_dir}", flush=True)


if __name__ == "__main__":
    # Run main extraction pipeline
    stream_textcaps(seed=1024, num_samples=256)
