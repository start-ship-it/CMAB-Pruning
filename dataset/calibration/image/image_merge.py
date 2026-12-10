# image_merge.py
import json
import os
import random


def merge_and_shuffle(base_dir, input_files, output_json_name, extract_num, global_shuffle_seed=2026):
    print(f"🔄 Step 1: Merging datasets (truncating first {extract_num} samples from each dataset)...")

    all_data = []

    # 1. Iterate through and truncate all sub-datasets
    for rel_file_path in input_files:
        full_path = os.path.join(base_dir, rel_file_path)

        if not os.path.exists(full_path):
            print(f"⚠️ File not found, skipped: {rel_file_path}")
            continue

        dataset_rel_dir = os.path.dirname(rel_file_path)
        dataset_name = dataset_rel_dir.split("/")[0]

        count = 0
        with open(full_path, "r", encoding="utf-8") as f:
            for line in f:
                # Truncation logic: stop reading once the target extract_num is reached
                if count >= extract_num:
                    break

                if line.strip():
                    record = json.loads(line)

                    # Resolve relative image path
                    original_img_path = record["image"]
                    corrected_img_path = os.path.join(dataset_rel_dir, original_img_path)
                    record["image"] = corrected_img_path
                    record["source_dataset"] = dataset_name

                    all_data.append(record)
                    count += 1

        print(f"✅ Successfully extracted and updated {count} samples from {dataset_name}")

    # 2. Global shuffling: shuffle all truncated samples using the specified random seed
    print(
        f"\n🎲 Step 2: Shuffling {len(all_data)} merged samples globally (Seed={global_shuffle_seed})..."
    )
    random.seed(global_shuffle_seed)
    random.shuffle(all_data)

    # 3. Export and save
    output_path = os.path.join(base_dir, output_json_name)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)

    print("\n🎉 [Done] Dataset truncation and global shuffling completed!")
    print(f"💾 Final calibration dataset saved to: {output_path}")


if __name__ == "__main__":
    BASE_DIR = "./data/image"

    input_jsonl_files = [
        "chartqa_sampled/chartqa_seed2026/chartqa_test_256.jsonl",
        # "docvqa_sampled/documentvqa_seed2026/documentvqa_validation_256.jsonl",
        "llava_coco_sampled/llava_coco_seed2026/llava_coco_256.jsonl",
        "scienceqa_sampled/scienceqa_seed2026/scienceqa_val_256.jsonl",
        "sharegpt4v_sampled/llava_instruct_seed2026/llava_instruct_256.jsonl",
        "textcaps_sampled/textcaps_seed2026/textcaps_val_256.jsonl",
    ]

    # Number of samples to extract per dataset
    x = 32

    # Dynamically generate output filename (e.g., mixed_calibration_192.json)
    OUTPUT_FILE = f"mixed_calibration_{6 * x}.json"

    merge_and_shuffle(
        base_dir=BASE_DIR,
        input_files=input_jsonl_files,
        output_json_name=OUTPUT_FILE,
        extract_num=x,
        global_shuffle_seed=2026,  # Random seed for global shuffling
    )
