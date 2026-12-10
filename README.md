<div align="center">

# CMAB: A Cross-Modal Activation Balance-Aware Pruning Method for MLLMs (Expert Systems with Applications)

</div>

- **Paper**：["A Cross-Modal Activation Balance-Aware Pruning Method for MLLMs"](https://doi.org/10.1016/j.eswa.2026.135435).
- **Authors**: [Qi Wu](https://orcid.org/0009-0003-9430-9817), [Rui Pan](https://orcid.org/0009-0002-0411-3398), [Jiaqi Zhao](https://orcid.org/0009-0000-6063-7351), [Zecheng Liu](https://orcid.org/0009-0003-5292-8708), [Wenhui Liu](https://orcid.org/0009-0007-7009-7361), [Xiaoyan Chen](https://orcid.org/0000-0002-4456-660X)

```bibtex
@article{WU2026135435,
  title   = {A Cross-Modal Activation Balance-Aware Pruning Method for Multimodal Large Language Models},
  journal = {Expert Systems with Applications},
  pages   = {135435},
  year    = {2026},
  issn    = {0957-4174},
  doi     = {https://doi.org/10.1016/j.eswa.2026.135435},
  url     = {https://www.sciencedirect.com/science/article/pii/S095741742604337X},
  author  = {Qi Wu and Rui Pan and Jiaqi Zhao and Zecheng Liu and Wenhui Liu and Xiaoyan Chen}
}

```

## 🌟 Highlights

- **Theoretical Foundation**: We reveal that the fundamental cause of weight evaluation distortion in MLLM pruning is the heterogeneous distribution between visual and textual features under the OBD framework.
- **Cross-Modal Feature Decoupling (CFD)**: Mitigates inter-modality magnitude biases and constructs a fair relative metric space for activations.
- **Dynamic Information Fusion**: Employs a Linear Routing Functional (LRF) and Sparsity-Aware Temperature Modulation Mechanism (TMM) to achieve fine-grained, depth-adaptive modal balancing across Transformer layers.
- **Training-Free & Fast**: Achieves performance comparable to computationally expensive second-order methods using only first-order computational cost.

<div align="center">
    <img width="13027" height="3248" alt="Figure2_01" src="https://github.com/user-attachments/assets/850ff315-cb35-4810-872b-099232105199" /> 
    <p><em>Figure 1: The overall architecture of the Cross-Modal Activation Balance-Aware (CMAB) Pruning Method.</em></p>
</div>

---

## 📊 Main Results

CMAB demonstrates highly competitive parameter compression across multiple MLLM architectures([LLaVA](https://github.com/haotian-liu/LLaVA),[Qwen](https://github.com/QwenLM/Qwen) ) on both multimodal cognitive reasoning and text-only language modeling tasks.

**Zero-shot performance of [LLaVA-1.5-7B](https://www.modelscope.cn/models/llava-hf/llava-1.5-7b-hf) at 50% sparsity:**

| Method | [TextVQA]([https://textvqa.org/](https://www.modelscope.cn/datasets/lmms-lab/textvqa))↑ | [ChartQA](https://www.modelscope.cn/datasets/swift/ChartQA)↑ | [MME](https://www.modelscope.cn/datasets/lmms-lab/MME)↑ | [POPE](https://www.modelscope.cn/datasets/lmms-lab/POPE)↑ | [MMBench](https://www.modelscope.cn/datasets/lmms-lab/MMBench_CN)↑ | Rel_ACC(%)↑ | [WikiText](https://www.modelscope.cn/datasets/modelscope/wikitext/)↓ | [C4](https://www.modelscope.cn/datasets/allenai/c4)↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100.00 | 6.83 | 9.27 | 100.00 |
| [Magnitude](https://github.com/magnitudedev/magnitude) | 39.54 | 12.68 | 29.73/36.00 | 71.50 | 65.00 | 73.86 | 13.17 | 21.04 | 47.96 |
| [SparseGPT](https://github.com/ist-daslab/sparsegpt) | 44.13 | 14.92 | **35.54**/**67.02** | **83.17** | <u>70.08</u> | **90.40** | 9.52 | 12.50 | 72.95 |
| [RIA](https://github.com/biomedical-cybernetics/Relative-importance-and-activation-pruning) | <u>44.99</u> | <u>15.36</u> | 28.84/<u>65.85</u> | <u>82.17</u> | 69.02 | 87.72 | 8.86 | 11.77 | 77.92 |
| [OWL](https://github.com/luuyin/OWL) | 44.08 | 14.68 | 28.26/46.50 | 77.00 | 66.97 | 80.60 | 9.52 | 12.07 | 74.37 |
| [ECoFLaP](https://github.com/ylsung/ECoFLaP) | 43.91 | 15.04 | 29.24/59.48 | 80.17 | 66.73 | 84.84 | 10.12 | 13.03 | 69.32 |
| [Wanda](https://github.com/locuslab/wanda) | 44.91 | **15.80** | 30.71/65.72 | 81.70 | 69.50 | 88.83 | <u>8.76</u> | <u>11.52</u> | <u>79.22</u> |
| **CMAB(Ours)** | **45.17** | **15.80** | <u>33.21</u>/65.32 | 81.67 | **70.17** | <u>89.96</u> | **8.67** | **11.47** | **79.80** |

**Zero-shot performance of [LLaVA-v1.6-Mistral-7B](https://www.modelscope.cn/models/llava-hf/llava-v1.6-mistral-7b-hf) at 50% sparsity:**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 65.60 | 53.08 | 37.69/75.30 | 88.17 | 78.21 | 100.00 | 6.82 | 10.07 | 100.00 |
| Magnitude | 58.92 | 43.56 | 34.73/65.65 | 82.00 | 74.52 | 89.91 | 8.46 | 12.41 | 80.88 |
| SparseGPT | 61.59 | **46.76** | 37.46/**70.24** | 86.83 | 76.77 | 95.20 | 8.50 | 12.32 | 80.99 |
| RIA | 63.58 | 46.60 | **40.45**/67.89 | 80.33 | 76.89 | <u>95.25</u> | <u>8.22</u> | 12.15 | 82.92 |
| OWL | 62.61 | 45.48 | 36.56/45.08 | 87.67 | <u>77.13</u> | 89.34 | 8.75 | 12.53 | 79.15 |
| ECoFLaP | **63.77** | 45.20 | 35.49/66.54 | 87.50 | 73.97 | 93.11 | 9.25 | 14.40 | 71.83 |
| Wanda | <u>63.63</u> | 44.32 | <u>38.21</u>/67.84 | <u>88.33</u> | 76.59 | 95.00 | 8.24 | <u>12.10</u> | <u>83.00</u> |
| **CMAB(Ours)** | 63.40 | <u>46.72</u> | **40.45**/<u>69.25</u> | **88.50** | **77.92** | **97.32** | **8.15** | **11.97** | **83.90** |

**Note: Bold and <u>underlined</u> values denote the best and second-best results among pruned models, respectively.**

---

## 🚀 Quick Start

### 1. Environment Setup

We recommend using Conda to manage the environment. The codebase has been strictly tested on an **NVIDIA RTX 4080 SUPER** GPU with the following core dependencies:
- **Python**: 3.10
- **PyTorch**: 2.1.2+cu121
- **Transformers**: 4.44.2
- **Flash Attention**: 2.5.8

Clone this repository and set up the environment:

```bash
git clone https://github.com/start-ship-it/CMAB-Pruning.git
cd CMAB-Pruning

# Create and activate a conda environment
conda create -n cmab python=3.10 -y
conda activate cmab

# Install PyTorch (CUDA 12.1)
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121

# Install exact versions of core dependencies to ensure reproducibility
pip install transformers==4.44.2
pip install flash-attn==2.5.8 --no-build-isolation

# Install remaining dependencies
pip install -e .
```
### 2. Prepare Calibration Data

CMAB requires a hybrid calibration dataset comprising both text-only and vision-language samples to accurately balance cross-modal activations. To ensure statistical robustness, evaluations are conducted across five distinct random seeds(`42`, `2026`, `3407`, `0`, `1024`).

**Vision-Language Datasets:**
- [ChartQA](https://github.com/vis-nlp/ChartQA) | [DocVQA](https://github.com/anisha2102/docvqa) | [LLaVA-COCO](https://huggingface.co/datasets/lmms-lab-encoder/llava-bench-coco) | [ScienceQA](https://scienceqa.github.io/) | [ShareGPT4V](https://github.com/ShareGPT4Omni/ShareGPT4V) | [TextCaps](https://huggingface.co/datasets/lmms-lab-encoder/TextCaps)
  
**Text-Only Datasets:**  
- [ShareGPT (Clean)](https://huggingface.co/datasets/philschmid/sharegpt-raw/tree/main) | [Alpaca](https://huggingface.co/datasets/shibing624/alpaca-zh/tree/main) | [WikiText-2](https://huggingface.co/datasets/mindchain/wikitext2)

*Note: Data extraction and merging scripts are provided in the `dataset/` directory to streamline this process.*

### 3. Run CMAB Pruning
Execute the corresponding Python script for your target architecture. For example, to prune the `LLaVA-v1.6-Mistral-7B` model, run the following command:
```bash
python cmab_llava_v1.6_mistral_7B_Ada.py 
```

### 4. Fine-tuning(Lora/Full)
[ms-swift](https://github.com/modelscope/ms-swift)  
[LLaMA Factory](https://github.com/hiyouga/LLaMAFactory)

### 5. 2:4 Sparse 
```bash
python cmab_llava_v1.6_mistral_7B_2:4.py 
```
### 6. Evaluation
We rely on standardized, open-source evaluation frameworks to ensure rigorous and reproducible zero-shot benchmarking across all tasks.
- For **Qwen** Architectures: We utilize [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) for specialized assessmentsmodel.
- For **LLaVA** Architectures: We utilize [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) for comprehensive evaluation on multimodal benchmarks.
