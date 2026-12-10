### 🧩 Ablation Study

**Table 3 Ablation study of the core components of CMAB on LLaVA-1.5-7B at 50% sparsity:**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100.00 | 6.83 | 9.27 | 100.00 |
| Wanda | 44.91 | **15.80** | 30.71/**65.72** | **81.70** | 69.50 | 88.83 | 8.76 | 11.52 | 79.22 |
| CFD | 44.97 | 15.44 | 32.54/64.83 | 81.33 | 69.02 | 88.87 | 8.71 | **11.43** | 79.76 |
| CFD+LRF | **45.17** | 15.24 | 31.12/62.59 | 81.50 | 69.51 | 87.81 | **8.65** | 11.44 | **80.00** |
| **CFD+LRF+TMM** | **45.17** | **15.80** | **33.21**/65.32 | 81.67 | **70.17** | **89.96** | 8.67 | 11.47 | 79.80 |

**Table 3 Ablation study of the core components of CMAB on LLaVA-1.5-7B at 65% sparsity:**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100 | 6.83 | 9.27 | 100 |
| Wanda | 34.63 | 9.56 | 25.71/**34.47** | 70.33 | **55.52** | 65.04 | 22.39 | 24.67 | 34.04 |
| CFD | 34.92 | 10.16 | **26.25**/31.67 | 68.33 | 52.10 | 64.12 | 22.14 | 23.41 | 35.22 |
| CFD+LRF | 34.42 | **10.40** | 25.54/32.09 | 67.00 | 51.23 | 63.52 | **21.41** | 22.70 | 36.37 |
| **CFD+LRF+TMM** | **35.10** | 10.28 | 25.71/34.24 | **70.50** | 54.68 | **65.66** | 21.42 | **22.56** | **36.49** |

*Note: **Bold** values denote the best results among pruned models.*

**Figure 4 to 5：**
<p align="center">
  <img width="49%" alt="Figure4a_01" src="https://github.com/user-attachments/assets/30e58504-923f-4792-a256-47f142405489" />
  <img width="49%" alt="Figure4b_01" src="https://github.com/user-attachments/assets/e223e127-0b4b-4a45-945b-a3093a036133" />
</p>
<p align="center">
  <img width="98.5%" alt="Figure5_01" src="https://github.com/user-attachments/assets/8cb849cf-6bf3-446a-a5c1-debcb27046b6" />
</p>

