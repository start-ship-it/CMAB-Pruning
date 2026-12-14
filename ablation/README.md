### 📊 Figure 3: Zero-Shot Performance Comparison on LLaVA-1.5-7B (Seed: 42)

Zero-shot multimodal benchmark accuracy (`↑`, higher is better) and language modeling perplexity (`↓`, lower is better) on **LLaVA-1.5-7B** across `40%`, `50%`, `60%`, `65%`, and `70%` sparsity (`seed: 42`). **Bold** indicates the best pruned result, and <u>underlined</u> indicates the second-best pruned result.

**1. 40% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100 | 6.83 | 9.27 | 100 |
| Magnitude | 44.15 | 14.72 | 27.95/47.92 | 79.83 | 71.75 | 82.48 | 9.12 | 12.73 | 73.86 |
| SparseGPT | 46.10 | 16.68 | 39.33/**71.48** | **83.17** | <u>74.09</u> | 96.13 | 8.13 | 10.91 | 84.49 |
| RIA | 46.57 | <u>17.80</u> | <u>39.96</u>/68.91 | 82.67 | **74.46** | <u>96.96</u> | <u>7.69</u> | **10.39** | <u>89.02</u> |
| OWL | 46.13 | 16.96 | 36.47/66.47 | **83.17** | 72.42 | 93.73 | 7.87 | 10.48 | 87.62 |
| ECoFLaP | **46.62** | 17.00 | 37.81/68.89 | 82.33 | 71.56 | 94.68 | 7.84 | 10.63 | 87.16 |
| Wanda | <u>46.59</u> | **17.84** | **40.27**/68.87 | <u>83.00</u> | 74.88 | **97.28** | **7.68** | **10.39** | **89.08** |
| **CMAB(Ours)** | 46.50 | 17.72 | 39.75/<u>69.94</u> | <u>83.00</u> | 73.68 | 96.91 | **7.68** | <u>10.41</u> | 88.99 |

**2. 50% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100 | 6.83 | 9.27 | 100 |
| Magnitude | 39.54 | 12.68 | 29.73/36.00 | 71.50 | 65.00 | 73.86 | 13.17 | 21.04 | 47.96 |
| SparseGPT | 44.13 | 14.92 | **35.54**/**67.02** | **83.17** | <u>70.08</u> | **90.40** | 9.52 | 12.50 | 72.95 |
| RIA | <u>44.99</u> | <u>15.36</u> | 28.84/<u>65.85</u> | <u>82.17</u> | 69.02 | 87.72 | 8.86 | 11.77 | 77.92 |
| OWL | 44.08 | 14.68 | 28.26/46.50 | 77.00 | 66.97 | 80.60 | 9.52 | 12.07 | 74.37 |
| ECoFLaP | 43.91 | 15.04 | 29.24/59.48 | 80.17 | 66.73 | 84.84 | 10.12 | 13.03 | 69.32 |
| Wanda | 44.91 | **15.80** | 30.71/65.72 | 81.70 | 69.50 | 88.83 | 8.76 | 11.52 | 79.22 |
| **CMAB(Ours)** | **45.17** | **15.80** | <u>33.21</u>/65.32 | 81.67 | **70.17** | <u>89.96</u> | **8.67** | **11.47** | **79.80** |

**3. 60% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100 | 6.83 | 9.27 | 100 |
| Magnitude | 20.70 | 2.72 | 19.11/25.51 | 41.83 | 26.14 | 37.21 | 3.55e3 | 8.97e3 | 0.15 |
| SparseGPT | 37.67 | 12.00 | **27.81**/**56.46** | **80.83** | **66.29** | **78.67** | 13.31 | 16.01 | 54.61 |
| RIA | 40.10 | 12.64 | 24.40/<u>41.80</u> | 77.00 | 62.60 | 73.78 | 13.08 | 15.71 | 55.61 |
| OWL | 36.54 | 10.88 | 25.18/31.80 | 62.33 | 52.24 | 63.79 | 19.33 | 21.12 | 39.61 |
| ECoFLaP | 39.89 | 10.64 | 25.36/39.89 | 77.33 | 52.84 | 69.77 | 19.94 | 21.28 | 38.91 |
| Wanda | **40.13** | <u>12.68</u> | 25.40/41.76 | 77.50 | 62.62 | <u>74.32</u> | 13.08 | 15.71 | 55.61 |
| **CMAB(Ours)** | <u>40.11</u> | **13.00** | <u>25.71</u>/35.69 | <u>77.90</u> | <u>62.73</u> | 73.43 | **12.81** | **15.25** | **57.05** |

**4. 65% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100 | 6.83 | 9.27 | 100 |
| Magnitude | 0 | 0.28 | 0/0.04 | 0.01 | 22.56 | 5.18 | 2.01e4 | 1.50e5 | 0.02 |
| SparseGPT | 32.88 | **10.68** | <u>26.12</u>/**46.43** | **78.50** | **56.50** | **70.21** | **19.50** | **20.69** | **39.91** |
| RIA | <u>34.81</u> | 9.56 | 25.80/33.36 | <u>71.00</u> | 55.29 | 64.97 | 24.39 | 24.67 | 32.79 |
| OWL | 32.29 | <u>10.36</u> | **26.34**/33.44 | 50.17 | 43.69 | 58.42 | 42.80 | 31.71 | 22.60 |
| ECoFLaP | 32.68 | 8.48 | 25.67/34.40 | 53.33 | 43.48 | 57.37 | 51.55 | 28.69 | 22.78 |
| Wanda | 34.63 | 9.56 | 25.71/<u>34.47</u> | 70.33 | <u>55.51</u> | 65.04 | 22.39 | 24.67 | 34.04 |
| **CMAB(Ours)** | **35.10** | 10.28 | 25.71/34.24 | 70.50 | 54.68 | <u>65.66</u> | <u>21.42</u> | <u>22.56</u> | <u>36.49</u> |

**5. 70% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100 | 6.83 | 9.27 | 100 |
| Magnitude | 0 | 0 | 0/0 | 0 | 0 | 0 | 7.59e3 | 5.90e3 | 0.12 |
| SparseGPT | **23.30** | **8.24** | **25.18**/**31.37** | **63.50** | **55.44** | **57.60** | **44.17** | **37.64** | **20.04** |
| RIA | 20.29 | 1.52 | <u>6.70</u>/19.26 | <u>50.50</u> | 27.72 | 31.59 | 65.81 | 58.84 | 13.07 |
| OWL | 12.56 | 1.04 | 2.63/18.37 | 48.83 | 12.56 | 22.99 | 119.46 | 83.30 | 8.42 |
| ECoFLaP | 5.58 | 2.40 | 0.18/1.51 | 13.67 | 19.80 | 11.56 | 117.12 | 91.44 | 7.98 |
| Wanda | <u>20.62</u> | 1.76 | 6.61/<u>19.44</u> | 50.17 | 26.73 | <u>31.65</u> | 65.82 | 58.84 | 13.07 |
| **CMAB(Ours)** | 19.08 | <u>2.48</u> | 3.93/15.78 | 50.17 | <u>30.69</u> | 30.71 | <u>58.25</u> | <u>52.86</u> | <u>14.63</u> |


### 📊 Figure 3: Zero-Shot Performance Comparison on LLaVA-v1.6-Mistral-7B (Seed: 42)

Zero-shot multimodal benchmark accuracy (`↑`, higher is better) and language modeling perplexity (`↓`, lower is better) on **LLaVA-v1.6-Mistral-7B** across `40%`, `50%`, `60%`, `65%`, and `70%` sparsity (`seed: 42`). **Bold** indicates the best pruned result, and <u>underlined</u> indicates the second-best pruned result.

**1. 40% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 65.60 | 53.08 | 37.69/75.30 | 88.17 | 78.21 | 100 | 6.82 | 10.07 | 100 |
| Magnitude | 62.87 | 49.72 | 37.59/71.57 | 85.33 | 77.32 | 96.66 | 7.62 | 11.09 | 90.15 |
| SparseGPT | 63.49 | <u>50.28</u> | 37.90/**73.33** | 87.50 | 77.54 | 97.97 | 7.56 | 11.05 | 90.67 |
| RIA | <u>65.03</u> | 49.84 | 38.44/72.46 | **88.33** | **78.16** | <u>98.56</u> | 7.40 | 10.88 | 92.34 |
| OWL | 64.3 | 50.12 | <u>40.09</u>/72.77 | 84.5 | 77.01 | 98.29 | 7.46 | 10.90 | 91.90 |
| ECoFLaP | **65.11** | **50.40** | 37.32/71.48 | <u>87.68</u> | 71.10 | 96.42 | 7.79 | 11.69 | 86.85 |
| Wanda | 64.93 | 49.84 | 39.11/<u>72.94</u> | 86.50 | 73.77 | 97.66 | **7.31** | <u>10.78</u> | <u>93.36</u> |
| **CMAB(Ours)** | 64.63 | 50.04 | **41.83**/72.64 | 87.17 | <u>77.99</u> | **99.81** | <u>7.32</u> | **10.76** | **93.38** |

**2. 50% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 65.60 | 53.08 | 37.69/75.30 | 88.17 | 78.21 | 100 | 6.82 | 10.07 | 100 |
| Magnitude | 58.92 | 43.56 | 34.73/65.65 | 82.00 | 74.52 | 89.91 | 8.46 | 12.41 | 80.88 |
| SparseGPT | 61.59 | **46.76** | 37.46/**70.24** | 86.83 | 76.77 | 95.20 | 8.50 | 12.32 | 80.99 |
| RIA | 63.58 | 46.60 | **40.45**/67.89 | 80.33 | 76.89 | <u>95.25</u> | <u>8.22</u> | 12.10 | <u>83.10</u> |
| OWL | 62.61 | 45.48 | 36.56/45.08 | 87.67 | <u>77.13</u> | 89.34 | 8.75 | 12.53 | 79.15 |
| ECoFLaP | **63.77** | 45.20 | 35.49/66.50 | 87.50 | 73.97 | 93.11 | 9.25 | 14.40 | 71.83 |
| Wanda | <u>63.63</u> | 44.32 | 38.21/67.84 | <u>88.33</u> | 76.59 | 95.00 | 8.24 | <u>12.10</u> | 83.00 |
| **CMAB(Ours)** | 63.40 | <u>46.72</u> | **40.45**/<u>69.25</u> | **88.50** | **77.92** | **97.32** | **8.15** | **11.97** | **83.90** |

**3. 60% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 65.60 | 53.08 | 37.69/75.30 | 88.17 | 78.21 | 100 | 6.82 | 10.07 | 100 |
| Magnitude | 47.97 | 32.04 | 21.25/40.92 | 73.67 | 59.79 | 67.37 | 15.39 | 19.43 | 48.07 |
| SparseGPT | 56.25 | 38.52 | 27.90/61.70 | 84.83 | <u>72.21</u> | 83.80 | **11.25** | **15.55** | **62.69** |
| RIA | **59.68** | <u>40.56</u> | <u>34.01</u>/63.59 | 81.33 | 72.11 | 87.75 | 12.01 | 17.89 | 56.54 |
| OWL | 57.34 | 33.20 | 30.71/60.42 | <u>86.67</u> | 66.56 | 82.51 | 13.90 | 20.12 | 49.56 |
| ECoFLaP | 58.97 | 36.28 | 28.84/60.39 | 85.67 | 64.04 | 82.33 | 16.85 | 28.17 | 38.11 |
| Wanda | <u>59.54</u> | **40.60** | 33.39/<u>63.67</u> | <u>86.67</u> | 71.81 | <u>88.42</u> | 12.02 | 17.90 | 56.50 |
| **CMAB(Ours)** | 59.51 | 40.08 | **35.00**/**66.99** | **87.17** | **72.33** | **89.90** | <u>11.26</u> | <u>16.61</u> | <u>60.60</u> |

**4. 65% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 65.60 | 53.08 | 37.69/75.30 | 88.17 | 78.21 | 100 | 6.82 | 10.07 | 100 |
| Magnitude | 30.49 | 20.00 | 8.62/33.24 | 71.83 | 25.75 | 44.26 | 43.29 | 49.10 | 18.13 |
| SparseGPT | 46.42 | 30.16 | **27.86**/<u>56.86</u> | 82.50 | **65.51** | 75.72 | **14.97** | **19.76** | **48.26** |
| RIA | **55.92** | **32.53** | 27.28/54.29 | **86.17** | 64.08 | <u>78.45</u> | 20.14 | 30.85 | 33.25 |
| OWL | 48.06 | 24.56 | 9.91/32.83 | 74.00 | 46.60 | 55.49 | 24.90 | 35.82 | 27.75 |
| ECoFLaP | 50.37 | 26.52 | 8.84/40.13 | 79.17 | 46.86 | 58.87 | 68.19 | 101.28 | 9.97 |
| Wanda | <u>55.71</u> | <u>32.36</u> | 26.29/53.48 | <u>85.83</u> | 63.09 | 77.45 | 20.20 | 31.07 | 33.09 |
| **CMAB(Ours)** | 55.35 | 31.56 | <u>27.68</u>/**59.08** | 85.00 | <u>65.13</u> | **79.24** | <u>17.13</u> | <u>25.62</u> | <u>39.56</u> |

**5. 70% Sparsity (`seed: 42`)**

| Method | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 65.60 | 53.08 | 37.69/75.30 | 88.17 | 78.21 | 100 | 6.82 | 10.07 | 100 |
| Magnitude | 1.21 | 1.08 | 0.36/0.65 | 0 | 28.71 | 7.07 | 126.87 | 112.32 | 7.17 |
| SparseGPT | 36.54 | 16.60 | **18.17**/**41.45** | **74.67** | 46.70 | **55.77** | **24.91** | **31.57** | **29.64** |
| RIA | <u>42.77</u> | <u>21.40</u> | 4.87/18.65 | 53.33 | 46.53 | 43.86 | 55.11 | 81.01 | 12.40 |
| OWL | 13.79 | 6.16 | 0.36/3.08 | 0 | 37.62 | 14.30 | 50.87 | 71.32 | 13.76 |
| ECoFLaP | 9.35 | 0.52 | 0/0.05 | 0 | 19.80 | 6.77 | 179.56 | 304.20 | 3.55 |
| Wanda | 42.49 | 21.16 | 4.73/18.46 | 52.67 | <u>47.52</u> | 43.70 | 53.44 | 78.34 | 12.81 |
| **CMAB(Ours)** | **44.40** | **21.88** | <u>7.99</u>/<u>27.22</u> | <u>63.17</u> | **49.51** | <u>50.20</u> | <u>42.98</u> | <u>63.81</u> | <u>15.82</u> |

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

### 🧩 Ablation Study on Linear Routing Functional (LRF) Components

Table 4 Ablation study of the linear routing functional (LRF) components on **LLaVA-1.5-7B** at `50%` and `65%` sparsity levels (`seed=42`). **Bold** denotes the best result among pruned variants, and <u>underlined</u> denotes the second-best result.

**1. 50% Sparsity (`seed=42`)**

| Variant | LRF Components Activated | Global $\lambda$ | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | - | - | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100.00 | 6.83 | 9.27 | 100.00 |
| Wanda | - | - | 44.91 | 15.80 | 30.71/65.72 | 81.70 | 69.50 | 88.83 | 8.76 | 11.52 | 79.22 |
| Energy Only | E | 0.4234 | 45.11 | <u>15.28</u> | 30.98/63.12 | <u>81.50</u> | 70.13 | 88.03 | <u>8.67</u> | **11.47** | <u>79.80</u> |
| Energy + Var | $\text{E} + \omega \cdot \Delta\sigma$ | 0.4959 | **45.36** | 15.20 | 30.76/<u>63.78</u> | 81.67 | 70.13 | 88.14 | **8.65** | <u>11.48</u> | **79.85** |
| Energy + JS | $\text{E} + \omega \cdot \mathcal{D}_{JS}$ | 0.4266 | 45.07 | <u>15.28</u> | <u>31.16</u>/63.07 | <u>81.50</u> | **70.33** | 88.12 | <u>8.67</u> | **11.47** | <u>79.80</u> |
| **Full LRF(Ours)** | $\text{E} + \omega \cdot \Delta\sigma \cdot \mathcal{D}_{JS}$ | 0.4239 | <u>45.17</u> | **15.80** | **33.21**/**65.32** | 81.67 | <u>70.17</u> | **89.96** | <u>8.67</u> | **11.47** | <u>79.80</u> |

**2. 65% Sparsity (`seed=42`)**

| Variant | LRF Components Activated | Global $\lambda$ | TextVQA↑ | ChartQA↑ | MME↑ | POPE↑ | MMBench↑ | Rel_ACC(%)↑ | WikiText↓ | C4↓ | Rel_PPL(%)↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | - | - | 47.89 | 18.28 | 41.43/72.13 | 84.50 | 76.51 | 100.00 | 6.83 | 9.27 | 100.00 |
| Wanda | - | - | 34.63 | 9.56 | 25.71/34.47 | 70.33 | 55.52 | 65.04 | 22.39 | 24.67 | 34.04 |
| Energy Only | E | 0.4004 | <u>35.07</u> | 10.08 | 25.36/30.42 | <u>66.83</u> | <u>52.25</u> | <u>63.19</u> | 21.48 | <u>22.57</u> | 36.43 |
| Energy + Var | $\text{E} + \omega \cdot \Delta\sigma$ | 0.4907 | 34.58 | **10.56** | 25.36/29.80 | 61.67 | 51.05 | 62.03 | 21.67 | 22.73 | 36.15 |
| Energy + JS | $\text{E} + \omega \cdot \mathcal{D}_{JS}$ | 0.4041 | 34.96 | 10.24 | <u>25.45</u>/30.91 | 66.17 | 51.65 | <u>63.19</u> | **21.37** | 22.61 | <u>36.48</u> |
| **Full LRF(Ours)** | $\text{E} + \omega \cdot \Delta\sigma \cdot \mathcal{D}_{JS}$ | 0.4010 | **35.10** | <u>10.28</u> | **25.71**/**34.24** | **70.50** | **54.68** | **65.66** | <u>21.42</u> | **22.56** | **36.49** |


### 🎛️ Hyperparameter Sensitivity Analysis (65% Sparsity)

Fig 6 Hyperparameter sensitivity analysis of **CMAB** on **LLaVA-1.5-7B** at `65%` sparsity (`seed=42`). **Bold** indicates the best result, and <u>underlined</u> indicates the second-best result.

<table align="center">
  <thead>
    <tr>
      <th align="center">Sweep Param</th>
      <th align="center">Value</th>
      <th align="center">Fixed Params</th>
      <th align="center">TextVQA↑</th>
      <th align="center">POPE↑</th>
      <th align="center">WikiText↓</th>
      <th align="center">Global λ</th>
      <th align="center">Layer 0–15 λ</th>
      <th align="center">Layer 16–31 λ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3" align="center"><b>γ</b></td>
      <td align="center">0.5</td>
      <td rowspan="3" align="center">ω = 1.0, &nbsp; T<sub>0</sub> = 1.0</td>
      <td align="center"><u>35.03</u></td>
      <td align="center">66.83</td>
      <td align="center">21.50</td>
      <td align="center">0.4337</td>
      <td align="center">0.5542</td>
      <td align="center">0.3133</td>
    </tr>
    <tr>
      <td align="center">1.5</td>
      <td align="center">34.89</td>
      <td align="center"><u>67.17</u></td>
      <td align="center">21.51</td>
      <td align="center">0.3670</td>
      <td align="center">0.6038</td>
      <td align="center">0.1303</td>
    </tr>
    <tr>
      <td align="center">2.0</td>
      <td align="center">34.46</td>
      <td align="center">63.00</td>
      <td align="center"><b>21.26</b></td>
      <td align="center">0.3420</td>
      <td align="center">0.6181</td>
      <td align="center">0.0658</td>
    </tr>
    <tr>
      <td rowspan="5" align="center"><b>ω</b></td>
      <td align="center">0</td>
      <td rowspan="5" align="center">γ = 1.0, &nbsp; T<sub>0</sub> = 1.0</td>
      <td align="center"><b>35.13</b></td>
      <td align="center"><u>68.17</u></td>
      <td align="center">21.48</td>
      <td align="center">0.4004</td>
      <td align="center">0.5789</td>
      <td align="center">0.2219</td>
    </tr>
    <tr>
      <td align="center">2.0</td>
      <td align="center">35.03</td>
      <td align="center">67.17</td>
      <td align="center"><b>21.33</b></td>
      <td align="center">0.4017</td>
      <td align="center">0.5807</td>
      <td align="center">0.2227</td>
    </tr>
    <tr>
      <td align="center">3.0</td>
      <td align="center">34.9</td>
      <td align="center">67.67</td>
      <td align="center"><u>21.35</u></td>
      <td align="center">0.4024</td>
      <td align="center">0.5816</td>
      <td align="center">0.2231</td>
    </tr>
    <tr>
      <td align="center">4.0</td>
      <td align="center">34.85</td>
      <td align="center">67.00</td>
      <td align="center">21.38</td>
      <td align="center">0.4030</td>
      <td align="center">0.5826</td>
      <td align="center">0.2235</td>
    </tr>
    <tr>
      <td align="center">5.0</td>
      <td align="center">34.84</td>
      <td align="center">67.10</td>
      <td align="center">21.38</td>
      <td align="center">0.4037</td>
      <td align="center">0.5835</td>
      <td align="center">0.2239</td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>T<sub>0</sub></b></td>
      <td align="center">0.5</td>
      <td rowspan="3" align="center">γ = 1.0, &nbsp; ω = 1.0</td>
      <td align="center">34.76</td>
      <td align="center">66.50</td>
      <td align="center">21.49</td>
      <td align="center">0.3576</td>
      <td align="center">0.6096</td>
      <td align="center">0.1056</td>
    </tr>
    <tr>
      <td align="center">1.5</td>
      <td align="center"><b>35.10</b></td>
      <td align="center">67.50</td>
      <td align="center"><u>21.43</u></td>
      <td align="center">0.4269</td>
      <td align="center">0.5597</td>
      <td align="center">0.2941</td>
    </tr>
    <tr>
      <td align="center">2.0</td>
      <td align="center">35.04</td>
      <td align="center"><u>69.00</u></td>
      <td align="center">21.80</td>
      <td align="center">0.4427</td>
      <td align="center">0.5470</td>
      <td align="center">0.3384</td>
    </tr>
    <tr>
      <td align="center"><b>Baseline (γ, ω, T<sub>0</sub>)</b></td>
      <td align="center"><b>1.0</b></td>
      <td align="center">Fixed at <code>1.0</code></td>
      <td align="center"><b>35.10</b></td>
      <td align="center"><b>70.50</b></td>
      <td align="center"><u>21.42</u></td>
      <td align="center">0.4010</td>
      <td align="center">0.5798</td>
      <td align="center">0.2223</td>
    </tr>
  </tbody>
</table>


### 🎲 Statistical Robustness Evaluation Across 5 Random Seeds (50% Sparsity)

Appendix D Statistical robustness evaluation of **LLaVA-1.5-7B** at `50%` sparsity across 5 distinct random seeds (`seed ∈ {0, 42, 1024, 2026, 3407}`).

<table align="center">
  <thead>
    <tr>
      <th align="center">Seed</th>
      <th align="left">Method</th>
      <th align="center">TextVQA↑</th>
      <th align="center">ChartQA↑</th>
      <th align="center">MME↑</th>
      <th align="center">POPE↑</th>
      <th align="center">MMBench↑</th>
      <th align="center">Rel<sub>ACC</sub>(%)↑</th>
      <th align="center">WikiText↓</th>
      <th align="center">C4↓</th>
      <th align="center">Rel<sub>PPL</sub>(%)↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>-</b></td>
      <td align="left">Dense</td>
      <td align="center">47.89</td>
      <td align="center">18.28</td>
      <td align="center">41.43/72.13</td>
      <td align="center">84.50</td>
      <td align="center">76.51</td>
      <td align="center">100</td>
      <td align="center">6.83</td>
      <td align="center">9.27</td>
      <td align="center">100</td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>0</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">44.08</td>
      <td align="center">14.84</td>
      <td align="center">35.49/67.05</td>
      <td align="center">83.33</td>
      <td align="center">69.03</td>
      <td align="center">90.11</td>
      <td align="center">9.49</td>
      <td align="center">12.46</td>
      <td align="center">73.18</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">45.00</td>
      <td align="center">15.88</td>
      <td align="center">30.40/64.20</td>
      <td align="center">81.83</td>
      <td align="center">70.46</td>
      <td align="center">88.69</td>
      <td align="center">8.78</td>
      <td align="center">11.53</td>
      <td align="center">79.09</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">45.39</td>
      <td align="center">15.72</td>
      <td align="center">32.54/65.74</td>
      <td align="center">80.83</td>
      <td align="center">70.59</td>
      <td align="center">89.73</td>
      <td align="center">8.61</td>
      <td align="center">11.35</td>
      <td align="center"><b>80.50</b></td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>42</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">44.13</td>
      <td align="center">14.92</td>
      <td align="center">35.54/67.02</td>
      <td align="center">83.17</td>
      <td align="center">70.08</td>
      <td align="center">90.40</td>
      <td align="center">9.52</td>
      <td align="center">12.50</td>
      <td align="center">72.95</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">44.91</td>
      <td align="center">15.80</td>
      <td align="center">30.71/65.72</td>
      <td align="center">81.70</td>
      <td align="center">69.55</td>
      <td align="center">88.83</td>
      <td align="center">8.76</td>
      <td align="center">11.52</td>
      <td align="center">79.22</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">45.17</td>
      <td align="center">15.80</td>
      <td align="center">33.21/65.32</td>
      <td align="center">81.67</td>
      <td align="center">70.10</td>
      <td align="center">89.96</td>
      <td align="center">8.67</td>
      <td align="center">11.47</td>
      <td align="center"><b>79.80</b></td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>1024</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">44.19</td>
      <td align="center">14.96</td>
      <td align="center">35.89/66.30</td>
      <td align="center">83.33</td>
      <td align="center">69.23</td>
      <td align="center">90.29</td>
      <td align="center">9.49</td>
      <td align="center">12.47</td>
      <td align="center">73.15</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">45.23</td>
      <td align="center">16.04</td>
      <td align="center">31.07/64.26</td>
      <td align="center">81.67</td>
      <td align="center">69.74</td>
      <td align="center">88.98</td>
      <td align="center">8.76</td>
      <td align="center">11.52</td>
      <td align="center">79.22</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">45.51</td>
      <td align="center">15.80</td>
      <td align="center">32.90/65.08</td>
      <td align="center">81.17</td>
      <td align="center">70.17</td>
      <td align="center">89.81</td>
      <td align="center">8.59</td>
      <td align="center">11.36</td>
      <td align="center"><b>80.56</b></td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>2026</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">44.23</td>
      <td align="center">14.88</td>
      <td align="center">33.48/67.01</td>
      <td align="center">83.17</td>
      <td align="center">69.23</td>
      <td align="center">89.40</td>
      <td align="center">9.49</td>
      <td align="center">12.46</td>
      <td align="center">73.18</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">45.13</td>
      <td align="center">15.44</td>
      <td align="center">32.86/65.28</td>
      <td align="center">81.67</td>
      <td align="center">70.46</td>
      <td align="center">89.54</td>
      <td align="center">8.78</td>
      <td align="center">11.52</td>
      <td align="center">79.13</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">45.30</td>
      <td align="center">15.28</td>
      <td align="center">35.58/66.56</td>
      <td align="center">80.67</td>
      <td align="center">70.37</td>
      <td align="center"><b>90.63</b></td>
      <td align="center">8.63</td>
      <td align="center">11.36</td>
      <td align="center"><b>80.37</b></td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>3407</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">44.45</td>
      <td align="center">15.16</td>
      <td align="center">35.71/66.44</td>
      <td align="center">83.50</td>
      <td align="center">69.73</td>
      <td align="center">90.67</td>
      <td align="center">9.48</td>
      <td align="center">12.43</td>
      <td align="center">73.31</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">44.96</td>
      <td align="center">15.80</td>
      <td align="center">30.27/62.96</td>
      <td align="center">81.67</td>
      <td align="center">69.54</td>
      <td align="center">88.03</td>
      <td align="center">8.78</td>
      <td align="center">11.51</td>
      <td align="center">79.16</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">45.38</td>
      <td align="center">15.68</td>
      <td align="center">32.95/65.21</td>
      <td align="center">81.00</td>
      <td align="center">70.63</td>
      <td align="center">89.77</td>
      <td align="center">8.64</td>
      <td align="center">11.39</td>
      <td align="center"><b>80.22</b></td>
    </tr>
  </tbody>
</table>

Appendix D Statistical robustness evaluation of **LLaVA-v1.6-Mistral-7B** at `50%` sparsity across 5 distinct random seeds (`seed ∈ {0, 42, 1024, 2026, 3407}`).

<table align="center">
  <thead>
    <tr>
      <th align="center">Seed</th>
      <th align="left">Method</th>
      <th align="center">TextVQA↑</th>
      <th align="center">ChartQA↑</th>
      <th align="center">MME↑</th>
      <th align="center">POPE↑</th>
      <th align="center">MMBench↑</th>
      <th align="center">Rel<sub>ACC</sub>(%)↑</th>
      <th align="center">WikiText↓</th>
      <th align="center">C4↓</th>
      <th align="center">Rel<sub>PPL</sub>(%)↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>-</b></td>
      <td align="left">Dense</td>
      <td align="center">65.60</td>
      <td align="center">53.08</td>
      <td align="center">37.69/75.30</td>
      <td align="center">88.17</td>
      <td align="center">78.21</td>
      <td align="center">100</td>
      <td align="center">6.82</td>
      <td align="center">10.07</td>
      <td align="center">100</td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>0</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">61.49</td>
      <td align="center">47.20</td>
      <td align="center">36.12/70.57</td>
      <td align="center">87.00</td>
      <td align="center">76.32</td>
      <td align="center">94.74</td>
      <td align="center">8.53</td>
      <td align="center">12.32</td>
      <td align="center">80.85</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">63.46</td>
      <td align="center">46.92</td>
      <td align="center">39.51/66.85</td>
      <td align="center">87.83</td>
      <td align="center">76.6</td>
      <td align="center">96.05</td>
      <td align="center">8.28</td>
      <td align="center">12.09</td>
      <td align="center">82.83</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">63.60</td>
      <td align="center">46.54</td>
      <td align="center">38.26/69.70</td>
      <td align="center">87.67</td>
      <td align="center">77.3</td>
      <td align="center"><b>96.16</b></td>
      <td align="center">8.04</td>
      <td align="center">11.89</td>
      <td align="center"><b>84.76</b></td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>42</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">61.59</td>
      <td align="center">46.76</td>
      <td align="center">37.46/70.24</td>
      <td align="center">86.83</td>
      <td align="center">76.77</td>
      <td align="center">95.20</td>
      <td align="center">8.50</td>
      <td align="center">12.32</td>
      <td align="center">80.99</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">63.63</td>
      <td align="center">44.32</td>
      <td align="center">38.21/67.84</td>
      <td align="center">88.33</td>
      <td align="center">76.55</td>
      <td align="center">95.00</td>
      <td align="center">8.24</td>
      <td align="center">12.10</td>
      <td align="center">83.00</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">63.40</td>
      <td align="center">46.72</td>
      <td align="center">40.45/69.25</td>
      <td align="center">88.50</td>
      <td align="center">77.92</td>
      <td align="center"><b>97.33</b></td>
      <td align="center">8.15</td>
      <td align="center">11.97</td>
      <td align="center"><b>83.90</b></td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>1024</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">61.55</td>
      <td align="center">47.08</td>
      <td align="center">36.52/70.65</td>
      <td align="center">87.00</td>
      <td align="center">76.32</td>
      <td align="center">94.92</td>
      <td align="center">8.51</td>
      <td align="center">12.32</td>
      <td align="center">80.94</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">63.63</td>
      <td align="center">46.76</td>
      <td align="center">38.53/66.30</td>
      <td align="center">79.83</td>
      <td align="center">76.72</td>
      <td align="center">94.00</td>
      <td align="center">8.27</td>
      <td align="center">12.11</td>
      <td align="center">82.81</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">63.60</td>
      <td align="center">46.68</td>
      <td align="center">38.57/69.76</td>
      <td align="center">87.50</td>
      <td align="center">77.00</td>
      <td align="center"><b>96.26</b></td>
      <td align="center">8.04</td>
      <td align="center">11.89</td>
      <td align="center"><b>84.76</b></td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>2026</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">61.54</td>
      <td align="center">47.28</td>
      <td align="center">35.63/70.35</td>
      <td align="center">87.33</td>
      <td align="center">76.32</td>
      <td align="center">94.58</td>
      <td align="center">8.52</td>
      <td align="center">12.31</td>
      <td align="center">80.93</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">63.63</td>
      <td align="center">46.96</td>
      <td align="center">38.69/67.32</td>
      <td align="center">88.17</td>
      <td align="center">76.62</td>
      <td align="center">95.91</td>
      <td align="center">8.26</td>
      <td align="center">12.09</td>
      <td align="center">82.93</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">63.58</td>
      <td align="center">46.76</td>
      <td align="center">39.55/70.27</td>
      <td align="center">88.33</td>
      <td align="center">77.41</td>
      <td align="center"><b>97.07</b></td>
      <td align="center">8.03</td>
      <td align="center">11.89</td>
      <td align="center"><b>84.81</b></td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>3407</b></td>
      <td align="left">SparseGPT</td>
      <td align="center">61.77</td>
      <td align="center">47.16</td>
      <td align="center">39.60/70.88</td>
      <td align="center">87.33</td>
      <td align="center">76.52</td>
      <td align="center">96.52</td>
      <td align="center">8.53</td>
      <td align="center">12.30</td>
      <td align="center">80.91</td>
    </tr>
    <tr>
      <td align="left">Wanda</td>
      <td align="center">63.76</td>
      <td align="center">46.72</td>
      <td align="center">39.70/62.86</td>
      <td align="center">87.83</td>
      <td align="center">77.05</td>
      <td align="center">95.36</td>
      <td align="center">8.27</td>
      <td align="center">12.08</td>
      <td align="center">82.91</td>
    </tr>
    <tr>
      <td align="left"><b>CMAB(Ours)</b></td>
      <td align="center">63.55</td>
      <td align="center">46.80</td>
      <td align="center">38.79/69.18</td>
      <td align="center">88.17</td>
      <td align="center">77.39</td>
      <td align="center"><b>96.45</b></td>
      <td align="center">8.07</td>
      <td align="center">11.89</td>
      <td align="center"><b>84.60</b></td>
    </tr>
  </tbody>
</table>
