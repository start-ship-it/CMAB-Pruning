### ⚡ 2:4 Structured Sparsity Kernel Speedup (M-Scaling)

Speedup ratios (`Dense Latency / 2:4 Sparse Latency`) across sequence lengths $M \in [1, 65536]$ using PyTorch `to_sparse_semi_structured` on NVIDIA Sparse Tensor Cores (values exceeding the `1.00x` break-even point are highlighted in **bold**):

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center">M (Tokens)</th>
      <th colspan="4" align="center">LLaVA-v1.6-Mistral-7B (GQA)</th>
      <th colspan="4" align="center">LLaVA-1.5-7B (MHA)</th>
      <th colspan="4" align="center">Qwen3-VL-8B-Instruct (GQA)</th>
    </tr>
    <tr>
      <th align="center">q/o</th>
      <th align="center">k/v</th>
      <th align="center">up/gate</th>
      <th align="center">down</th>
      <th align="center">q/o</th>
      <th align="center">k/v</th>
      <th align="center">up/gate</th>
      <th align="center">down</th>
      <th align="center">q/o</th>
      <th align="center">k/v</th>
      <th align="center">up/gate</th>
      <th align="center">down</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>1</b></td>
      <td align="center">0.03x</td><td align="center">0.02x</td><td align="center">0.09x</td><td align="center">0.13x</td>
      <td align="center">0.03x</td><td align="center">0.03x</td><td align="center">0.09x</td><td align="center">0.10x</td>
      <td align="center">0.03x</td><td align="center">0.02x</td><td align="center">0.10x</td><td align="center">0.11x</td>
    </tr>
    <tr>
      <td align="center"><b>64</b></td>
      <td align="center">0.05x</td><td align="center">0.03x</td><td align="center">0.17x</td><td align="center">0.19x</td>
      <td align="center">0.05x</td><td align="center">0.05x</td><td align="center">0.17x</td><td align="center">0.14x</td>
      <td align="center">0.05x</td><td align="center">0.03x</td><td align="center">0.17x</td><td align="center">0.16x</td>
    </tr>
    <tr>
      <td align="center"><b>256</b></td>
      <td align="center">0.10x</td><td align="center">0.03x</td><td align="center">0.34x</td><td align="center">0.26x</td>
      <td align="center">0.10x</td><td align="center">0.08x</td><td align="center">0.34x</td><td align="center">0.21x</td>
      <td align="center">0.10x</td><td align="center">0.03x</td><td align="center">0.35x</td><td align="center">0.23x</td>
    </tr>
    <tr>
      <td align="center"><b>512</b></td>
      <td align="center">0.17x</td><td align="center">0.05x</td><td align="center">0.67x</td><td align="center">0.48x</td>
      <td align="center">0.17x</td><td align="center">0.16x</td><td align="center">0.51x</td><td align="center">0.38x</td>
      <td align="center">0.17x</td><td align="center">0.05x</td><td align="center">0.67x</td><td align="center">0.43x</td>
    </tr>
    <tr>
      <td align="center"><b>1024</b></td>
      <td align="center">0.34x</td><td align="center">0.10x</td><td align="center">1.00x</td><td align="center"><b>1.16x</b></td>
      <td align="center">0.29x</td><td align="center">0.32x</td><td align="center">1.00x</td><td align="center">0.81x</td>
      <td align="center">0.34x</td><td align="center">0.10x</td><td align="center">1.00x</td><td align="center"><b>1.01x</b></td>
    </tr>
    <tr>
      <td align="center"><b>2048</b></td>
      <td align="center">0.66x</td><td align="center">0.17x</td><td align="center"><b>1.80x</b></td><td align="center"><b>1.88x</b></td>
      <td align="center">0.65x</td><td align="center">0.65x</td><td align="center"><b>1.66x</b></td><td align="center"><b>1.77x</b></td>
      <td align="center">0.67x</td><td align="center">0.17x</td><td align="center"><b>1.66x</b></td><td align="center"><b>1.92x</b></td>
    </tr>
    <tr>
      <td align="center"><b>4096</b></td>
      <td align="center"><b>1.33x</b></td><td align="center">0.30x</td><td align="center"><b>1.65x</b></td><td align="center"><b>2.03x</b></td>
      <td align="center"><b>1.32x</b></td><td align="center"><b>1.33x</b></td><td align="center"><b>1.76x</b></td><td align="center"><b>2.06x</b></td>
      <td align="center"><b>1.35x</b></td><td align="center">0.34x</td><td align="center"><b>1.77x</b></td><td align="center"><b>2.08x</b></td>
    </tr>
    <tr>
      <td align="center"><b>8192</b></td>
      <td align="center"><b>1.84x</b></td><td align="center">0.67x</td><td align="center"><b>1.61x</b></td><td align="center"><b>1.74x</b></td>
      <td align="center"><b>1.81x</b></td><td align="center"><b>1.82x</b></td><td align="center"><b>1.65x</b></td><td align="center"><b>1.75x</b></td>
      <td align="center"><b>1.85x</b></td><td align="center">0.68x</td><td align="center"><b>1.64x</b></td><td align="center"><b>1.77x</b></td>
    </tr>
    <tr>
      <td align="center"><b>16384</b></td>
      <td align="center"><b>1.68x</b></td><td align="center"><b>1.35x</b></td><td align="center"><b>1.57x</b></td><td align="center"><b>1.59x</b></td>
      <td align="center"><b>1.65x</b></td><td align="center"><b>1.65x</b></td><td align="center"><b>1.58x</b></td><td align="center"><b>1.62x</b></td>
      <td align="center"><b>1.68x</b></td><td align="center"><b>1.39x</b></td><td align="center"><b>1.57x</b></td><td align="center"><b>1.63x</b></td>
    </tr>
    <tr>
      <td align="center"><b>32768</b></td>
      <td align="center"><b>1.58x</b></td><td align="center"><b>1.79x</b></td><td align="center"><b>1.57x</b></td><td align="center"><b>1.55x</b></td>
      <td align="center"><b>1.58x</b></td><td align="center"><b>1.58x</b></td><td align="center"><b>1.56x</b></td><td align="center"><b>1.57x</b></td>
      <td align="center"><b>1.59x</b></td><td align="center"><b>1.79x</b></td><td align="center"><b>1.57x</b></td><td align="center"><b>1.59x</b></td>
    </tr>
    <tr>
      <td align="center"><b>65536</b></td>
      <td align="center"><b>1.54x</b></td><td align="center"><b>1.65x</b></td><td align="center"><b>1.56x</b></td><td align="center"><b>1.54x</b></td>
      <td align="center"><b>1.55x</b></td><td align="center"><b>1.57x</b></td><td align="center"><b>1.56x</b></td><td align="center"><b>1.54x</b></td>
      <td align="center"><b>1.56x</b></td><td align="center"><b>1.63x</b></td><td align="center"><b>1.56x</b></td><td align="center"><b>1.57x</b></td>
    </tr>
  </tbody>
</table>

<p align="center"><em>Note: <b>Bold</b> values indicate speedups exceeding the 1.00x break-even threshold over dense execution.</em></p>

<p align="center">
  <img width="32%" alt="Figure7a_01" src="https://github.com/user-attachments/assets/339505de-b00f-4fa3-bd89-4d04e2f6d1ab" />
  <img width="32%" alt="Figure7b_01" src="https://github.com/user-attachments/assets/b3e9ad2f-9c7c-4c9e-abcb-0f2ffe65bfe3" />
  <img width="32%" alt="Fig_Qwen3_GQA_Only_01" src="https://github.com/user-attachments/assets/bda03a25-7c6b-49b6-b77a-7a193c41b37b" />
</p>
