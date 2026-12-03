# SLQ 混合量化 + 稀疏高精度补偿 + 按需高精度计算：方案细化与可行性评估

> 注：本文为早期简版；**完整设计（含 SLQ 混合量化方案）见 [mixed-quantization-design.md](mixed-quantization-design.md)**。

**版本**：v0.1（2026-12-01）
**作者**：实验组（基于 Qwen3.8-27B / Ascend 910B3 / vLLM-Ascend 的实测）
**一句话方案**：在 SLQ/GPTQ 混合位宽量化权重的基础上，对**敏感矩阵**中量化误差最大的 **n%** 元素/通道，用稀疏高精度格式单独存储；自定义算子同时读取"量化权重 + 稀疏补偿"，在算子内完成"反量化 + 补偿 + GEMM"；再用一个轻量 **token 预测器**决定当前 token/批次是否走"补偿路径"（类似 CPU offload 的按需高精度计算）。

> 本方案的核心结论来自我们已完成的实测：**uniform-4（名义 4.156 bpp）上把 0.25% 的输入通道恢复为 FP16，即可在 GSM8K+MMLU 全量上通过无损判定（有效 bpp≈4.186）**；4.62/4.75 配置加 0.5% 补偿则余量更大。这说明"稀疏补偿"在**精度**上已经成立；本方案要解决的是把它做成**真正省存储、可部署**的工程形态。

---

## 1. 背景与已证结论

### 1.1 已完成的实验证据

| 实验 | 结果 |
|---|---|
| SLQ 混合量化前沿 | b3.6 MMLU 80.63（不可无损）；b4.75 双数据集无损（MMLU p=0.093）；b4.62 差 7 题（p=0.023） |
| 层级误差 vs 模型精度 | ResComp-CAE 把层输出误差降 11.8–38.3%，模型级 **无收益**（甚至 3.6 恶化）⇒ 逐层 MSE 不是好目标 |
| Post-hoc 补偿（W1） | **uniform-4 + 0.25% channel patch → 有效 bpp≈4.186，GSM8K 96.892%（Δ+0.607, p=0.169）、MMLU 84.475%（Δ−0.299, p=0.0547）双达标**；0.5% channel（4.215）、0.75%/1% diff（4.245/4.274）、4.294+1%（4.411）、4.62+0.5%（4.677）、4.75+0.5%（4.807）均通过 |
| 选择粒度 | 同样 0.5%：**channel 模式通过（4.215, p=0.88）**，元素 diff 模式不通过（p=0.043）⇒ **结构化（整通道）补偿更高效** |
| 低秩残差 | 4-bit 残差近白噪声，rank-256 仅降层误差 4.6%/7.3% ⇒ 稀疏通道补偿优于低秩 |

### 1.2 现状与差距

- 我们现在的 W1 checkpoint 是 **BF16 稠密存储**（把 0.25% 权重换成 BF16 值），**精度已验证，但存储没有节省**（仍 51 GB）；
- 要获得真实收益，需要：
  1. **基数权重真正以 4/6-bit 打包存储**；
  2. **补偿权重以稀疏高精度格式单独存储**；
  3. **自定义算子**在计算时把两者合并（或等价地做"基数 GEMM + 窄 GEMM 补偿"）。
- 当前 vLLM-Ascend 没有稠密 W4A16 路径；因此本方案分"**离线正确性验证（fake-quant 基座）**"与"**真正打包部署（需 W4A16 kernel）**"两阶段，见 §8。

---

## 2. 方案总览

```
                    ┌──────────────────────────────┐
                    │ 1. SLQ/GPTQ 混合量化           │
                    │    Wq (4/6-bit packed)         │
                    │    + scales/zeros              │
                    └──────────────┬───────────────┘
                                   │ E = W0 - Wq
                    ┌──────────────▼───────────────┐
                    │ 2. 敏感矩阵选择（矩阵级）        │
                    │    + 误差元素/通道选择（矩阵内）  │
                    │    W̃ = Wq + P ⊙ E             │
                    └──────────────┬───────────────┘
                                   │ 稀疏补偿 C（FP16/FP8 + 索引）
                    ┌──────────────▼───────────────┐
                    │ 3. 稀疏压缩存储                 │
                    │    base: int4 packed           │
                    │    corr: channel-sparse C      │
                    └──────────────┬───────────────┘
                                   │
        ┌──────────────────────────▼──────────────────────────┐
        │ 4. 自定义算子：y = dequant(Wq)·x + C·x[cols]          │
        │    （或融合进 GEMM epilogue）                          │
        └──────────────────────────┬──────────────────────────┘
                                   │
        ┌──────────────────────────▼──────────────────────────┐
        │ 5. Token 预测器：p_t = P(需高精度)                     │
        │    fast path: 只用 Wq                                 │
        │    hp path:   启用 C（常驻 HBM 或按需 load）            │
        └──────────────────────────────────────────────────────┘
```

**符号**：
- 原始权重 `W0 ∈ R^{d_out×d_in}`；量化权重 `Ŵ = Wq`；误差 `E = W0 − Ŵ`；
- 补偿掩码 `P ∈ {0,1}^{d_out×d_in}`（结构化：整列/整行/块）；修正权重 `W̃ = Ŵ + P⊙E`；
- 激活 `x ∈ R^{d_in×T}`；量化反量化函数 `D(·)`；
- 每层输出 `y = W̃ x`；base 输出 `ŷ = Ŵ x`；补偿项 `Δy = (P⊙E)x`。

---

## 3. 敏感权重矩阵的选择策略（矩阵级）

目标：**只对"补偿收益/字节"最高的矩阵做补偿**，而不是全模型 496 个矩阵都做。

### 3.1 敏感度定义

对第 `l` 个线性矩阵，定义三个层次的敏感度：

**(a) 层输出相对误差（局部）**

$$
r_l = \frac{\mathbb{E}_{x\sim D}\|(W_{0,l}-\hat W_l)x\|_2^2}{\mathbb{E}_{x\sim D}\|W_{0,l}x\|_2^2}
= \frac{\mathrm{tr}(E_l H_l E_l^\top)}{\mathrm{tr}(W_{0,l}H_lW_{0,l}^\top)},\quad H_l=\mathbb{E}[xx^\top]
$$

**(b) 下游放大系数（全局）**：用校准集上任务损失/ KL 对层输出的梯度估计：

$$
g_l = \mathbb{E}_{x}\left\|\frac{\partial \mathcal{L}}{\partial y_l}\right\|_2^2
$$

（一次 backward 即可得到所有层的 `g_l`；也可用 Fisher 对角近似。）

**(c) 块级消融（最准、最贵）**：只把第 `l` 个矩阵换成量化版、其余保持 FP/BF16，测 MMLU 子集或 KL 的变化：

$$
s_l^{\text{abl}} = \Delta \mathrm{Acc}_l \quad \text{或}\quad \Delta \mathrm{KL}_l
$$

**推荐打分**：`S_l = r_l × g_l`（便宜、覆盖全模型），再用 `top-K` 块级消融校验并校准 `S_l`。我们已有 KL 评测链路（MMLU 4 选项 KL 与 Δacc 的 R²=0.994），可作为快速消融指标。

### 3.2 选择算法（预算约束下的贪心/背包）

给定总补偿存储预算 `B` 字节，选择矩阵集合 `S` 和每矩阵补偿比例 `n_l`：

$$
\max_{\{S,n_l\}} \sum_{l\in S} G_l(n_l)
\quad \text{s.t.}\quad \sum_{l\in S} \mathrm{bytes}_l(n_l) \le B,\; 0\le n_l\le n_{\max}
$$

其中 `G_l(n)` 是该矩阵补偿 `n` 比例后的**模型级收益估计**。由于 `G_l` 未知，用"捕获误差能量 × 下游敏感度"作代理：

$$
\hat G_l(n) \approx \alpha \cdot g_l \cdot \big[\mathrm{tr}(E_lH_lE_l^\top)-\mathrm{tr}(E_l^{P(n)}H_lE_l^{P(n)\top})\big]
$$

**伪代码**：

```python
# 输入：候选矩阵列表 layers、校准集 D、预算 B、最大补偿比例 nmax
# 1) 便宜代理：逐层 rel error + 梯度敏感度
for l in layers:
    H_l = hessian(layer_inputs[l])                 # 已有 GPTQ Hessian，可直接复用
    E_l = W0[l] - Wq[l]
    r[l] = trace(E_l @ H_l @ E_l.T) / trace(W0[l] @ H_l @ W0[l].T)
    g[l] = grad_sensitivity[l]                     # 一次 backward / Fisher
    score[l] = r[l] * g[l]

# 2) 块级消融校验 top-K（K≈20–30）
cand = topk(score, K)
for l in cand:
    acc_l = eval_subset(quantize_only(l))          # MMLU 2k 子集 / 4-way KL
    gain[l] = acc_bf16_subset - acc_l

# 3) 估计每字节边际收益，贪心分配
budget = B; chosen = []
while budget > 0:
    l* = argmax_{l not chosen} (gain[l] / bytes_per_n[l])   # bytes ∝ n
    n_l = choose_n(l*, marginal_gain_curve[l*], budget)
    chosen.append((l*, n_l)); budget -= bytes_per_n[l*](n_l)
```

**工程简化**：先用"全模型统一 n%"（我们已验证 0.25% 通道即可无损），再逐步收敛到"敏感矩阵多补、其余少补"；预计可把总补偿字节再降 2–5×。

### 3.3 我们已有的先验（用于初始候选集）

- **2-bit 层**（b3.6 配置中的 MLP/部分 attention）最敏感：2-bit 残差 relFro 0.484，4-bit 只有 0.0157；
- **MLP down/gate/up** 的层输出误差最大（4-bit down 11.9%、gate 7.8%）；
- attention 的 `q/k/v/o` 与 linear-attn 的 `in_proj_*` 相对不敏感（4-bit q 仅 1.4%）；
- 因此初始候选优先级：`2-bit 层 > MLP 4-bit 层 > attention/linear-attn 4-bit`。

---

## 4. 矩阵内误差元素/通道的选择

### 4.1 选择准则

**元素级（简单）**：

$$
\mathcal{P}=\mathrm{TopK}_{(i,j)}\ |E_{ij}| \quad\text{或}\quad \mathrm{TopK}\ E_{ij}^2 H_{jj}
$$

（`H_jj` 是第 j 个输入通道激活二阶矩；Hessian 加权更贴近输出误差。）

**通道级（推荐，结构化）**：选整个输入通道（列）：

$$
s_c=\sum_i E_{ic}^2 H_{cc}\;(+\text{交叉项}),\quad
\mathcal{P}=\{c: s_c \in \mathrm{TopK}\}
$$

（若选整个输出通道（行）同理。）

**精确目标（小集合时）**：对已选列集合 `C`，误差能量为

$$
\mathcal{E}(C)=\mathrm{tr}\big(E_{:,C}H_{C,C}E_{:,C}^\top\big)
$$

可用贪心逐列加入（每次计算边际下降），`|C|` 很小（几十列）时精确计算成本可接受。

**我们实测的结论**：
- 同样 0.5% 比例，**channel 模式**（整列）通过（MMLU p=0.88），**元素 diff 模式**不通过（p=0.043）⇒ 结构化的"整通道"选择优于"散点最大误差"；
- 0.25% channel（43/17408 列）即可无损 ⇒ 误差高度集中在少数通道。

### 4.2 n 的选取与自适应

- **全局 n**：从 0.25% 起（已证无损），按精度余量需要上调；n 超过 1–2% 后边际收益递减（4-bit 残差近白噪声，低秩 pilot 也显示 rank-256 仅降 4–7% 层误差）。
- **自适应 n_l**：对每个矩阵，按"捕获误差能量"曲线选最小 n 使

  $$
  \frac{\mathrm{tr}(E H E^\top)-\mathrm{tr}(E^{P(n)}H E^{P(n)\top})}{\mathrm{tr}(EHE^\top)} \ge 1-\varepsilon
  $$

  （如 ε=0.05），或按 `Δgain/Δbyte` 阈值。
- **建议**：先做全模型 0.25% channel；再对 top-20 敏感矩阵提到 0.5–1%，其余降到 0.1–0.25%，用 §3.2 贪心分配。

### 4.3 与 GPTQ 的联合优化（进阶）

当前方案是"先量化、后补偿"。更优做法是**在量化时保护这些权重**：

1. 先选保护集 `P`（列/元素）；
2. 对非保护权重做 GPTQ，保护权重视为"已精确"（误差反馈中 `e=0`）；
3. 或者对保护列单独用更高 bit（如 6/8-bit）而非 FP16，进一步省存储。

预期：同样 n% 下误差更小，或同样误差下 n 更小（可省 20–40% 补偿字节）。代价：需要重跑一次 GPTQ（~6–9h），工程改动中等。

---

## 5. 稀疏高精度存储格式

设可量化参数约 **24.4B**（Qwen3.8-27B 的线性层），基数 4-bit 打包约 **12.2 GB**。补偿元素数 = `n% × 24.4B`。

### 5.1 格式对比

| 格式 | 元素存储 | 索引开销 | n=0.25% 总量 | n=1% 总量 | 说明 |
|---|---|---|---|---|---|
| **通道稀疏（推荐）** | FP16 2 B/元素 | 每列 2–4 B，按 `d_out` 摊薄 | **~122 MB** + ~1 MB | **~488 MB** + ~2 MB | 整列连续，可直接做窄 GEMM；算子最简单 |
| 块稀疏 16×16 | FP16 2 B/元素 | 每块 4 B，块内可只存非零 | ~130–180 MB | ~520–720 MB | 折中；kernel 可用 block 索引 |
| 元素 COO | FP16 2 B/元素 | row 2 B + col 2 B | **~366 MB** | ~1.46 GB | 索引占 2/3；kernel 需 gather |
| 元素 CSR（按行） | FP16 2 B/元素 | row ptr 4 B/行 + col 2 B | ~244 MB | ~976 MB | 需行内排序；kernel 中等 |
| 元素 + 位图 | FP16 2 B/元素 | bitmap `d_out×d_in/8` | ~244 MB + 位图 | ~976 MB + 位图 | 位图对稀疏率敏感 |
| **压缩增强** | FP8/INT8 值（+scale） | delta/varint + zstd | 可再降 **30–50%** | 同 | 值小、分布集中，适合 FP8 |

**倍增系数**：`n=0.25%` 时，补偿体积仅为基座的 **~1%**；`n=1%` 时约 **4%**。所以总模型从 BF16 48.7 GB → **约 12.3–12.8 GB（3.8–4.0×）**。

### 5.2 有效 bpp 公式

$$
\mathrm{bpp}_{\text{eff}}=(1-\rho)\cdot \mathrm{bpp}_{\text{base}}+\rho\cdot b_{\text{corr}}
$$

其中 `ρ` 是按元素计的补偿比例，`b_corr` 是每个补偿元素的**等效位数**（含索引摊薄）：
- 通道稀疏 + FP16：`b_corr≈16.01`；
- 元素 COO + FP16：`b_corr≈48`（索引很贵，故不推荐元素级大比例）；
- FP8 + 通道稀疏：`b_corr≈8.01`。

对 `bpp_base=4.156`、`ρ=0.25%`、FP16：`4.156×0.9975 + 16×0.0025 = 4.186`（与我们的实测口径一致）。

### 5.3 存储布局（通道稀疏版）

```text
layer_l/
  qweight.bin        # int4 packed, [d_out, d_in/2]
  scales.bin         # [d_out, d_in/128] fp16
  zeros.bin          # [d_out, d_in/128] fp16
  corr/
    cols.bin         # uint16/uint32, 升序, k 个输入通道
    vals.bin         # fp16, [d_out, k] 连续（列优先或行优先）
    scale.bin        # (可选) 每列 fp8 scale，用于 FP8 值
    meta.json        # k, d_out, dtype, layout
```

**压缩技巧**：
- 列索引升序 + delta varint（k≈几十，开销可忽略）；
- vals 用 FP8 E4M3 + 每列 scale（补偿值范围小，量化误差可忽略）；
- 对 vals 做 zstd（通道间相关）；
- 全部只读，可 mmap/直接 HBM 常驻。

---

## 6. 自定义算子设计

### 6.1 关键洞察：结构化补偿可退化为"窄 GEMM"

若补偿是**整输入通道（列）**，则

$$
\Delta y = (P\odot E)x = C\,x_{\text{cols}},\qquad
C=[E_{:,c_1},\dots,E_{:,c_k}]\in\mathbb{R}^{d_{out}\times k},\;
x_{\text{cols}}\in\mathbb{R}^{k\times T}
$$

即**补偿项是一个 `d_out × k` 的小矩阵乘**，`k/d_in = 0.25%`，**无需任何稀疏 gather/scatter**。

因此算子可以写成：

$$
y = \underbrace{\mathrm{GEMM}_{\text{int4}}(\hat W, x)}_{\text{基数路径}}
+ \underbrace{C\,x_{\text{cols}}\cdot \mathbf{1}[\text{use\_corr}]}_{\text{补偿路径（可选）}}
$$

**伪代码**：

```python
def fused_linear_forward(x, packed_q, scales, zeros, corr_cols, corr_vals, use_corr):
    # 1) 基数：int4 反量化 + GEMM（或现有 fake-quant BF16 GEMM）
    y = int4_gemm_dequant(x, packed_q, scales, zeros)      # [d_out, T], fp32 accum
    # 2) 补偿：仅在需要高精度时执行（C 常驻 HBM）
    if use_corr:
        x_c = gather_rows(x, corr_cols)                     # [k, T]
        y += matmul(corr_vals, x_c)                         # [d_out, k] @ [k, T]
    return y
```

**实现路径（按风险从低到高）**：

1. **两段 GEMM（推荐先做）**：`base_gemm` 用现有量化/fake-quant MatMul；`corr` 用标准 FP16 MatMul + add。**不需要新 kernel**，只需在模型线性层替换 forward（vLLM-Ascend 自定义 op / patch），可立即做端到端正确性和性能验证。
2. **融合 epilogue**：把 `C@x_cols` 的结果在 base GEMM 的 epilogue 中累加（同一 kernel，避免额外 launch 和中间写回）；AscendC 里 base GEMM 的 L0C 结果 + 补偿 GEMM 的 L0C 结果相加后统一 fixpipe 写出。
3. **元素级稀疏融合 kernel**（仅在需要元素级补偿时）：在 UB 中按 K-tile 反量化 base、按坐标 scatter-add FP 值，再做 MMA；复杂、访存不规则，性能风险高，**不建议作为第一版**。

**精度**：base 反量化用 BF16/FP16 累加，补偿用 FP32 累加，最后 `y = y_base + y_corr`（FP32→BF16 输出）；与我们 W1 的"稠密合并"数值等价（误差只来自 FP16 补偿值的量化）。

**性能估算**：
- 补偿 FLOPs：`2·d_out·k·T`，相对 base `2·d_out·d_in·T`，比例 `k/d_in = 0.25%` ⇒ **<0.3%**；
- 额外访存：`C` 每层 `d_out×k×2B`，全部层 ~122 MB；base 权重 ~12.2 GB ⇒ **~1%**；
- 额外 kernel launch：每层一次小 GEMM（496 层）⇒ 若 eager，每次 ~几 µs 级；建议融合 epilogue 或按层 batch；预估端到端 **+2–8%**，融合后可 <3%。

### 6.2 张量并行（TP）适配

- 列并行（q/k/v/gate/up）：每卡只持有部分输出通道，补偿列集合按卡切分；`C` 每卡 ~1/TP；
- 行并行（o/down）：输入通道按卡切分 ⇒ 补偿列落在某张卡上，需 all-reduce 前完成；与现有 TP 通信兼容；
- 补偿 `x_cols` 的 gather 需要该卡上的激活列，注意切分边界。

### 6.3 备选："静态高精度"预合并

对于**离线/段级高精度**（如整段 CoT），可在加载时把 base+corr 合并成 BF16 权重（每层一次性），之后用标准 BF16 GEMM：
- 优点：零算子改动、精度最高；
- 缺点：merged 权重回到 2 B/参数（51 GB），只适合少数敏感层或短时高精度段；
- 用途：作为"高精度模式"的保底实现，与 §7 的按需路径互补。

---

## 7. Token 预测器与按需高精度计算

### 7.1 问题形式化

设第 `t` 个 token 走补偿路径的收益为 `b_t∈{0,1}`（补偿后答案变对 / KL 改善超阈值），成本为 `c_hp`；fast 路径成本 `c_fast`。预测器输出 `p_t=P(b_t=1|features)`，决策 `d_t=1[p_t>τ]`。期望效用：

$$
U(\tau)=\sum_t \big[\,d_t\cdot \mathbb{E}[b_t\mid p_t]-\lambda\,(c_{\text{fast}}+d_t\,c_{\text{hp}})\,\big]
$$

`λ` 是延迟/算力价格。离线用验证集选 `τ` 最大化 `U`（或固定延迟预算下最大化准确率）。

### 7.2 预测器设计

**输入特征**（廉价）：
- 当前/上一步隐状态（某中间层，如第 32 层）的 `h_t`（可降维到 256）；
- 上一步 logits 的 **top-1/top-2 margin、熵**（强信号：near-tie 时补偿收益大）；
- 位置、层类型、是否在 CoT 的关键步（可用简单规则）；
- 当前 token 的 embedding 范数。

**结构**：2 层 MLP（256→128→1）或线性 + 特征工程；成本 ~0.05 GFLOP/token（模型 ~54 GFLOP/token 的 0.1%）。

**标签**：离线跑 base-only 与 corrected 两条路径（同一 prompt），对每个 token 比较：
- 若 corrected 最终答案正确、base 错误 ⇒ 该样本内的高收益 token 标 1（可用 attention/梯度归因定位关键 token）；
- 更细：`Δlogprob_target>δ` 或 `KL(base‖corr)>δ`；
- 训练集：GSM8K 训练题 + 生成 CoT、MMLU 5-shot 解释、通用语料混合；按题划分避免泄漏。

**基线（无需训练）**：`margin < τ_m or entropy > H_0` 的启发式；先测其 AUROC/收益，再上 MLP。

### 7.3 调度与"CPU offload"分析

**关键结论：补偿权重应常驻 HBM，而不是每个 token 从 CPU 加载。**

- 补偿体积：0.25% → ~122 MB（FP16 通道稀疏），1% → ~488 MB；相对 64 GB HBM 很小；
- 若每 token 从 CPU 加载 122 MB：PCIe Gen4 x16 实测 ~20–25 GB/s ⇒ **~5–6 ms/次**；27B 模型 decode 单 token 约 20–50 ms ⇒ **+10–30% 延迟**，且引入同步/抖动；
- 若 1% 补偿（488 MB）⇒ ~20 ms/token，不可接受；
- 因此：
  - **默认常驻**：补偿张量在模型加载时 pinned 到 HBM，fast/hp 切换只切换计算路径；
  - **CPU offload 仅用于**：多模型/显存紧张、或补偿比例很大（>3–5%）时；且应以**段级/请求级**切换（prefill 或整段 CoT），避免逐 token 传输；
  - 若必须逐 token 按需加载：需 **预取 + 双缓冲 + 异步拷贝**，并把切换粒度提升到"token 组"（如 8–32 个 token 一起决策），把传输摊薄。

**推理循环伪代码**：

```python
# 常驻模式
corr = load_corrections_to_hbm(model)          # 一次性 ~0.1–0.5 GB
for step in range(max_tokens):
    h = model.hidden_states[layer_probe]       # 或复用上一步
    p = predictor(h, prev_margin, prev_entropy)
    use_hp = (p > tau) or (prev_margin < margin_th)
    with hp_path(use_hp):                      # 两个静态图 / 两个 op 变体
        logits = model.forward_step(...)       # 内部 fused_linear(..., use_corr=use_hp)
    ...
```

**图捕获/编译**：vLLM-Ascend 使用 ACLGraph/图捕获；动态分支会破坏图。建议：
- 预编译 **fast 图** 与 **hp 图** 两套，按决策选择执行；
- 或把 `use_corr` 作为**批次级常量**（一个 batch 内统一），batch 内混合请求时分组；
- 预测器本身放在图外（CPU/小 kernel），只输出一个布尔/整数给调度器。

### 7.4 预测器收益估算

- 若补偿路径本身只提升 0.1–0.3pp（我们的 0.25% 补偿：uniform-4 从 MMLU 84.368→84.475，+0.107pp；GSM8K 96.513→96.892，+0.379pp），则预测器主要价值是**省算力**：只在 ~10–30% token 上启用补偿，仍保留大部分收益；
- 若全量启用补偿的算力开销只有 +2–8%，**预测器的净收益可能为负**（预测器开销 + 图切换开销 > 省的补偿算力）。因此：
  - **建议先做"静态全量补偿"**（零预测器风险、已验证精度），把预测器作为"进一步降算力/支持更大 n"的可选优化；
  - 预测器更适合**补偿比例较大（n≥2%）或高精度模式很贵**的场景，或按"请求级"路由（简单题 fast、难题 hp）。

---

## 8. 可行性评估

### 8.1 精度可行性：**高（已验证）**

| 配置 | 有效 bpp | GSM8K | MMLU | 判定 |
|---|---|---|---|---|
| uniform-4 + 0.25% channel | 4.186 | 96.892（p=0.169） | 84.475（p=0.0547） | ✅ 双达标 |
| uniform-4 + 0.5% channel | 4.215 | 96.285（p=1.0） | 84.760（p=0.880） | ✅ 更稳 |
| 4.62 + 0.5% | 4.677 | 96.133（p=0.815） | 84.511（p=0.0538） | ✅ |
| 4.75 + 0.5% | 4.807 | 96.437（p=0.625） | 84.831（p=0.312） | ✅ 余量大 |

> 注意：这些数字是"BF16 稠密存储的 patch"得到的；**精度结论可直接迁移**，但存储收益需打包格式才能兑现。

### 8.2 存储可行性：**高（约 3.8–4.0×）**

- base 4-bit 打包 12.2 GB + 0.25% 通道补偿 ~0.12 GB ⇒ **12.3 GB**，对比 BF16 48.7 GB ⇒ **3.95×**；
- 1% 补偿 ⇒ 12.7 GB（3.8×）；
- 若用 FP8 补偿 + 压缩，可再省 30–50% 补偿体积（对总量影响 <1%）。

### 8.3 算子可行性：**中高（通道结构化路径低风险）**

- 通道结构化 ⇒ 补偿退化为窄 GEMM，**不需要稀疏 kernel**；
- 第一版可用两段 GEMM（现有 MatMul）验证正确性与性能；
- 融合 epilogue 需 AscendC 开发（1–2 周），风险中等；
- 元素级稀疏 kernel 复杂度高、收益低（索引开销大），**不推荐**作为第一版。

### 8.4 预测器可行性：**中（工程集成是主要成本）**

- 离线标签可生成（两条路径对比），MLP 成本低；
- 图捕获/动态分支、批次混合模式是工程难点；
- **先做静态全量补偿**，预测器作为第二阶段可选优化；
- CPU offload 逐 token 加载**不推荐**（延迟 +10–30%），补偿常驻更优。

### 8.5 依赖与阻塞项

| 依赖 | 状态 | 影响 |
|---|---|---|
| dense W4A16 kernel（vLLM-Ascend） | **缺失** | 没有它，base 仍是 fake-quant BF16（51 GB），存储收益无法兑现 |
| 自定义量化 linear op 框架 | 有（vLLM-Ascend 支持自定义 op/patch） | 两段 GEMM 路径可立即实现 |
| AscendC 融合 GEMM 开发 | 需开发 | 1–2 周；可先用两段 GEMM |
| 校准数据/评测链路 | 有 | 可直接复用 |
| 图捕获双分支 | 需适配 | 影响预测器上线；静态模式无此问题 |

**结论**：精度与存储方案成立；真正的阻塞是"W4A16 基数 kernel"。在 W4A16 就绪前，可先用 **6-bit 打包基座 + 0.25% 补偿**（bpp≈6.2，仍比 BF16 省 2.6×）做端到端原型，验证算子/服务链路。

---

## 9. 优化建议（按优先级）

1. **结构化补偿优先**：整输入通道（列）而非元素散点——我们实测同比例下 channel 通过、元素 diff 不通过；且算子退化为窄 GEMM，工程风险最低。
2. **敏感矩阵选择**：先用 `r_l×g_l` 代理排序 + top-K 块级消融，再贪心分配；预计总补偿字节可再降 2–5×。
3. **Hessian/激活加权选择**：用 `E_ij²H_jj`（或列分数 `H_ccΣ_iE_ic²`）代替裸 `|E|`；GPTQ 的 H 已在手，零额外成本。
4. **与 GPTQ 联合**：量化时保护补偿列（e=0 或更高 bit），同 n 下误差更小，或同误差下 n 更小。
5. **补偿值压缩**：FP8 E4M3 + 每列 scale、索引 delta/varint、zstd；目标再省 30–50%。
6. **算子融合**：把补偿窄 GEMM 融进 base GEMM epilogue，避免 496 次额外 launch；TP 下按列切分补偿。
7. **静态全量补偿优先**：先上线"所有 token 都走补偿"（已无损，开销 +2–8%），再评估预测器是否值得。
8. **预测器设计**：先 margin/entropy 启发式（零训练），再蒸馏 MLP；决策粒度用"token 组/请求级"，避免逐 token 传输；补偿常驻 HBM。
9. **CPU offload 只作兜底**：多模型/显存紧张时按段级切换；逐 token 加载 122–488 MB 不可行。
10. **评测口径**：沿用 GSM8K/MMLU 全量 + Δ/恢复率/McNemar；同时报告 KL/near-tie 指标作为诊断（不改变判定）。

---

## 10. 分阶段实施计划与验收

| 阶段 | 内容 | 产出 | 验收门槛 | 预估 |
|---|---|---|---|---|
| **P0 离线** | 打包/解包参考实现；有效 bpp/存储核算；用已有 patch 结果做数值对照 | packed 格式 + 报告 | 解包后与 W1 checkpoint 数值一致（或误差 <1e-3） | 2–3 天 |
| **P1 两段 GEMM 算子** | 自定义 linear op：base GEMM + 窄 GEMM 补偿；支持 `use_corr` 开关 | eager 实现 + 单测 | 输出与稠密合并误差 <1e-3；层微基准开销 <5% | 3–5 天 |
| **P2 端到端精度** | packed 模型跑 GSM8K/MMLU 全量（fake-quant 基座） | 精度/延迟/显存报告 | 双数据集判定不劣于 W1（4.186 基准） | 3–5 天 |
| **P3 融合 kernel** | AscendC 融合 epilogue；TP 适配 | 融合 kernel + 性能 | 端到端延迟 ≤1.05× 两段 GEMM；无精度损失 | 1–2 周 |
| **P4 预测器** | 两条路径数据生成、MLP 训练、双图调度 | 预测器 + AB 测试 | AUROC≥0.75；在 20% token 上保留 ≥80% 补偿收益，延迟 +<3% | 1 周 |
| **P5 部署** | 与 W4A16 base kernel 集成（依赖上游）；打包发布 | 可服务模型 | 显存 ≤1/3 BF16，精度无损，吞吐不降 >10% | 视 W4A16 进度 |

**Go/No-Go 门**：
- P1/P2 必须通过"精度不劣 + 开销 <5%"；否则回到纯 fake-quant 交付（4.186 的稠密版仍可用，但无存储收益）；
- P4 若预测器净收益为负（省下的补偿算力 < 预测器+切换开销），则放弃预测器，保留静态全量补偿。

---

## 11. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| vLLM-Ascend 无 dense W4A16 | 存储收益无法兑现 | 先用 6-bit 打包基座做原型；推动/等待 W4A16 kernel；或用 fake-quant 验证精度链路 |
| 通道结构化仍不够（某些层误差分散） | 需元素级补偿 → 算子复杂 | 敏感层可退化为"行/列/块"混合；对极少数层用预合并 BF16 |
| 校准集过拟合（n=0.25% 的 p=0.0547 是边界） | 换数据/seed 后不达标 | 用 0.5% channel（4.215，p=0.88）做发布档；第二 seed 复核 |
| 预测器分布漂移/图捕获 | 收益不稳、工程复杂 | 先静态补偿；预测器仅作可选；请求级路由 + 启发式兜底 |
| 逐 token CPU 传输 | 延迟不可接受 | 补偿常驻 HBM；offload 仅段级/多模型场景 |
| TP 切分导致补偿列跨卡 | 通信/正确性问题 | 按输出/输入通道切分规则预分配；all-reduce 前完成补偿 |
| 补偿值 FP16 存储 | 少量额外空间 | FP8 + scale；或对值做 8-bit 量化（误差 <1e-3） |

---

## 12. 与我们已有工作的衔接

- **精度基线**：W1（`u4mix_ch025`，有效 4.186 bpp）已双数据集无损；本方案是它的"真实存储版"。
- **选择策略先验**：We already know 2-bit/MLP 最敏感、channel 优于 element；可直接用于 §3 初始候选集。
- **评测链路**：GSM8K/MMLU 全量 + 配对统计 + KL/near-tie 诊断均已就绪（`experiment/quant-error-analysis/`）。
- **算子落点**：vLLM-Ascend 的 quantized linear 替换点（`vllm_ascend/quantization/` 或模型 patch）可承载"两段 GEMM"版本；后续再下沉 AscendC。

---

## 13. 附：关键公式汇总

1. 修正权重：`W̃ = Ŵ + P⊙E`，`E=W0−Ŵ`；
2. 输出误差（给定 H）：`E[(Δy)(Δy)^T] = E_M H E_M^T`，`E_M=(1−P)⊙E`；
3. 通道选择目标：`min_C tr(E_{:,C}H_{C,C}E_{:,C}^T)` s.t. `|C|≤k`；
4. 有效 bpp：`bpp_eff=(1−ρ)bpp_base+ρb_corr`；
5. 补偿 GEMM：`y = GEMM(Ŵ,x) + C·x_cols·1[hp]`，`C∈R^{d_out×k}`；
6. 预测器效用：`U(τ)=Σ_t [d_t·E[b_t|p_t] − λ(c_fast+d_t c_hp)]`；
7. 传输时间：`t_xfer = bytes/BW`（122 MB @25 GB/s ≈ 5 ms/token，故常驻）；
8. 存储：`S ≈ 12.2 GB + n·24.4B·(2+idx)B`（通道稀疏）。

---

**结论**：该方案在**精度上已被我们的实验证明可行**（0.25% 通道补偿 → 4.186 bpp 无损），在**存储上可做到 ~3.8–4.0× 压缩**，**算子通过"窄 GEMM 补偿"可低风险落地**；主要阻塞是 vLLM-Ascend 缺少 dense W4A16 基数 kernel。Token 预测器在补偿开销仅 +2–8% 时净收益可能为负，建议**先静态全量补偿，再按需引入预测器**；CPU offload 逐 token 加载不可行，补偿应常驻 HBM。
