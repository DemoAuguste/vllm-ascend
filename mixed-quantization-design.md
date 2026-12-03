# 完整设计：SLQ 混合量化 + 稀疏高精度补偿 + 按需高精度计算

**版本**：v1.0（2026-12-01）
**目标读者**：量化/推理工程、AscendC/kernel、vLLM-Ascend 服务侧同学
**适用范围**：Qwen3.8-27B（`Qwen3_5ForConditionalGeneration`，64 层，48 GatedDeltaNet 线性注意力 + 16 全注意力，hidden 5120，intermediate 17408）；Ascend 910B3（64 GB HBM）×8；vLLM-Ascend v0.30.0（TP=2）；SLQ/GPTQ 工具链
**文档结构**：Part I 给出 SLQ 混合量化方案（基数）；Part II–V 给出在其之上的稀疏补偿、压缩存储、自定义算子、按需高精度计算；Part VI–XII 给出端到端流程、可行性、实施计划、测试、风险与附录。

---

## 0. 摘要

本设计包含四层能力：

1. **SLQ 混合量化（基数）**：用一次性 GPTQ（FastOBQ）+ 混合位宽分配，把 27B 模型从 BF16 压到 **4.0–4.75 bpp** 名义位宽；我们已实测 b4.75 在 GSM8K+MMLU 上双达标（4.7505 bpp，GSM8K 96.513%，MMLU 84.553%）。
2. **稀疏高精度补偿**：对敏感权重矩阵，把量化误差最大的 **n%** 元素/通道以高精度（FP16/FP8）单独保存，使 **4.156 bpp 的 uniform-4 配置在 4.186 有效 bpp 下双数据集无损**（我们已实测：GSM8K 96.892%、MMLU 84.475%）。
3. **自定义算子**：算子同时接收打包量化权重与稀疏补偿；对**通道结构化**补偿，补偿项退化为一个窄 GEMM（`C @ x_cols`），可在不写稀疏 kernel 的前提下实现；进一步可融合进 base GEMM 的 epilogue。
4. **Token 预测器/按需高精度**：用轻量预测器决定当前 token/请求组是否启用补偿；补偿权重常驻 HBM，按需切换计算路径（CPU offload 仅作兜底），类似训练侧 offload 的调度思想。

**关键结论**：
- 精度：稀疏通道补偿已被实验证明可无损（0.25% 通道，4.186 bpp）；
- 存储：理论 **3.8–4.0×**（12.3 GB vs BF16 48.7 GB），但需 dense W4A16 base kernel 才能兑现；
- 算子：通道结构化路径低风险（两段 GEMM → 融合 epilogue）；
- 预测器：补偿算力开销仅 +2–8% 时，预测器净收益可能为负，推荐**先静态全量补偿**、预测器作为第二阶段可选优化；
- **逐 token 从 CPU 加载补偿权重不可行**（122 MB ≈ 5 ms，488 MB ≈ 20 ms/token），补偿应常驻 HBM。

---

## 1. 术语与符号

| 符号 | 含义 |
|---|---|
| `W0 ∈ R^{d_out×d_in}` | 原始 BF16 权重 |
| `Ŵ` / `Wq` | SLQ 量化（反量化后）权重 |
| `E = W0 − Ŵ` | 量化误差 |
| `P ∈ {0,1}^{d_out×d_in}` | 补偿掩码（元素/通道/块） |
| `W̃ = Ŵ + P⊙E` | 补偿后的等效权重 |
| `H = 2XᵀX/n` | GPTQ 的输入 Hessian（`X` 为校准激活） |
| `g`、`s`、`z` | 分组量化 scale/zero |
| `n` | 补偿比例（按元素计，0.1%–2%） |
| `bpp` | bits per parameter（含 group scale/zero 开销） |
| `ρ` | 补偿元素比例（= n，按元素计） |
| `b_corr` | 每个补偿元素的等效位数（含索引摊薄） |
| `S` | TP 并行度（本设计 S=2） |

---

## 2. 系统架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│ 离线：SLQ 混合量化                                                   │
│  calib 262k → 逐层 Hessian → FastOBQ（{2,4,6,8}）→ 层库（layer store）│
│  → 混合位宽分配搜索（KL/恢复率约束）→ config（layer:bits）            │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────┐
│ 离线：敏感矩阵选择 + 稀疏补偿                                        │
│  E=W0−Ŵ → 敏感度排序（r_l×g_l + 块级消融）→ 矩阵内通道选择（H 加权）   │
│  → n% 通道的 FP16 残差 C → 压缩存储（packed base + sparse C）        │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────┐
│ 运行时：vLLM-Ascend（TP=2）                                          │
│  base 路径: y = int4/6-bit GEMM(Ŵ, x)                                │
│  hp   路径: y = base + C @ x[cols]（自定义 op / 融合 epilogue）       │
│  token 预测器：p_t → 选择 fast/hp（两套静态图 / 请求级路由）           │
└─────────────────────────────────────────────────────────────────────┘
```

---

# Part I. SLQ 混合量化方案

## 3. SLQ 是什么

**SLQ（Statistically-Lossless Quantization of Large Language Models）**：Helcig、Kurtic、Alistarh，COLM 2026，arXiv:2605.02404，代码 `github.com/IST-DASLab/SLQ`。

SLQ 的目标不是"每个权重误差最小"，而是**让量化模型输出分布与 BF16 输出的统计距离最小（statistically lossless）**。其组成：

1. **一次性 GPTQ（FastOBQ）**：对每个线性层用校准激活估计 Hessian `H`，逐列量化并做误差反馈；
2. **混合位宽分配**：在 {2,4,6,8}-bit 中为每层选位宽，使模型级 KL/恢复率满足约束且总 bpp 最低；
3. **顺序校准（Quant-flow）**：按 `calibration_bitwidth` 逐块前向，用已量化块的真实输出校准后续块，减少"校准-部署"分布差。

## 4. 量化基元：分组非对称 INT + GPTQ 误差反馈

### 4.1 分组非对称量化

对每个权重矩阵，按 group（本设计 `group_size=128`）沿输入维分组，每组独立计算 scale/zero：

$$
s_g=\frac{\max(W_g)-\min(W_g)}{2^b-1},\qquad
z_g=\min(W_g),\qquad
q_g=\mathrm{round}\!\left(\frac{W_g-z_g}{s_g}\right)\in[0,2^b-1]
$$

反量化：

$$
\hat W_g=q_g\cdot s_g+z_g
$$

实际实现中 `scale/zero` 以 BF16/FP16 保存（`scale.to(bfloat16).float()`），保证保存精度与误差反馈一致。

### 4.2 GPTQ/FastOBQ 逐列更新

对一层权重 `W`（`d_out×d_in`）和 Hessian `H`：

1. **Hessian**：`H = 2XᵀX/n`（X 为该层校准输入，n 为 token 数）；
2. **阻尼与退化列**：
   - 对 `diag(H)==0` 的"死"输入通道：`H[dead,dead]=1`、`W[:,dead]=0`；
   - 对角加 `rel_damp · mean(diag(H))`（本设计 `rel_damp=1e-2`）；
   - 全零权重列：把对应行列清零并置对角 1（避免数值爆炸）；
3. **Cholesky 逆**：`U = chol(H^{-1})`（上三角，`H^{-1}=UᵀU`）；代码：`H_inv=cholesky_inverse(cholesky(H)); U=cholesky(H_inv, upper=True)`；
4. **逐列量化 + 误差反馈**（按 group 懒更新）：

   $$
   q_i=\mathrm{quant}(W_{:,i}),\quad
   e_i=\frac{W_{:,i}-D(q_i)}{U_{ii}},\quad
   W_{:,i:}\;-\!=\;e_i\,U_{i,:}
   $$

   其中 `U_{i,:}` 从第 i 列开始；组间用块级更新：

   $$
   W_{:,c_2:}\;-\!=\;\sum_{i\in g}e_i\,U_{i,c_2:}
   $$

5. **保存**：每个 bits 的 `qweight/scales/zeros` 由同一份 `H` 一次性产生（**一个 Hessian 出多档位宽**），层库按 `{2,4,6,8}` 各存一份反量化权重。

### 4.3 为什么"一个 Hessian 出多档"是关键

SLQ 的层库（layer store）在一次 GPTQ 中同时产出 `{2,4,6,8}` 四档位宽的权重：

- 搜索阶段可以**零成本**尝试任意 per-layer 位宽组合（拼 checkpoint 即可，2 min/次）；
- 补偿设计（Part II）也复用同一份 `E = W0 − Ŵ` 与 `H`；
- 本设计的所有"配置"都是层库 + config 的组合，不需要重新量化。

## 5. 校准数据与顺序校准

### 5.1 校准集

本设计使用 **mixed 262k token** 校准集：
`data/mix_calib/calib_27b_mix262k_8192_clean.pt`（32 个 chunk × 8192 token，混合 FineWeb-Edu/代码/数学/对话/中文等清洗数据）。

- 与 65k FineWeb 校准相比，mixed 262k 使 4-bit 级 MMLU 提升约 **+1.0 pp**（我们实测），因为校准分布更接近评测域；
- 形态：list of tensors，每个 `[1, 8192]`；GPTQ 时按 chunk 逐批 update Hessian。

### 5.2 Quant-flow（cal_bits=4）

部署时后续层看到的是前面层的**量化输出**，所以校准也必须"顺序量化"：

```
for block in range(64):
    quantize(block) using Hessian from inputs
    replace block weights with 4-bit fake-quant version   # calibration_bitwidth=4
    forward calibration chunks through quantized block     # produce inputs for later blocks
```

- `--calibration_bitwidth 4`：后续块用 4-bit 输出校准；
- 对混合位宽模型，4-bit 是"中间档"，其输出与最终部署（4/6-bit mix）最接近；
- 逐块前向的代价是 GPTQ 的主要耗时来源（见 §6.4）。

## 6. 混合位宽分配搜索

### 6.1 目标

给每层 `l` 分配位宽 `b_l∈{2,4,6,8}`，使总 bpp 最小，同时满足"统计无损"约束：

$$
\min_{\{b_l\}} \sum_l \frac{\mathrm{params}_l\cdot b_l + \mathrm{ovh}_l}{\sum_l \mathrm{params}_l}
\quad \text{s.t.}\quad
\mathrm{KL}\big(p_{\text{BF16}}\,\|\,p_{\text{mix}}\big)\le \epsilon,\;
\mathrm{recovery}\ge 99.5\%
$$

SLQ 实际用逐层误差传播 + 校准集估计 `predicted_kl / final_kl / final_ear / recovery`（这些字段会写进 config 头部），并用贪心/约束搜索选位宽：

- **贪心加法**：从全 2-bit 或全 4-bit 锚点出发，每步把"KL 降低/增加字节"最大的层升一档，直到约束满足；
- **约束回退**：对违反恢复率的层加档，对冗余层降档；
- 不同位宽选项可组合（本设计 {2,4,6,8}；我们的前沿实验里 4.62 与 4.75 的差别正是若干 attention/linear-attn 层从 4→6）。

### 6.2 本项目的配置格式

`config_tl27b_*.txt` 是 SLQ 搜索输出：

```text
# constraint_min_ear: ...
# min_recovery: 99.5
# final_kl: ...
# final_ear: ...
# calibrated_kl: ...
# predicted_kl: ...
# predicted_ear: ...
# predicted_recovery: ...
model.language_model.layers.0.self_attn.q_proj: 4
model.language_model.layers.0.mlp.gate_proj: 4
...
```

构建时只需 `--config <file> --layer-dir <store>`（见 §7）。

### 6.3 bpp 计算

$$
\mathrm{bpp}=\frac{\sum_l \mathrm{params}_l\cdot b_l}{\sum_l \mathrm{params}_l}+\mathrm{ovh}
$$

本设计 `group=128` 的 `scale/zero` 开销 `ovh≈0.156 bpp`（与层库/配置元数据一致）；因此：

- uniform-4 = **4.156 bpp**；
- uniform-6 = **6.156 bpp**；
- b3.6 分配 ≈ **3.600 bpp**；
- `u4_attn6`（attention 6-bit、其余 4-bit）= **4.294 bpp**；
- `u4_attn6_z6`（再加 qkv/in_proj_z 6-bit）= **4.620 bpp**；
- `mix_mlp4rest6`（MLP 4-bit、其余 6-bit）= **4.7505 bpp**。

### 6.4 本项目已实测的配置前沿（GSM8K/MMLU 全量）

| 配置 | bpp | GSM8K | MMLU | MMLU p (vs BF16) | 备注 |
|---|---|---|---|---|---|
| b3.6 | 3.600 | 94.390 | 79.625 | ≈0 | 不可无损 |
| b3.6 + mixed 校准（b36mix） | 3.600 | **96.664** | 80.630 | ≈0 | GSM8K 被校准救回，MMLU 仍差 4.1pp |
| b3.8 | 3.800 | — | 82.552 | — | 中间档 |
| b4.0 | 4.000 | — | 83.457 | — | 中间档 |
| uniform-4（u4mix） | 4.156 | 96.513 | 84.368 | 0.0064 | MMLU 差 0.41pp |
| u4_attn6 | 4.294 | 96.361 | 84.418 | 0.0116 | — |
| u4_attn6_z6 | 4.620 | — | 84.468 | 0.0232 | 差 7 题 |
| **mix_mlp4rest6** | **4.7505** | **96.513** | **84.553** | **0.093** | 原交付点 |
| uniform-6 | 6.156 | — | 84.3–84.5 | — | 收益饱和 |

**SLQ 单独能达到的极限**：4.62–4.75；3.6 无法 PTQ 无损（校准只能回收 1.0pp，缺口 4.1pp）。这正是 Part II 稀疏补偿要解决的问题。

## 7. 层库与 checkpoint 构建流水线

### 7.1 量化（一次性，~6–9h/单卡）

```bash
# 单卡 910B3；世界大小=1；后续可用 torchrun 多卡（H 用 all_reduce 平均）
python slq_quantize.py \
  --model_name_or_path <Qwen3.8-27B-snapshot> \
  --model_class Qwen3_5ForConditionalGeneration \
  --quantizable_modules '.*layers.*((q|k|v|o|gate|up|down)_proj|in_proj_qkv|in_proj_a|in_proj_b|in_proj_z|out_proj)$' \
  --pre_block_modules model.language_model.embed_tokens \
  --block_modules model.language_model.layers \
  --calibration_data <calib_27b_mix262k_8192_clean.pt> \
  --calibration_tokens 262144 --calibration_sequence_length 8192 \
  --bitwidth_options 2 4 6 8 --calibration_bitwidth 4 --group_size 128 \
  --low_cpu_mem_usage --cpu_offload_modules --cpu_offload_activations \
  --dtype bfloat16 --attn_implementation sdpa \
  --save_dir <data/slq_27b_mix>
```

**实测耗时**（单卡 910B3）：

| 任务 | 耗时 |
|---|---|
| {2,4,6,8} 全档 | 20,774 s（5.8 h） |
| {2,4,6,8} + CAE 补偿 | 31,998 s（8.9 h） |
| {4,6} + group 64 | 13,811 s（3.8 h） |

层库大小：{2,4,6,8} 约 **275 GB**（每档 ~49 GB + qparams）。

### 7.2 拼装 checkpoint（2–3 min/个）

```bash
python slq_build_checkpoint.py \
  --model <snapshot> --layer-dir <store>/<snap>/4bit \
  --config configs/config_tl27b_mix_mlp4_rest6.txt \
  --output-dir ckpt_27b --subdir-name mix_mlp4rest6 \
  --dtype bfloat16 --quant-format fake --group-size 128
```

- 层库的每个 `<layer>/<bits>.pth` 是**反量化后的 BF16 权重**；build 脚本按 config 取对应 bits 的权重替换模型参数；
- 输出是**标准 HF checkpoint**，vLLM-Ascend 直接 serve（fake-quant 格式，无需自定义 kernel）；
- 需要把 VLM 的 `preprocessor_config.json / video_preprocessor_config.json / vocab.json / merges.txt` 等一并复制（注意**不要**复制源模型的 `model.safetensors.index.json`，否则 2-shard checkpoint 会被 18-shard 索引覆盖——我们踩过这个坑）。

### 7.3 服务与评测

```bash
# TP=2，两卡；同一脚本服务 BF16 与量化 checkpoint，保证对照一致
MODEL_DIR=<ckpt>/mix_mlp4rest6 SERVED_NAME=qwen3.8-27b-slq-mix_mlp4rest6 \
  PORT=8100 DEVS=5,7 TP=2 WAIT=1 bash serve_mmlu.sh

python run_gsm8k_eval.py --base-url http://127.0.0.1:8100/v1 --model qwen3.8-27b-slq-mix_mlp4rest6 \
  --tokenizer <snapshot> --output results/mix_mlp4rest6 --concurrency 16 --max-tokens 1024
python run_mmlu_eval.py --base-url ... --prompt-style chat --candidate-mode letter_single \
  --concurrency 32 --output results/full_mix_mlp4rest6
```

**判定口径（预注册）**：GSM8K 1319 题 + MMLU 14042 题全量；Δ≥−0.5 pp、恢复率≥99.5%、McNemar p>0.05；KL/near-tie 指标只作诊断。

## 8. SLQ 的局限（本设计的动机）

1. **4-bit 以下不可无损**：3.6 bpp 的 MMLU 缺口 4.1 pp，远大于误差棒；
2. **4.62–4.75 是边界**：4.62 只差 7 题（p=0.023），4.75 余量仅 3 题（p=0.093）；
3. **继续加 bit 饱和**：u4_mlp6（5.56）、u6（6.16）无进一步收益；
4. **逐层 MSE 不是好目标**：CAE 把层误差降 12–38%，模型级无收益；
5. **校准/分配只能回收 ~1 pp**：无法弥补 3.6 的缺口。

⇒ 需要一种**比"全升位宽"更省、比"调分配/校准"更强**的手段：稀疏高精度补偿（Part II）。

---

# Part II. 稀疏高精度补偿（基座之上）

## 9. 问题定义

在 SLQ 量化之后：

$$
W_0=\hat W+E,\qquad E=W_0-\hat W
$$

选择掩码 `P`（结构化），保存补偿 `P⊙E`，运行时：

$$
\tilde W=\hat W+P\odot E,\qquad
y=\tilde W x=\underbrace{\hat W x}_{\text{base GEMM}}+\underbrace{(P\odot E)x}_{\text{补偿}}
$$

**我们已实测**：uniform-4 + 0.25% **通道**补偿 → 有效 4.186 bpp 双数据集无损；而 0.5% 元素补偿不够。这说明"选对结构 + 选对元素"比"多补"更重要。

## 10. 敏感矩阵选择（矩阵级）

### 10.1 打分

对第 `l` 个线性矩阵：

$$
r_l=\frac{\mathrm{tr}(E_lH_lE_l^\top)}{\mathrm{tr}(W_{0,l}H_lW_{0,l}^\top)},\qquad
g_l=\mathbb{E}\left\|\frac{\partial\mathcal L}{\partial y_l}\right\|^2,\qquad
S_l=r_l\cdot g_l
$$

- `H_l` 直接用 SLQ 已算好的 Hessian（零额外成本）；
- `g_l` 用校准集一次 backward（或 Fisher 对角）估计；
- 对 `top-K`（K≈20–30）做**块级消融**：只量化该矩阵，测 MMLU 子集/KL 的变化，校准 `S_l`。

### 10.2 预算约束分配

$$
\max_{\{S,\,n_l\}}\sum_{l\in S}G_l(n_l)\quad
\text{s.t.}\quad\sum_{l\in S}\mathrm{bytes}_l(n_l)\le B
$$

`G_l(n)` 用"捕获误差能量 × `g_l`"近似：

$$
\hat G_l(n)\approx\alpha\,g_l\left[\mathrm{tr}(E_lH_lE_l^\top)-\mathrm{tr}(E_l^{P(n)}H_lE_l^{P(n)\top})\right]
$$

**伪代码**：

```python
for l in quantized_layers:
    H = hessians[l]                       # SLQ 已保存/可重算
    E = W0[l] - Wq[l]
    r = trace(E @ H @ E.T) / trace(W0[l] @ H @ W0[l].T)
    S[l] = r * grad_sens[l]

cand = topk(S, K=25)
for l in cand:
    gain[l] = subset_acc_bf16 - subset_acc(quantize_only(l))

chosen = []
budget = B
while budget > 0:
    l = argmax_{l not in chosen} gain[l] / bytes_per_n(l)
    n_l = smallest_n_satisfying(marginal_gain_curve[l], budget)
    chosen.append((l, n_l))
    budget -= bytes(l, n_l)
```

### 10.3 初始候选先验（来自我们的层误差实测）

- **2-bit 层最敏感**（b3.6 的 MLP/部分 attention）：2-bit relFro 0.484 vs 4-bit 0.0157；
- **MLP down/gate/up** 层输出误差最大（4-bit down 11.9%、gate 7.8%）；
- **attention/linear-attn** 的 q/k/v/o、in_proj_* 相对不敏感（4-bit q 仅 1.4%）；
- 初始优先级：`2-bit 层 > MLP 4-bit > attention 4-bit`。

## 11. 矩阵内补偿单元的选择

### 11.1 元素级

$$
\mathcal P=\mathrm{TopK}_{(i,j)}\;E_{ij}^2H_{jj}
$$

（Hessian 加权；无 `H` 时退化为 `|E_ij|`。）

### 11.2 通道级（推荐）

选整个输入通道（列）：

$$
s_c=\sum_i E_{ic}^2H_{cc}\;(+\text{交叉项}),\qquad
\mathcal P=\{c: s_c\in\mathrm{TopK}\}
$$

精确目标（对已选列集合 `C`）：

$$
\mathcal E(C)=\mathrm{tr}\!\left(E_{:,C}H_{C,C}E_{:,C}^\top\right)
$$

小集合时可用贪心逐列加入，精确计算边际下降。

### 11.3 为什么通道级更好（实测）

| 同一 base（uniform-4，4.156 bpp） | 补偿 | 有效 bpp | MMLU | GSM8K | 结论 |
|---|---|---|---|---|---|
| channel 0.25% | 整列 | **4.186** | 84.475（p=0.0547） | 96.892（p=0.169） | ✅ 双达标 |
| channel 0.5% | 整列 | 4.215 | 84.760（p=0.880） | 96.285（p=1.0） | ✅ 更稳 |
| diff 0.5% | 散点 | 4.215 | 84.468（p=0.0434） | — | ❌ 卡在 p |
| diff 0.75% | 散点 | 4.245 | 84.781（p=1.0） | 96.285（p=1.0） | ✅ |
| diff 1% | 散点 | 4.274 | 84.796（p=0.780） | 96.133（p=0.5） | ✅ |

⇒ 同 bpp 下 channel 结构更优；且 channel 结构化让算子退化为窄 GEMM。

### 11.4 n 的选取

- 默认 **n=0.25%**（已证无损）；需更稳余量用 0.5%（4.215）；
- 敏感矩阵可提到 0.5–1%，其余降到 0.1–0.25%；
- 自适应判据：捕获误差能量占比 ≥1−ε，或边际 `Δgain/Δbyte` 低于阈值即停；
- 上限：n>2% 后 4-bit 残差近白噪声，边际收益骤降（低秩 pilot：rank-256 仅降层误差 4.6%/7.3%）。

## 12. 与 GPTQ 的联合优化（进阶）

当前是"先量化、后补偿"。更优：

1. 先选保护集 `P`（列/元素）；
2. GPTQ 时把保护权重视为"精确"（误差反馈 `e=0`），只对非保护权重量化；
3. 或保护列单独用 6/8-bit（而非 FP16）。

预期：同 n 下误差更小，或同误差下 n 小 20–40%。代价：一次 GPTQ 重跑（~6–9 h）+ 中等代码改动。

---

# Part III. 稀疏高精度压缩存储

## 13. 存储格式与尺寸

可量化参数约 **24.4B**；base 4-bit 打包 **12.2 GB**。补偿元素数 `n%×24.4B`。

| 格式 | 值存储 | 索引开销 | n=0.25% | n=1% | 说明 |
|---|---|---|---|---|---|
| **通道稀疏（推荐）** | FP16 2 B/元素 | 每列 2–4 B（按 d_out 摊薄） | **~122 MB** | ~488 MB | 整列连续；算子=窄 GEMM |
| 块稀疏 16×16 | FP16 2 B/元素 | 每块 4 B | ~130–180 MB | ~520–720 MB | 折中 |
| 元素 COO | FP16 2 B/元素 | row 2 B + col 2 B | ~366 MB | ~1.46 GB | 索引占 2/3；需 gather |
| 元素 CSR | FP16 2 B/元素 | row ptr 4 B + col 2 B | ~244 MB | ~976 MB | 需行内排序 |
| 元素 + bitmap | FP16 2 B/元素 | bitmap | ~244 MB+位图 | ~976 MB+位图 | 稀疏率敏感 |
| **通道稀疏 + FP8** | FP8 1 B/元素 + 每列 scale | 同上 | **~61 MB** | ~244 MB | 再省 50% |

**总量**：
- 4-bit base + 0.25% 通道 FP16：**12.3 GB** vs BF16 **48.7 GB** ⇒ **3.95×**；
- 1% 通道 FP16：12.7 GB ⇒ 3.8×；
- 6-bit base（W4A16 未就绪时的折中）：18.3 GB + 补偿 ⇒ **2.6×**。

## 14. 有效 bpp

$$
\mathrm{bpp}_{\mathrm{eff}}=(1-\rho)\,\mathrm{bpp}_{\mathrm{base}}+\rho\,b_{\mathrm{corr}}
$$

- 通道稀疏 + FP16：`b_corr≈16.01`；
- 通道稀疏 + FP8：`b_corr≈8.01`；
- 元素 COO + FP16：`b_corr≈48`（不推荐）。

例：`4.156×0.9975 + 16×0.0025 = 4.186`。

## 15. 二进制布局（通道稀疏版）

```text
layer_l/
  qweight.bin        # int4 packed, [d_out, d_in/2]
  scales.bin         # [d_out, d_in/group] fp16
  zeros.bin          # [d_out, d_in/group] fp16（或 fp8）
  corr/
    cols.bin         # uint16/uint32 升序，k 个输入通道
    vals.bin         # fp16，[d_out, k]，列优先（每列 d_out 连续）
    scale.bin        # (可选) fp8 每列 scale
    meta.json        # {k, d_out, d_in, dtype, layout, n}
```

**压缩技巧**：
- 列索引升序 + delta-varint；
- values 用 FP8 E4M3 + 每列 scale（补偿值范围小）；
- zstd（通道间相关）；
- 只读，可 mmap / 直接 HBM 常驻。

---

# Part IV. 自定义算子

## 16. 数学形式

通道结构化补偿下：

$$
y=\underbrace{\mathrm{GEMM}_{\text{int4}}(\hat W,x)}_{\text{base}}
+\underbrace{C\,x_{\text{cols}}\cdot\mathbf 1[\text{use\_corr}]}_{\text{补偿}},
\quad C=[E_{:,c_1},\dots,E_{:,c_k}]\in\mathbb R^{d_{out}\times k}
$$

`k/d_in = n%`（0.25%），补偿 FLOPs <0.3%。

## 17. 三种实现路径

### 路径 A：两段 GEMM（先做，低风险）

```python
def fused_linear_forward(x, packed_q, scales, zeros, corr_cols, corr_vals, use_corr):
    y = int4_gemm_dequant(x, packed_q, scales, zeros)   # base
    if use_corr:
        x_c = gather_rows(x, corr_cols)                 # [k, T]
        y += matmul(corr_vals, x_c)                     # [d_out, k] @ [k, T]
    return y
```

- 无需新 kernel，用现有 MatMul/量化 GEMM；
- 可在 vLLM-Ascend 的 quantized linear 替换点直接实现；
- 代价：每层一次额外小 GEMM（496 次 launch），预估 +2–8%。

### 路径 B：融合 epilogue（优化，AscendC，1–2 周）

- base GEMM 的 L0C 结果 + 补偿 GEMM 的 L0C 结果相加后统一 fixpipe 写出；
- 避免额外 launch 与中间写回；
- TP 适配：列并行按输出通道切补偿；行并行在 all-reduce 前完成补偿。

### 路径 C：元素级稀疏融合（不推荐第一版）

- UB 内按 K-tile 反量化 base、按坐标 scatter-add FP 值，再做 MMA；
- gather 访存不规则，索引开销大（COO 索引占 2/3 存储）；
- 仅当通道结构化不足以覆盖某些层时再考虑。

## 18. TP 适配

- **列并行**（q/k/v/gate/up）：每卡只持有部分输出通道，补偿矩阵按输出行切分；
- **行并行**（o/down）：输入通道按卡切分，补偿列落在某卡，需在 all-reduce 前完成；
- 补偿列索引跨卡时预先按切分规则重排。

## 19. 精度与性能

- **精度**：base 反量化 BF16 累加，补偿 FP32 累加，`y = y_base + y_corr`；与稠密合并数值等价（误差仅来自 FP16/FP8 补偿值量化）；
- **算力**：+0.25% FLOPs（k/d_in）；
- **访存**：补偿 ~122 MB（0.25%）；base 12.2 GB ⇒ +1%；
- **延迟**：两段 GEMM +2–8%；融合 epilogue 目标 <3%。

---

# Part V. Token 预测器与按需高精度计算

## 20. 形式化

设第 `t` 个 token 走补偿的收益 `b_t∈{0,1}`、成本 `c_hp`，fast 成本 `c_fast`：

$$
U(\tau)=\sum_t\left[d_t\,\mathbb E[b_t\mid p_t]-\lambda(c_{\text{fast}}+d_t c_{\text{hp}})\right],
\quad d_t=\mathbf 1[p_t>\tau]
$$

## 21. 预测器设计

**特征**（廉价）：
- 中间层隐状态（如第 32 层）降维（256 维）；
- 上一步 logits 的 **top-1/top-2 margin、熵**（near-tie 时补偿收益大）；
- 位置、层类型、token embedding 范数。

**结构**：2 层 MLP（256→128→1）或线性；成本 ~0.1% 模型 FLOPs。

**标签**：同 prompt 跑 base-only 与 corrected 两条路径：
- corrected 正确 & base 错误 ⇒ 该样本内关键 token 标 1（可用梯度/attention 归因定位）；
- 或 `Δlogprob > δ` / `KL(base‖corr) > δ`；
- 训练集：GSM8K 训练题 + 生成 CoT、MMLU 5-shot 解释、通用语料；按题划分防泄漏。

**基线（无需训练）**：`margin < τ_m or entropy > H_0` 的启发式；先测 AUROC。

## 22. 调度与 CPU offload 分析

### 22.1 关键结论：补偿常驻 HBM

| 补偿比例 | 体积（FP16 通道稀疏） | 从 CPU 加载耗时（~25 GB/s） | 结论 |
|---|---|---|---|
| 0.25% | ~122 MB | ~5 ms/token | 常驻 |
| 0.5% | ~244 MB | ~10 ms/token | 常驻 |
| 1% | ~488 MB | ~20 ms/token | 常驻 |
| 2% | ~976 MB | ~39 ms/token | 常驻或段级 offload |

- 27B 模型 decode 单 token 约 20–50 ms；逐 token 加载会 +10–100% 延迟，不可接受；
- HBM 64 GB/card，补偿 <2% 完全放得下；
- **CPU offload 仅用于**：多模型/显存紧张、补偿比例很大（>3–5%）、或段级高精度（prefill/整段 CoT），配合预取 + 双缓冲 + 异步拷贝，切换粒度到"token 组/请求级"。

### 22.2 图捕获与批处理

- 预编译 **fast 图** 与 **hp 图** 两套，按决策选择执行；
- 或把 `use_corr` 作为**批次级常量**（batch 内统一），混合请求时分组；
- 预测器放在图外（CPU/小 kernel），只输出布尔/整数给调度器。

### 22.3 预测器收益判断

- 若全量补偿只增加 +2–8% 算力，**预测器净收益可能为负**（预测器 + 图切换开销 > 省的补偿算力）；
- 建议：**先静态全量补偿**（零预测器风险、已验证无损），预测器作为第二阶段：
  - 补偿比例较大（n≥2%）；
  - 请求级路由（简单题 fast、难题 hp）；
  - 或需要严格延迟预算时。

---

# Part VI. 端到端流程

## 23. 离线构建流水线（伪代码）

```python
# 1) SLQ 混合量化（一次性）
run_slq_quantize(model, calib, bitwidths=[2,4,6,8], cal_bits=4, group=128,
                 out="data/slq_27b_mix")

# 2) 选一个目标配置（例如 uniform-4 或 mix_mlp4rest6）
config = read_config("configs/config_tl27b_uniform4.txt")

# 3) 计算每层误差与 Hessian 加权通道分数
for layer in config.layers:
    W0 = load_original_weight(layer)
    Wq = layer_store.get_weight(layer, config[layer])
    H  = hessian_store[layer]           # 可复用 SLQ 的 H
    E  = W0 - Wq
    scores[layer] = channel_scores(E, H)   # [d_in]

# 4) 矩阵级选择（r×g + top-K 消融）与预算分配 → 每层 n_l
selected, n_l = select_matrices_and_ratios(...)

# 5) 打包
pack_model(out="ckpt_packed/u4_corr",
           base="data/slq_27b_mix", config=config,
           corrections=build_corrections(selected, n_l),
           format="int4_packed+channel_sparse_fp16")

# 6) 导出服务配置（vLLM-Ascend custom op 开关）
write_serving_config(model_dir="ckpt_packed/u4_corr", use_corr=True)
```

## 24. 运行时前向（伪代码）

```python
# vLLM-Ascend 模型线性层替换
class PackedCorrLinear(nn.Module):
    def forward(self, x):
        y = self.base_gemm(x)                       # int4/6-bit dequant + GEMM
        if self.use_corr and self.scheduler.hp_enabled():
            y = y + self.corr_gemm(x[:, self.corr_cols])
        return y

# decode 循环
for step in range(max_tokens):
    p = predictor(hidden_state, prev_margin, prev_entropy)
    hp = (p > tau) or (prev_margin < margin_th)
    scheduler.set_hp(hp)                            # 切换 fast/hp 图
    logits = model.forward_step(...)
```

## 25. 打包模型元数据（建议 schema）

```json
{
  "quant": {"method": "slq_gptq", "group_size": 128, "cal_bits": 4,
            "bitwidths": {"layer.q_proj": 4, "...": 6}},
  "correction": {
    "format": "channel_sparse_fp16",
    "fraction_by_param": 0.0025,
    "layers": {
      "model.language_model.layers.3.mlp.down_proj": {
        "cols": [12, 345, 678],
        "vals_file": "corr/.../vals.bin",
        "vals_shape": [5120, 3],
        "dtype": "float16"
      }
    }
  },
  "effective_bpp": 4.186
}
```

---

# Part VII. 可行性评估

## 26. 总表

| 维度 | 结论 | 依据 |
|---|---|---|
| **精度** | **高（已验证）** | 0.25% 通道补偿 → 4.186 bpp 双数据集无损；4.62/4.75 配置也通过 |
| **存储** | **高（~3.8–4.0×）** | 12.3 GB vs BF16 48.7 GB；补偿仅占 base 1–4% |
| **算子** | **中高（通道结构化低风险）** | 补偿退化为窄 GEMM；两段 GEMM 可先落地；融合 epilogue 需 AscendC |
| **预测器** | **中（工程集成主要成本）** | 标签可生成、MLP 便宜；图捕获/批次混合是难点；净收益可能为负 |
| **CPU offload** | **低（逐 token 不可行）** | 122–488 MB/token ⇒ 5–20 ms 延迟；应常驻 HBM |
| **依赖** | **W4A16 base kernel 缺失** | 无它则 base 仍 fake-quant BF16，存储收益无法兑现 |

## 27. 关键风险

1. **W4A16 缺失**（最大阻塞）：先用 6-bit 打包/ fake-quant 做原型；
2. **n=0.25% 的 MMLU p=0.0547 是边界**：发布用 0.5% channel（4.215，p=0.88）；
3. **校准过拟合**：换 seed/数据复核；用 0.5% 作为稳健档；
4. **预测器净收益为负**：先静态补偿，预测器仅作可选；
5. **TP 切分与补偿列跨卡**：预先按通道切分规则分配；
6. **算子数值一致性**：base 与 merge 两种路径必须对拍（误差 <1e-3）。

---

# Part VIII. 实施计划

## 28. 阶段、产出与门禁

| 阶段 | 内容 | 产出 | 验收门禁 | 预估 |
|---|---|---|---|---|
| **P0 离线** | packed 格式（int4 base + channel-sparse FP16）；打包/解包；存储核算 | `pack/unpack` 工具 + 报告 | 解包与 W1 checkpoint 数值一致（误差 <1e-3）；bpp 与公式一致 | 2–3 天 |
| **P1 两段 GEMM** | 自定义 linear op：base GEMM + 窄 GEMM 补偿；`use_corr` 开关 | eager 实现 + 单测 | 输出 vs 稠密合并 <1e-3；层微基准 <5% | 3–5 天 |
| **P2 端到端精度** | packed 模型（fake-quant/6-bit base）跑 GSM8K+MMLU 全量 | 精度/延迟/显存报告 | 不劣于 4.186 基准（判定口径） | 3–5 天 |
| **P3 融合 kernel** | AscendC 融合 epilogue；TP 适配 | 融合 kernel | 延迟 ≤1.05× 两段 GEMM，无精度损失 | 1–2 周 |
| **P4 预测器** | 两路径数据生成、MLP、双图调度 | 预测器 + AB 测试 | AUROC≥0.75；20% token 保留 ≥80% 收益，延迟 +<3% | 1 周 |
| **P5 部署** | 与 W4A16 base kernel 集成；发布 | 可服务模型 | 显存 ≤1/3 BF16、精度无损、吞吐不降 >10% | 视 W4A16 |

**Go/No-Go**：
- P1/P2 必须"精度不劣 + 开销 <5%"，否则保留 fake-quant 4.186 稠密交付（无存储收益）；
- P4 若净收益为负，放弃预测器，保留静态全量补偿。

## 29. 测试计划

- **单元**：量化/反量化对拍；打包/解包 round-trip；补偿通道选择正确性；
- **数值**：`y_base + C@x_cols` vs 稠密合并 `y = W̃x`，max rel error <1e-3；
- **模型级**：GSM8K 1319 + MMLU 14042 全量，Δ/恢复率/McNemar；
- **性能**：单层微基准（tokens/s、延迟）、端到端 TP=2 serve（吞吐/首 token 延迟）；
- **显存**：base packed + 补偿常驻 vs BF16；
- **回归**：与现有 fake-quant checkpoint 逐题对比（同 prompt hash）。

---

# 附录 A. 关键公式汇总

1. 分组量化：`s=(max−min)/(2^b−1)`，`z=min`，`q=round((W−z)/s)`，`Ŵ=qs+z`；
2. GPTQ：`e_i=(W_{:,i}−D(q_i))/U_{ii}`，`W_{:,i:} −= e_i U_{i,:}`；
3. 补偿：`W̃=Ŵ+P⊙E`，`y=Ŵx+(P⊙E)x`；
4. 通道分数：`s_c=Σ_i E_ic² H_cc`；
5. 有效 bpp：`bpp_eff=(1−ρ)bpp_base+ρb_corr`；
6. 补偿 GEMM：`y=GEMM(Ŵ,x)+C·x_cols·1[hp]`；
7. 预测器效用：`U(τ)=Σ_t[d_t E[b_t|p_t]−λ(c_fast+d_t c_hp)]`；
8. 传输时间：`t=bytes/BW`。

# 附录 B. 本设计引用的实测结果

| 项 | 数值 |
|---|---|
| SLQ {2,4,6,8} GPTQ 耗时 | 20,774 s（5.8 h，单卡 910B3） |
| +CAE 补偿耗时 | 31,998 s（8.9 h） |
| g64 {4,6} 耗时 | 13,811 s（3.8 h） |
| 原交付点 | mix_mlp4rest6，4.7505 bpp，GSM8K 96.513%，MMLU 84.553%（p=0.093） |
| 本方案最佳点 | uniform-4+0.25% channel，**有效 4.186 bpp**，GSM8K 96.892%（p=0.169），MMLU 84.475%（p=0.0547） |
| 稳健档 | uniform-4+0.5% channel，4.215 bpp，MMLU 84.760%（p=0.880），GSM8K 96.285%（p=1.0） |
| 4.62 档 | z6+0.5% diff，4.677 bpp，MMLU 84.511%（p=0.0538），GSM8K 96.133%（p=0.815） |
| 4.75 档 | final+0.5% diff，4.807 bpp，MMLU 84.831%（p=0.312），GSM8K 96.437%（p=0.625） |

# 附录 C. 参考

- SLQ：*Statistically-Lossless Quantization of Large Language Models*，COLM 2026，arXiv:2605.02404，`github.com/IST-DASLab/SLQ`
- GPTQ：Frantar et al., ICLR 2023
- 本项目实验记录：`experiment/quant-error-analysis/`（w1-posthoc-results.md、kl-evaluation-analysis.md、lossless-options.md、c2-results.md）

---

**最终结论**：SLQ 混合量化提供 4.0–4.75 bpp 的强基座；稀疏通道补偿把无损点从 4.75 降到 **4.19**（已验证）；压缩存储与"窄 GEMM 补偿"算子使其具备 **3.8–4.0×** 的工程可行性；token 预测器/CPU offload 收益有限，建议静态补偿优先、预测器后置。最大工程依赖是 vLLM-Ascend 的 dense W4A16 base kernel。
