---
model: Promera2
aliases: [Promera-2, promera2]  # 与一代 Promera（bjing-mit/promera，bioRxiv 2026.06.07.729267）区分
family: 生物分子共折叠 + 反传序列设计与推理期筛选（统一模型路线）
granularity: 全原子坐标（扩散采样输出）+ 34 类残基/特殊 token（标准残基 1 token/残基，非标准残基与配体 1 token/原子）
backbone: 冻结 ESM-C 6B（80 层，2560 维，81 层隐状态混合）+ 4 MSA blocks（无行/列注意力）+ 48 简化 Pairformer blocks（仅三角乘法 + transition，无 token/pair 注意力）+ 双 PAE 头；非 ESMC 部分精确统计 236.69M 参数
generative: 双轨——结构预测为 EDM 全原子笛卡尔坐标扩散；设计本身不跑扩散，而是对 CDR 氨基酸概率/logits 做基于 trunk PAE 的反传优化（PGD / GD）+ 温度再升温精修 + 四 critic 共识筛选 + 群体多样性选择
conditioning: MSA（仅 fold/score 可选，design 不用）/ 表位与 anti-表位 token flag / hotspot 限制或接触损失 / 可选稀疏距离 distogram（打包任务未启用）/ prompt 中 `#` 指定的框架固定与 CDR 可设计掩码 / VHH 框架库
data_scope: PDB（≤2023-12-31 实验结构）+ OpenFold3 自蒸馏单体 16.1M + MGnify 样本（用于合成界面 MSA 打乱增广）；主训练主 run 60,000 步 + PAE 头冻结主干微调 3,000 步；具体清洗/配比与训练代码未披露
status: 已完成（代码/权重/预印本交叉核验完成；未在本地跑 GPU 复现）
verified_at: 2026-12-29
---

# Promera-2

> **状态**：已完成（学习整理与一手资料交叉核验完成；本机未执行 GPU 推理或湿实验复现）
> **记录人**：团队共同学习
> **最后更新**：2026-12-29
> **取证基线**：
> - 代码仓 [`DivergenceLabs/promera2`](https://github.com/DivergenceLabs/promera2)，initial commit `7fecf765503c79498aa2259f65cb3393f199bb66`（2026-12-23 06:47 UTC，截至核查仅 1 个提交）。MIT 许可证（衍生代码另见 `NOTICE` 与 `LICENSE-APACHE-2.0`）。
> - Promera-2 预印本：Jing, B.*, Erives, E.*, Ismoldayeva, A., Sledzieski, S. *Promera-2: few-shot antibody design with an open-source generative model*（* equal contribution，全部作者任职于 Divergence Labs）。bioRxiv [`10.64898/2026.12.23.776524`](https://www.biorxiv.org/content/10.64898/2026.12.23.776524v1)，v1 PDF 35 页（DOI 日期 2026-12-23，页面正式 posted 2026-12-28；SHA256 `4fbdef0a…402ec00`）。注：Divergence Labs 官网 publications 列表标题写作 *Promera-2: democratizing few-shot generative antibody design*，正文 PDF 标题以 bioRxiv 版为准。
> - BenchBench 预印本：Sledzieski, S.*, Ismoldayeva, A., Robertson, N., Erives, E., Larus-Stone, N., Singhal, A., Jing, B.*（* equal contribution；Divergence Labs + Benchling）*A Large-Scale Experimental Benchmark of Open-Source Generative Antibody Design Methods*。bioRxiv [`10.64898/2026.12.17.774732`](https://www.biorxiv.org/content/10.64898/2026.12.17.774732v1)，v1 PDF 51 页（posted 2026-12-18；SHA256 `2e1ea7a3…6d343`）。
> - 一代 Promera：Jing, B., Bafna, M., Diaz, D.J., Klivans, A.R., Berger, B. *Promera: a unified model for biomolecular structure prediction, filtering, and design*。bioRxiv [`10.64898/2026.06.07.729267`](https://www.biorxiv.org/content/10.64898/2026.06.07.729267v1)（posted 2026-06-10，22 页，SHA256 `cf5a3788…7782c4778`）；一代代码 [`bjing2016/promera`](https://github.com/bjing2016/promera)，权重 HF `bjing-mit/promera`（MIT）。
> - 外部基准与依赖：Benchling 官方博客 *Can AI design nanobodies?*（2026-12-10）与 [`Benchling-Labs/benchbench-nanobodydesign`](https://github.com/Benchling-Labs/benchbench-nanobodydesign)（Apache-2.0）；`bjing2016/tinyprot` 锁定提交 `631f8b9a3993d17fd9d35a1384728d466e82af20`；HF `biohub/ESMC-6B` 锁定 revision `af1602ba7406f521b11bf8f81d52af378cde09e4`；HF 权重仓 `bjing-div/promera-2`（本机直连 HF 被网络拒绝，权重文件内容未逐字节下载核验，6 个文件名与对应 run 步数已从 `promera2/utils/load_weights.py` 代码核实）。

> **证据标记**：【代码核实】＝直接读公开仓库代码/配置得出（含用纯 Python 桩运行真实构造函数统计参数）；【论文自称】＝作者在预印本中的主张；【表格核实】＝在 PDF 表格中逐项核对并做过算术复算；【推断】＝基于事实的外推判断；【未披露】＝代码与论文均未给出，不做猜测。

---

## 1. 学习背景与目标

### 为什么学这个模型

1. **定位特殊：不是又一个「结构生成器」，而是「共折叠预测器 + 测试时反传序列优化 + 打分集成」的全栈开源设计系统**。本仓库此前学过的全原子生成模型大多直接生成坐标或骨架（RFdiffusion-AA、BoltzGen、AnewOmni、Pallatom2），或者只做测试时序列反传但冻结通用预测器（TorchCraft 冻结 AF3）。Promera-2 的做法是：**从头训练一个专门为反传优化和低成本筛选改造过的共折叠模型**（论文称专门加了免扩散的 trunk PAE 头），再用它在推理时直接优化 CDR 序列概率，并用 4 个独立/半独立 checkpoint 组成的 critic 集成打分与防「镜像结构」过滤。
2. **实验规模与开源程度罕见地同时开放**：在 BenchBench 上，作者按统一框架库（15 个临床/开发阶段 VHH 框架）、不给表位、每靶 192 H100 GPU-hour 预算、每靶选出 24 个设计上机 SPR 的严格口径做横向比较。Promera-2 在 bioRxiv 正式预印本口径下拿到 **15/17 靶点有 binder、55/408（13.5%）单设计命中率**【表格核实】，且**代码（MIT）+ 全部 6 个权重（MIT）+ 框架/靶标模板**全部公开。对比本仓库 2026-11 笔记里的开放程度分级，属于 A 级（代码与权重全开放、许可宽松）。
3. **与本团队的 VNAR 方向高度相关但带硬边界**：Promera-2 主打纳米抗体（VHH）CDR 设计，且代码允许完全自定义 `prompt`（用 `#` 标可设计位点）。但官方 README 明确警告：*Design, refinement, scoring and selection have been tested only for VHHs against single-chain protein targets. Other configurations may require adaptation; correctness is not guaranteed.*（共折叠 `fold` 支持一般生物分子复合物，设计/精修/打分/选择只测过 VHH 对单链蛋白靶标）【代码核实/README】。

### 本次学习目标

- 弄清**训练数据**：PDB 切点、自蒸馏来源与规模、合成界面增广、软序列增广、三阶段训练配置，以及哪些没披露。
- 弄清**架构**：为什么它把主干做成「ESM-C 6B + 纯三角乘法 Pairformer + 双 PAE 头」，为什么这种主干适合反传序列设计，又为什么会产生「镜像高置信假阳性」。
- 弄清**结果与口径**：拆开 BenchBench 的 16 靶/17 靶/20 靶三个口径（这直接决定「13.3% 还是 13.5%、14/16 还是 15/17」），区分 **in silico 代理指标的计算缩放曲线** 与 **湿实验命中率的实证**，以及 APJ GPCR「候选部分激动剂」的真实证据强度。

---

## 2. 核心概念

| 术语 | 含义与代码/论文对应 | 证据 |
| ---- | ---- | ---- |
| Co-folding（共折叠） | 同时预测复合物中多链（蛋白/核酸/小分子）全原子结构。`python -m promera2 fold` 走完整「trunk + 扩散采样 + sample PAE」流程 | 【代码核实】 |
| Trunk PAE head（`trunk_confidence_module`） | 直接从主干 pair 表征 `z` 预测 PAE 的对齐误差矩阵，**不跑扩散、跨样本共享**。默认前向会对 `z` 做 `detach`，设计代码绕过前向直接调子层实现全链路反传 | 【代码核实】 |
| Sample PAE head（`sm_confidence_module`） | 由扩散采样得到的每个结构代表原子距离分箱条件化后预测**逐样本 PAE**，用于 `fold` 的 pTM/ipTM/ipSAE 等置信输出 | 【代码核实】 |
| 无 pLDDT 头 | README 明确写明 "there is no pLDDT head"；所有置信度均来自 PAE、PAE 派生的 pTM/ipTM/ipSAE 或 distogram | 【代码核实】 |
| ESM-C 6B | Biohub 的 6B 参数蛋白语言模型（80 层、隐维 2560）。在 Promera-2 中**全程冻结**，提取 81 层隐状态经学习权重混合成 pair 特征，推理多个 checkpoint 时可共享同一份显存实例 | 【代码核实】 |
| Pair-only Pairformer | 48 层 `PairformerLayer` 只含 `tri_mul_out`（外三角乘）、`tri_mul_in`（内三角乘）和 `transition_z`（4× 扩张 transition）；**无 token self-attention、无 pair bias attention、无 triangle attention**。类 docstring 自称 "Triangle multiplications and a transition on the pair representation" | 【代码核实】 |
| `prompt` 与 `#` 可设计位点 | 输入 `prompt` 字符串长度等于 VHH 序列，非 `#` 字符为固定框架残基，`#` 位置为可设计位点（进入模型时作为 `UNK`）。`design_losses` 把全部 `mutable`（即所有 `#` 位点）传给 `cdr` 参数——所以 **代码里的 CDR-ipTM 默认作用于全部 `#` 位点合集，不是只算 CDR3** | 【代码核实】 |
| `design` checkpoints | 主训练 run（`22frwugt`）的 step 50,000 与 54,000 两个 checkpoint（`promera2_design_50k`、`promera2_design_54k`），每步优化随机选一个做**单次**前向（checkpoint switching） | 【代码核实】 |
| `heroes` 四 critic 集成 | 4 个打分 checkpoint：主 run 的 40k 与 52k（`promera2_score_a40k`、`promera2_score_a52k`），加上两个独立训练 run 各自 40k（`promera2_score_b40k` 对应 run `0wtpbort`，`promera2_score_c40k` 对应 run `7qmu4gfj`）。负责优化结束后的序列打分与筛选 | 【代码核实/表格核实】 |
| `probs` vs `logit` 策略 | `probs`（默认）：对氨基酸概率直接在概率单纯形上做投影梯度步（Duchi 阈值投影），温度作用于概率幂次 `p^{1/T}` 再归一；`logit`：对 logits 做归一化梯度步，输入模型为 `softmax(logits / T)` | 【代码核实】 |
| `cdripTM`（`cdr_iptm`） | `metrics.py` 自定义界面 TM 公式：64 个 PAE bin（中心 `0.25 + 0.5b` Å），`d0` 由**全复合物非填充 token 数** `max(N_tok, 19)` 计算，对目标组 `j` 求均值后对来源组 `i` 取 **max** | 【代码核实】 |
| `ipTM`（`score["iptm"]`） | 来自 `promera2/inference/confidence.py` 的 `compute_agg_confidence`（`NOTICE` 注明 `tm_function` 移植自 Boltz），对应 AF3/Boltz 标准复合物 ipTM 聚合口径；与上面自定义 `interface_iptm` 不是同一个函数 | 【代码核实】 |
| Refine（序列精修） | 以已有候选序列（`logits × scale`）为起点，温度从 `Tmin=0.01` 升到 `Tmax=1.15`（默认第 40/80 步达峰）并**分叉成 4 个分支（`n_fork=4`）**各自降温回 `0.01`；每个父代典型产 3 轨迹 × 4 = 12 个变体 | 【代码核实/论文自称】 |
| 群体精修与 rung（Algorithm 5） | 把预算一半给初始独立 design，另一半分 `R = max(1, floor(B/64))` 轮做 refinement；每轮在「置信度–多样性（Vendi）」前沿上选 128 个父代（top rung `τ=1` 或 diverse rung `Pick`） | 【论文自称】+ 代码 `scripts/select_diverse.py` |
| Vendi score（表位 Vendi / pose Vendi） | 多样性度量（有效多样性秩），表位相似核用修改的 Jaccard 核（交集元素个数除以两集合较小者的基数，即 `intersection(A,B) / min(size(A), size(B))`；作者注明该核非半正定，负特征值做截断处理）。默认 `select_diverse.py` 用 epitope Vendi，`--metric pose` 可切换为 IMGT 编号位置接触定义的 pose Vendi | 【论文自称/代码核实】 |
| Mirror design 与 MirrorScore | 模型偶尔给出极高 ipTM、但扩散结构呈现「镜像 VHH 链或镜像靶链」（氨基酸化学手性不变、链折叠手性翻转/倒置）的序列。Trunk 检测比较接触图对齐在旋转（det=+1）与镜像（det=−1）下的 Cα RMSD 差；Diffusion 检测还加上非 Gly 残基骨架 `ϕ>0` 比例 >20% 的翻转判据 | 【论文自称/代码核实】 |

---

## 3. 原理与推导

### 3.1 一句话总览：最容易被误读的一点

**Promera-2 的设计（`design`）和精修（`refine`）默认完全不运行扩散、不输出三维结构。**

- 优化发生在 **20 维标准氨基酸概率/logits 空间**（长度 = CDR `#` 位点数 `L_design`），模型只跑一次（单步内）或几次（打分时 4 个 critic）trunk 前向，读出 **trunk PAE 头**预测的界面几何期望误差。
- 结构扩散只出现在三处：
  1. `fold` 模式（结构预测：默认每 seed 5 个样本 × 200 步去噪）；
  2. 显式开启 `scoring.save_structure=true`（design/refine/score 中每个 critic 采 1 个样本保存 `.cif`）；
  3. 显式开启 `scoring.mirror_filter.policy=diffusion`（每个 critic 采 5 个结构做镜像过滤；默认 policy 为 `none` 不跑）。
- 因此它的范式归属是 **「基于共折叠模型的测试时反传序列设计」**（与 TorchCraft、ESMFold2 backprop design、BindCraft 同类思路），而不是 RFdiffusion/Pallatom2/BoltzGen 那种「扩散模型直接生成骨架/全原子坐标」。它相对 TorchCraft 的核心差异在于：**打分骨干是作者自己按反传需求专门训练、并额外加了可微 trunk PAE 头的共折叠模型**，且把「序列精修 + 多样性前沿选择」做成了系统算法。

### 3.2 输入表征、token 化与防原子嵌入泄漏（代码核实）

数据结构与 token 化来自 pinned `tinyprot`（`tinyprot/tokenize.py` 的 `AF3Tokenizer` 与 `tinyprot/feature.py`）：

- **34 类词表** `_tokens`：`<pad>`、`<gap>`、20 个标准氨基酸、`UNK`、RNA `A/G/C/U/N`、DNA `DA/DG/DC/DT/DN`、`<other>`，共 **34** 项。
- **Token 划分**：标准残基（标准 AA、RNA、DNA）每残基 1 个 token；非标准残基、修饰残基、配体、离子等（`_is_std` 为假）**每个存在的原子各 1 个 token**（不建模氢原子）。
- **标准 token 代表原子**（`is_token` / `token_to_rep_atom`，用于 sample PAE 条件等）：`GLY`/`UNK` 用 `CA`；嘌呤 `A/G/DA/DG` 用 `C4`；嘧啶 `C/U/DC/DT` 用 `C2`；`N/DN` 用 `C1'`；其余氨基酸用 `CB`；非标准原子 token 代表原子为自身。
- **标准残基屏蔽原子嵌入（防软序列反传泄漏）**：`InputEmbedder` 内部含一个 `AtomAttentionEncoder`（`atom_s=144`），但前向中执行：
  `a = torch.where(feats["is_std"][..., None], 0.0, a)`。
  即**标准氨基酸/核酸 token 的原子特征在输入嵌入中被清零**，它们的身份只通过 `restype`（one-hot 或软概率 `restype_soft`）、MSA `profile`、`deletion_mean` 和 `is_epitope` flag 进入。只有非标准 token（配体、非天然残基等）保留原子注意力嵌入。这一处理直接延续自一代 Promera 为反传设计做的改造（v1 附录 A 指出 gathered atomic embedding 不可微是 Boltz/AF3 系做 backprop design 的障碍之一），在 `InputEmbedder` 代码中得到了验证。

**Pair 初始表征 `z_init` 的组装**（`model.py` `pairformer_forward`）：

`z_init` 由五项相加：
1. `z_init_1(s_inputs)[:, :, None] + z_init_2(s_inputs)[:, None, :]`（由 token 表征 `s_inputs`（384 维）投影外积成 pair，维数 `token_z = 256`）；
2. 相对位置编码 `rel_pos`；
3. token 间共价键特征 `token_bonds`；
4. **ESM-C pair 特征** `esmc_pair_embedder`（0.924M 参数）；
5. 可选稀疏距离条件 `disto_embed(distogram_emb)`（1–50 Å 距离 bin，由 `distogram_mask` 控制是否启用；代码注释明确「打包任务均不填充该条件」，属于保留给构象控制的接口）。

**ESM-C 6B 桥接细节**（`promera2/model/esmc.py`）：
- ESM-C 在**完整未裁剪的链**上跑序列（`full chains`），然后用 forward pre-hook 在每个 transformer block 输入处捕获隐状态，并在最后 `norm` 处捕获输出，共 **80 + 1 = 81 层**状态；为避免显存累积，通过 hook 只 gather 当前 crop 需要的 token 位置后立即释放全长张量。
- 推理时 `cfg.model.esmc_args.model_name` 被 `load_model` 替换为本地快照路径（`local_weights()`，离线校验 safetensors 完整性，不联网）；ESM-C 被放在 `object.__setattr__(self, "_esmc_model", None)` 中，**不属于 `nn.Module` 注册子模块树，因此不在 `.safetensors` checkpoint 文件里**，训练/设计/打分反向传播时也不会更新它的参数。多模型共享通过 `share_esmc(other, device)` 实现。
- 81 层隐状态经可学习 softmax 层权重 `base_z_combine` 加权混合 → `base_z_mlp`（2560 → 256 投影）→ `SingleToPair`（从单层序列特征构造 token pair 特征，源自 ESMFold2 的 `layers.py`，Apache-2.0 片段见 `NOTICE`）→ 加上 `pair_dim` 映射后注入 `z_init`。

### 3.3 Trunk：MSA 模块、简化 Pairformer 与 Recycling

**维度与层数**（`promera2/model/config.yaml`，与 AF3/Boltz 对比）：
- `token_s = 384`（同 AF3/Boltz）；`token_z = 256`（**pair 维数为 256，是 AF3/Boltz 默认 128 的两倍**，Fig 1A 也明确把 pair dim=256 作为 Promera-2/ESMFold2 档位，OpenDDE 384、Mol-1 448）；`msa_s = 64`；`atom_s = 144`，`atom_z = 16`。

**每次 recycle 的计算顺序**（`pairformer_forward`）：
1. `z = z_init + z_recycle(z_norm(z))`；
2. `MSAModule`（`msa_blocks: 4`）：每个 `MSALayer` 包含 `PairWeightedAveraging`（8 heads，`c_h=32`，从 MSA 聚合到 pair 引导权重）+ `msa_transition` → `outer_product_mean`（写入 pair `z`）+ `tri_mul_out`/`tri_mul_in` + `z_transition`（更新 pair `z`）。**注意 MSA 模块没有 MSA 行 attention、也没有列 attention**，只有 pair-weighted 加权平均、transition、outer product mean 和三角乘法。每次 trunk 迭代子采样 MSA 深度上限 `msas_per_trunk_iter: 1024`。设计任务不用 MSA（仅 query 行）。
3. `PairformerModule`（`pairformer_args.num_blocks: 48`）：每层只有 `tri_mul_out` → `tri_mul_in` → `transition_z`（4× 扩张，packed projection + fused layer norm，支持 Triton/cuEquivariance 融合核）。
4. `DistogramModule`（16,448 参数）预测 token 对距离分布 logits：`num_bins = 64`，范围 **`min_dist = 2.0` Å 到 `max_dist = 22.0` Å**（bin 宽 20/64 ≈ 0.3125 Å；注意与 PAE 的 0–32 Å 范围不同）。`<12 Å` 接触概率即 distogram 概率在该阈值内 bin 上求和。

**Recycling 次数与梯度截断**：
- `fold`：默认 `recycling_steps = 4`；`score` 与 `design` 输出评分：默认 `recycling_steps = 4`（`score_one` 注释「Four critics evaluate the full target without MSAs, with four trunk iterations」；`promera2 score` 在 README 中写「without MSAs」，而 `cofolding.py` 的 `fold` 模式默认 `assert_msa: true` 要求蛋白链预取 MSA，可用 `assert_msa=False` 或逐链 `"use_msa": false` 关闭）。
- `design` 优化步内：默认 `recycling_steps: 1`（每步优化不做 recycling）。
- 优化中只有**最后一次 recycle 开梯度**：`enable_grad = self.training and i == recycling_steps - 1`，并且前面 recycle 在 `torch.no_grad` 下跑、进入最后一步梯度前清除 autocast cache。这是显存友好的设计，但意味着如果给 design 开多次 recycle，梯度也只穿过最后一轮主干迭代（【推断】这解释了为何官方 design 默认 `recycling_steps=1`）。

### 3.4 双 PAE 头与「绕过 detach 反传」的工程核心

模型有两个结构完全同型（各 4 层 PAE Pairformer blocks，`num_blocks: 4`，bin 数 64）但条件输入不同的 PAE 头：

1. **Trunk PAE 头（`trunk_confidence_module`）**：
   - 输入仅为主干输出的 pair 表征 `z`（不依赖扩散采样坐标），对给定序列是**确定性**输出（trunk 无 diffusion 随机性，打分模式下也不开 `lm_dropout`），并输出 PAE logits。
   - **默认 `forward` 对 `z` 做 `detach`**：这也解释了为何附录 A.2 可以「在冻结的主干 EMA 权重上单独训练 PAE 头」（梯度只更新 6.32M 的 PAE 头参数，不回传主干）。
   - **设计代码的关键修改**（`nanobody_design.py` `design_losses` 注释原文）：
     > *The layers of the PAE head are called directly, without the detach that its forward applies to z, so the gradient reaches the trunk.*
     设计损失手动依次调用 `head.pairformer_stack(out["z"], ...)` 和 `head.to_pae_logits(z)`，跳过标准 `forward` 中的 detach，使 `1 - ipTM` 的梯度一路回传到 **trunk pair `z` 和最后一轮 recycling 的主干参数计算图**（注意：权重本身 `requires_grad_(False)` 冻结，更新的是序列输入 `θ`，梯度只是穿过冻结网络去更新输入）。同时 `promera2/model/confidence.py` 用 `to_pae_logits` 提供纯 logits 接口供可微 softmax 期望计算。

2. **Sample PAE 头（`sm_confidence_module`）**：
   - 输入为 `z` 加上**当前扩散样本代表原子间距离的分箱嵌入**（样本条件），每个采样结构得到各自的 PAE。`fold` 模式的置信 JSON 中的 pTM、ipTM、chain-pair ipTM、ipSAE 均来自这一头（README 原话），可设 `save_full_confidence=true` 额外保存 `.npz` PAE 矩阵。

**PAE bins 与 distogram bins 不要混淆**：PAE logits 为 64 bins，bin 中心为 `e_b = (b + 0.5) × (32/64)` Å，即 **0.25, 0.75, …, 31.75 Å**（覆盖 0–32 Å）；distogram 为 64 bins 覆盖 **2–22 Å**。两头的 PAE 均为 `[B, N, N, 64]`。

**自定义 `interface_iptm` 的精确公式**（`promera2/inference/metrics.py`，也是 design 默认损失与 `cdr_iptm` 指标的来源）：
设两组残基/token 掩码 `first`（设计时为 CDR/`mutable` 或全 binder）与 `second`（靶标蛋白或 `hotspots`）不相交：
- 有效行：`frames = feats.get("frames_mask", valid) & valid`（`valid = token_pad_mask`），交叉对掩码 `cross_ij = (i∈first ∧ j∈second) ∨ (i∈second ∧ j∈first)`。
- `d0`：令 `n` 为**全复合物非填充 token 数**（不是两组子集大小），`n = clamp(n, min=19)`，`d0 = 1.24 (n − 15)^{1/3} − 1.8`。
- TM 权重：64 个 bin 上 `tm_b = 1 / (1 + (e_b / d0)^2)`，对每个 `(i,j)` 在 PAE softmax 概率上求期望得到 `E[tm_ij]`。
- 聚合：`rows_i = (Σ_j E[tm_ij] · cross_ij) / (Σ_j cross_ij)`（对组内目标 `j` 求平均），最后对满足 `usable`（`frames_i` 为真且该行至少有一个 cross 对）的 `i` **取最大值 `max_i`**。
- 两个重要性质（【代码核实】+【推断】）：
  1. **取 `max_i` 而非全局均值**：只要界面中存在一个预期对齐特别好的「锚点」残基位置，就能撑起高分；作为设计梯度目标这会推动局部锚点形成，但也可能忽略整体松散。这正是它与 `score["iptm"]`（Boltz/AF3 标准聚合 `complex_iptm`）数值不可直接互换的原因。
  2. **`d0` 随全复合物 token 数增大而增大**：对固定 PAE，`d0` 越大 `tm_b` 越接近 1。因此跨不同大小抗原比较原始 CDR-ipTM 绝对值有偏差（大抗原略占便宜），**同一靶标内部排序与比较则不受影响**（靶标大小固定）。

### 3.5 结构扩散模块（用于 `fold` 与结构审计）

`structure_module`（`AtomDiffusion` 包装 `DiffusionModule`，共 **139.21M** 参数，是最大头的非 ESMC 参数）：
- 结构与 Boltz/AF3 的 all-atom 扩散去噪器同源（`NOTICE` 声明派生自 Boltz 与 alphafold3-pytorch）：
  - 原子编码器：`atom_encoder_depth: 3`，4 heads，`atom_s = 144`，窗口注意力（query 窗口 32 原子 / key 窗口 128 原子）；
  - token 主干去噪器：`DiffusionTransformer`，`token_transformer_depth: 12`，16 heads，在 token 表征上做条件化注意力（条件来自 `s_inputs`、`z_trunk`、`relpos` 经 `conditioning_transition_layers: 2` 处理；`dim_fourier: 256` 时间步傅里叶嵌入）；
  - 原子解码器：`atom_decoder_depth: 3`，4 heads，把 token 信息写回原子并预测去噪后的笛卡尔原子坐标。
- **3D RoPE**：`DiffusionModule` docstring 明确——原子层注意力用加噪原子三维坐标的 3D 旋转位置编码（每轴空间对数 `atom_rope_spatial_pairs_per_axis: 6`、base 100.0），token 层注意力用 **token 内原子平均坐标** 的 3D RoPE（`token_rope_spatial_pairs_per_axis: 8`、base 625.0）。注意这里 token 位置是「均值坐标」，不同于 PAE 条件的代表原子。
- **EDM 采样超参**（与 AF3/Boltz 完全一致）：`sigma_data = 16`、`sigma_min = 4e-4`、`sigma_max = 160`、`rho = 7`、`gamma_0 = 0.8`、`gamma_min = 1.0`、`noise_scale = 1.003`、`step_scale = 1.5`。每次去噪前对坐标做去质心和随机刚体旋转平移（`compute_random_augmentation`）以保持 SE(3) 对称性。
- `fold` 默认 `diffusion_samples: 5`（每个 seed 跑一次 trunk，复用 trunk `z` 采样 5 个结构）、`diffusion_steps: 200`、`num_seeds: 1`。

### 3.6 Design、Refine、Score 三个模式的算法细节

#### (a) Design（`python -m promera2 design`）

- **固定框架 + `#` 设计位点**：框架池默认 `examples/frameworks/vhh_frameworks.csv`（**15 个** VHH 框架：CSV 列为 `name,sequence,cdrh1_len,cdrh2_len,cdrh3_len`，`sequence` 中以 `<cdrh1>`, `<cdrh2>`, `<cdrh3>` 占位符标记插入区，由代码展开为相应长度的 `#`）。每个设计随机抽一个框架（指定 `"seeds"` 列表时按种子运行）；binder 链固定用链 ID **`B`**（靶标链不得用 `B`）。
- **优化变量与候选氨基酸**：状态 `θ` 形状为 `[L, 20]`（仅 20 种标准氨基酸，不含非天然氨基酸；优化位置由 `mutable` 掩码选定，框架非 `#` 位点永远保持原始序列）。`allow_cysteine: false`（默认）会把 `'C'` 的 `allowed` 掩码置 False，通过投影与梯度掩码把 Cys 概率压为 0——**非 Cys 依赖的纳米抗体默认值；若迁移到常靠 Cys 二硫键稳定框架的 VNAR，需谨慎评估这一默认**（见 §6 与 §7）。
- **`probs` 策略（默认）**：
  - 初始 `θ` 为高斯噪声 `N(0, 0.01^2)`（`init_noise: 0.01`，近乎均匀分布），`probabilities` 经温度调节后输入：`T(t) = 0.01 + 0.99 × 0.5 × (1 + cos(π t / S))`，`S = steps = 150`，温度从 **1.0 余弦降到 0.01**。`probs` 下模型拿到 `softmax(log(p)/T)`（YAML 注释表述为概率的 `1/T` 次幂再归一化，两者等价）。
  - 步长：`probs.step_scale = 0.05`，实际步长为 `step_scale × sqrt(L_design)`（`designed = mutable.sum(-1).sqrt()`，代码 358/380 行核实），每次更新用 `project_simplex`（Duchi 阈值单纯形投影）投回非负且和为 1 的概率单纯形（只在 `allowed` 的氨基酸维度上投影）。
  - **取历史最佳软损失那一步的 argmax 作为最终序列**，而不是固定取第 150 步（`best` 记录最低 `loss["total"]` 对应步的序列，Figure 1C 与 YAML 头注释均确认）。原因：温度降到 0.01 后的末期步可能略微过拟合或尖锐化，最佳软损失步保留了最好的预测概率解。
- **`logit` 策略（可选）**：`strategy: logit` 时对 logits 做归一化梯度步（normalized gradient steps on logits），模型输入 `softmax(logits/T)`；refine 中 `logit.one_hot_init_scale: 0.8` 控制起始 logit 尖锐度。
- **三路输入的分工（代码硬编码，训练增广配合）**：`design_inputs` 中：
  1. `restype_soft`（残基类型软概率）＝ 当前温度下的连续概率（**唯一携带概率与梯度的身份入口**）；
  2. `esmc_input_ids`（ESM-C 输入序列）＝ 可设计位点的 **`argmax` 氨基酸**（硬离散，不反传梯度进 ESM-C；`model.eval()` 冻结参数）；
  3. `profile` 与 MSA query 行（`msa_soft` 中非 gap 处）＝ **`argmax` 硬 one-hot**（无同源性 MSA，只有 query 单行，`Design uses no MSA`）。
  - 12 种输入编码消融（ESM-C 与 MSA 各自在 argmax / soft / UNK（或 `<mask>`）间组合）表明：**ESM-C 输入 argmax + MSA 输入 argmax** 在 OpenDDE 正交打分下质量和多样性最佳（Fig 1D）。
- **`lm_dropout: 0.5`**：名字容易误解——它**不是丢弃语言模型 token**，而是在优化步内对由 ESM-C 隐状态投影得到的 pair 特征做 50% dropout（打分阶段不开启）。与 checkpoint switching（每步按 `random.Random(seed + step)` 从 `promera2_design_50k`、`promera2_design_54k` 中随机抽 1 个跑 1 次前向）共同起到正则与防过拟合单一权重的作用。
- **损失函数**（`design_losses`）：
  `L_total = confidence_weight × (1 − ipTM) + epitope_weight × L_epitope`（默认 `confidence_weight = 1.0`）。
  - 默认 `design.objective: cdr_iptm`（计算 `first = mutable`（全部 `#` 位点）与 `second` 的 `interface_iptm`；备选 `iptm` 则用全 `binder`）。
  - 默认 `epitope.mode: hotspot_restricted`、`epitope.weight: 0.0`：代码里 `target = 所有非 binder 的蛋白 token`；**仅当输入提供了非空 `hotspots` 时**才把 `target` 替换为 `hotspots` 子集（`hotspot_restricted` 模式下若 `weight > 0` 会直接报错）。BenchBench 主实验**不给 hotspots**，因此相当于对全靶标蛋白算 CDR-ipTM。
  - 若给正权重（如 `epitope.weight: 0.5`）可切换两种表位损失模式（此时 ipTM 对全靶标算，`L_epitope` 单独约束 hotspot，YAML 注释核实）：
    - `contact_nll`：每个 hotspot 处 distogram `<12 Å` 接触概率的 `-log`，在接触概率最高的 **5 个** VHH 残基上取平均；
    - `contact_ce`：ColabDesign 风格的接触分类交叉熵（二值接触目标 vs distogram 分布），在 loss 最低的 **5 个** VHH 残基上取平均（注意 CE 模式「loss 最低」取的是接触概率较高的 VHH 残基——代码用 NaN 排序技巧把非候选排到尾部，已在 `metrics.py` 核实实现）。
  - 可选 `epitope.scanning`（默认 `enabled: false`）：给定 `target_structure_dir` 或输入 `"structure"` 路径，从候选表位点中每次随机抽一个 hotspot 并保留 **10 Å** 半径内的 hotspot 集合。

#### (b) Refine（`python -m promera2 refine`）

- 输入 `binder` 含 `sequence` 与 `prompt`（`#` 标出本次允许改动的位置；未标 `#` 的位置锁定）。起始 logits 为输入序列 one-hot 乘以 `refine.logit.one_hot_init_scale`（默认 **0.8**，越小走得越远）。
- **温度先升后降 + 峰顶分叉**（默认 `start: min`）：`steps: 80`，前 `apex_fraction = 0.5`（即第 40 步）温度从 `Tmin = 0.01` 升到 `Tmax = 1.15`，在温度最高点之后**分叉成 `n_fork = 4` 个分支**，各分支独立继续降温回 `0.01` 并各自输出一条精修序列（每个输入默认 `num_designs: 1` 得到 1×4 = 4 个变体；campaign 中通常对每个父代跑 3 条 refine 种子即得 12 个变体）。
- `refine.probs.step_scale: 0.1`（比 design 的 0.05 大），且 `step_follows_temperature: true`（步长随当前温度缩放，高温时改得多、低温时只做微调）。
- YAML 中给了「精修已经很高分的设计、少改位置」的保守预设提示：`design.steps=40`、`refine.temperature.max=0.7`、`refine.temperature.start=apex`、`refine.logit.one_hot_init_scale=2.0`。

#### (c) Score（`python -m promera2 score`）与 Heroes 四 critic

- 四个 critic（`promera2_score_a40k`, `promera2_score_b40k`, `promera2_score_a52k`, `promera2_score_c40k`）对**完整靶标**（不做 target crop 来打分；`score_one` docstring 写明 "Run the trunk on the full target with one binder sequence"）、不用 MSA、跑 **4 次 trunk 迭代**，各自用**自己的 trunk PAE 头 + distogram 头**计算指标（设计/精修流程中每个候选也默认立刻被这 4 个 critic 打分并保存 per-model 分数与均值）。
- 默认 `score` **不跑扩散**（`scoring.save_structure: false` 且 `mirror_filter.policy: none`）。输出的核心分数（`score.json` / `design.json`）包括：
  - `iptm`（`complex_iptm`，Boltz 移植的 AF3 ipTM 聚合）、`ipsae`（binder 与靶标间 `interface_ipsae`）、`iptm_pairs`（各链对 ipTM）与 `binder_pair_iptm`；
  - 当 `prompt` 含 `#` 时额外给出 **`cdr_iptm`** 与 **`cdr_ipsae`**（`prompt` 的 `#` 标记在此用于告诉 scorer 哪些位置算 CDR，因此对外部序列跑 `score` 想拿 `cdr_iptm` 也必须提供带 `#` 的 `prompt`）；
  - `target_contacts` 等基于 trunk distogram 的接触概率统计。
- 四模型参数不完全独立：两个来自主 run（40k 与 52k），两个来自独立 run（`0wtpbort` 与 `7qmu4gfj`）的 40k。代码注释与附录 A.2 均说明它们**共享同一架构**（加载时仅按训练记录切换 PAE 头的 `fused_residual` 和 `fused_triangle_epilogue` 两个融合核开关，只影响浮点舍入）——融合核差异不是模型结构差异（作者为 bitwise 对齐训练时配置而设）。

### 3.7 群体级精修（Population-level refinement）与前沿选择

论文 Algorithm 5 给出预算 `B`（GPU-hours）的完整 campaign 协议（对应官方 `.agents/skills/design-campaign/SKILL.md` 与 `scripts/select_diverse.py`、`scripts/plan_refinement_round.py`）：
1. **预算切分**：`B/2` 用于独立并行 design（新种子），`K = max(1, floor(B / 64))` 轮 refinement（Algorithm 5 伪代码里这个轮数符号写成了 `R`，与后面的前沿集合符号 `R` 重名；官方 `.agents/skills/design-campaign/SKILL.md` 第 57 行用 `K` 表示轮数），每轮预算 `B/(2K)`。按 192 h 预算计算为 `K = 3` 轮（`96 h` design + `3 × 32 h` refine）。BenchBench Methods（p.18）与 Table 1（p.4）均写明 Promera-2 是「an initial round of design, then **three rounds** of refinement / with three refinement rounds」；唯 Promera-2 论文正文 §3.1（p.6）有一句写 "half to design and half to **four** rounds of population-level refinement"，与脚本公式和 BenchBench 的 3 轮表述不一致——复现时建议以官方 campaign skill 的 `floor(B/64)` 公式（192 h → 3 轮）为准，并留意这处原文文字出入。中间轮父代数取 `k = 128`（top-rung 或 diverse-rung 前沿面板），最后一轮以最终输出面板大小 `k_out`（如 24）构建前沿。
2. **父代池只增不减**：`P` 累积所有已生成候选（含此前被 refine 过的父代）。
3. **`Eligible(P)` 合格性过滤**（比单纯按分数排序更严）：
   - 剔除任一 critic 给出 `MirrorScore > 0`（镜像解释更好）或界面接触残基数少于 4 的候选；
   - **跨 critic 表位共识**：每个 critic 依据自己的 trunk 接触预测，取溶剂可及表面残基（rSASA ≥ 0.25）且预测接触概率 ≥ 0.7 的集合 `F_{d,c}`；要求 4 个 critic 两两 Jaccard 相似度均值 **≥ 0.7**，且至少 3/4 个 critic 共有的共识表位集合 `F_d` **非空**（剔除表位飘忽不定的候选——APJ 战役中也是靠这一条剔掉了 5 个初始设计和 16 个精修变体）；
   - 候选得分 `s_d` 定义为**4 个 critic 的 CDR-ipTM 均值**。
4. **前沿构建与 `Pick`**：在「平均置信度 `s̄` ↔ 面板多样性 `V_1`（epitope Vendi）」上构建 Pareto 阶梯前沿（参数 `τ` 控制多样性下限约束）。`Pick` 规则：
   - 先算无约束 top-k 面板 `S_1`（top rung，`τ=1`）的均值 `s̄_top`；
   - 若 `s̄_top < 0.85`，直接返回 `S_1`（连高分组均值都不到 0.85 时，不拿置信度换多样性）；
   - 否则在满足 `s̄(S_τ) ≥ max(s̄_top − Δ, 0.85)` 的面板中选**多样性 `V_1` 最大**的那一组。伪代码与发布代码 `select_diverse.py pick` / `rung.py` 中的默认阈值都是 **`Δ = 0.05`**（floor 为 `0.85`）。
5. **论文文本 vs 伪代码/脚本的小口径差异（已核实）**：正文 §3.3 描述湿实验 Diverse 24 时写的是 "a CDR-ipTM penalty of 0.01"（正文解释平均 CDR-ipTM 确实只比 Top 24 低 0.01，且称校准曲线上惩罚 >0.01 后结合率从 10–15% 跌到约 5%）；而 Algorithm 5 与官方脚本默认写的是 `0.05`。两者不矛盾到不可解释（Diverse 24 也可能经 CDR 聚类去重等额外步骤使实际均值差落在 0.01 附近，脚注 4 专门说明 "Due to CDR clustering and epitope consensus criteria, this is not equivalent to the raw top ranking of the sequence pool"），但**复现时不能假设脚本默认跑出来的面板分布与湿实验 Diverse 24 完全等同**——要精确复现 Diverse 24 需要显式指定目标掉分阈值与 CDR 聚类步骤。此外，独立 CLI 默认 `mirror_filter.policy: none`，而官方 campaign skill（`.agents/skills/design-campaign/SKILL.md`）在 design 与每轮 refine 中**显式开启 `scoring.mirror_filter.policy=trunk`**（免扩散镜像过滤，保持 `save_structure=false`），这一点 README 第 149 行已明确说明。

### 3.8 Mirror design（镜像伪高置信）与对称性根源

这是本篇最值得记入「模型认知」的现象之一，也是理解「为什么 PAE 头好骗」的极佳案例：
- **现象**：某些设计序列在 trunk 上拿到极高 ipTM（Fig 7 展示的例子达 **0.934** 和 **0.928**），但扩散采样出的结构中，**VHH 链或靶标链呈现镜像构象（mirror-image chain）**，作者描述「氨基酸本身仍是正确手性，但链构象呈镜像倒置，导致界面镜像翻转」。不同样本或不同 critic 之间这种翻转未必一致——即模型内部对这类序列的镜像简并没有被打破。
- **Trunk Mirror Score（Algorithm 8，免扩散启发式）**：
  - 输入某 critic 的 trunk 接触对 `M = {(i, j) : P(dist(i, j) < 12 Å) > 0.5}`（`i` 在 binder，`j` 在靶标），以及原生 parent 框架的 Cα 坐标 `X` 和靶标参考结构的 Cα 坐标 `Y`（因此开 trunk mirror 过滤必须提供靶标参考 CIF 和框架父代 CIF，这也是 README 提醒需配结构文件的原因）。
  - 对每个 binder 残基取其接触靶标残基质心 `ȳ_i`，对每个靶标残基取其接触 binder 残基质心 `x̄_j`，分别在两侧做**最佳刚体旋转拟合（det = +1）**与**最佳镜像拟合（det = −1）**的 Cα RMSD 比较（Kabsch 允许/禁止反射）。
  - 若任一侧接触残基数 `< 4`（接触太少无法判定），直接返回 `+∞` 并拒绝该设计；否则当**平均反射拟合 RMSD 低于平均旋转拟合 RMSD** 时分数为正（论文 B.4 原文：*"A positive score means that reflection gives a lower RMSD on average"*），拒绝规则是**任一 critic 给出正分即拒**。
- **Diffusion Mirror Filter（昂贵，需 4 critic × 5 = 20 个样本）**：任一扩散样本的 VHH Cα 坐标对 parent VHH 做「反射对齐的 RMSD」低于「正常旋转对齐的 RMSD」，或 VHH / 靶标链出现骨架手性翻转——判据为非 Gly 且 `ϕ` 有定义的残基数 **≥ 20** 时，其中 **`ϕ > 0` 的比例 > 20%**（天然 L-肽链骨架 `ϕ` 大多分布在负值区，整体翻成镜像骨架后 `ϕ` 符号大面积反转）——即被标记。
- **为什么免扩散的 trunk 会被镜像骗过（【推断】，几何与表征分析）**：
  - trunk 的输入没有任何全局三维坐标，pair 表征与 distogram 本质描述的是**原子间相对距离与相对位置统计**，而 PAE 又是「对齐后的预期位置偏差」统计量；**纯距离/未定向 pair 统计在三维空间反射变换下不变（E(3) 中的镜像群作用不改变距离）**。因此仅凭 pair/距离监督训练出来的 trunk PAE 头，其「高置信结合」流形天然对左右手镜像近似简并，反传优化器沿着这个梯度爬升时完全可以收敛到镜像结合拓扑上！
  - 扩散去噪模块直接在三维笛卡尔坐标上生成坐标并学习 L-肽链骨架几何先验（训练数据全是 L-型天然蛋白），能显式区分正常手性与镜像折叠——但扩散慢、200 步又不可微地塞进内环。作者的天才之处是用「原生框架 Cα + 靶标 Cα + trunk 预测接触图 + det=±1 Kabsch」这个**外部手性参考锚点**把镜像不一致在 trunk 层面抓了出来。
  - **对 VNAR 的迁移警示**：任何基于 PAE / distogram / pair 置信度做「免扩散反传设计」的 pipeline（TorchCraft、BindCraft、ESMFold2 系、Promera-2 系）理论上都有镜像/手性伪高分的风险，过滤步骤不可省略，或至少应定期用 AF3/Mol-1/OpenDDE/扩散 refold 做结构正交审计。

---

## 4. 训练数据构成与切分

### 4.1 数据源与规模（哪些披露了、哪些没披露）

| 数据流 | 规模与时间范围 | 用途与处理 | 未披露项 |
| ---- | ---- | ---- | ---- |
| **实验 PDB 复合物/单体** | 发布时间 **≤ 2023-12-31**（论文明确写 "trained Promera-2 on the PDB up to 31 December 2023"，PAE 微调写 "experimental PDB examples"） | 主结构/界面监督 + PAE 头训练（含 5 个采样结构/例） | 具体 PDB 条目数、分辨率阈值、序列聚类同一性阈值、链长范围、缺失残基/侧链处理、配体/核酸过滤规则均**未披露**【未披露】 |
| **OpenFold3 自蒸馏单体** | **16.1M** 个自蒸馏单体（OF3 预测结构） | 大幅扩充序列–结构监督；一代 v1 曾用 1.13M ColabFold 预测的 Mgnify 代表（长 ≥200 aa）+ 3.35M OpenProteinSet 中有 MSA 的 AFDB 条目（长 ≥200 aa），v2 改为 OpenFold3 自蒸馏单体集 | 16.1M 的具体筛选指标（如自蒸馏 pLDDT/ipTM 阈值）、是否做序列去重聚类、序列是否经 ProteinMPNN 改写、以及 **v2 各数据源的精确采样配比**，附录 A.2 均未给出【未披露】。注意不要把 v1 的 PDB:Mgnify:AFDB = 50%:35%:15% 误当成 v2 配比 |
| **MGnify 样本（合成界面增广源）** | 规模未单列（含于增广逻辑中） | 论文 A.2 明确写 *"We attempted synthetic interface augmentation on each MGnify example with probability 0.50 throughout training"* ——说明 v2 训练流中**确实还有 MGnify 序列/MSA 样本**（与 OpenFold3 单体是两条数据概念） | MGnify 子集版本、过滤阈值、在总 batch 中的采样占比**未披露**【未披露】 |

### 4.2 合成界面增广（Synthetic interface augmentation）：不是拼假复合物，而是打乱 MSA 配对

这是 A.2 最容易被只看摘要的读者误解的一段，原文机制（`promera2_paper.txt` p.14 A.2）非常具体：
- 目的（【论文自称】）：摘要与正文写 *"introduced synthetic interfaces from self-distillation monomers to reduce dependence on co-evolutionary signals"*（降低模型对共进化信号的依赖）。
- 具体实现（【论文自称】附录 A.2）：
  - 在每个 **MGnify 样本**上以 **概率 0.50** 触发；
  - 在 crop 内随机取一条分割边界，位置比例 `0.2 + 0.6u`，其中 `u ~ Beta(2, 2)`（即边界落在 crop 的 20%–80% 处，且中间概率密度最高）；
  - **把边界一侧的非 query MSA 行（homolog rows）随机打乱重排（permuted）**，另一侧保持原顺序。这样边界两侧各自的内部序列–MSA 对齐关系还在，但**跨界面的残基对失去了原有的共进化配对对应关系**——相当于在 MSA 层面制造了一个「没有共进化信号的假界面」。
  - **Query 行（query MSA row）、真实三维坐标（coordinates）和完整链的 ESM-C 输入序列全部保持原样不动**——也就是说结构标签没变、真实界面几何没变，只是把 MSA 的跨段共进化提示打掉了，迫使 Pairformer 不能只靠 MSA 共进化抄答案，必须学会用单链/局部信息去对齐界面。
  - 损失配合：在 distogram 损失中，跨界面的残基对获得与真实蛋白链间残基对相同的 **5 倍相对权重**。

### 4.3 Residue identity augmentation（软序列抗噪训练，为反传设计量身定制）

附录 A.2 原文（p.14）：
- 选 **5% 的蛋白链**；在被选中的链内，每个残基以 **0.30** 的独立概率被选中（故平均约 `0.05 × 0.30 = 1.5%` 的残基被替换，【推断】）。
- 被选中残基的 one-hot 身份替换为来自 **Dirichlet(1 + 2.735 · e_native)** 的软向量（`e_native` 为原生氨基酸的 one-hot，作用于 20 种标准氨基酸）——即以原生氨基酸为峰、带可控方差 Dirichlet 平滑的**软概率分布**，模拟 `probs` 反传设计时模型看到的连续概率输入！
- 同步扰动其他输入通道（与测试时的鲁棒性完全对应）：
  - 原子模板（atom templates）改用 **`UNK`（未知残基）化学属性**；
  - **ESM-C 输入接收其 `<mask>` token**；
  - **query MSA 行接收 `X`**，**同源 MSA 行（homolog rows）接收 gap**；
  - 最后根据修改后的对齐**重新计算 `profile`**。
- 与 §3.6 对照：训练时专门见过 `<mask>`/`X`/gap 输入下仍要给出好结构的样本；而推理设计时作者消融发现给 argmax 比给 `<mask>` 更好，这是「训练鲁棒性覆盖多模态缺失输入、推理挑选最优测试输入」的组合策略（12 种编码消融 Fig 1D 是独立验证这一选择的）。

### 4.4 训练阶段、批次与超参（Table 1 + A.2 逐项核实）

主训练共三个独立同构 run（1 个主 run + 2 个独立 run 用于提供异源 scoring critic）：

| 优化步区间 | Crop tokens | 有效 batch（结构例数） | Diffusion multiplicity（每例采样结构数） | Trunk passes（recycling 次数） |
| ---- | ---- | ---- | ---- | ---- |
| 0 – 35,000 | 384 | 256 | 48 | 4 |
| 35,000 – 45,000 | 512 | 256 | 48 | 4 |
| 45,000 – 50,000 | 640 | 256 | 32 | 4 |
| 50,000 – 60,000 | 512 | 256 | 48 | **10** |

- **主 run** 跑满 **60,000 步**（产出 4 个 checkpoint：50k、54k 作 design；40k、52k 作 scoring）。**另外两个独立 run** 各在 **step 40,000** 取 1 个 checkpoint 作 scoring（对应 `0wtpbort-40000` 与 `7qmu4gfj-40000`）。总共 3 个独立训练的模型——这解释了 HF 权重目录里 `generation/`、`heroes/` 下的 run ID 与步数命名，也解释了为什么打分集成能兼顾「同 run 早/晚期间距」与「跨独立 run 的正交多样性」。
- 最后 10k 步把 **trunk passes 从 4 提到 10**、crop 从 640 回到 512（同时 diffusion multiplicity 从 32 恢复 48），属于高分段精调/对齐更多循环展开的配比调整（【推断】），主 run 的 60k/52k/50k/40k 权重即对应此表。
- **Loss 细节披露程度**：A.2 明确披露的是 **distogram 损失中跨蛋白链残基对权重 ×5**（合成界面跨边界对同权 ×5）；扩散去噪损失遵循 EDM 形式（非 ESM 开源训练代码未给出，附录未展开完整加权公式、AdamW 学习率/warmup/weight decay、梯度裁剪、EMA decay 具体数值、混合精度与总训练 GPU 小时数——**全部未披露**【未披露】，因此无法从外部复现主训练）。
- **PAE 置信头单独训练**（A.2 p.14）：
  - 冻结来自选定 **EMA checkpoints** 的主干权重，只在**实验 PDB 样本**上训练 PAE 头；
  - 标准置信训练跑 **3,000 次优化更新**，有效 batch **128** 例，crop size **512**，每例 **5 个采样结构**；
  - 结合代码看，PAE 头标准 `forward` detach `z` 正与此训练协议自洽（头学习预测冻结主干坐标误差，不反过来扭曲主干）。
- **训练过程内验证集（防止把测试集混入验证）**：从 **2024 年首次发布的 173 个 PDB 条目**中整理出 **190 个抗体–抗原靶点**（均晚于 2023-12-31 训练切点），使用 homolog MSA，对每个复合物的可评估抗体–抗原界面算 DockQ 先按复合物平均、再跨靶点平均（Fig 6 跟踪 mean DockQ 与 DockQ > 0.23 的靶点比例随 0–60k 步的变化）。

### 4.5 切分、泄漏控制与覆盖偏置（对结果解读至关重要）

- **结构时间切分明确且有效**：训练 PDB ≤ **2023-12-31**；共折叠测试集为 **CoFold Arena 中 2025 年发布的 203 个抗体–抗原复合物**（`Figure 1A`，与 ESMFold2、Boltz-2、Chai-1、OpenDDE、Mol-1 在 CoFold Arena 方法学下比较）以及训练曲线里的 **2024 年 173 PDB / 190 靶点验证集**。因此「共折叠预测精度对比」的时间泛化是干净的【论文自称/切点核实】。
- **BenchBench 治疗靶点 ≠ 完全未见过的蛋白（必须强调）**：
  - BenchBench 的 20 个候选靶点（PD-L1、LAG-3、IL-13、IL-7RA、IL-18、IFN-α2、CSF1R、CD33、Mesothelin、TGF-α、IGF-1、GM-CSF、FGF-1、IL-20、IL-1β 等）绝大多数是**研究多年的人源治疗蛋白，在 2023-12-31 之前早已有大量 PDB 结构**。论文并未声称「按抗原序列聚类剔除所有治疗靶点同源蛋白」；我们在预印本全文中检索 `homology`、`overlap with`、`sequence identity`、`leakage`、`contamination`、`training set`，未找到针对 BenchBench 17 靶做训练集序列同一性剔除的声明【未找到相关说明】。
  - 真正新颖的是**为给定已知抗原从零设计的新 VHH 序列及其复合物界面**（训练 cutoff 之后不存在这些设计复合物）。所以湿实验成功证明的是**在已知结构可预测的靶蛋白上生成新结合界面与序列的能力**，不能外推成「对训练集中从未见过的陌生折叠靶标同样 15/17 命中」。同理，15 个 VHH 框架全部来自临床/开发阶段纳米抗体，人类 VHH 框架 motif 本身也广泛存在于 PDB/SAbDab。
  - 对比之下，APJ 战役明确给出了靶标 PDB 重叠清单：9 个 APJ 结合 JN241/JN241-9 的 PDB 中只有最早的拮抗剂结构 **6KNM** 在训练集内，**激动剂 JN241-9 复合物（9LR1）不在训练集**；且 89 个入选设计没有任何一条 CDR 与 JN241 或 JN241-9 共享超过 **6 个连续/匹配 IMGT 位置的相同残基**（正文 p.8 用「matching IMGT positions 的相同残基不超过 6 个连续」，附录 D p.30 写 "six consecutive residues"，此处按正文措辞理解并注明两页措辞微差）——这是作者主动做的一次具体的泄漏/新颖性自证。
- **化学与模态覆盖偏置**：
  - 虽然训练目标是通用生物分子共折叠（含核酸/配体接口，distogram 和扩散支持多模态），但**设计与筛选流程只围绕蛋白–蛋白（VHH 对蛋白）训练与验证**；输入词表中配体按重原子逐原子 token 化，不建模氢。
  - 训练数据中抗体/纳米抗体天然结构在 PDB 中占比不高（共折叠模型常见短板），论文没有单独报告抗体专门数据增强的比例（除 2024 验证集外）【未披露】；其抗体性能提升主要来自置信头/筛选与测试时优化，而非公开的抗体数据配比披露。
- **可获取性与许可**：
  - 训练数据集本身（PDB / MGnify / OpenFold3 模型）公开可得，但 **Promera-2 的 16.1M OF3 自蒸馏子集清单、具体配比与预处理脚本未公开**；**训练代码与数据 dataloader 完全未开源**（仓库 `promera2/` 下只有 `model/`、`inference/`、`data/esmc.py` 等推理相关模块，无任何训练循环或训练 loss 实现）——这意味着**无法独立重训 Promera-2 权重**，开源属于「权重 + 推理/设计 pipeline 全开源」（介于纯推理开放与完整可复现训练之间）。
  - 许可证：**代码 MIT**（`NOTICE` 列出 Boltz、alphafold3-pytorch、ESM 的 MIT 衍生部分，PyTorch3D BSD-3-Clause 函数，以及 ESM `esmfold2/layers.py` 与 `fused_triangle.py` 衍生部分的 **Apache-2.0** 声明与全文 `LICENSE-APACHE-2.0`；捆绑框架与靶标来自 BenchBench，上游 Apache-2.0）。ESM-C 6B 权重本身为 **MIT**（Biohub 官方模型文档标注 MIT，附 `THIRD_PARTY_NOTICE.md`）。总体上允许商业使用，远宽于 AF3 权重的非商业限制条款，商用前建议按惯例核查 `NOTICE` 和 Biohub `THIRD_PARTY_NOTICE.md`。

---

## 5. 宣称与可验证性

### 5.1 参数规模与非 ESMC 权重构成（代码精确统计）

作者未在论文或 README 中直接列出 Promera-2 的总参数量。本学习通过在**纯 Python `nn` 桩**（只实现 `Linear/Embedding/LayerNorm/Module/ModuleList` 的参数张量形状与计数，不执行 `forward`、不加载权重）下调用仓库真实的 `Promera2(cfg)` 构造函数并加载 `model/config.yaml`，逐参数精确求和得到非 ESM-C 部分的参数量为 **236,686,925（约 236.69M）**：

| 子模块（`Promera2` 成员名） | 参数量 | 占比 / 说明 |
| ---- | ----: | ---- |
| `structure_module`（原子编码 3 层 + token 扩散 12 层 + 原子解码 3 层） | 139,208,940（139.21M） | 占非 ESMC 参数 **58.8%** |
| `pairformer_module`（48 层纯三角乘法 Pairformer） | 75,620,352（75.62M） | 占 **31.9%** |
| `msa_module`（4 层 MSA blocks） | 7,804,032（7.80M） | 无行/列注意力的精简 MSA 模块 |
| `trunk_confidence_module`（4 层 + PAE 投影） | 6,318,080（6.32M） | 反传设计直接优化的头 |
| `sm_confidence_module`（4 层 + PAE 投影） | 6,334,464（6.33M） | 样本条件化 PAE 头 |
| `esmc_pair_embedder`（层权重混合 + 投影 + `SingleToPair`） | 923,985（0.92M） | **不含 ESM-C 6B 权重**（该桥接层可训练） |
| 其余（`input_embedder`、rescale/`rel_pos`/`z_init`/`z_recycle`/`disto_embed` 等） | 477,072（0.48M） | — |
| **非 ESMC 合计** | **236,686,925（236.69M）** | 其中 `requires_grad` 为 True 的有 236,686,413 个；构造函数内仅 `structure_module.score_model.single_conditioner.fourier_embed.proj`（`Linear(1, 256)`，512 参数）的权重与偏置在 `__init__` 中被设为冻结（作为固定傅里叶时间特征投影） |

- 加上标称 **6B** 的冻结 **ESM-C 6B**（bf16 存储，权重约 12 GB 量级【推断：按 6B × 2 bytes 估算】），单次加载推理的模型总参数规模约 **6.2B 级别**。与 ESMFold2 同量级 backbone 相当（ESMFold2 也构建在 ESM-C 6B 上），但比 Boltz-2 / Mol-1 / OpenDDE 这类 pair 主干本身更大的全原子模型在 pairformer 上更轻（无注意力运算，主要是 `O(N²)` 三角乘法和 transition）。
- 注意：6 个 checkpoint 的 `.safetensors` **只包含上述约 236.7M 非 ESMC 参数**；若一次 campaign 同时驻留多个 checkpoint 或切换，非 ESMC 权重很小（约 0.95 GB/个 bf16），**显存大头是共享的一份 ESM-C 6B（约 12 GB）及其激活，加上全复合物 `256×256` pair 矩阵在 48 层三角乘法上的激活**。

### 5.2 核心宣称核查总表

| 宣称 | 证据类型 | 核查状态 | 备注 |
| ---- | ---- | ---- | ---- |
| 共折叠能力显著优于同规模 ESMFold2，接近更大的 OpenDDE / Mol-1 | Fig 1A 柱状图（CoFold Arena，2025 年 203 个抗体–抗原复合物） | 论文自称（图数字已核） | Fig 1A 横轴标 `Success rate (%)`（图例按 High/Med./Acc. 分级，具体 DockQ 阈值随 CoFold Arena 口径）：Promera-2 **43%**（pair dim 256）、ESMFold2 **31%**（pair dim 256）、Boltz-2 **26%**（pair dim 128）、Chai-1 **25%**、OpenDDE **46%**（pair dim 384）、Mol-1 **46%**（pair dim 448）。测试集时间切点干净（训练 PDB ≤2023-12-31） |
| Trunk PAE 头比 distogram 目标更适合反传设计，且免扩散、确定、可微 | 消融 Fig 1E（30 靶 × 16 框架 = 480 设计，用**独立的 OpenDDE ipTM** 做正交验证） | 论文自称（消融数字已核） | 三项改动累计把 **OpenDDE ipTM > 0.9 的设计比例从 6.7% 提到 24%**：Base **6.7%** → `+checkpoint switch` **9.0%** → `+LM(pair) dropout` **9.8%** → `+trunk ipTM loss` **24%**。这一步用外部模型 OpenDDE 复核，可信度高于自评 |
| 优化目标改为 CDR-ipTM 且直接优化概率（probs GD）优于 logits GD | Fig 1G（8 个靶点：1433B、AMBP、CSF1、EFNA1、PDL2、RNF43、SORCN、XIAP，每靶 200 设计） | 论文自称（注意自评口径） | CDR-ipTM > 0.9 比例从 **27% → 31% → 42%**（对应 `ipTM loss` → `+CDR-ipTM loss` → `+prob GD`）。**注意 Fig 1G 的指标是 4 个 Promera-2 critic 自身的 CDR-ipTM 均值**（用自家 critic 评自家设计的分，存在自评/奖励黑客偏差风险），不是外部模型 ipTM，更非湿实验 |
| 序列 refinement 优于继续盲目重采样与 ProteinMPNN 逆折叠 | Fig 2B（CSF1、XIAP 96h 池分层抽样）与 Fig 2C–D（CSF1、RNF43、SORCN、XIAP 四靶计算缩放曲线） | 论文自称（代理指标配对曲线，证据较强） | 详见 §5.4；in silico CDR-ipTM 尺度上证据扎实，**但没有对应的 SPR 湿实验随计算量变化曲线** |
| BenchBench 17 靶 Top 24 达到 15/17 靶命中、13.5% 单设计命中率 | 独立 CRO（GenScript）SPR 湿实验，BenchBench Table A1 + Promera-2 Fig 3A | 已核实（预印本表格数字算术自洽，非本地重测） | **55/408 = 13.48%（约 13.5%，摘要约写 13%）**；命中 15/17（仅 IL-1β、TrkA 为 0/24）。但**分母含 mirror designs**（见 §5.3 说明），且是 17 个主流已知蛋白靶，未测多浓度亲和力 |
| 开源程度：首个在宽面板靶标上报告稳定 hit 的开源模型 | 代码仓 + 6 权重 + BenchBench 数据开放 | 代码与许可已核实 | 代码 MIT、6 个权重与 ESMC-6B 均为 MIT（ESMC 另附第三方声明）；框架/靶标来自 Apache-2.0 的 BenchBench。**训练代码与完整训练数据配比未开源**；「首个」为作者自称 |
| 能设计功能性的 GPCR 部分激动剂（APJ） | 体内外细胞 cAMP 发光实验（DiscoverX CHO-K1 cAMP Hunter） | 部分支持，作者自己定性为 **candidate（候选）** | Design 043 在稀释梯度中使发光降低 **52%**、表观 EC50 **38 nM**（对照激动肽 [Pyr1]-apelin-13 EC50 0.22 nM，JN241-9 降低 90%、EC50 10 nM）；**但未测 Design 043 与 APJ 的结合（SPR），也未证明 cAMP 效应依赖 APJ 受体**（作者原文明示） |
| 多样性面板选择能大幅提升真实表位覆盖 | Diverse 24 湿实验与 Table/图分析（Fig 3B/3C，作者 Discussion） | 部分成立但作者承认整体有限 | Diverse 24 面板的表位 Vendi 从 3.4 升至 6.8，但**真实 binder 的有效表位数仅从 1.27 升到 1.34**，binder 数却从 55 跌到 33；作者在 Discussion 承认 *"our diverse panel selection was largely unsuccessful in increasing epitope coverage beyond the naïve pool"* |
| Trunk PAE 集成在回顾性 binder 筛选上全面领先 | 附录 E.2 Tables 3–5（三个独立数据集，AP 与 EF@10%） | 不成立（部分数据集领先，部分落后） | Overath 上并列第一梯队；但在 SAbDab 2025 检索与 AABio minibinder 数据集上落后于 OpenDDE-v2（部分也落后 Mol-1）。优势是 **0 个扩散样本就完成打分**，省算力但非全场景最强 |

### 5.3 湿实验结果与 BenchBench「三套数字」对账（本篇最关键的口径核查）

外部传播中你会同时看到 Promera-2 是「**14/16 靶、13.3%（51/384）**」「**15/17 靶、13%（或 13.5%，55/408）**」「榜单最高 13.8%」。**这些数字各自都有真实出处，只是来自不同版本/分母的快照，混引就会出错。** 经逐字核对 Benchling 博客、BenchBench bioRxiv v1 PDF 和 Promera-2 bioRxiv v1 PDF，三者关系如下：

#### (1) 快照 A：2026-12-10 Benchling 官方博客 / Toolome 榜单（2026-12-20 更新）/ 早期汇总表

- **规模**：**7 个计算方法**（当时 Promera-2 尚未开源，博客原文：*"Six of the methods are open source. The seventh, Promera-2, is Divergence Labs' own model and will be open-sourced later this month."*）、**16 个靶点**、统一 **15 个 VHH 框架**、**无表位（no epitope）**、每靶 **192 H100 GPU-hours**、每方法选 **24 个设计/靶**、单 CRO（GenScript）SPR。
- **总设计数核对**：`7 × 16 × 24 = 2688`，实际报告 **2,685**（BindCraft2 上机 381 = 384 − 3，其余 6 方法均为 384，差额 `2685 = 2688 − 3` 完全吻合）【算术复核】。
- **16 靶结果表**（Toolome 抄录自早期 Table A1）：

| 方法 | Binders / Tested | 单设计成功率 | 命中靶点数 |
| ---- | ---- | ---- | ---- |
| **Promera-2** | **51 / 384** | **13.3%** | **14 / 16** |
| BindCraft2 | **55 / 381** | **14.4%**（最高单设计成功率） | 11 / 16 |
| ESMFold2 | 28 / 384 | 7.3% | 8 / 16 |
| mBER | 24 / 384 | 6.2% | 4 / 16 |
| Germinal | 5 / 384 | 1.3% | 3 / 16 |
| RFD4-Proteina | 4 / 384 | 1.0% | 3 / 16 |
| BoltzGen | 9 / 384 | 2.3% | 1 / 16 |

- **其他外部信息（仅快照 A 报道，bioRxiv v1 摘要未重复）**：
  - Promera-2 单设计命中率第 2、**靶点覆盖第 1（14/16）**；BindCraft2 相反（命中率第 1、覆盖 11/16，且 55 个 binder 中 **22 个集中在 LAG-3 单一靶点**上）。博客原话强调：*Choosing the right method for the target is the most important predictor of success*（选对靶点比选方法更决定成败），且各方法 binder 都高度集中在少数靶点上。
  - **跨 CRO 重复性检查（PD-L1）**：在第二家 CRO 重复测了 PD-L1 的 **144 个共享设计**，两家实验室终点响应相关性 **r = 0.51**；在匹配 cutoff 下，第二家实验室复现了第一家实验室 **17 个 binder call 中的 14 个**。这是评估「13% 命中率是否稳健」时非常重要的外部证据（跨实验室有约 2–3/17 个边界 call 差异，属于中等偏好的重复性而非完美一致）。

#### (2) 快照 B：bioRxiv BenchBench 正式预印本 v1（posted 2026-12-18）与 Promera-2 论文（posted 2026-12-28）——**本学习推荐的基准引用口径**

- **靶点池与剔除规则**：计算设计阶段覆盖 **20 个候选靶点**（10 个可溶蛋白 + 10 个膜蛋白胞外域 ECD）。其中 **ICAM-1、ST2/IL-33R（基因名 IL1RL1）、IL-6** 三个靶点被 GenScript 观察到对 SPR 传感芯片表面产生**非特异吸附**（nonspecific adsorption），按预先设定的规则从主分析中剔除，得到 **17 个主分析靶点**（17 个靶点逐个的名字见下表）。
- **纳入比较的方法数与 RFD4-Proteina 的特殊情况**：
  - 正式 Table A1 列出 **6 个模型**：Promera-2、ESMFold2、BindCraft2、Germinal、mBER、BoltzGen。
  - **RFD4-Proteina 的 408 个设计（17×24）实际上机测了 SPR**，其全部序列与 sensorgrams 也已公开释放——BenchBench 正文明确提到在 17 个基准靶点上共上机 **2,853** 个设计（`2,445 + 408 = 2,853`，算术完全吻合【算术复核】）。但因运行偏离已发表的 RFD4-Proteina VHH 协议，作者写 *"we no longer consider these design pools to be representative and have elected not to report these results"*（p.4、Methods p.19），**决定不在结果表格中报告 RFD4-Proteina 的数值**。Methods p.19 列出的四项偏离（v0.0.3，commit `bc004fe6`）非常具体，记录如下以免误传：
    1. **Refold 模型**：原协议用 AF3 重折叠打分，因 AF3 权重仅非商业许可，改用官方建议的 **OpenFold3**；
    2. **Hotspots 关闭**：原 VHH 配方会围绕给定的初始 hotspot 采样 2–3 个目标 hotspot 点；因本基准为无表位任务，关掉了 hotspot 采样阶段，而 RFD4-Proteina 训练几乎总带 hotspot 采样，属**训练分布外（OOD）**用法；
    3. **自洽过滤（scRMSD）被迫放弃**：原协议通过线为界面 PAE ≤ 2.0 Å **且** binder 对齐靶标后的 scRMSD ≤ 2.0 Å。实测中 OpenFold3 常把 VHH 对接到远离原设计位点的位置——在已过界面 PAE 门控的设计中，**scRMSD 中位数高达 45.9 Å**；17 个靶点共 3,525 个过界面 PAE 门控的设计里，**只有 6 个能同时满足 scRMSD ≤ 2.0 Å**，连一个 24 面板都凑不齐。因此作者**删除了 scRMSD 项，只按 OpenFold3 界面 PAE ≤ 2.0 Å 过滤并按 PAE 升序选 Top 24**（不足 24 个则用按 PAE 排序的下一位不同序列回填）；
    4. **只跑了初始生成池，未跑精修阶段**：因原发表 VHH 协议未给出固定预算下如何选择精修候选、如何平衡初始生成与精修算力的细节，基准「initially ran only the first pool-generation step」，并承认未做聚类+精修使最终候选池大概率差于完整已发表协议。
- **各方法的生成家族、门控与自身排名指标不同（Table 1，p.4）**：本基准评的是「各方法自己的 pipeline（生成 + 自筛 + 自排名）」在统一外部条件下的表现，每家用来挑 Top 24 的分数并不一样：
  - **Promera-2**：经自家 trunk 反传 CDR + 3 轮精修；Table 1 Filters 一栏为 **None**（不在最终选 Top 24 时设通过阈值门控）；排名分数为 **4 个 Promera-2 打分 checkpoint 的平均 CDR-ipTM（`mean_cdr_iptm`）**（其中精修父代的选择要求「4 个打分 checkpoint 对结合足迹一致」）。Promera-2 论文脚注 4 补充 Top 24 因 CDR 聚类去重与表位一致性条件，不完全等同于原始序列池裸分数排名前 24。
  - **BindCraft2**：AF2-Multimer 幻觉 + ProteinMPNN 局部重设计 + 9 项 AF2-M 重折叠接受过滤；用 **AF2-Multimer ipDAE** 排名（无门控设计过线的靶点按 ipTM 排名回填）。
  - **ESMFold2**：自家 trunk 幻觉、无最终过滤器，按 4 个 ESMFold 模型的**平均 ipTM** 排名。
  - **mBER**：AF2-M 幻觉 + ESM2-650M 序列先验，门控 `ipTM ≥ 0.75` 且 `pLDDT ≥ 0.70`，按 AF2-M ipTM 排名（上机 408 条均满足门控）。
  - **Germinal**：AF2-M 幻觉 + IgLM `[HUMAN]` 先验 + AbMPNN，**换用 Protenix-v1 共折叠代替原版 AF3**（同样因 AF3 非商业许可）；删除了原 11 项过滤器中 3 项依赖指定表位的项（2 个 hotspot 项 + 自洽 RMSD），并在 **20 个靶中的 11 个**（FGF-1、PD-L1、IL7RA、CD33、Mesothelin、ST2、TrkA、LAG-3、ICAM-1、CSF1R、DLL4）放宽了幻觉置信阈值和初始过滤（因默认参数试跑产出为零或极少）；即便如此，**没有任何一条上机的 Germinal 设计通过放宽后的完整 11 项最终门控**，所有 Germinal Top 24 面板都由未过终门控、按 Protenix-v1 ipTM 回填的设计组成（Methods p.18）——这也是为什么解释 Germinal 低命中率时必须考虑「无表位任务被迫拆掉 3 个表位过滤项 + 11 个靶放宽阈值」的协议背景。
  - **BoltzGen**：CDR 骨架全原子扩散 + 逆折叠 + Boltz-2 共折叠复合过滤与多样性降选。
- **分母双列（`Counted` vs `All tested`，表头原文，均在 17 靶上统计）**：Table A1 同时给出两列，目的是检验「门控过线设计太少、用低分序列回填面板」对成功率的影响（附录 A.2 `Designs counted`，p.27）。列头明确注明：*"The target denominator includes targets with at least one design in the corresponding set"*（某靶在该列集合里没有任何设计时，该靶也不计入该列的靶点分母）。`Counted` 的具体规则**逐方法不同**（Appendix A.2 原文）：
  - **Promera-2、ESMFold2、mBER、BoltzGen**：因无额外回填差异，`Counted` 直接**等于全部上机设计（all tested）**，故两列数值完全相同（Promera-2 均为 55/408）；
  - **BindCraft2**：`Counted` 计入「由 ipDAE 选出的过门控设计」**以及**「在没有任何设计过门控的靶点上的 ipTM 排序面板」，结果恰好仍为 **56/405**（与 All tested 相同）；
  - **Germinal**：因为**0 条**设计通过完整 11 项门控，作者对 Germinal 的 `Counted` 单独定义为「**Protenix-v1 ipTM > 0.74**（11 项门控中的其中一项指标）的设计」，共 **152** 条；只在 14 个靶上有满足该条件的设计（其余 3 个靶的 Counted 集合为空，在图 A5 中显示为破折号「–」），因此 `Counted` 靶点分母变成 **14**（命中写 `3/14`），而 All tested 靶点分母是 **17**（`3/17`）——Germinal 的 `3/14` 和 `3/17` 的分母不同就是这个原因，不是笔误！此外图 A5 用红框标出了有效 GPU-hours 低于预算 75% 的 Germinal 运行（Appendix C.2）。
  - 摘要说的 *"Of 2,445 designs, 178 bind, with a median apparent KD of 310 nM"* 用的是 **All tested 分母**：`408×5 + 405 = 2,445`；binder 数 `55+29+56+5+24+9 = 178`（精确复算吻合）【算术复核】。
- **正式 17 靶结果全表（BenchBench Table A1 / 正文 Figure 1 首页面板交叉核对）**：

| 类别与靶点（构建长度，UniProt 跨度） | Promera-2 Top 24 | 类别与靶点（构建长度） | Promera-2 Top 24 |
| ---- | ----: | ---- | ----: |
| 可溶 TGF-α（50 aa，P01135 40–89） | 1/24 | ECD IL7RA（219 aa） | 4/24 |
| 可溶 IGF-1（70 aa，P05019 49–118） | 4/24 | ECD PD-L1（220 aa） | **17/24** |
| 可溶 IL-13（112 aa，P35225 35–146 Q144R） | 1/24 | ECD CD33（242 aa） | 2/24 |
| 可溶 GM-CSF/CSF2（127 aa） | 1/24 | ECD Mesothelin（285 aa） | 4/24 |
| 可溶 FGF-1（140 aa） | 4/24 | ECD TrkA（374 aa） | **0/24** |
| 可溶 IL-20（152 aa） | 1/24 | ECD LAG-3（418 aa） | 5/24 |
| 可溶 IL-1β（153 aa） | **0/24** | ECD CSF1R（493 aa） | 2/24 |
| 可溶 IL-18（157 aa） | 3/24 | ECD DLL4（498 aa） | 3/24 |
| 可溶 IFN-α2（165 aa） | 3/24 | — | — |
| **可溶小计（9 靶）** | **18/216（8.3%），8/9 靶** | **ECD 小计（8 靶）** | **37/192（19.3%），7/8 靶** |
| **合计（17 靶）** | — | — | **55/408（13.5%），15/17 靶** |

> 分类与构建长度出自 BenchBench Table 2 与正文目标筛选段落（20 个靶点按长度排序列出：前 10 个 50–183 aa 为可溶蛋白含被剔除的 IL-6 183 aa，后 10 个 219–498 aa 为膜蛋白 ECD 含被剔除的 ST2 310 aa、ICAM-1 453 aa；剔除后保留 9 个可溶 + 8 个 ECD）。与 Promera-2 论文 Fig 3D 横轴的 `50 aa … 165 aa`（9 个可溶长度）和 `219 aa … 498 aa`（8 个 ECD 长度）逐一吻合【交叉核实】。
> **分组观察**（【算术复核】由 Table A1 逐靶分子求和）：Promera-2 的命中率在不同靶标类别上高度不均——**8 个膜蛋白胞外域贡献 37/192（19.3%）结合、7/8 命中**（仅 TrkA 挂零，PD-L1 一靶就有 17 个 binder），而 **9 个可溶细胞因子/生长因子只贡献 18/216（8.3%）结合、8/9 命中**（IL-1β 挂零，除 IGF-1 外其余可溶靶多为 1–4/24）。这提醒读者：总平均 13.5% 和「15/17 靶覆盖」掩盖了巨大的靶标类型异质性，在可溶性小蛋白因子上并不能直接期待两位数命中率。
> 靶点构建的实验约束也值得记录（BenchBench Methods p.15）：靶点来自 Open Targets release 26.09 中 242 个抗体可及人源蛋白（按抗体/ADC 项目数排序选 10 膜 ECD + 10 可溶），避免选择共用同一受体信号链的可溶配体对（例如选 GM-CSF 而非 IL-5，因二者共用 common beta chain，减少交叉反应假阳性）；排除 His 标签抗原（因为 SPR 芯片固定的是 **His 标签的 VHH**，抗原在流动相中，若抗原也带 His 标签会干扰）、生物素化蛋白、Fc/GST 融合蛋白、病毒样颗粒与已知自聚集蛋白（防多价 avidity 效应），长度上限 512 残基。结构条件类方法拿到的靶标参考是 **AF-DB 模型（`AF-<UniProt>-F1`）按 vendor 构建跨度裁剪后的坐标**（平均 pLDDT > 85 算高可信，20 个中 16 个达标，IGF-1 68.7、TGF-α 73.2、TrkA 82.7、LAG-3 84.0 未达 85，但**所有方法仍对全部达标或未达标靶点设计**，未剔除低 pLDDT 靶点）。而 **Promera-2 的 `design` 本身不读靶标三维结构坐标**（无表位、纯序列靶标输入），不像 BindCraft2/BoltzGen/Germinal/mBER/RFD4-Proteina 那样依赖 AF-DB 初始构象作为设计条件——这让它避免了「靶标 AF-DB 静态构象不合适」的起点偏差，但也意味着完全不能显式指定靶标构象状态（如受体激活态的特定胞外构象），构象只能隐式寄托于共折叠模型自身的预测先验（APJ 例外：APJ 用了激动态 PDB 9LR1 的接触表位做 hotspot 引导）。

- **6 方法汇总对比（17 靶，Top 24）**：

| 方法 | Counted（各方法特定计入口径，见上） | All tested（全部上机） | All tested 命中靶点 | 关键备注 |
| ---- | ---- | ---- | ---- | ---- |
| **Promera-2** | **55 / 408（13.5%）** | **55 / 408（13.5%）** | **15 / 17（第 1）** | 靶点覆盖最宽；PD-L1 单靶贡献 17/55（31%）个 binder |
| **BindCraft2** | **56 / 405（13.8%）** | **56 / 405（13.8%）** | **12 / 17（第 2）** | 单设计命中率最高（比 Promera-2 高 0.3 个百分点，且少上机 3 个设计） |
| ESMFold2 | 29 / 408（7.1%） | 29 / 408（7.1%） | 9 / 17 | — |
| mBER | 24 / 408（5.9%） | 24 / 408（5.9%） | 4 / 17 | — |
| BoltzGen | 9 / 408（2.2%） | 9 / 408（2.2%） | 1 / 17 | — |
| Germinal | 5 / 152（3.3%，覆盖 3/14） | 5 / 408（1.2%，覆盖 3/17） | 3 / 17（全测） | 0 条过完整 11 项终门控；Counted 3.3% 只是 Protenix-v1 ipTM>0.74 子集且靶分母为 14，不可直接与其他方法比分母 |
| 随机基线参考 | — | 整体基线结合率约 **7.3%**（178/2445 = 7.28%） | — | Mol-1 ipTM 校准曲线引用的全局基线 7.3%（178/2445 精确等于 7.28%） |

- **亲和力/响应强度分层（防把弱信号全当高亲和）**：BenchBench 对每个靶点设了 `binder cutoff (RU)` 与更高的 `high-confidence cutoff (RU)`（Table 4，按各靶点响应标定）。汇总全部 178 个 binder（Table 4 两列求和）：**102 个达到 high-confidence 阈值，76 个处于 binder cutoff 与 high-confidence cutoff 之间**（`76 + 102 = 178`，算术吻合【表格核实】）。也就是说约 **42.7%（76/178）的结合信号属于「判定为 binder 但未达高置信档」**（对 6 方法整体而言，正文 Figure 1C 的堆叠条与图 A5 右图给出了各方法 called / high-confidence binder 的图形化拆分，但未在文字或表格中列出 Promera-2 单独的精确 high-confidence 整数，因此不臆造该分子数；精确拆分以作者释放的序列与 SPR 原始数据为准）。
- **Promera-2 论文 vs BenchBench 论文在亲和力报告措辞上的差异**：Promera-2 正文 Discussion 写「没有做多个浓度点结合测定，因此（在本文中）不报告亲和力（affinities）」；BenchBench 论文则报告了 178 个 binder 的**表观 KD（apparent KD）中位数 310 nM**。引用时应优先按 BenchBench 口径写「apparent KD 中位数 310 nM（非严格平衡亲和力 Kd）」，并注明这是 BenchBench 全方法汇总值，不是 Promera-2 单独的 Kd 中位数。

#### (3) 口径 C：Promera-2 独有的 Diverse 24 与 in silico 扩展池（不要和 BenchBench 主表混为一谈）

- **Diverse 24（同样做了湿实验 SPR，17 靶各 24 个，但在 BenchBench 主表之外由 Promera-2 论文报告）**：
  - **33/408 = 8.1%**，平均面板表位 Vendi **6.8**（Top 24 为 **3.4**，约翻倍）；但真实 binder 中的平均有效表位数只有 **1.34 vs Top 24 的 1.27**（几乎没增加）；在 Top 24 至少有 2 个 binder 的靶点中，只有 **LAG-3** 的真实结合表位多样性显著高于 Top 24 候选池的随机预期。
  - 两个面板取并集后共 **662 个唯一序列**实际上机（即 Top 24 与 Diverse 24 重叠了 `408 + 408 − 662 = 154` 条相同序列【算术复核】），其中**唯一 binder 总数为 70 个**（Top 贡献 55、Diverse 贡献 33、两面板共有的 binder 为 `55 + 33 − 70 = 18` 个【算术复核】，70 与附录 C.5 审计表的 68 + 2 完全吻合）。
  - **差值主要来自 PD-L1**：Top 24 比 Diverse 24 多出的 22 个 binder 中，PD-L1 一个靶点占了 **14 个**（即 PD-L1 在 Top 24 为 17/24，Diverse 24 为 `17 − 14 = 3/24`）【正文数字 + 算术复核】。
  - **为什么掉分 0.01 却掉了一半命中率**：作者解释 Diverse 24 虽然面板均值只差 0.01，但内部结构不同——大量样本被分配到了分数略低的档位。校准曲线（Fig 3G）显示只要 CDR-ipTM 掉分超过约 **0.01**，观察到的结合率就从 **10%–15% 掉到约 5%**；且跨靶点看，面板平均 CDR-ipTM 对成功率的预测力很弱（Fig 3E，作者原话 "poorly predictive"）。**结论：CDR-ipTM 在 0.85 以上的「高分窄带」内排序能力很粗糙，面板均值好看 ≠ 每个单体的真实结合概率高。**
- **In silico 对比池（附录 E.1，未做湿实验）**：作者在 **20 个靶点**上把 Promera-2 的面板/候选池与 **6 个其他方法**（含在基准进行期间才发布、因此未上机的 **OpenDDE-v2**）做了 in silico 对比，评分指标用了 Mol-1 ipTM 与 OpenDDE-v2 ipTM 等。这属于「计算指标筛选 + 外部模型 refold」层面的比较，不能当作湿实验命中率。
- **独立第三方评分器（Mol-1）在 BenchBench 上的表现与局限**（对理解自家打分器偏差很有参考价值）：
  - 6 个参赛方法没有一家使用 Mol-1 做设计或打分，因此 Mol-1 ipTM 是真正独立的 oracle。在全部 **2,445** 个设计上，Mol-1 ipTM 区分 binder/non-binder 的 AUROC 为 **0.80**。
  - Mol-1 ipTM > 0.95 的最高分箱整体结合率 **44.1%**（远高于基线 7.3%），但**分方法极不均匀**：BindCraft2 高达 **73%**，Promera-2 只有 **39%**，ESMFold2 **30%**（靶内置换检验 p = 0.00036）。且 Mol-1 ipTM 与 binder 的表观 KD 相关性很弱（Spearman **ρ = −0.16**）。
  - 跨 6 个方法取「各方法平均 Mol-1 ipTM」与实验成功率相关：与单设计成功率 Pearson **r = 0.78（p = 0.07，注意 n=6 个方法，p 值在 0.05 边缘未达显著）**，与靶点命中率 **r = 0.92（p = 0.0082）**。这说明 **ipTM 在「方法群体层面」是很好的宏观预测指标，但在「同一方法内部给具体单序列排亲和力/结合率」时远没那么可靠**。

#### (4) 为什么快照 A 与快照 B 数字不同？如何处理引用？

- 我们确认到的事实：快照 A（12-10 公开）是 16 靶、7 方法（含 RFD4-Proteina 结果）的汇总；快照 B（12-18 bioRxiv）是 20 靶设计池剔除 3 个非特异吸附靶点后 17 靶、表格报告 6 方法（含 OpenDDE-v2 在 E.1 补做 in silico）的正式分析。
- 可数学交叉验证的内部一致性：
  - 快照 A 总设计 `7×384 − 3 = 2,685`（BindCraft2 381 缺 3）；快照 B 总设计（含未报告的 RFD4-Proteina）`17×24×7 − 3 = 2,853`（与 BenchBench 附录写的 "2,853 assayed designs" 完全一致）【算术复核】；
  - 快照 B 去掉 RFD4-Proteina 的 408 个后正好是摘要与 Table A1 的 `2,445`；Promera-2 在正式 17 靶为 `55/408`（比早期 16 靶的 `51/384` 多 4 个 binder）。
- **引用规范建议（写综述时照此写，零争议）**：
  > “在 BenchBench 正式预印本（bioRxiv 2026.12.17.774732）的 17 个无 SPR 非特异吸附靶点、每靶 24 个设计（Top 24）口径下，Promera-2 取得 55/408（13.5%）的 SPR 结合率并在 15/17 个靶点上获得 binder（靶点覆盖数为参评方法最高，单设计命中率仅次于 BindCraft2 的 56/405 = 13.8%）；而早期 16 靶汇总（Benchling 2026-12-10 博客版）报告为 51/384（13.3%）、14/16 靶，两种数字对应不同靶点集合与快照，不应混用。注意作者披露的上述命中率分母包含了 campaign 早期尚未前置剔除的少量 mirror designs。”

- **Mirror designs 进入分母的重要细节**（正文 §3.1 原文核实，经常被二手解读漏掉）：由于镜像过滤规则是在 benchmark 进行期间发现并加入的，作者只对 **IL7RA 和 TrkA** 两个面板做了事前 mirror 预过滤；**其余面板保留最多达 6 个受影响（mirror）的设计**，并且**后续所有报告的成功率（Top 24 的 13.5%、Diverse 24 的 8.1%）都把 mirror designs 算在分母里**！
  - 审计结果（662 个上机设计）：trunk 过滤与 diffusion 过滤一致率 **97.0%（642/662）**；共 **77 个（11.6%）**被至少一个过滤器标记。混淆矩阵显示（列 = Trunk check，行 = Diffusion check）：

| | Trunk Clear | Trunk Flagged | 行合计 |
| ---- | ----: | ----: | ----: |
| **Diffusion Clear** | 585（含 **68** 个 binder） | 19（含 **2** 个 binder） | 604（70 binder） |
| **Diffusion Flagged** | 1（0 binder） | 57（0 binder） | **58（0 binder）** |
| **列合计** | 586 | **76（含 2 binder）** | **662（70 binder）** |

  - 结论：① **被 diffusion 过滤器标记的 58 个设计无一结合（0/58）**，说明镜像过滤确实精准抓出了假高置信样本；② trunk 免扩散过滤器灵敏度更高（标记了 76 个，覆盖了几乎全部 57 个 diffusion-flagged），但代价是误杀了 **2 个真 binder**（那 19 个 trunk-flagged/diffusion-clear 里有 2 个 binder）——注意分母中还有 1 个 diffusion-flagged 但 trunk-clear 的设计也未结合；③ 这意味着如果全部 17 个面板都统一做事前 trunk mirror 过滤，命中率分子会略损 2 个左右、分母会清掉一批假阳性，作者选择把脏分母如实保留，反而增强了数据可信度。

### 5.4 推理时计算缩放（Test-time scaling）的实证边界：支持什么、不支持什么

本节直接呼应本仓库此前的联合分析 [推理时优化机制对比（AnewOmni × RFD4-Proteina）](../../联合分析/推理时优化机制对比-AnewOmni与RFD4-Proteina.md) 中提出的「机制存在 ≠ 增加计算量能持续提高设计质量」。Promera-2 提供了**比 AnewOmni 默认 60 轮循环更细的对照消融证据**，但同样要分层看：

1. **有配对计算缩放曲线，且优化算法本身优于「花同样算力多采样」（证据较强，in silico）**：
   - **局部精修起点实验**（Fig 2B，CSF1、XIAP 的 96 h 设计池按初始均值 CDR-ipTM 分 0.7–0.8 / 0.8–0.9 / 0.9–1.0 三档，从 25 个聚类代表出发比较 best-of-12）：
     - Promera-2 refine（3 条轨迹 × 4 分支 = 12 变体）的 best-of-12 超过初始种子比例的为 **76%–100%**（所有分桶）；初始分 0.7–0.8 的种子中位增益 **+0.11 ~ +0.13**，初始分已 >0.9 的种子中位增益只有 **约 0.01**。
     - 对照 **SolubleMPNN 逆折叠**（`solublempnn_v_48_020`，CDR 重采样温度 0.1，12 条序列，用同一 4 个 critic 打分）：只有 **13%–70%** 的种子比原来好，中位变化 **+0.02 到 −0.06**；且在 **78%–100%** 的种子上，refine 的最好输出优于逆折叠的最好输出。→ 证明「沿可微 trunk 置信面做温度退火局部搜索」比「脱离原几何先验重新逆折叠」更能保持并改进已有设计。
   - **固定总预算缩放曲线**（Fig 2C–D，4 个内部靶 CSF1、RNF43、SORCN、XIAP）：先各花 **64 GPU-hours (H100)** 跑初始 design，再比较三种花法用掉下一个 64 h（总计 128 h）：
     - **继续独立 design 64 h**：top-128 平均 CDR-ipTM 只增加 **0.005–0.014**（明显边际递减）；
     - **top-rung refinement（2 × 32 h）**：增加 **0.011–0.023**（在全部 4 个靶上高于继续 design）；
     - **diverse-rung refinement（2 × 32 h）**：增加 **0.007–0.012**（也高于继续 design），并且在 Fig 2D 的「平均 CDR-ipTM ↔ 表位 Vendi」前沿上把更多样的一半面板推高（虽牺牲最高置信端的分数）。
     - 这说明在 Promera-2 上，**把算力从「独立重采样」转向「对群体前沿上的亲代做局部精修」，在 64 h → 128 h 区间确实提升了代理指标的设计质量**——这是「test-time compute 优化分配」成立的正面实证，比单纯堆算力重采样有效。
2. **但该证据的三条硬边界（写综述必须一并交代）**：
   - **边界一：缩放的是代理指标（CDR-ipTM），不是湿实验命中率**。Fig 2C–D 的纵轴全是「Promera-2 自家 4 critic 平均 CDR-ipTM」；湿实验只测了最终 campaign 选出的 Top 24 与 Diverse 24 两个静态面板，**论文没有给出 32 h / 64 h / 128 h / 192 h 预算下的 SPR 命中率曲线**。因此「增加计算量能持续提高湿实验设计成功率」在 Promera-2 里**仍未被直接曲线证明**（只有横向跨方法相关性 r=0.78/0.92 的间接证据）。
   - **边界二：高分端收益迅速饱和，且置信分与实际结合率在极窄区间脱钩**。初始 CDR-ipTM >0.9 的种子 refine 中位增益仅约 0.01；Diverse 24 掉分仅 0.01 却少拿了 40% 的 binder（33 vs 55）。这恰好实证了本团队之前的判断——**优化机制本身没问题、算力也确实能推高分数，但「分数持续上涨」与「真实物理结合改善」之间隔着评分器的分辨率瓶颈（高分段压缩 + Goodhart 效应）**。
   - **边界三：作者自己把多样性选择的净效果写进了局限**。Discussion 明确写「diverse panel selection 在超越朴素池表位覆盖方面基本不成功」，说明「群体多样性优化机制存在」也不等于「它能稳定换来更宽的湿实验命中谱」。

### 5.5 回顾性 Binder 过滤能力（附录 E.2）：省算力优势真实，判别力非全榜第一

Promera-2 强调 trunk PAE 做筛选快（不跑扩散），那么它在**静态候选池筛选**上到底比得过别人用 25 个扩散样本算的 ipTM/ipSAE/LIS 吗？附录 E.2 给了公平对齐条件：其他 4 个模型（Boltz-2、ESMFold2 的 ESMFold2.1 checkpoint、Mol-1、OpenDDE-v2）在相同非配对 target MSA（MMseqs2 搜 UniRef30 + ColabFold 环境库，binder 不给 MSA）下，各跑 **5 seeds × 5 samples = 25 个扩散样本**（10 trunk passes，200 步去噪），平均 5 seeds 或看 1-seed 均值±标准差；**Promera-2 直接用 trunk PAE 头打分（0 个扩散样本）并集成 4 个 checkpoint**。指标为靶内计算后按靶平均的 **AP（average precision）** 与 **EF@10%（前 10% 富集倍数）**。完整数据如下（数字摘自 Tables 3–5）：

| 数据集（规模与性质） | 模型 | 5 seeds/集成 ipTM AP | ipTM EF@10% | ipSAE AP | LIS AP |
| ---- | ---- | ----: | ----: | ----: | ----: |
| **Overath et al.**（已发表 minibinder 设计活动汇总 meta-analysis；15 靶，3,669 个设计序列，含 394 个真 binder；随机 AP 0.176） | Boltz-2 | 0.319 | 2.19 | 0.361 | 0.307 |
| | ESMFold2 | **0.475**（1st ipTM AP） | 3.70 | **0.547** | 0.509 |
| | Mol-1 | 0.467 | 3.88 | 0.504 | 0.476 |
| | OpenDDE-v2 | 0.361 | 3.27 | 0.411 | 0.405 |
| | **Promera-2（免扩散）** | **0.473**（≈并列 1st） | **3.92**（最高） | 0.531 | **0.512**（最高 LIS） |
| **SAbDab 2025**（2025 年结构检索任务：51 个纳米抗体–单链抗原复合物做笛卡尔积 2,601 对，每个抗原仅 1 个真 binder + 50 个错配纳米抗体；随机 AP 0.089） | Boltz-2 | 0.338 | 3.33 | 0.345 | 0.330 |
| | ESMFold2 | 0.486 | 6.10 | 0.519 | 0.480 |
| | Mol-1 | 0.535 | 6.12 | 0.573 | 0.602 |
| | OpenDDE-v2 | **0.618**（1st） | **7.08**（1st） | **0.620**（1st） | **0.617**（1st） |
| | **Promera-2（免扩散）** | **0.498**（**第 3**） | **5.92**（**第 4**，低于 ESMFold2 的 6.10） | 0.513（第 4） | 0.515（第 3） |
| **AABio**（私有 AlphaSeq minibinder 筛靶 VHH 数据，25,518 对，亲和力 ≤10 µM 判 binder；数据不公开，需向 A-Alpha Bio 单独授权；随机 AP 0.085） | Boltz-2 | 0.139 | 1.92 | 0.142 | 0.111 |
| | ESMFold2 | 0.164 | 2.31 | 0.170 | 0.158 |
| | Mol-1 | 0.183 | 2.36 | 0.182 | 0.161 |
| | OpenDDE-v2 | **0.208**（1st） | **2.58**（1st） | **0.209**（1st） | **0.188**（1st） |
| | **Promera-2（免扩散）** | **0.181**（第 3） | **2.53**（第 2） | 0.188（第 3） | 0.168（第 3） |

（注：Overath 原文写 "3,669 designed binders ... including 394 binders" 属于用词笔误，指 3,669 个设计候选中含 394 个实验 binder，由 Random AP 0.176 为各靶正例率均值可知「靶内正负比」口径。）

**怎么客观总结这张表（写综述直接可用的判断）**：
1. **Promera-2 的定位不是「静态过滤器之王」，而是「为反传优化而生的可微 oracle + 极省算力的合格初筛器」**。在 Overath 混合靶集上它与 ESMFold2 并列第一梯队且 EF@10% 更高；但在最贴近「纳米抗体选对靶」场景的 **SAbDab 2025 一对一检索**上，OpenDDE-v2（0.618）和 Mol-1（0.535）的 ipTM AP 明显高于 Promera-2（0.498）。
2. **成本效率比非常突出**：Promera-2 用 **0 次扩散采样**（每个 critic 仅 4 次 trunk recycle）达到了别人 **25 个扩散样本**才有的相近 AP（尤其 Overath 上）。对于需要评估几万条候选的 campaign 初筛，这个速度优势是数量级的；但高价值终筛若只依赖 Promera-2 的 trunk PAE，在 SAbDab 这类检索任务上会弱于 OpenDDE-v2/Mol-1——这也解释了为什么作者自己在 APJ 战役里还要额外引入 **ESMFold2 + Boltz-2 双模型共折叠 DockQ 一致性**来筛构象（见下），没有只用自家 critic。

### 5.6 APJ GPCR 部分激动剂设计：结果亮眼，但证据等级必须标为「候选级」

**设计逻辑（非常漂亮的功能定向思路，而不仅是结合）**：
- **靶点与科学问题**：全长人源 APJ（Apelin receptor，380 残基 GPCR）。GPCR 天然配体结合口袋深，传统抗体大多结合胞外环起拮抗作用，想设计「结合并激活」的 de novo VHH 极难（此前报道的计算设计 GPCR 激动抗体多来自专有模型，作者称 APJ 尚无 de novo VHH 激动剂报道【论文自称】）。
- **借用天然激动/拮抗对的结构微差做表位与深度编程**：天然纳米抗体 **JN241（拮抗剂，PDB 6KNM，在训练集内）** 与 **JN241-9（激动剂，PDB 9LR1，不在训练集内）** 序列上只差 CDR3 的一个酪氨酸插入，而这个 Tyr 插入深插进 apelin 正构口袋导致构象激活。作者**只把 JN241-9 周围 4.5 Å 内的 38 个 APJ 残基作为 hotspots**（来自 9LR1，即用激动态表位做引导），在初始阶段使用 **binary contact loss（`contact_ce`/contact loss，权重 `w = 0.5`）**，精修阶段切回 **CDR-ipTM 目标**。
- **规模与预算**（附录 D，p.30）：16 个 Thera-SAbDab 纳米抗体框架；初始轮仅 **22 GPU-hours** 产生 **228** 条初始设计；精修其中过构象初筛的 48 条产生 **968** 个变体，耗 **32 GPU-hours**（总设计计算预算约 **54 GPU-hours**，远低于 BenchBench 的 192 h/靶）。

**双重正交筛选漏斗（作者没有只信自家 critic，值得学习）**：
1. **外部双模型共折叠一致性**：用 **ESMFold2（5 seeds）** 和 **Boltz-2（3 seeds）** 把候选序列与 APJ 共折叠，要求每个模型内部样本间 mean pairwise **DockQ ≥ 0.4**、两模型之间 mean pairwise **DockQ ≥ 0.3**。228 条初始设计中 79 条过关。
2. **四 critic 表位共识**：剔除 4 个 critic 对接触表面意见不一致者（剔除初始中的 5 条、精修中的 16 个变体）。
3. **口袋插入深度与底面接触几何硬门槛**（针对功能构象的核心筛选）：在 ESMFold2 姿态中，要求最深的 **CDR3 原子位于 7 次跨膜螺旋胞外端连线平面以下至少 9.5 Å**（该深度阈值正好能把 JN241-9 激动姿态与 JN241 拮抗姿态分开），且接触 6 个口袋底残基（**Y35, I109, F110, Y264, T295, Y299**）中的至少 **4 个**。共 **520** 个精修变体通过全部过滤。
4. **最终挑选**：从 520 个中按平均 CDR-ipTM 选 **85** 个（其中 40 个优先选 ESMFold2 最高 ipTM 姿态里 CDR3 最深残基为芳香族者，再从剩余补 45 个；每个 refine 轨迹最多取 1 个、每个起始设计最多取 2 个以保多样性），另加 **4 个**带芳香尖端但未过深度阈值的初始设计 → 计划测试 **89** 个。与 JN241 / JN241-9 均无超过 6 个 CDR 残基的连续/对应位置完全匹配（泄漏与直接抄序列控制良好）。

**实验结果与「候选级」限定（作者原话逐字核实）**：
- 表达纯化用 **GenScript 无细胞蛋白合成（CFPS，E. coli 体系，Twin-Strep 标签）**，不是哺乳动物细胞表达抗体；88/89 个设计成功上机（1 个未进入功能筛选，论文未在此处单独说明原因，写「筛选了 88/89 个设计」即可）。
- 初筛直接做的是 **cAMP 细胞功能检测**（Eurofins DiscoverX cAMP Hunter，APJ 过表达 CHO-K1 细胞，15 µM forskolin 背景；APJ 是 Gi 偶联 GPCR，激活时抑制腺苷酸环化酶 → cAMP 下降 → **发光信号降低**），不是 SPR！
- 单浓度初筛挑出 **8 个发光下降（正信号）**的设计进入浓度梯度稀释实验，再对 **2 个有希望的候选做三次重复（triplicate）** 并与 JN241-9 和内源激动肽 **[Pyr1]-apelin-13** 对比。
- **Design 043**：呈浓度依赖性发光下降，最大信号降幅 **52%**，拟合表观 **EC50 = 38 nM**；对照 JN241-9 发光降幅 **90%**、本次拟合 EC50 **10 nM**（文献已发表 EC50 为 36 nM），[Pyr1]-apelin-13 本次拟合 EC50 **0.22 nM**（文献值 0.21 nM）——阳性对照复现了已发表活性量级（37–90% 区间见 Fig 5D 三次独立孔点），说明实验体系本身工作正常。
- **但作者自己在正文明写两条未验证项（必须原样传达，绝不可夸大成「成功设计出 GPCR 激动纳米抗体」）**：
  > *"Hence, the functional effect of Design 043 is consistent with partial agonism; however, since we did not measure binding to APJ or establish whether the response depended on APJ, we describe Design 043 as a candidate partial agonist."*
  即：**① 没有测 Design 043 与 APJ 的结合（无 SPR 结合证据）；② 没有用不表达 APJ 的对照细胞（或 APJ 敲除细胞）验证发光降低是由 APJ 介导的**（排除对细胞 cAMP 通路的非特异干扰）。因此准确结论是「**1/88 上机设计（或按 2 个进入复测计 1/2）在 cAMP 细胞实验中表现出与部分激动一致的剂量依赖效应，是 APJ 部分激动剂的候选分子**」，且下游亲和力 Kd、受体依赖性、选择性和体内活性均待验证。证据链完整性属于「令人兴奋的单点存在性验证（proof of concept）」，而非可重复率统计（88 个里只有 1 个走到复测确认，信号产出效率 ~1.1% 级别）。

### 5.7 代码 / 配置 / 论文的一致性核对汇总

- **与官方 README 一致的部分**（【代码核实】全部通过）：
  - `fold` 默认 `recycling_steps=4`、`diffusion_samples=5`、`diffusion_steps=200`、`checkpoint=promera2_score_a52k`；无 pLDDT 头，置信度来自样本条件 PAE 头；默认 `assert_msa: true`（`fold` 要求预取 MSA）。
  - `design`/`refine`/`score` 默认不跑扩散、不保存结构；`score` 用 4 个 critic 对全靶标、无 MSA、4 trunk 迭代跑 trunk PAE，给出 ipTM、CDR-ipTM（prompt 含 `#` 时）、ipSAE、CDR-ipSAE 等。
  - `design` 默认 `strategy: probs`、`objective: cdr_iptm`、`steps: 150`、2 个 design checkpoints、`lm_dropout=0.5`、`allow_cysteine=false`、`probs.step_scale=0.05`、温度余弦 1.0→0.01；框架池 15 个 VHH、链 B 保留给 binder、不用 MSA——与代码逐项吻合。
- **已在正文标出的 4 处非矛盾但需注意的差异**：
  1. **独立 CLI 默认 vs campaign skill 默认**：YAML 里 `mirror_filter.policy` 均为 `none`（保证即开即用不需外部 CIF 和额外接触比较），但官方 campaign skill 显式设 `policy=trunk`；Algorithm 5 的 `Eligible` 也默认含 mirror 与表位共识过滤。直接跑 `python -m promera2 design` 出来的是**未开 mirror 过滤的裸候选**，要复现论文 campaign 效果必须按 campaign skill 开启过滤并跑 `select_diverse.py`。
  2. **Pick 掉分阈值**：Algorithm 5 和 `select_diverse.py pick` 默认是 `0.05`（下限 0.85），湿实验 Diverse 24 正文写的是 `penalty of 0.01` 并叠加了 CDR 聚类去重（脚注 4），两者算法档位不完全相同。
  3. **训练数据源配比不可跨代套用**：v1 的 PDB:Mgnify:AFDB = 50:35:15（合计 120k 步）属于一代；v2 是 PDB（≤2023-12-31）+ 16.1M OF3 单体 + MGnify 样本（含 50% 概率的合成界面打乱增广），主 run **60k 步**，v2 的具体数据源采样百分比未披露。
  4. **预印本标题双版本**：bioRxiv PDF 标题为 *Promera-2: few-shot antibody design with an open-source generative model*，官网列表为 *Promera-2: democratizing few-shot generative antibody design*；检索引用以 DOI `10.64898/2026.12.23.776524` 与 bioRxiv 标题为准。

- **可复现所需材料**（本地复现评估）：
  - **推理/打分/设计全部可复现**（权重已公开 6 个 `.safetensors`，MIT）：1 张具备较大显存的 NVIDIA GPU（代码依赖 CUDA 12 的 `cuequivariance-ops-torch-cu12==0.8.0`、`triton==3.5.0`、`torch==2.9.0`，PyTorch 索引锁 `pytorch-cu126`）。显存需求官方 README 未给硬下限【未披露】；考虑常驻冻结 ESMC-6B（bf16 约 12 GB）+ 全链 ESMC 激活 + `N_token²` pair 矩阵，单卡 H100/H800 80 GB 跑常规靶点–VHH（总 token 约 350–600）应较充裕，跑大抗原长链时需实测（【推断】，非官方基准）。也可直接用官方提供的 **Modal**（`uv sync --extra modal`，`.agents/skills/modal-runner`）或 **Slurm**（`.agents/skills/slurm-runner`）编排脚本做多卡 campaign。
  - **训练不可完整复现**：没有训练代码、无完整学习率/优化器/数据混合比例超参、无 16.1M OF3 自蒸馏子集列表与过滤阈值、无 MGnify 采样配比。只能做微调思路的自行实现，不能从零训练复刻 Promera-2。

---

## 6. 实践与应用

### 6.1 适用场景与硬前提

**适合做什么**：
1. **VHH（骆驼科重链抗体）对单链人源/蛋白抗原的 de novo CDR 序列设计**（固定 VHH 框架，设计 CDR1/2/3，框架由 prompt 决定）；支持给或不给人为指定的表位 hotspots（无表位自由打靶已在 17 个治疗靶点上验证）。
2. **已有候选 VHH 的局部序列优化与亲和力/置信度精修**（`refine`：在已有序列上围绕 `#` 位点做局部温度退火搜索，适合拯救「框架已定、想改几处提升 CDR-ipTM 或微调局部接触」的场景，或对已有阳性克隆做亲和力成熟的前置候选生成——后者属【推断】外推用途，需湿实验验证）。
3. **外部候选序列的快速初筛**（`score`：4 个独立/半独立 checkpoint 的 trunk PAE 打分，0 次扩散，适合大规模候选池初筛）与一般生物分子复合物的**共折叠预测**（`fold`：支持蛋白/DNA/RNA/配体等 tinyprot schema，走完整扩散与 sample PAE）。

**官方硬限制与代码校验边界**（README WARNING + `check_target` / `read_binder` 代码核实）：
- README 明确声明：**设计、精修、打分和选择只在「VHH 对单链蛋白靶标」上测试过**，其他配置「正确性不予保证」；只有 `fold` 共折叠明确支持一般生物分子复合物。
- 代码强制约束（在输入解析阶段就抛错）：
  - `target` 中每条链的字典**只允许恰好含 `{"type", "sequence"}` 两个键**，`type` 必须为 `"protein"`，序列只接受 20 种大写标准氨基酸单字母码或 `X`（不接受 `B/J/O/U`，不接受非蛋白链）；靶标链 ID 不能等于 binder 链（默认 `B`）。（注：代码允许多个蛋白链放进 `target`，但官方只测试过单链蛋白靶标。）
  - `binder.sequence` 必须**全部是 20 种标准氨基酸**（连 `X` 都不能有）；`prompt` 长度与 `sequence` 相同，且每个字符只能是该位置的原始字母或 `#`（不能塞入与 `sequence` 不同的字母）。

### 6.2 安装与环境（按官方 README 与 pyproject.toml 核实）

```bash
# 官方推荐 uv（Python >= 3.12）
git clone https://github.com/DivergenceLabs/promera2.git
cd promera2
uv sync
source .venv/bin/activate

# 1. 初始化 tinyprot 本地化学组分资源（CCD 等）
python -m tinyprot.init --download

# 2. 预下载冻结的 ESM-C 6B 权重（必须在能联网的机器执行一次；推理代码本身强制离线 local_files_only）
python scripts/download_esmc.py

# 3. 下载 6 个模型权重（存到 weights/，保留下方的 generation/ 与 heroes/ 子目录结构）
hf download bjing-div/promera-2 --local-dir weights
export PROMERA2_WEIGHTS="$PWD/weights"
```

**关键踩坑提醒（pyproject.toml 注释核实，非常重要）**：
- `pyproject.toml` 依赖写 `esm==3.4.1.post1`，但注释说明：`esm 3.4.1` 官方声明依赖 `torch 2.11`、`cuequivariance-torch 0.8.1` 和 **CUDA 13 版** cuEquivariance 内核，直接装会覆盖本项目需要的 **CUDA 12** 内核。
- 官方解决办法写在 **`[tool.uv] override-dependencies`** 中（强制锁 `torch==2.9.0`、`cuequivariance-torch==0.8.0` 并排除 cu13 包，且 `torch` 显式指向 `pytorch-cu126` wheel 源）。
- **务必使用 `uv sync` 而不是裸 `pip install .`**——`pip` 不识别 `tool.uv` 的 overrides，若改用 pip 必须手动对齐 `torch==2.9.0` + `cuequivariance*-0.8.0`（cu12）+ `pytorch-lightning==2.4.0` + `triton==3.5.0`。
- ESM-C 权重缓存在 HF 默认缓存或 `PROMERA2_ESMC_MODEL` 指定目录；`local_weights()` 校验 `config.json`、`tokenizer.json`、`model.safetensors`（或分片索引）存在且非空后才允许 GPU 任务启动。通过 `share_esmc` 让 6 个模型共享一份 ESM-C 6B 显存实例，不会加载 6 份 6B 模型。
- 可选 extras：`uv sync --extra modal`（云端 Modal 并行 campaign，`modal==1.6.1`）；`uv sync --extra pose-selection`（ANARCII 抗体编号做 pose Vendi 选择，`anarcii==2.0.8`）。
- 多卡/集群：仓库自带三个 agent skills（位于 `.agents/skills/`）：`design-campaign`（完整 campaign 编排）、`modal-runner`（Modal 云执行）、`slurm-runner`（HPC Slurm 集群执行）。如需离线内网部署，推荐用官方 Modal skill 做参考改写为内部 Slurm 脚本。

### 6.3 四个模式的输入 JSON 与运行命令（与官方示例格式完全一致）

仓库自带可直接跑的示例输入（位于 `examples/` 下）：`fold/lysozyme_nanobody.json`、`targets/IL7R.json`、`refine/IL7R.json`、`score/IL7R.json`。

#### (1) `fold`：共折叠结构预测

输入为 tinyprot JSON schema（一个 JSON 文件放一个复合物，键为链 ID，值为 `{"type": ..., "sequence": ...}` 等 tinyprot 字段；示例 `examples/fold/lysozyme_nanobody.json` 为两条蛋白链 `"A"` 与 `"B"`）。

```bash
# 预取 MSA（默认 assert_msa=true，不给 MSA 会报错）
python -m tinyprot.mmseqs2 --input examples/fold --url https://api.colabfold.com --msa_dir msas

# 运行共折叠（默认用 promera2_score_a52k，每 seed 5 个扩散样本）
python -m promera2 fold input=examples/fold output=predictions msa_dir=msas

# 不想用 MSA（例如单链/小肽或测试无 MSA 表现）：加 assert_msa=False
python -m promera2 fold input=examples/fold output=predictions assert_msa=False num_seeds=3 diffusion_samples=5
```
输出位于 `predictions/<complex>/<complex>_seed<s>_samp<n>.cif` 与 `_conf.json`（含 pTM、ipTM、链对 ipTM、ipSAE；来自 sample PAE 头，无 pLDDT）。

#### (2) `design`：从框架库设计新 VHH

最简输入（无表位、纯序列靶标）——直接放一个靶标 JSON，内容就是链字典（官方 `examples/targets/IL7R.json` 原样）：

```json
{
  "A": {
    "type": "protein",
    "sequence": "ESGYAQNGDLEDAELDDYSFSCYSQLEVNGSQHSLTCAFEDPDVNITNLEFEICGALVEVKCLNFRKLQEIYFIETKKFLLIGKSNICVKVGEKSLTCKKIDLTTIVKPEAPFDLSVVYREGANDFVVTFNTSHLQKKYVKVLMHDVAYRQEKDENKWTHVNLSSTKLTLLQRKLQPAAMYEIKVRSIPDHYFKGFWSEWSPSYYFRTPEINNSSGEMD"
  }
}
```

也可写带元信息的形式（允许的顶层键严格限定为 `target`, `hotspots`, `design_crop`, `binder`, `seeds`, `structure`, `structure_chain_map`）：

```json
{
  "target": {
    "A": {
      "type": "protein",
      "sequence": "<靶蛋白全长或构建序列>"
    }
  },
  "hotspots": ["A:51", "A:52", "A:67", "A:89"],
  "design_crop": {"A": [1, 220]},
  "seeds": [101, 102, 103]
}
```
- `"hotspots": ["A:51", ...]`：格式为 `链名:位置`，**位置按输入序列 1-based 编号**（若同时给了 `design_crop`，落在 crop 外的 hotspot 自动过滤）。
- `"design_crop": {"A": [1, 220]}`：只把目标链的 `[first, last]`（1-based 闭区间）残基喂给 trunk 去噪/坐标上下文，并裁掉未列出的其他靶标链；**ESM-C 依然对保留链的完整全长序列编码**，打分也仍在完整靶标上进行（`design_crop` 只影响设计不影响打分——`crop_ranges` docstring 原文）。
- 要复现较完整的带镜像过滤与前沿选择的 campaign（官方推荐流程），按 README 需额外提供靶标参考结构（`--target-structure-dir` 或输入 `structure` 键）与框架父代结构，并开启 `scoring.mirror_filter.policy=trunk`（它会自动去读框架父代 Cα 坐标）。

```bash
# 裸 design 快跑（默认 15 个框架随机抽、不开 mirror 过滤）
python -m promera2 design input=examples/targets/IL7R.json output=designs sampling.num_designs=10

# 带 trunk 免扩散镜像过滤的设计（需 examples/targets 下对应靶标 CIF 与框架父代 CIF）
python -m promera2 design input=examples/targets/IL7R.json output=designs \
  sampling.num_designs=50 target_structure_dir=examples/targets scoring.mirror_filter.policy=trunk

# 开 hotspot 接触损失（例如 contact_ce 权重 0.5），让设计往给定表位上打
python -m promera2 design input=my_hotspot_targets/ output=designs_epi \
  design.objective=iptm epitope.mode=contact_ce epitope.weight=0.5 scoring.mirror_filter.policy=trunk target_structure_dir=refs/
```
输出：`designs/<target>/sample<i>/design.json`（含最终序列、seed、`generation.best_step`、最佳软损失分数、`binder_prompt` 等，以及 4 个 critic 的 per-model 分数和均值）。当 `scoring.save_pae=true` 或 `save_structure=true` 时保存对应 PAE `.npz` 与结构 `.cif`。

#### (3) `refine`：局部精修已有候选

输入格式（官方 `examples/refine/IL7R.json` 原样，注意 `binder` 是单对象）：

```json
{
  "target": {
    "A": {
      "type": "protein",
      "sequence": "ESGYAQNGDLEDAELDDYSFSCYSQLEVNGSQHSLTCAFEDPDVNITNLEFEICGALVEVKCLNFRKLQEIYFIETKKFLLIGKSNICVKVGEKSLTCKKIDLTTIVKPEAPFDLSVVYREGANDFVVTFNTSHLQKKYVKVLMHDVAYRQEKDENKWTHVNLSSTKLTLLQRKLQPAAMYEIKVRSIPDHYFKGFWSEWSPSYYFRTPEINNSSGEMD"
    }
  },
  "binder": {
    "framework": "Isecarosmab",
    "sequence": "DVQLVESGGGVVQPGGSLRLSCAASGRTVSSYAMGWFRQAPGKEREFVAGISRSAERTYYVDSLKGRFTISRDNSKNTVYLQMNSLRPEDTALYYCAADLDPNRIFSREEYAYWGQGTLVTVSS",
    "prompt": "DVQLVESGGGVVQPGGSLRLSCAAS########MGWFRQAPGKEREFVAG########YYVDSLKGRFTISRDNSKNTVYLQMNSLRPEDTALYYC#################WGQGTLVTVSS"
  }
}
```
- 注意 `refine` 输入的 `"sequence"` 给的是完整起始序列，`"prompt"` 中写 `#` 的位置就是允许改动的位置（**同时也是计算 `cdr_iptm` 的位置**，代码 docstring 建议 mark all CDRs）。若只想精修 CDR3，就只把 CDR3 段换成 `#`、CDR1/2 保留原字母——此时 `cdr_iptm` 就只在这几个标记位点上计算。

```bash
# 默认每个输入产 n_fork=4 条分支变体
python -m promera2 refine input=examples/refine/IL7R.json output=refined sampling.num_designs=3

# 保守精修（已经高分的设计，少改几个残基；官方 YAML 头部推荐参数）
python -m promera2 refine input=examples/refine/IL7R.json output=refined_gentle \
  design.steps=40 refine.temperature.max=0.7 refine.temperature.start=apex refine.logit.one_hot_init_scale=2.0
```
输出位于 `refined/<input>/sample<i>/branch<b>/design.json`。

#### (4) `score`：给外部候选序列打分（不重新设计）

输入格式（官方 `examples/score/IL7R.json` 原样，`binders` 是字典，可一次放多条外部候选统一打分；**想拿 `cdr_iptm`/`cdr_ipsae` 必须在 `prompt` 里用 `#` 标出 CDR**，只写裸 `sequence` 则只返回全界面指标）：

```json
{
  "target": {
    "A": {
      "type": "protein",
      "sequence": "ESGYAQNGDLEDAELDDYSFSCYSQLEVNGSQHSLTCAFEDPDVNITNLEFEICGALVEVKCLNFRKLQEIYFIETKKFLLIGKSNICVKVGEKSLTCKKIDLTTIVKPEAPFDLSVVYREGANDFVVTFNTSHLQKKYVKVLMHDVAYRQEKDENKWTHVNLSSTKLTLLQRKLQPAAMYEIKVRSIPDHYFKGFWSEWSPSYYFRTPEINNSSGEMD"
    }
  },
  "binders": {
    "Isecarosmab": {
      "framework": "Isecarosmab",
      "sequence": "DVQLVESGGGVVQPGGSLRLSCAASGRTVSSYAMGWFRQAPGKEREFVAGISRSAERTYYVDSLKGRFTISRDNSKNTVYLQMNSLRPEDTALYYCAADLDPNRIFSREEYAYWGQGTLVTVSS",
      "prompt": "DVQLVESGGGVVQPGGSLRLSCAAS########MGWFRQAPGKEREFVAG########YYVDSLKGRFTISRDNSKNTVYLQMNSLRPEDTALYYC#################WGQGTLVTVSS"
    }
  }
}
```

```bash
python -m promera2 score input=examples/score/ output=scores
# 输出在 scores/<target>/<binder>/score.json，含 4 critic 分数及均值
```

#### (5) 多样性前沿面板选择（`scripts/select_diverse.py`）

```bash
# 1. 汇总候选，计算靶标暴露面，筛出 4 个 critic 表位一致的候选池
python scripts/select_diverse.py prepare campaign/candidates \
  --target examples/targets/IL7R.json --target-structure-dir examples/targets --out campaign/pool.csv

# 2. CDR 序列预聚类 + 构建质量-表位 Vendi 前沿（k=128）
python scripts/select_diverse.py frontier campaign/pool.csv --k 128 --out-prefix campaign/final

# 3. 自动挑选最终面板（默认 mean CDR-ipTM ≥ max(top-128 mean − 0.05, 0.85)，可加 --drop 0.01 逼近论文 Diverse 24）
python scripts/select_diverse.py pick --frontier campaign/final_frontier.csv \
  --sets campaign/final_sets.json --out campaign/selection
```

### 6.4 自定义框架池与 VNAR 迁移建议（针对本团队场景）

**自定义框架池 CSV**：通过 `sampling.framework_pool=/path/to/custom.csv` 传入自定义 CSV（不需要改代码）。CSV 格式硬要求（`load_frameworks` 代码核实）：
- 列名必须为：`name,sequence,cdrh1_len,cdrh2_len,cdrh3_len`；
- `sequence` 中**必须同时包含 `<cdrh1>`、`<cdrh2>`、`<cdrh3>` 三个占位标签**（缺任意一个直接 `ValueError`）；
- 展开规则：`<cdrhX>` 被替换为 `cdrhX_len` 个 `#`，其余字符为框架固定残基；展开后的字符串只允许 20 个大写标准氨基酸和 `#`。提示：若想锁定某个 CDR 不让它动，可以保留占位标签但把对应长度设为 `0`（替换成空字符串，等效于该 CDR 完全固定）；**行顺序会影响按随机种子抽样框架的可复现性**（docstring 原话：行序是设计记录的一部分）。

**把 VHH 经验迁移到鲨鱼 VNAR（团队核心关切）的机会与风险**：
- **可行路径**（【推断】，工程上可直接做，但无官方实验背书）：
  1. 用 IMGT 或 Kabat/Chothia 编号对 VNAR 序列比对，把保守的 FR1–FR4 骨架残基写进 `sequence` 非占位区，把 VNAR 的 CDR1、CDR2、HV4/CDR3 区写入 `<cdrh1>`、`<cdrh2>`、`<cdrh3>` 并按目标长度填 `len`（注意 VNAR 常被研究的成熟互补位主要是 CDR1+CDR3，CDR2 常较短或呈特殊环——用上面说的 `cdrh2_len=0` 技巧可以灵活冻结不需要改的区段，或者全部放开做全互补位设计）；
  2. 以已知 VNAR 正构骨架（或天然 VNAR 序列）作为起始框架，**优先走 `refine`（局部改造现有 VNAR 结合面）而不是从近乎均匀分布做完全 de novo `design`**——因为 refine 初始 logits 从给定序列出发、`one_hot_init_scale=0.8` 锚定在自然序列附近，对偏离训练分布的 VNAR 框架更稳健。
- **四大风险（必须在实验设计前正视）**：
  1. **训练分布是人类 VHH 与通用蛋白复合物**：模型 trunk 与 ESM-C 从未针对软骨鱼 VNAR 特有的框架拓扑（如 FR2 区非典型保守氨基酸替代、较早形成框架内二硫键的 Cys 位置、H1/H3 长度分布差异）做专门监督。4 个 critic 都是人类 VHH 友好的打分器，可能对 VNAR 的分数校准偏移（表现为系统性偏高或偏低、与湿实验相关性下降）。→ **上湿实验前必须先用已知有 SPR/BLI 数据的 VNAR 阳性/阴性对照跑 `score` 做本地校准曲线（测 AUROC / AP，而不是只看平均 ipTM）**。
  2. **`allow_cysteine: false` 默认值会抹掉 Cys**：VNAR 框架内/互补位间的二硫键对热稳定性至关重要（很多 VNAR 的 CDR3 含 Canonical Cys 参与二硫键锁定）。在 VNAR 上设计时必须显式设 **`design.allow_cysteine=true`**，并对输出序列检查框架原有二硫键配对 Cys 是否被改动（`prompt` 中锁定不动）以及新引入游离 Cys 的位置（避免新游离 Cys 引起错配或聚集）。
  3. **打分只用蛋白靶标、不控 developability**：模型不会自动避开 VNAR 常见的贴壁/聚集倾向、极端疏水补丁或糖基化/脱酰胺 liability；README campaign 第 5 步专门提醒「订购前注释序列 liabilities（如氧化、脱酰胺、异构化 motif）」——这一步在 CLI 里不是自动 veto，需要人工或用 ANARCII/NetMHC/在线 liability 工具补充脚本过滤。
  4. **镜像过滤依赖原生父代框架 Cα 坐标**：要对 VNAR 开启 `scoring.mirror_filter.policy=trunk`（强烈建议开），必须先提供靶标参考 CIF 和该 VNAR 父代框架的 CIF（`binder.framework` 与 `--framework-structure-dir`），并确保 `structure_chain_map` 把链名对应好、CIF 序列与输入序列完全一致（`scan_hotspots` 中代码会严格校验 `chain.seq != spec["target"][name]["sequence"]` 不一致即报错）。没有晶体/冷冻电镜结构时可用 AF3/Mol-1 先折叠 VNAR 单体作为父代参考，但要意识到参考构象误差会传导给 MirrorScore。

### 6.5 关键参数调优速查表

| 参数（YAML 路径） | 默认值 | 调整方向与依据 |
| ---- | ---- | ---- |
| `design.objective` | `cdr_iptm` | 默认只优化全部 `#` 位点与靶标的 `interface_iptm`（`max_i` 聚合）；若想偏整体 paratope 对齐可切 `iptm`（全 binder），但全界面 ipTM 更易忽略 CDR 质量，作者内部消融选 `cdr_iptm` |
| `design.strategy` | `probs` | 官方主推，直接优化概率避免 logits 尺度问题；只有想做 logit 归一化梯度对比时改 `logit` |
| `design.steps` / `design.recycling_steps` | `150` / `1` | 增大 `recycling_steps` 会显著涨显存与时间且**梯度只传最后一轮 recycle**（代码限制），官方默认 1 是速度与效果的平衡选择，不建议盲改大 |
| `design.lm_dropout` | `0.5` | 作用于 ESM-C pair 特征 dropout（仅优化步）；调低（如 0.2）减少搜索噪声但更容易过拟合单个 ckpt 偏好，论文消融把 LM dropout 列为从 9.0% → 9.8% 的小幅正贡献项（OpenDDE ipTM>0.9 比例） |
| `design.checkpoints` | `50k, 54k` | 设计时随机二选一切换；若自定义加入其他 checkpoint 做切换，需确保它们是适合反传生成的同系列 checkpoint，而非只为打分挑的 critic（分工不同） |
| `scoring.checkpoints` | 4 个 heroes（a40k, b40k, a52k, c40k） | 四模型 consensus 是论文核心稳定性来源；砍成单模型会增大过拟合某个头打分的风险，除非做大规模粗筛且用外部 refold 二次复核 |
| `design.allow_cysteine` | `false` | 避免设计出游离 Cys（改善成药性/减少聚集）；做含保守 Cys 依赖的 VNAR 或需要二硫键锁定时必须改为 `true` 并加后处理检查 |
| `epitope.mode` / `epitope.weight` | `hotspot_restricted` / `0.0` | 不给表位时默认不动即可（`weight=0` 不加任何表位项）；给表位时推荐先用 `hotspot_restricted`（只对 hotspots 算 CDR-ipTM，`weight` 保持 0），或显式 `contact_ce` + `epitope.weight=0.5`（APJ 初始轮即用 contact loss `w=0.5`） |
| `refine.temperature.max` / `one_hot_init_scale` | `1.15` / `0.8` | 初值 0.8 让序列离起点更远；如果只想微调几个残基不破坏已有骨架姿态，降到 `2.0`（logit 模式下把 logits 拉尖）并把 `max` 降到 `0.7`、`steps` 降到 40 |
| `mirror_filter.policy` | `none` | **强烈建议在正式 campaign 中开 `trunk`**（免扩散、只读原生参考 Cα + critic 接触图，成本极低）；`diffusion` 政策每候选要 4 critic × 5 = 20 个扩散样本，成本高，适合留作最终前 100–200 名的终审 |

---

## 7. 疑问与讨论

> 本节问题围绕本次学习整理与团队既有讨论线索（推理时优化、全原子表示、VNAR 设计）整理，答案均基于上文核实的代码/论文事实。

- **Q1：Promera-2 的「生成」到底是什么？为什么它开源 6 个权重却能在纳米抗体设计上打赢一堆扩散设计模型？**
  - **A**：它的「设计」不是生成结构再配序列，而是**直接优化序列**——在固定框架下让 CDR 氨基酸概率经过冻结的共折叠模型主干后，预测出更小的界面 PAE（更高的 CDR-ipTM）。结构扩散（`structure_module`）只在预测复合物结构（`fold`）或做结构级镜像审计时才跑。它效果好的来源按作者归因（Discussion）主要有二：① 优化的就是与真实 binder 区分度更强的置信度指标（trunk PAE 导出的 CDR-ipTM），而不是受架构限制退而求其次的代理项（如纯 distogram 接触）；② 把算力花在**基于起始序列的局部精修（refine）**和**四 critic 共识 + 表位共识 + 镜像过滤**上，避免了独立盲采样的边际收益递减与单模型打分被「刷分」。BenchBench 的外部对照（无表位、统一框架、同预算、同 CRO）让这一优势比常见的自选靶小样本对比可信得多。

- **Q2：它的训练数据「自蒸馏 16.1M」会不会导致模型学了 OpenFold3 的偏见？合成界面增广又是怎么回事？**
  - **A**：16.1M OF3 单体提供了远超实验 PDB 数量级的序列–单链折叠监督，这是当代共折叠模型的主流做法（一代 Promera 用的是 AF2/ColabFold 来源的约 4.48M 单体，二代换成 OF3 并扩到 16.1M）。代价是模型对单体折叠的先验会部分继承 OF3 的风格与分布（【推断】，论文未单独拆解 OF3 偏置消融）。作者针对「自蒸馏 + 共进化信号依赖」做的关键补丁是**合成界面增广**：在 50% 的 MGnify 样本里，在 crop 内 20%–80% 位置切一刀，把一侧的非 query MSA 行打乱，只破坏跨边界的共进化配对而保持结构与 ESM-C 输入不变，同时对跨界面的残基对给 **5 倍 distogram 损失权重**。这迫使模型学习「在没有共进化证据时，纯靠序列/化学与结构上下文判断蛋白–蛋白界面」——本质上是在模拟设计 VHH 与靶标结合时缺乏天然共进化历史的真实处境（设计出来的新 VHH 与靶蛋白在进化树上根本不相干，天然 PDB 训练集里全是共同进化或有宿主背景的真实复合物，反而让模型过度依赖 MSA 共进化，这就是设计型 co-folding 面临的核心分布偏移）。这个洞察非常深刻，值得写进综述。

- **Q3：为什么默认把 argmax 硬序列喂给 ESM-C 和 MSA，却把软概率喂给残基嵌入？这样反传不会断吗？**
  - **A**：梯度路径是**刻意收窄、只留一条干净主路**：梯度只从 `restype_soft`（连续概率，无离散跳变）→ `InputEmbedder`（标准残基原子嵌入已被 `is_std` 清零，避免不可微的原子特征泄漏）→ Pairformer trunk → 最后一轮 recycling → trunk PAE 头（绕过 `detach`）→ `1 - CDR-ipTM`。而 ESM-C 6B（80 层）和 MSA query 行拿到的是**不带梯度的 `argmax` 离散序列**——它们扮演的是「告诉网络当前序列大概是什么」的上下文锚点，每步重算一次（相当于交替做硬序列离散化与软概率精修）。作者系统测试了 12 种软/硬/掩码组合，证明 **ESM-C=argmax + MSA=argmax + 残基=soft** 的「混合输入」在正交 OpenDDE 打分上质量与多样性最好（Fig 1D），而且绕过了对冻结 6B 语言模型做全链路高阶/深层反传的显存爆炸与梯度不稳定（【推断】后两点是基于工程结构的解释，论文直接给出的是 12 组合消融结果）。

- **Q4：CDR-ipTM 名字听起来就是 AF3 的 ipTM，为什么代码里有两个不同的 ipTM 函数？**
  - **A**：这是读代码才发现的细节。`score.json` 里的 `"iptm"` 字段走的是从 Boltz 移植过来的 `compute_agg_confidence`（标准 AF3 风格的复合物/链对 ipTM 计算）；而 `cdr_iptm`（以及 `design` 的优化目标）走的是 `promera2/inference/metrics.py` 中自定义的 `interface_iptm`：① 允许指定任意两组 token 集合（CDR 掩码 `mutable` vs 靶标蛋白或 `hotspots`）；② 64 个 PAE bin（中心 0.25–31.75 Å）算期望 TM 贡献后，对组内 `j` 求均值再**对组内 `i` 取最大值**（单锚点可取最大值聚合），并且 `d0` 的分母参数用的是**全复合物非填充 token 数** `max(N_tok, 19)` 而不是两组大小。这意味着它的数值和 Boltz/OpenDDE/AF3 报告里的 `ipTM` **不完全同尺**，不能直接把 Promera-2 的 `cdr_iptm` 0.9 和其他论文 AF3 ipTM 0.9 画等号。比较时必须看公式或统一用外部 oracle（如 Mol-1 / OpenDDE ipTM）重算。

- **Q5：既然 trunk PAE 能反传优化，为什么还会出现「镜像结构」且分数高达 0.934？**
  - **A**：根本原因在于**手性/定向对称性信息在 pair–距离层面的部分缺失**：trunk 不看三维坐标，distogram 与 PAE 的本质都是距离/对齐误差分布，而三维笛卡尔距离在镜像反射下严格不变。当反传优化只把序列往「产生高置信 PAE 接触模式」的方向推时，它无法从纯距离统计里分辨界面朝向对应的是真实 L-型链折叠还是镜像折叠拓扑，就会收敛到「几何上满足接触距离、但立体手性不对」的解——作者观察到个别链折成镜像（氨基酸仍 L 型、链构象翻转），扩散模块在真实三维坐标空间采样时才把镜像暴露出来。作者的应对是「外部手性参考锚点 + 双规则过滤」：用原生 parent 框架和靶标的真实 Cα 坐标做 det=±1 的 Kabsch 对比（trunk 免扩散快筛）以及骨架 `ϕ` 正负比例检验（扩散慢筛）。实证上 diffusion 标记的 58 个镜像可疑设计 **0 个结合**——证明这绝不是玄学后处理，而是真实有效的反 Goodhart 防线。

- **Q6：论文说「机制存在」之外，Promera-2 有没有证明「增加推理计算量能持续提高设计质量」？**
  - **A**：要分两层回答：
    1. **在代理指标（CDR-ipTM）层面，有正面证据**：固定预算对比（64 h 初始 design 后再加 64 h）显示，把后一半算力花在 refine 前沿候选上比继续重采样能把 top-128 平均 CDR-ipTM 多推高 **+0.011–0.023（对继续 design 仅 +0.005–0.014）**，且在低分种子（0.7–0.8）上单次 refine 中位就能提升 +0.11–0.13。
    2. **在真实湿实验命中率层面，证据仍是不完全的**：① 增益随初始分数升高迅速收敛到约 0（CDR-ipTM >0.9 的种子 refine 中位只涨约 0.01）；② 湿实验只测了最终选出的两个 24 面板，没有测不同 GPU 预算下的 SPR 命中率曲线；③ 高分段 CDR-ipTM 分辨率很粗糙（Diverse 24 掉分仅 0.01，binder 却从 55 掉到 33；跨靶点面板均分预测成功率能力差），且不同方法在 Mol-1 ipTM >0.95 最高箱的真实结合率从 30% 到 73% 差异巨大。所以准确的表述是：**Promera-2 证明了「把推理预算从全局重采样重分配到基于可微置信面的局部精修，能在代理置信面上获得比盲目堆采样更高的回报」，但代理分继续涨不保证湿实验命中率同步线性增长**。

- **Q7：为什么第三方常引用 Promera-2 是 13.3%（14/16），论文却写 13.5%（15/17）？到底哪个对？**
  - **A**：都对，只是快照不同。**13.3%（51/384，14/16）** 来自 Benchling 2026-12-10 官方博客的 16 靶、7 方法早期汇总（Toolome 榜单沿用）；**13.5%（55/408，15/17）** 来自 bioRxiv 正式 BenchBench 预印本（posted 12-18）与 Promera-2 论文（posted 12-28）的正式分析（设计 20 靶 → 因 GenScript 观察到 ICAM-1、ST2、IL-6 非特异吸附而剔除这 3 靶 → 剩 17 靶；正式表格报告 6 个模型，RFD4-Proteina 的 408 个设计上机了但因偏离原协议未入表）。写综述时推荐引用 **bioRxiv 正式预印本的 17 靶口径（13.5%、15/17）**，同时在脚注注明 12-10 博客快照为 13.3%、14/16。另外别忽略：BindCraft2 的单设计命中率（13.8%，56/405）其实略高于 Promera-2（13.5%），Promera-2 的第一名是「**靶点覆盖广度**」（15/17 vs BindCraft2 12/17），而不是单发命中率。并且这组数字的分母还保留了早期未前置过滤的少量 mirror designs。

- **Q8：Promera-2 能不能直接拿来给鲨鱼 VNAR 做设计？最应该注意什么？**
  - **A**：代码接口上可以直接跑（改框架 CSV 的 `prompt` `#` 位置或给 `refine` 传 VNAR 序列 + 标记 `#`），但必须牢记三个未经官方验证的前提：① 设计/critic 全部只按 **VHH（骆驼科）**对单链蛋白靶标开发与测试，官方 README 明确声明其他配置正确性不保证；VNAR 框架拓扑与 CDR 特征和人源化/天然 VHH 有差异，critic 分数校准可能偏移。② 默认 **`allow_cysteine: false`** 会禁止生成任何新 Cys，而 VNAR 常依赖额外框架二硫键稳定——做 VNAR 要检查这个参数并锁定骨架保守 Cys。③ 模型不做成药性/聚集控制，对 VNAR 高分候选的聚集倾向与热稳定性没有保证。建议路线：先拿团队**已有湿实验数据的 VNAR binder 与非 binder** 用 `score` 画校准曲线验证 4-critic 排序对 VNAR 是否有效，再从阳性 VNAR 出发做 `refine` 局部亲和成熟 + trunk mirror 过滤 + 外部共折叠（Mol-1 / OpenDDE / Boltz）交叉复核，最后小批量 BLI/SPR 湿实验验证（这正是本仓库专题 04 强调的「先例复用先做小规模命中确认」原则）。

---

## 8. 学习心得

- **「训练模型适配反传」比「拿现成模型硬做反传」更值得借鉴**。TorchCraft 类方法冻结 AF3 做设计，受到 AF3 权重许可、缺乏适配软输入训练、以及原 ipTM 头为预测而非优化设计的多重限制。Promera-2 从训练端就铺好了三件事：① 训练时 5% 链做 Dirichlet 软残基分布替换、同时给 ESM-C `<mask>` 和 MSA `X`/gap，让 trunk 对软输入/缺失上下文抗噪；② 标准残基在 `InputEmbedder` 中显式清零原子嵌入（`is_std` 掩码），彻底堵死软 one-hot 反传中的原子特征离散梯度泄漏；③ 单独在冻结主干 EMA 权重上训练一对 PAE 头（3k 步、batch 128、5 样本/例），其中一个 trunk PAE 头专门服务免扩散打分与反传优化。这一套组合拳是把「共折叠模型」改造成「反传设计引擎」的完整工程范式。
- **主干做减法换来了速度和确定性，但把立体化学的负担甩给了后处理**。48 层 Pairformer 只保留三角乘法 + transition（无 token attention、无 pair attention、无 triangle attention）、4 层 MSA 只保留 PairWeightedAveraging 与 OuterProductMean（无 MSA 行列注意力），把非 ESMC 参数压到 **236.69M**。而其中平时不跑的扩散头占 **139.21M**、仅 `fold` 用的 sample PAE 头占 **6.33M**——**优化和打分真正前向跑的主干 + trunk PAE + distogram 头精确合计只有 91,143,521（91.14M）参数**（MSA 7.80M + Pairformer 75.62M + trunk PAE 6.32M + distogram/嵌入/z_init 等约 1.39M）！也就是说真正在反传循环里运转的是一个约 91M 参数的无坐标注意力 Pairformer 主干（外加冻结的 ESM-C 6B 作为外置特征提取器）。这用极小的可微主干撬动了 6B 语言模型的序列先验，架构性价比非常高。主干只剩三角乘法与距离分布，计算快、对同一序列完全确定（不像扩散 PAE 每次采样结果都变），但也因此把大量计算负担留给了外部的「mirror 检测 + 多 checkpoint 一致性 + 表位共识」约束。这再次印证我们在全原子解题四路线分析中的核心结论：**模型输出的几何/置信表征越抽象或越对称不变，越需要在生成端或筛选端显式补上物理与几何不变量（在这里就是手性与定向性）**。
- **「多 checkpoint 自集成」与「跨家族外部复核」要配合使用，不要混为一谈**。Promera-2 的 4 个 critic 全是同一个架构、同一个训练方案、甚至一半来自同一个 run 的 checkpoint——它们之间共享大量系统偏差（比如都对某类疏水接触高估 ipTM，或者共享镜像伪高置信盲区）。论文自己的数据也证明自家 quartet 不是万能 oracle：Diverse 24 掉分 0.01 命中率腰斩，回顾性筛选在 SAbDab 2025 上输给 OpenDDE-v2 和 Mol-1。作者真正在 APJ 战役和 Figure 1E 里做对的一件事是：**用异构家族的外部模型（OpenDDE、Mol-1、ESMFold2、Boltz-2）做独立裁判**。这对我们团队的启示非常直接：以后无论用哪个共折叠模型反传做设计，内环优化可以用它自家的快打分头，但最终候选清单一定要过至少 2 个不同架构家族的 refold（例如 Mol-1 + Boltz/OpenDDE 系列）+ 物理能量/界面检查，并且承认跨 CRO 重复性本身就有噪声（BenchBench 实测 PD-L1 跨 CRO `r = 0.51`、17 个 binder call 复现 14 个）。
- **结果解读的「三对齐」在 Promera-2 身上体现得淋漓尽致**：对齐**切点/数据泄漏**（训练 ≤2023-12-31，共折叠测 2025 年 203 复合物很干净；但 BenchBench 靶抗原本身大多在训练 PDB 中存在，测的是新结合序列而非未知折叠）、对齐**靶点集与方法集口径**（20 设计 → 17 SPR → 16 早期快照 → 纳入 6 模型 vs 上机 7 模型，2,445 vs 2,685 vs 2,853 的设计总数差每一例都能算清）、对齐**评分者与预算分母**（Germinal 的 Counted 3.3% vs All tested 1.2%，带不带 mirror designs 进分母，用自家 4 critic 打分 vs Mol-1/OpenDDE 正交打分，in silico CDR-ipTM 缩放曲线 vs 真正没测的 SPR 缩放曲线）。这些核查没有推翻作者的结果——55/408 和 15/17 在正式口径下真实且令人印象深刻——但让引用它的位置准确、可辩护。
- **VNAR 迁移的实操优先级**：先验证 critic 在 VNAR 上的判别力（用已知 BLI/SPR 数据测 AP/AUROC），再谈大规模生成；从阳性 VNAR 做 `refine`（可设 `allow_cysteine=true`、锁保守 Cys、保守温度）通常比从均匀分布从零 `design` 人类风格框架更贴近 VNAR 物理化学现实。

---

## 9. 参考资料

1. **Promera-2 代码仓**：[`https://github.com/DivergenceLabs/promera2`](https://github.com/DivergenceLabs/promera2)（核查基线 commit `7fecf765503c79498aa2259f65cb3393f199bb66`，2026-12-23）。
   - 模型定义与配置：`promera2/model/model.py`、`trunk.py`、`esmc.py`、`diffusion.py`、`confidence.py`、`transformers.py`、`encoders.py`、`metrics` 对应 `promera2/inference/metrics.py`，`promera2/model/config.yaml`。
   - 推理任务与参数：`promera2/inference/cofolding.py` / `cofolding.yaml`、`nanobody_design.py` / `.yaml`、`nanobody_refine.py` / `.yaml`、`nanobody_score.py` / `.yaml`、`confidence.py`。
   - 权重加载与 checkpoint 映射：`promera2/utils/load_weights.py`（`CHECKPOINTS` 字典）、`promera2/utils/esmc_weights.py`（`biohub/ESMC-6B` revision `af1602ba…09e4`）、`promera2/utils/diversity/`、`scripts/select_diverse.py`、`scripts/plan_refinement_round.py`、`scripts/download_esmc.py`。
   - 编排与工程技能：`.agents/skills/design-campaign/SKILL.md`、`.agents/skills/modal-runner/SKILL.md`、`.agents/skills/slurm-runner/SKILL.md`；`NOTICE`（第三方代码来源与许可声明）、`pyproject.toml`（`override-dependencies` 说明）。
2. **Promera-2 预印本**：Jing, B., Erives, E., Ismoldayeva, A., & Sledzieski, S. *Promera-2: few-shot antibody design with an open-source generative model*. bioRxiv (2026), doi: [`10.64898/2026.12.23.776524`](https://doi.org/10.64898/2026.12.23.776524)（v1 posted 2026-12-28，PDF 35 页）。
   - 重点章节索引（已按 PDF 物理页码/页脚逐页核对）：§2（Optimizing a backpropagation-based design protocol，trunk PAE、12 编码消融、checkpoint switch/LM drop/ipTM 消融、heroes quartet 选择，Fig 1 与正文，p.3–4）；§2 后半（Inference-time scaling with backpropagation-based sequence refinement，Fig 2，p.4–5）与 Population-level refinement improves quality-diversity tradeoffs（p.5）；§3（Few-shot design campaigns against diverse therapeutic targets，17 靶 Top 24 / Diverse 24、Vendi 与校准曲线，正文 p.6、Fig 3 p.7、表位覆盖图 p.8）；APJ GPCR 功能设计（正文结果 p.8，Fig 5 与图注 p.9）；Discussion（含 limitations，p.9）；附录 A（A Architecture and training：A.1 架构、A.2 训练开头 p.13；验证集、distogram 链间 5× 加权、合成界面增广、Table 1 训练阶段、Dirichlet 残基身份增广、置信头训练 p.14；Training runs 三个独立 run p.15）；附录 B（B VHH Design：B.1 design/refine 算法 p.15–16；B.2 population refinement / Vendi / `Pick` 规则，其中 Algorithm 5 在 p.20，B.2 跨 p.16–20；B.3 表位条件 p.20–22；B.4 Mirror designs 与 Algorithm 8 p.22–23）；附录 C（C.5 662 设计镜像审计与 Fig 12 混淆矩阵 p.29）；附录 D（APJ 设计/筛选/表达/cAMP 方法全流程 p.30–31）；附录 E（E In silico results：E.1 In silico design benchmark 与 Table 2 p.31–33；E.2 Binder filtering benchmark p.34–35，其中 Table 3 在 p.34，Tables 4 与 5 及 Fig 15 在 p.35）。
3. **模型权重**：Hugging Face [`bjing-div/promera-2`](https://huggingface.co/bjing-div/promera-2)（6 个 checkpoint：`promera2_design_50k`、`promera2_design_54k`、`promera2_score_a40k`、`promera2_score_b40k`、`promera2_score_a52k`、`promera2_score_c40k`）；依赖语言模型：[`biohub/ESMC-6B`](https://huggingface.co/biohub/ESMC-6B)（MIT，附 `THIRD_PARTY_NOTICE.md`）。
4. **BenchBench 预印本**：Sledzieski, S., Ismoldayeva, A., Robertson, N., Erives, E., Larus-Stone, N., Singhal, A., & Jing, B. *A Large-Scale Experimental Benchmark of Open-Source Generative Antibody Design Methods*. bioRxiv (2026), doi: [`10.64898/2026.12.17.774732`](https://doi.org/10.64898/2026.12.17.774732)（v1 posted 2026-12-18，PDF 51 页）。重点位置（已逐页核对页脚页码）：Results 方法总述与 Table 1（各方法生成方式、Filters、Ranking score、RFD4-Proteina 不报告原因说明、17 靶名单与回填规则，p.3–4）；正文 Mol-1 独立 ipTM 校准分析（Fig 4 相关正文，AUROC 0.80、>0.95 箱 44.1% vs 73%/39%/30%、Spearman ρ=−0.16、方法均值相关 r=0.78 p=0.07 / r=0.92 p=0.0082，p.8）；Methods Targets / Table 2（20 靶 UniProt/跨度/长度/vendor、AF-DB 裁剪 pLDDT>85 统计与 ICAM-1/ST2/IL-6 非特异吸附剔除说明，p.15）；Frameworks（Thera-SAbDab 15 框架，p.15–16）；Methods 各方法运行细节（Germinal/mBER/Promera-2 段 p.18；RFD4-Proteina 四项协议偏离与 45.9 Å scRMSD 中位数、Mol-1 scoring 参数（1 seed, 5 扩散样本, 20 recycles, 200 步）p.19）；`2,853 assayed designs`（含 RFD4-Proteina 上机总数，p.20）；Selection criteria 与 Table 4（逐靶 binder RU cutoff 与 high-confidence RU cutoff，178 binder = 102 high-conf + 76 below-high，p.21）；附录 A.2 `Designs counted` 与 Table A1（17 靶 6 方法 Counted / All tested 逐靶 binder 表、Germinal Protenix-v1 ipTM > 0.74 口径定义，p.27）、Figure A5（Counted 子集逐靶 binder 与 Germinal 低于 75% 预算红框，p.27）、Table A2（p.29）、Table C6（Promera-2 完整超参表，p.46）。
5. **BenchBench 官方仓库与早期博客/榜单**：
   - Benchling 博客（Nicholas Larus-Stone，2026-12-10）：[Can AI design nanobodies?](https://www.benchling.com/blog/can-ai-design-nanobodies)（16 靶、7 方法、2,685 设计、51/384 vs 55/381、PD-L1 跨 CRO 144 共享设计 r=0.51 与 14/17 复现）。
   - GitHub：[`Benchling-Labs/benchbench-nanobodydesign`](https://github.com/Benchling-Labs/benchbench-nanobodydesign)（Apache-2.0；含各方法运行脚本、靶点 JSON、panel 序列与 sensorgrams；HF 数据集 `benchling/benchbench-nanobodydesign`）；交互榜单 [`benchling.com/benchbench/nanobodydesign`](https://www.benchling.com/benchbench/nanobodydesign)。
   - Toolome 汇总榜单（2026-12-20 更新）：[BenchBench nanobody design (wet lab) leaderboard](https://toolome.bio/leaderboards/benchbench-nanobodydesign/)（逐字收录早期快照 A 的 16 靶 7 方法表）。
6. **一代 Promera 与底层依赖**：
   - Jing, B., Bafna, M., Diaz, D.J., Klivans, A.R., & Berger, B. *Promera: a unified model for biomolecular structure prediction, filtering, and design*. bioRxiv (2026), doi: [`10.64898/2026.06.07.729267`](https://doi.org/10.64898/2026.06.07.729267)（附录 A：Boltz-1 派生架构五项修改与 1.13M Mgnify + 3.35M AFDB 自蒸馏 50/35/15 配比、80k/20k/20k 三阶段训练）；代码 [`bjing2016/promera`](https://github.com/bjing2016/promera)（MIT，权重 `bjing-mit/promera`）。
   - `tinyprot` 库：[`bjing2016/tinyprot`](https://github.com/bjing2016/tinyprot)（锁定 commit `631f8b9a3993d17fd9d35a1384728d466e82af20`；`tokenize.py` 的 `AF3Tokenizer`、`feature.py` 的 34 词表与特征处理、`mmseqs2.py`、`crop.py`）。
   - ESMFold2 / ESMC 上游代码与许可：[`Biohub/esm`](https://github.com/Biohub/esm)（`esm==3.4.1.post1`，`esm/models/esmc.py` 的 `EsmcModel` 与 `esm/models/esmfold2/layers.py`）；ESMC 许可说明页 [`docs.biohub.ai/models/esmc`](https://docs.biohub.ai/models/esmc)。
   - 相关正交评估/筛选模型：Mol-1（见本仓库 [模型篇章/Mol-1](../Mol-1/README.md)）、OpenDDE / OpenDDE-v2、Boltz-2、BindCraft2、ESMFold2、SolubleMPNN。

### 本仓库内部相关篇章

- [全原子模型解题思路归类分析](../../联合分析/全原子模型解题思路归类分析.md)（路线 ①「全原子直出 + 置信度排序」与反传设计分支的对照参考；注意 Promera-2 的结构预测属于路线 ① 的变体，但其设计属于**序列空间反传优化**而非坐标扩散）
- [推理时优化机制对比（AnewOmni × RFD4-Proteina）](../../联合分析/推理时优化机制对比-AnewOmni与RFD4-Proteina.md)（「机制存在 vs 计算缩放实证」框架；本篇 §5.4 为该框架新增了一个「固定预算重分配 refine 优于继续 design」的正面对照案例）
- [模型篇章/AlphaFold3](../AlphaFold3/README.md)、[模型篇章/AnewOmni](../AnewOmni/README.md)、[模型篇章/Pallatom2](../Pallatom2/README.md)、[模型篇章/Proteina](../Proteina/README.md)
- 专题：[01 全原子表示与生成范式](../../专题/01_全原子表示与生成范式.md)、[02 训练数据构成与切分](../../专题/02_训练数据构成与切分.md)、[03 评测体系与可复现性](../../专题/03_评测体系与可复现性.md)、[04 抗体与 VNAR 可迁移点](../../专题/04_抗体与VNAR可迁移点.md)
