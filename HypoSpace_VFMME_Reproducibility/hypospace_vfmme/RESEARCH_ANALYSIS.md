# VF-MME: Structure-Conditioned Hypothesis Discovery with Validity-Filtered Missing-Mass Estimation

## 基于 HypoSpace 的训练外推理优化：理论、实验与研究分析

**对应工程版本：V2.2 frozen standard｜模型：DeepSeek Flash｜结果：2026-11 原始在线实验及离线审计**

> **证据边界。** 本文依据交付工程中的 `scheduler.py`、`official.py`、`run_api.py`、`stopping.py`、`serial_metrics.py`、`calibrate.py` 与用户实际上传的 `validation_standard.zip`、官方 Boolean 源码和离线审计结果编写。所有表中实验数据来自已完成实验；公式对应真实实现，未将设计中尚未实现的机制写成既有成果。原始报告仍为 `PROVISIONAL_SCORING_REVIEW_REQUIRED`。本文为研究分析与写作底稿，不是已发表论文。

## 摘要

科学推断通常具有欠定性：同一组观测可能对应多个有效假设。HypoSpace 将 LLM 视为有限假设空间的采样器，发现模型在有效性较高时也可能反复生成相同解释，导致覆盖率塌缩。我们提出一个不更新 LLM 权重的推理阶段框架，将结构条件化生成、全局感知的有效性过滤剩余概率质量估计（Validity-Filtered Missing-Mass Estimation, VF-MME）、自适应预算分配和低收益停止结合。该方法不使用完整答案集合指导生成，通过确定性验证反馈维护跨生成器的有效假设频数，并用池化正则化估计下一次发现新有效结构的概率。

在 DeepSeek Flash 上，我们进行了242组固定预算在线运行（13,344条候选、9,249,274记录 Tokens）以及8类概率分布、640个合成估计场景。Boolean 主任务的 Recovery 从普通采样的22.28%增至29.10%（+6.81百分点，按实例配对95% Bootstrap CI [3.53, 10.46] pp）；Causal DAG 和3D Voxel 测试子集分别从82.50%增至100.00%、从5.93%增至20.74%。在合成场景中，VF-MME 相对 Good-UCB 型估计基线的 MAE 下降19.69%；真实历史记录中的 Brier Score 下降21.47%，但经验 MAE 增加。停止消融的反事实回放表明，在保留91.44%平均 Recovery 的情况下，可能节省44.39% Tokens。对 Boolean 的评分一致性审计发现官方枚举空间与在线验证的 AST 深度规则存在差异；在三种评分口径下，整体方法相对于普通生成的提升均得到支持。

核心结论不是 VF-MME 全面优于 Good-UCB：其独立 Recovery 优势尚未得到统计支持，3D 上点估计还略低。本文的贡献是面向有限多解 LLM 任务的可解释发现概率估计、结构条件搜索、预算与停止分析，以及评分鲁棒性证据。

**关键词：** LLM；Hypothesis Generation；HypoSpace；Missing Mass；Good–Turing；Adaptive Sampling；Inference-Time Optimization；Adaptive Stopping。

---

## 1. 研究问题与原 Benchmark

### 1.1 欠定性与覆盖率塌缩

HypoSpace（Chen et al., ICML 2026）针对同一观测可由多个合理假设解释的情形，评估模型能否覆盖可行假设集合，而非仅返回一个正确答案 [1]。定义观测为 $O$，语法/结构允许的候选集合为 $\mathcal H$，确定性验证器为 $V(h,O)$，canonicalizer 为 $C(h)$。理想情况下：

$$
\mathcal H_O=\{C(h):h\in\mathcal H,\ V(h,O)=1\}.
$$

若 $M=|\mathcal H_O|$，生成 $B$ 次候选，在第 $t$ 步之前已知有效 canonical class 的集合为 $S_{t-1}$。如果 LLM 每次都生成相同正确答案，有效率可以接近1，但 Recovery 可能仅有 $1/M$。

当前实验特别需要区分两个集合：

- $G_O$：官方数据文件枚举并保存的标准答案 canonical classes（仅用于评价）。
- $S_t$：实际在线验证器认可的、截至 $t$ 步已发现的不同有效 canonical classes（用于调度反馈）。

官方 Boolean 验证器与枚举空间存在不一致，二者并不必然满足 $S_t\subseteq G_O$。因此不能将在线 `n_unique_valid` 直接当成官方恢复数。

### 1.2 指标与真实工程实现

对固定预算 $B$，令 $N_v$ 是在线验证通过的生成次数，$A_B$ 是适配器接受并赋予 uniqueness key 的不同候选集合，$S_B$ 是有效 key 集合：

$$
VR=\frac{N_v}{B},\qquad NR=\frac{|A_B|}{B},\qquad RR=\frac{|S_B\cap G_O|}{|G_O|}.
$$

实际 `run_api.py` 按官方 gold 列表逐项计数（若重复 key 会影响分母，审计检查重复；本次相关集合无重复）。Boolean 的 NR 统计通过解析和空间约束的不同结构，包括可能不满足观测的表达式；截断、解析失败和空间检查失败不产生 key。Causal 和3D 使用结构哈希，3D 额外检查高度。官方 runner 的完整协议尚未逐项证明等价，准确表述是“在官方数据和官方函数适配器上的固定候选预算实验”。

搜索全过程的归一化离散 AUC 为

$$
\mathrm{AUC}_B=\frac{1}{B}\sum_{t=1}^{B}RR(t).
$$

实际提前停止时，程序将最后 RR 延伸至原计划预算长度再计算 `auc`；`auc_observed` 则只对实际生成部分计算。正式实验均为 fixed budget，二者相同。Token 成本是 API 报告的输入和输出 total_tokens 之和，不等于实际货币费用。

### 1.3 三个实验域与复现范围

| 任务 | 观测与候选 | 实际数据配置 | 研究角色 |
|---|---|---|---|
| Boolean Genetic Interaction | 部分输入/输出观测；完整布尔表达式 | 变量 x、y；AND/OR/NOT/NOR；max depth=2；65个结构类、16个语义类、80个观测实例 | 主任务：结构条件、调度、估计、停止、评分审计 |
| Causal DAG | 干预观测；完整有向无环图 | 3节点 A/B/C，25个图假设，61个观测实例 | 调度器跨域迁移 |
| 3D Voxel | 二维观测、重力等约束；完整体素结构 | 3×3网格，max_height=3，数据元信息 max_blocks=3，84个观测实例 | 调度器跨域迁移 |

Boolean canonicalizer 采用局部结构规范化（交换、AND/OR 幂等、结合展开），并非按完整真值表合并所有逻辑等价式。论文贡献应表述为提高“benchmark-defined structural hypothesis recovery”，不要把所有新增结构都描述为不同的科学机制。

---

## 2. 从均匀采样到 VF-MME：理论动机

### 2.1 为什么单纯增加生成预算并不够？

设某有效 canonical class $h_i\in G_O$ 在固定提示的独立采样下概率为 $p_i$，其余概率分配给无效或非 gold 输出。经过 $B$ 次生成至少发现一次该类的概率为 $1-(1-p_i)^B$，由期望的线性性：

$$
\mathbb E[RR_B]=\frac1M\sum_{i=1}^{M}\big[1-(1-p_i)^B\big].
$$

增量为

$$
\mathbb E[RR_{B+1}-RR_B]=\frac1M\sum_{i=1}^{M}p_i(1-p_i)^B.
$$

高频类别很早被发现，低频类别增长缓慢。如果有类别在当前模型分布中 $p_i=0$，单纯增加预算无法发现它们。覆盖率趋于平台并不证明完整恢复。以上推导要求固定分布和独立抽样，用于解释机制，不是对服务端 LLM 随机性的严格保证。

### 2.2 固定 Prompt 生成器的混合分布

把生成器（arm）$k\in\{1,\ldots,K\}$ 定义为同一 LLM、同一观测 $O$ 和不同的固定结构提示 $P_k$：

$$
h\sim q_k(h)=P_\theta(h\mid O,P_k).
$$

若选取生成器的概率为 $w_k(t)$，总体生成分布为混合：$q_{\mathrm{mix},t}=\sum_k w_k(t)q_k$。当各 $q_k$ 高度相似，调度预算几乎无法改变覆盖；因此生成器必须具有足够的行为差异。结构条件是为改变生成分布，不是由程序枚举答案或给 LLM 标准答案。结构 arm 允许重叠，模型不遵守条件但生成有效假设时仍计入有效解；结构遵守率作为额外诊断，不是新的评分门槛。

固定结构提示不将 $S_t$ 加入 LLM 上下文，因此相对于动态历史提示更接近固定分布。Memory baseline 单独反馈不同有效假设，它不是静态生成器，不能直接用同一 IID 分析解释。API 未接收 provider seed，模型可能有服务端随机性、版本更新等扰动，固定提示只建立近似条件。

### 2.3 在线目标与剩余概率质量

令 $Y(h)=C(h)$ 若通过在线验证，否则 $Y(h)=\bot$，其中 $\bot$ 不计入新有效类。每次采样的奖励：

$$
r_t=\mathbb I[Y(h_t)\neq\bot,\ Y(h_t)\notin S_{t-1}],
\qquad S_t=S_{t-1}\cup\{Y(h_t):Y(h_t)\neq\bot\}.
$$

固定 $S_t$ 时，第 $k$ 个生成器的真实剩余发现概率为

$$
U_k(t)=\Pr(Y(h)\neq\bot,\ Y(h)\notin S_t\mid k)
=\sum_{j\notin S_t,\ j\neq\bot}q_k(j).
$$

它满足 $U_k(t)=v_k d_k(t)$，其中 $v_k=\Pr(Y\neq\bot\mid k)$，$d_k=\Pr(Y\notin S_t\mid Y\neq\bot,k)$。这是**概率质量而非未发现答案数量**。在未知 gold 时，我们最大化 $\mathbb E_\pi[\sum_{t=1}^{B}r_t]=\mathbb E_\pi[|S_B|]$（初始集合为空）。当验证器和枚举空间一致时它对应最大化官方 RR；在本次评分不一致情形下，它是与 RR 紧密相关但不完全相同的在线代理目标。

---

## 3. 核心估计器：Validity-Filtered Missing-Mass Estimation

### 3.1 Good–Turing 及其基线

Good–Turing 估计利用恰好出现一次的类别频数，估计未见类别的概率质量。对于 $n$ 次 IID 抽样、固定分布 $p_j$ 和类别集合 $\mathcal J$，令 $N_j$ 为类别 $j$ 出现次数，$F_1=\sum_j\mathbf1[N_j=1]$。经典估计为 $F_1/n$。例如，

$$
\mathbb E[F_1/n]=\sum_j p_j(1-p_j)^{n-1},
\qquad \mathbb E[U_n]=\sum_j p_j(1-p_j)^n.
$$

这解释了 singleton 比例为何可以近似 missing mass，也说明不能直接称其为当前 unseen mass 的无偏估计。Good-UCB 已在“概率专家的最优发现”问题中结合 Good–Turing 和乐观探索 [2]，所以我们的创新不能写成首次提出 Good–Turing + UCB。

### 3.2 实际实现的计数

对生成器 $k$：$n_k$ 统计全部生成（包括无效和截断），$N_{k,j}$ 是有效 canonical class $j$ 在该 arm 的出现次数，$m_k=\sum_jN_{k,j}$ 是有效生成数。全局频数 $N_j=\sum_kN_{k,j}$，总有效次数 $M_v=\sum_jN_j$。局部和全局 singleton 分别为

$$
F_{1,k}^{L}=\sum_j\mathbb I[N_{k,j}=1],\qquad
F_{1,k}^{G}=\sum_j\mathbb I[N_{k,j}=1\land N_j=1].
$$

因此代码的两条简单基线为

$$
\widehat U_k^{\mathrm{LocalGT}}=F_{1,k}^{L}/n_k,\qquad
\widehat U_k^{\mathrm{GoodUCB}}=F_{1,k}^{G}/n_k.
$$

全局 singleton 去掉“在该生成器仅出现一次，但已被其他生成器发现”的类别，减少重叠生成器造成的局部新颖性高估。这里 `good_ucb` 指本工程中可运行的 global-singleton Good-UCB 型基线，不宣称完全复刻 [2] 的所有理论设定。

**例子（仅用于推导）：** arm A 采样6次，得到有效 $h_1,h_1,h_2$ 与3个无效结果；arm B 又生成了 $h_2$。则 A 的 $m_A=3,n_A=6,F_{1,A}^L=1,F_{1,A}^G=0$。Local GT 认为还存在 $1/6$ 的发现概率，而 Global GT 为0。全局校准有用，但小样本下归零也可能过早抑制有潜力的生成器。

### 3.3 有效性分解与池化正则化（核心公式）

用 Jeffreys 型 Beta(1/2,1/2) 平滑有效率：

$$
\widehat v_k=\frac{m_k+\tfrac12}{n_k+1}.
$$

在已观测的所有有效结果中构造经验池化概率：

$$
\overline d=\frac{\sum_j \mathbb I[N_j=1]}{\max(1,M_v)}.
$$

再使用池化强度 $\tau$ 把全局 singleton 比例向总体发现水平收缩：

$$
\widehat d_k=\frac{F_{1,k}^{G}+\tau\overline d}{m_k+\tau},
$$

$$
\boxed{\widehat U_k^{\mathrm{VF\!\!\text{-}\!MME}}=\frac{m_k+\tfrac12}{n_k+1}\cdot\frac{F_{1,k}^{G}+\tau\overline d}{m_k+\tau}}.
$$

`tau=8`，当 $n_k=0$ 时程序返回1用于初始化探索；若分母为0则条件估计设为0。公式来源：`scheduler.py::Controller.estimates`。将条件估计写成

$$
\widehat d_k=\frac{m_k}{m_k+\tau}\frac{F_{1,k}^G}{m_k}+\frac{\tau}{m_k+\tau}\overline d\quad (m_k>0),
$$

可以直接看到小样本时更多借用全局经验，大样本时更信任本 arm 的频数。有效率平滑防止少量无效样本让有效概率硬归零。该设计降低估计方差的代价是引入偏差；共享池与各 arm 不是独立统计样本，所以这是 empirical shrinkage / heuristic calibration，不是经证明的 Bayesian posterior 或严格置信区间。若 arm 之间分布差异大、稀有类别被过度收缩、全部已观测类别频繁重复，它可能低估剩余概率。概率估计不能区分一个尚未采到的极稀有合法假设与真正概率为零的类别。

### 3.4 消融的准确含义

| 实现名 | 公式 | 检验对象 |
|---|---|---|
| `local_gt` | $F^L_{1,k}/n_k$ | 局部 singleton |
| `good_ucb` | $F^G_{1,k}/n_k$ | 全局 singleton 基线 |
| `vfmme_no_pool` | $\widehat v_k F^G_{1,k}/m_k$，$m_k=0$ 时为0 | 去掉池化项 |
| `vfmme_no_global` | $\widehat v_k(F^L_{1,k}+\tau\bar d)/(m_k+\tau)$ | 只去掉分子中的全局 singleton 筛选；仍保留全局池 |
| `vfmme` | 上述完整公式 | 全局筛选 + 池化 + 有效性平滑 |

注意 No Global 并没有移除所有跨 arm 信息，不能把它描述为“完全不使用全局历史”。这些消融主要针对估计准确性；正式在线主任务没有对每一种 estimator ablation 重新运行 LLM。

---

## 4. 从估计到控制：自适应搜索与停止

### 4.1 结构条件化生成

Boolean 的10个生成器由任务元信息构造（`official.py::structural_arm_prompts`），只指定结构占位符，不指定正确变量赋值或答案。下表为本次冻结数据集的全部生成器：

| Arm | 结构偏好 |
|---|---|
| `base` | 原始官方提示，无额外结构要求 |
| `root_AND`, `root_OR`, `root_NOT`, `root_NOR` | 指定根算子 |
| `mix_AND_OR` | AND 根，至少一个 OR 子节点 |
| `mix_OR_AND` | OR 根，至少一个 AND 子节点 |
| `neg_AND` | NOT 根，子节点为 AND |
| `wide_AND`, `wide_OR` | 指定结合展开后至少3个不同子节点，其中包含 NOT 子节点 |

模型依旧生成完整表达式，而不是由程序填充模板。`structure_matches` 仅用于诊断，不能以结构不遵守拒绝官方有效答案。Causal 使用 base 和边数区间提示；Voxel 使用 base 与高度条件提示。它们共享调度器，但不是 Boolean 模板的直接迁移。

### 4.2 自适应选择

正式参数：warmup=1、$\beta=0.5$、$\tau=8$。每个生成器最少采样一次，随后选择

$$
k_t=\arg\max_k\left[\widehat U_k(t-1)+\beta\sqrt{\frac{\log(t)}{n_k}}\right].
$$

程序以已完成步数 $T$ 计算 `log(T+1)`，与上式一致；并列时由局部 seeded RNG 选择。没有把该分数裁剪为1；它是排序分数，不是置信上界。Uniform 为轮转采样。其余固定结构方法使用相同 prompt arms，对比预算分配。完整方法无需梯度、训练、外部求解器或完整答案列表来控制采样。

```text
输入：观测 O、候选预算 B、K 个固定提示、LLM、验证器
初始化：每个 arm 的计数器、全局有效 key 集合、seeded RNG
for t = 1..B:
    if 存在未完成 warmup 的 arm:
        从最少采样 arm 中选取
    else:
        计算每个 arm 的有效性、全局 singleton 与池化估计
        按估计 + 探索奖励选取 arm
    生成一个完整候选（一次 API 请求）
    截断则记无效；否则解析、空间检查、验证、canonicalize
    更新 n_k、有效频数、全局新颖性与 stop diagnostic
    原子保存 trace；固定模式继续至预算上限
结束后：读取 gold keys，计算 VR、NR、RR、AUC 与 token 统计
```

`gold_keys()` 仅在评价时调用，独立的 preflight audit 也会读取标准答案，但不向控制器、提示词传入答案。官方 Causal 构造器可能从 gold 推断边数上限，适配器特意将 `max_edges` 重置为公开 metadata 的值，避免把推断出的答案信息传入 arm 提示。正式实验不是对模型能力“无外部反馈”的纯测评，而是有确定性验证器的推理阶段系统优化。

### 4.3 Adaptive stopping：什么时候应停止？

我们不把 Recovery=100%作为真实部署停止条件，因为在线不知道 $|G_O|$。定义 $t^*$ 为最近一次发现新**在线有效** canonical class 的时刻，$n_{k,\mathrm{post}}$ 是此后每个 arm 的尝试次数，$W=30$。启发式上界代理为

$$
Q_k(t)=\min\left(1,\widehat U_k(t)+\beta_s\sqrt{\frac{\log(t+1)}{n_k(t)}}\right),\qquad \beta_s=0.1.
$$

未采样 arm 的代理值为1。实际停止需同时满足：

$$
\begin{aligned}
&|S_t|\ge1,\quad t-t^*\ge30,\quad \min_k n_k\ge10,\\
&\min_k n_{k,\mathrm{post}}\ge2,\quad
\mathrm{unusableRate}_{W}\le0.2,\quad
\max_kQ_k(t)\le0.10.
\end{aligned}
$$

`unusableRate` 统计最近窗口的截断或无法解析，不包括每一种语法/观测无效原因。正式实验阈值为0.10，而非早期建议的0.05。程序还有可选 conservative 规则，但未用于正式结果，不将其写成已验证保证。只有同时满足门控才出现 `first_stop_candidate`；fixed 模式继续采样，adaptive 模式才真正提前终止。$Q_k$ 是启发式 proxy，**不构成严格统计置信上界**；停止只意味着当前策略估计收益低，不代表全部合法解已恢复。

---

## 5. 正式实验设计与公平性

### 5.1 样本与预算

| 阶段 | 选中实例索引（原始数据顺序的0基索引） | seeds | 预算/方法 | 总候选 |
|---|---|---|---|---:|
| Boolean main | 34, 74, 18, 59, 11, 56, 50, 3, 79, 32 | 43/44/45 | 48；5方法 | 7,200 |
| Boolean stopping | 34, 74, 18, 59, 11, 56（同主任务的子集） | 43/44 | 192；VF-MME | 2,304 |
| Causal | 5个（索引集合9,17,29,36,50） | 43/44 | 48；4方法 | 1,920 |
| Voxel | 5个（索引集合11,18,34,58,72） | 43/44 | 48；4方法 | 1,920 |
| Calibration | 8类合成 ×80 seeds (2000–2079)；30组真实 structure_uniform trace | — | 合成120 draws；真实复用 | 0额外API |

总计242组 method-instance-seed run、13,344条已保存生成记录。Boolean 排除开发阶段使用的索引55、66；选择 seed=33550337。停止实验与主任务有重叠，不应视为完全独立测试集。Causal/3D样本较少，不能宣称覆盖完整 Benchmark。标准任务使用相同模型 DeepSeek Flash、非思考模式、temperature=1.0、max_tokens=512；同任务内相同实例、重复编号与生成预算；方法顺序由本地 RNG 打乱。真实 API 采样 seed 未固定，所以重复编号不是服务端公共随机数。原始研究约9.25M Tokens；价格和 API 超时未保存请求不在此结算。

### 5.2 Baselines

| 方法 | 生成方式 | 搜索策略 |
|---|---|---|
| Plain | 官方基础 Prompt | 普通独立采样 |
| Memory | 历史不同有效假设反馈 | 单生成器 |
| Structure-Uniform | 相同10个结构提示 | 均匀轮转 |
| Structure-Good-UCB | 相同10个结构提示 | global-singleton + 探索 |
| Structure-VF-MME | 相同10个结构提示 | 完整 VF-MME + 探索 |

Causal/3D 将结构前缀换为边数、高度的 legacy arms，使用 Plain、Uniform、Good-UCB、VF-MME。HypoSpace 作者的复杂度分层是相关对照，但本次没有复现其依赖 gold 复杂度分布的原始诊断配置，不应声称已经直接击败该论文全部方法或发表榜单。当前结果与相同模型和约束下的自建对照比较。

### 5.3 统计方法

同一实例内对不同重复的 RR 差异求平均，随后按实例配对重采样（`analyze_api.py` 5000次 Bootstrap，随机种子987）。报告平均差异和95%百分位区间，而非把同一实例的3次输出当成三个独立任务。离线评分审计使用20,000次实例重采样（seed=827）。区间包含零意味着本样本不能明确排除无增益。区间为名义95%，未对多重比较校正，小样本下不能夸大统计普遍性。

---

## 6. 正式结果：整体框架的覆盖率提升

### 6.1 Boolean 主任务

| 方法 | VR (%) | NR (%) | RR (%) | AUC | Tokens（30 runs合计） |
|---|---:|---:|---:|---:|---:|
| Plain | 77.71 | 7.01 | 22.28 | 0.1836 | 991,415 |
| Memory | 52.22 | 7.01 | 24.86 | 0.2033 | 1,039,721 |
| Structure-Uniform | 28.75 | 16.94 | 28.09 | 0.2333 | 978,465 |
| Structure-Good-UCB | 27.78 | 16.18 | 27.61 | 0.2219 | 974,609 |
| **Structure-VF-MME** | **30.14** | **16.67** | **29.10** | **0.2335** | **971,229** |

结构条件增加 NR、降低 VR，但整体 RR 上升，符合 coverage 目标。VF-MME 平均 RR 比 Plain 高6.81 pp（相对约30.58%），比 Memory 高4.24 pp，单位方法 token 总量略低于 Plain（约2.04%）。不要将 stopping 的44.39%节省误用于48步主实验。

| 对照 | VF-MME − Baseline (pp) | 名义95% CI (pp) | 解读 |
|---|---:|---|---|
| Plain | +6.81 | [3.53, 10.46] | 支持整体框架改善 |
| Memory | +4.24 | [1.33, 7.49] | 支持整体框架改善 |
| Structure-Uniform | +1.01 | [−1.24, 3.42] | 独立调度优势未确立 |
| Structure-Good-UCB | +1.49 | [−0.29, 3.33] | 独立调度优势未确立 |

结构条件均匀分配本身已经达到28.09%，接近完整方法29.10%。不能用 Plain→VF-MME 的6.81 pp 全部归因于估计器。合理解释是：首先改变生成分布使新解可被访问，其次控制器尝试更有效利用预算；后者的独立终点 RR 证据较弱。结构均匀方法并未单独给出相对 Plain 的配对 CI，故不能由本表直接推断该差异的显著性。

### 6.2 跨域迁移

| 任务 | 方法 | RR (%) | AUC | Tokens（10 runs合计） |
|---|---|---:|---:|---:|
| Causal | Plain | 82.50 | 0.7193 | 279,740 |
| Causal | Uniform | 97.50 | 0.8286 | 191,343 |
| Causal | Good-UCB | 100.00 | 0.8729 | 195,310 |
| Causal | VF-MME | 100.00 | 0.8760 | 189,161 |
| Voxel | Plain | 5.93 | 0.0483 | 520,079 |
| Voxel | Uniform | 22.22 | 0.1538 | 455,600 |
| Voxel | Good-UCB | 22.96 | 0.1640 | 454,454 |
| Voxel | VF-MME | 20.74 | 0.1458 | 448,854 |

Causal 相对 Plain +17.50 pp，约+21.21%，但配对 CI [0,37.50] pp 接触零；Good-UCB 同为100%，存在天花板效应。Voxel 相对 Plain +14.81 pp（约+250%相对提升），CI [11.85,17.41] pp；相对 Good-UCB −2.22 pp，CI [−6.67,0.74] pp。总体框架在测试子集三个域均提高点估计，但不能声称三个域均显著优于 Plain，更不能宣称 VF-MME 在所有域优于强对照。

3D 的原始 Plain 截断率53.33%、VF-MME 35.42%，是重要混杂因素；Causal 也分别存在38.13%和13.75%截断。结构提示中要求短输出可能同时影响截断与生成分布，现有对照未单独隔离“短输出提示”与“结构约束”的贡献。3D 还使用显式高度检查，完整官方 Runner parity 未证实。若后续增加统一短输出对照或调整 token cap，应作为新实验，不改写原始结果。

---

## 7. 核心估计器验证（Novelty 的主要证据）

### 7.1 合成实验

8类模拟分布，每类80个 seeds，共640场景；6个生成器、120次采样。对同一均匀轮转采样历史，在第18次后计算所有 arm 的真实 missing mass $\sum_{j\notin S}p_{k,j}$，并比较各 estimator。此处可获得真实概率，区别于真实 LLM。评价定义：

$$
MAE=\frac{1}{N}\sum_i|\widehat U_i-U_i|,\qquad RMSE=\sqrt{\frac{1}{N}\sum_i(\widehat U_i-U_i)^2}.
$$

实际实现先对每个场景/seed的时间与 arm 误差平均，再汇总所有测试。结果来源：`02_calibration/synthetic/summary.csv` 的 ALL 行。

| 估计器 | MAE ↓ | RMSE ↓ |
|---|---:|---:|
| Local GT | 0.17801 | 0.23025 |
| Good-UCB 型估计 | 0.14710 | 0.19391 |
| No Pool | 0.13966 | 0.18290 |
| No Global | 0.12859 | 0.16353 |
| **VF-MME** | **0.11814** | **0.15220** |

MAE 相对 Good-UCB 型估计下降19.69%，RMSE 下降约21.51%。配对 MAE 绝对下降0.02896，名义95% CI [0.02694,0.03078]。No Pool 和 No Global 均比完整算法误差高，支持两组件在这些合成分布下的价值。这是**估计准确性**证据，不等于在线调度必然获得更高 RR。

| 场景 | Good-UCB MAE | VF-MME MAE | 相对误差下降 |
|---|---:|---:|---:|
| Uniform Disjoint | 0.16916 | 0.12287 | 27.36% |
| Skew Disjoint | 0.16264 | 0.11617 | 28.57% |
| Heterogeneous | 0.15073 | 0.14028 | 6.93% |
| Overlap | 0.14987 | 0.12403 | 17.24% |
| High Overlap | 0.13766 | 0.09629 | 30.06% |
| All Invalid Arm | 0.11575 | 0.09327 | 19.42% |
| Rare Tail | 0.13973 | 0.14130 | −1.13% |
| Balanced Overlap | 0.15126 | 0.11091 | 26.67% |

7/8场景更好，Rare Tail 反例符合收缩可能压制稀有质量的风险。这比只给整体均值更具解释性。

### 7.2 真实 LLM 生成记录校准

`serial_metrics.py::calibration` 复用30组 `structure_uniform` 的固定提示、均匀历史。每个检查点冻结已发现集合 $S_t$，检查每个 arm 未来至多2次采样是否产生未在 $S_t$ 中的在线有效类。记二元标签 $y_i$，计算

$$
\mathrm{Brier}=\frac1N\sum_i(\widehat U_i-y_i)^2.
$$

经验 MAE 用预测与未来至多2次的经验比例比较。检查点和未来样本重叠，不是独立 probing，更不是精确真实概率。结果来源：`02_calibration/real_calibration_summary.csv`。

| 估计器 | Brier ↓ | Empirical MAE ↓ |
|---|---:|---:|
| Local GT | 0.10283 | 0.15111 |
| Good-UCB | 0.05297 | **0.07639** |
| No Pool | 0.05241 | 0.07663 |
| No Global | 0.04397 | 0.09721 |
| **VF-MME** | **0.04160** | 0.08722 |

真实 Brier 比 Good-UCB 低21.47%，但 Empirical MAE 高约14.17%。Brier 对较大概率预测偏差施加平方惩罚；经验 MAE 使用极少数未来样本的噪声比例，不能断言真实 mass 的绝对误差一定下降。应该同时呈现两指标，避免选择性报告。未来可设计独立固定 $S_t$ 的 probing 集合，进行 calibration reliability diagram 或分组误差分析，但这未在当前项目执行。

---

## 8. 自适应停止：Recovery–Cost 权衡

12组独立运行（6实例×2 repeats），每组完整生成192次。停止规则离线回放同一真实生成轨迹，只截取首次触发位置后的前缀，故不额外消耗 API。比较四种规则：Fixed（192步）、Patience Only（已发现有效解且30步无新解）、Gates without Mass（全部保护门控、无 mass 阈值）、VF-MME Stop（完整规则）。

| 规则 | 平均 RR (%) | RR损失 (pp) | 潜在节省调用 | 潜在调用节省率 |
|---|---:|---:|---:|---:|
| Fixed | 37.96 | 0 | 0 | 0.00% |
| Patience Only | 32.83 | 5.12 | 1,636 | 71.01% |
| Gates without Mass | 33.88 | 4.08 | 1,090 | 47.31% |
| **VF-MME Stop** | **34.71** | **3.25** | **1,028** | **44.62%** |

原始总Tokens为1,559,294；完整停止规则反事实节省692,226 Tokens（44.39%），剩余867,068。Recovery保持比例 $34.7098/37.9594\approx91.44\%$。不能表述为无损或实际节省，因为真实实验仍用了全部调用。它提供了成本与覆盖率之间的选择，而非单一无代价最优点。

**实例34，seed44：** Patience 在第83步停止、RR=30%；去除 mass 的门控在第107步停止、RR=30%；完整 VF-MME 第145步停止、RR=40%，与192步最终 RR一致。此案例表明 mass 门控能防止过早终止，但12组中只有这一例比 No Mass 多恢复有效类，且在部分运行中延迟而没有增益。应报告平均权衡和案例，不将一个成功案例推广为普遍保证。

---

## 9. Benchmark 评分一致性与离线鲁棒性

### 9.1 发现的问题

用户上传的官方源码与固定数据文件通过重新枚举：65个结构类与数据中的65个一致，80个观测实例的 gold 集合完全一致，数据 SHA-256 一致。问题在于**官方内部评分逻辑**而非数据损坏：

1. 数据生成器的递归枚举将 NOR 当一层门；SymPy 在线 AST 将 NOR 展开为 NOT(OR(...))，在线深度多一层。例如 AND(NOT(x),NOR(x,y)) 在生成器深度2，在展开后的 AST 深度3，被拒绝。主任务119个 gold 条目中56个空间检查失败，停止实验65个条目中31个失败；均对应深度超限，规范化 key 未改变。
2. SymPy 对相同算子的结合/合并可能把更深二元树展开成多元节点，导致某些非枚举结构通过在线空间/一致性检查。全部9,504条 Boolean 原始记录中103次在线有效输出的 key 在对应 gold 集之外，涉及13种非枚举结构。在线控制器会视其为有效新类，但最终 RR 不计入。

这不是说评分不一致没有任何影响：它可能差异化地影响复杂结构、改变有效率估计和预算轨迹。相同规则保证比较有共同口径，但并不能自动消除评分偏差。因此进行同一原始输出的三种评分敏感性分析，而不是篡改官方标准答案。

### 9.2 三种离线评分的精确定义

| 口径 | 真实实现 | 地位 |
|---|---|---|
| Original | 直接使用原 trace 已保存的有效 canonical keys；截断排除；RR 与 gold 匹配 | 主结果，原实验实际采用 |
| Official-function replay | 对原 raw 重新运行官方 parser、lexical guard、mechanistic key 与 `validate_expression`；不将 `_in_space` 作为额外有效性前置门槛；允许检查截断前完整表达式 | 敏感性分析，非完整官方 Runner 等价性 |
| Enumeration diagnostic | 对非截断、通过安全过滤且能取得 canonical key 的原输出，直接检查对应官方 gold 集成员关系 | 诊断枚举与在线深度差异；非新的在线实验 |

`replay_boolean_audit.py` 对原始9,504条 Boolean 记录（150主实验 runs + 12停止 runs）执行上述计算。原有调度顺序和生成表达式完全不变，没有新 API 调用。原代码安全过滤保留，不执行不可信表达式。离线重评无法预测若在线反馈发生改变，后续 LLM 输出与调度会怎样变化。

### 9.3 结果与鲁棒性结论

| 方法 | Original RR (%) | Official replay RR (%) | Enumeration diagnostic RR (%) |
|---|---:|---:|---:|
| Plain | 22.28 | 22.70 | 24.07 |
| Memory | 24.86 | 25.11 | 30.78 |
| Structure-Uniform | 28.09 | 28.55 | 36.48 |
| Structure-Good-UCB | 27.61 | 27.61 | 35.95 |
| **Structure-VF-MME** | **29.10** | **29.22** | **36.68** |

| 口径 | VF-MME vs Plain (pp) | 按实例95% CI |
|---|---:|---|
| Original | +6.81 | [3.56,10.40] |
| Official function replay | +6.52 | [3.12,10.24] |
| Enumeration diagnostic | +12.61 | [7.51,18.02] |

原始评分的本表区间与主实验略不同，原因是离线采用不同的 Bootstrap seed 和20,000次重采样，不是数据改变。三个口径对 Plain 均支持正向增益，说明整体框架提升不依赖单一评分实现。对 Structure-Uniform 或 Good-UCB 的差异在三种口径下均仍含零。

停止实验原始 RR 与官方函数回放均为37.96%；枚举诊断为49.01%。停止决策使用原在线反馈，不应把49.01%与原节省比例组合成新的停止结果。当前建议主报告仍使用 Original，另列本节为 Robustness Analysis。若未来修复验证器，需要所有 baseline 在统一版本下重新运行并标明新协议。

---

## 10. Novelty、Importance、Quality：可答辩的研究贡献

| 评分维度 | 可以主张 | 必须限定 |
|---|---|---|
| Novelty | 在受控 LLM 多解生成中结合有效性分解、跨 arm singleton 与经验池化，构建可解释新解概率估计；用于调度与停止 | Good–Turing/UCB 本身已有研究；不能宣称首次提出；仅该估计器的在线 RR 优势未确立 |
| Importance | 有效性高不代表覆盖充分；通过结构生成扩大可访问支持集，避免重复；同时考虑推理成本与停止 | 任务为结构化有限假设空间，固定提示/确定性验证器是关键条件，不能直接外推到任意开放科学推理 |
| Quality | 13,344真实生成记录、主任务+两泛化、配对CI、估计器消融、停止消融、评分审计、完整复现工程 | 单模型、小测试子集；原 API seed 不固定；停止为反事实回放；官方 runner parity 与 Boolean 一致性仍有边界 |

**建议按三条主要贡献组织报告：**

1. **Structure-conditioned discovery:** 在不读取 gold 的情况下用不同固定结构提示产生完整假设，整体框架相对 Plain 改善 Boolean RR（22.28→29.10%）。
2. **Validity-filtered missing-mass estimation:** 在8类合成场景中 MAE下降19.69%，真实 trace 上 Brier下降21.47%，并诚实报告 Rare Tail 与真实 MAE 的反例。
3. **Budget-aware decision and robustness:** 停止机制在真实 trace 回放中潜在减少44.39% Tokens、保持91.44% RR；另用评分审计验证整体改进的鲁棒性。

**不要写：** “我们把 HypoSpace 的所有分数全面提高”“VF-MME 显著优于 Good-UCB”“44.39%的费用已经实际节省”“所有假设均收敛到全局最优”“已修复官方 benchmark”“36.68%是新的在线 RR”。

**建议英文摘要式结果句：**

> On the tested HypoSpace subsets, our training-free structure-conditioned VF-MME framework improves Boolean recovery from 22.28% to 29.10% under an equal candidate budget (paired 95% bootstrap interval for the difference: 3.53–10.46 percentage points). The missing-mass estimator reduces synthetic MAE by 19.69% relative to the Good-UCB-style estimator and lowers the real-trace Brier score by 21.47%. Counterfactual stopping replay suggests a 44.39% token reduction while retaining 91.44% of mean recovery. We do not establish a statistically reliable recovery advantage over the stronger structure-conditioned scheduling baselines, and scoring consistency is explicitly audited.

---

## 11. 可视化与汇报建议

建议最终报告采取白底学术风格，统一方法颜色/线型，VF-MME 用高对比强调，其他基线用可辨识中性色；优先使用实测曲线和误差区间，不使用假想曲线充当实验结果。交付 `plot_results.py` 可直接从原始结果生成10张参考 PNG（均由真实数据计算，包含合成实验和反事实回放，应在图题区分）。

| 图 | 内容、坐标及来源 | 读图重点 |
|---|---|---|
| Fig.1 Problem / Method | 自绘流程：O → arm选择 → LLM → parse/validate/canonicalize → counts & VF-MME → next arm / stop；gold 仅接最终 evaluator | 展示无答案泄漏、生成与验证反馈、where/when |
| Fig.2 Recovery curves | `01_boolean_recovery_curve.png`；x=候选生成次数，y=平均RR%；五条方法，先对每实例 seeds 平均再跨实例平均 | 48次内的覆盖增长；终点与AUC共同解读 |
| Fig.3 Paired CIs | `01_boolean_paired_ci.png`；x=Ours−baseline pp，y=对照方法，零线+95% CI | 把整体提升与独立调度未显著分开 |
| Fig.4 Estimator | `synthetic_mae.png` + `real_calibration.png`；MAE及Brier均越低越好；额外可按8场景绘制成组条形图 | 全局校准、池化、Rare Tail反例；真实Brier好而MAE差 |
| Fig.5 Stopping trade-off | `stop_tradeoff.png`；x=实际前缀占预算比例（反事实），y=平均RR；四规则 | 44%节省对应3.25pp损失，不是无损 |
| Fig.6 Case study | 从 `03_stopping/traces/boolean_34_44_structure_vfmme.json` 及对应 `results.json` 绘制真实RR step curve，标83/107/145/192 | Mass 门控多发现1个 gold 类的案例 |
| Fig.7 Generalization | Causal/Voxel 各自 recovery curves 与 CI；可画任务内终点柱图，注明不同难度和分母 | Causal天花板、Voxel强baseline更高 |
| Fig.8 Scoring robustness | `scoring_robustness.png`；同批表达式三种口径，五组方法 | 原始结果与离线诊断不混用 |
| Fig.9 Failure analysis（可选） | 从 trace 统计 `finish_reason`、parsed、in_space、valid、structure_match；堆叠图 | 3D截断、Boolean空间约束、结构模板低有效率 |

附录推荐用 NOR 的两种树表示（NOR单门 vs NOT→OR两层）做评分缺陷示意图，并给出119/56和65/31的实际审计计数；画 `S_t` 与 $G_O$ 的交集图解释为何在线有效类数不等于 Recovery。

**图表复现命令：** 按复现指南解压参考数据并离线重评后运行 `python plot_results.py --results reference/validation_standard --replay results/offline_reference/boolean_offline_replay.json --out figures/reference`。参考证据包中也有已生成 PNG。CI 图是按实例 Bootstrap；当前脚本的 Recovery 曲线是均值，不带置信带。如需置信带，应按实例重采样完整曲线，避免逐候选误作独立样本。

### 11.1 推荐汇报顺序（可用于 8–12 页 PPT）

1. 任务动机：多解问题，Validity 与 Recovery 不同；
2. HypoSpace 三域、原 benchmark、测试范围和指标；
3. Coverage collapse 与混合生成器分布；
4. VF-MME 数学推导：$v_k\times d_k$、全局 singleton、池化；
5. 结构 Prompt 与 adaptive search 流程，gold 隔离；
6. Boolean 主结果和置信区间；
7. 合成与真实估计器消融（Novelty 的重点）；
8. Adaptive stopping、成本权衡和实例34；
9. Causal/3D 泛化、局限；
10. Benchmark consistency 与鲁棒性审计；
11. 贡献、局限、可复现工程与总结。

---

## 12. 复现与后续研究边界

交付工程保留了正式 manifest 的10个核心源文件和3个原数据集的精确哈希；不改动算法或评分口径。官方仓库需要固定 commit `c69e9318577b34b5b896996571aefd4ba6053f58`。本次重构环境验证了20项本地测试、参考记录数量/VR/token/manifest核查、Boolean 9,504条原始输出的离线重评分（与前次 replay.json 字节级一致）及图表生成。由于环境无 GitHub 网络、无 API Key，未再次运行完整真实三任务或验证上游 clone；Causal/3D官方源码没有随用户审计包提供，不能宣称已做同级源码审计。原 Windows 完整依赖锁未知，API 可能有时间版本差异，所以建议第三方保存自己的环境和新结果，不用“逐字重复所有在线输出”作为可复现定义。

若有预算进行后续研究，优先考虑：统一简短输出提示对照并减少截断；扩大 Boolean 实例与模型；对完整枚举空间一致的在线验证器重新运行所有对照；对独立 probing 数据验证估计器校准；在相同成本下对比停止规则；使用更多困难 Causal 和 Voxel 实例消除天花板与低基线效应。当前课程报告不需要为了追求更高分而改动既有实验。

## 13. 数据溯源与参考文献

**外部文献**

[1] Chen, T., Lin, B., Yuan, Z., Zou, Q., He, H., Goyal, A., Ong, Y.-S., & Liu, D. (2026). *HypoSpace: A Diagnostic Benchmark for Set-Valued Hypothesis Generation under Underdetermination and Sublinear Coverage Bounds*. Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 15451–15465. https://proceedings.mlr.press/v306/chen26bz.html . 官方代码：https://github.com/CTT-Pavilion/_HypoSpace 。

[2] Bubeck, S., Ernst, D., & Garivier, A. (2013). *Optimal Discovery with Probabilistic Expert Advice: Finite Time Analysis and Macroscopic Optimality*. Journal of Machine Learning Research, 14(17), 601–623. https://www.jmlr.org/papers/v14/bubeck13a.html 。

**内部原始证据（随 reference evidence 交付）**

- `validation_standard.zip/validation_standard/manifest.json`, `progress.json`, `validation_report.json`：版本、计划、完成状态与限制。
- `01_boolean`, `04_causal`, `05_voxel` 的 `summary.json`, `results.json`, `paired_comparison.csv`, `traces/`：主实验、迁移、逐生成记录。
- `02_calibration/synthetic/summary.csv`, `real_calibration_summary.csv`, `real_calibration_trials.csv`：估计器及消融。
- `03_stopping/stop_ablation_summary.csv`, `stop_ablation_trials.csv`, `traces/`：停止反事实。
- `audit/`、`boolean_offline_replay.json`、`audit_log.txt`：评分一致性和离线鲁棒性。
- 复现指南、`provenance/original_manifest.json`、`verify_reproduction.py`、`TEST_REPRODUCTION.txt`：工程版本核验及复现操作。

**最终结论：** 该项目已在既有 HypoSpace 数据与固定预算适配器协议下给出可解释、可复核的推理阶段改善证据。整体框架的 Boolean 改进、估计器合成/真实部分指标与停止成本权衡构成核心成果；对强调度基线的独立优势、完整官方评分一致性和更广泛泛化仍是开放问题。
