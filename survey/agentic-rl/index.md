# Credit Assignment on Agentic RL
- [Credit Assignment on Agentic RL](#credit-assignment-on-agentic-rl)
  - [Problem Formulation](#problem-formulation)
    - [Token-Level MDP（Reasoning RL）](#token-level-mdpreasoning-rl)
    - [Turn-Level POMDP（Agentic RL）](#turn-level-pomdpagentic-rl)
    - [Episode / Turn / Token: Three Granularities](#episode--turn--token-three-granularities)
  - [From Reasoning RL to Agentic RL: A Brief History](#from-reasoning-rl-to-agentic-rl-a-brief-history)
  - [Why Episode-Level Credit Breaks in Long-Horizon Agentic RL](#why-episode-level-credit-breaks-in-long-horizon-agentic-rl)
  - [Optimization Directions for Agentic RL](#optimization-directions-for-agentic-rl)
    - [Turn-Level Policy Optimization](#turn-level-policy-optimization)
      - [Unified Notation and Shared Objective](#unified-notation-and-shared-objective)
      - [REINFORCE-family: RLOO / IPA](#reinforce-family-rloo--ipa)
      - [GRPO-family: GiGPO / Step-GRPO](#grpo-family-gigpo--step-grpo)
      - [PPO-family: Turn-PPO](#ppo-family-turn-ppo)
    - [Process Reward Modeling](#process-reward-modeling)
      - [Agent-native PRM: AgentPRM](#agent-native-prm-agentprm)
      - [Information-gain reward: IGPO](#information-gain-reward-igpo)
      - [Implicit turn-level reward: ITPO](#implicit-turn-level-reward-itpo)
      - [Segment-level: AdaptSeg / SPO](#segment-level-adaptseg--spo)
      - [Token-level reward redistribution](#token-level-reward-redistribution)
    - [Trajectory Management](#trajectory-management)
      - [Token/Turn-Level Masking: CARL / RAGEN](#tokenturn-level-masking-carl--ragen)
      - [Attribution-based variants](#attribution-based-variants)
      - [Truncation-aware masking: MicroCoder-GRPO](#truncation-aware-masking-microcoder-grpo)
      - [Rollout-Level Filtering](#rollout-level-filtering)
    - [Asymmetric Actor-Critic](#asymmetric-actor-critic)
      - [SWEET-RL](#sweet-rl)
      - [CriticSearch](#criticsearch)
      - [Critic Capacity](#critic-capacity)
    - [Curriculum \& Reward Shaping](#curriculum--reward-shaping)
    - [Training Stability](#training-stability)
  - [Discussion](#discussion)
  - [References](#references)



## Problem Formulation

LLM 强化学习有两类 MDP 抽象，对应 reasoning 与 agentic 两种范式。所有后续算法的差异，本质上落在"在哪一层做信用分配"上，因此先把这两个抽象与三种粒度讲清楚。

### Token-Level MDP（Reasoning RL）

模型针对 prompt $x$ 生成单一响应 $y = (y_1, \ldots, y_L)$，对应：

- 状态 $s_t = (x, y_1, \ldots, y_{t-1})$；
- 动作 $a_t = y_t$，即下一个 token；
- 转移：确定性，$s_{t+1}$ 即字符串拼接；
- 奖励：仅在终止处由可验证信号（如答案正确性）给出；
- 可观测性：完全可观测。

信用分配的问题是：**哪些 token 对最终正确性起决定作用？**

### Turn-Level POMDP（Agentic RL）

模型与环境交互 $T$ 轮，对应：

- 状态 $s_t$：包含历史对话、环境状态、检索上下文，部分可观测；
- 观测 $o_t = \mathcal{O}(s_t)$：通常是有损的文本投影；
- 动作 $a_t$：第 $t$ 轮的完整响应（含 reasoning 与 tool call），由若干 token 组成；
- 转移：随机（工具非确定、API 返回不稳、代码执行有副作用）；
- 奖励：稀疏，仅在终止处给出。

信用分配是双层的：**哪一轮关键？该轮内哪些 token 关键？**

### Episode / Turn / Token: Three Granularities

同一条轨迹可在不同粒度上观察：

$$
\underbrace{\tau}_{\text{Episode}} = \underbrace{[\text{Turn}_1, \ldots, \text{Turn}_T]}_{\text{Turn level}} = \underbrace{[a_{1,1}, a_{1,2}, \ldots]}_{\text{Token level}}
$$

- **Episode**：一次完整任务，10–100+ 轮、$10^5$–$10^6$ token。
- **Turn**：一次"LLM 响应 + 工具调用 + 环境反馈"，是 harness 下最自然的原子单元。
- **Token**：单个生成 token，reasoning RL 中的最细粒度。

[GRPO](https://arxiv.org/abs/2402.03300) 在 Episode 层给统一优势；标准 PPO 通过 value function 在 Token 层提供隐式 baseline；Agentic RL 的核心问题是**如何把信号下沉到 Turn 甚至更细的合理粒度上**。

## From Reasoning RL to Agentic RL: A Brief History

<p align="center"><img src="figures/agentic-rl-history.png" width="78%"/></p>

**RLHF（2022—2023）**。代表工作 [InstructGPT](https://arxiv.org/abs/2203.02155)：先用人类偏好训奖励模型，再用 [PPO](https://arxiv.org/abs/1707.06347) 微调。轨迹是单轮约 500 token 的响应，信用分配通过 PPO 内部学到的 value function 隐式完成。

**Reasoning RL（2023—2025）**。[DeepSeek-R1](https://arxiv.org/abs/2501.12948) 与 OpenAI o1 直接用结果可验证的奖励训练，无需独立 reward model。轨迹长度从 500 扩展到 30K+ token，单一终端奖励如何分摊给数千 token 成为核心难题，催生了 PRM、token-level value、step-level advantage 等首批专用方法。

**Agentic RL（2024—）**。RL 扩展到多轮工具交互：由 [Toolformer](https://arxiv.org/abs/2302.04761) 之类工作奠定的工具使用能力开始与 RL 训练结合，在 [WebArena](https://arxiv.org/abs/2307.13854) 等真实交互环境中被系统化评估，并覆盖网页导航、软件工程、多智能体协作等任务。轨迹跨度 10–100+ 轮、$10^5$–$10^6$ token，奖励仍稀疏。在如此长的视角下，episode-level 信用分配几乎失效——一个错误动作和后续一系列正确动作受到相同的奖励/惩罚信号。这一问题与经典 RL 中的时序信用分配一脉相承（综述见 [Pignatelli et al., 2023](https://arxiv.org/abs/2312.01072)），但在 LLM agent 上被尺度放大。与本文并行的两份综述分别从 agentic RL 生态（[Zhang et al., 2025a](https://arxiv.org/abs/2509.02547)）与 reasoning RL 方法（[Zhang et al., 2025b](https://arxiv.org/abs/2509.08827)）角度做了整体梳理，本文聚焦"信用分配在哪一层、用什么信号"。

## Why Episode-Level Credit Breaks in Long-Horizon Agentic RL

[GRPO](https://arxiv.org/abs/2402.03300) 通过组间比较计算优势：

$$
\hat{A}^{\text{GRPO}}_i = R(\tau_i) - \frac{1}{G}\sum_{j=1}^{G} R(\tau_j),
$$

轨迹 $\tau_i$ 内每一个 token 共享同一标量 $\hat{A}^{\text{GRPO}}_i$。这一设定在 reasoning RL（$L\!\sim\!10^3$–$10^4$ token、单轮）下尚可接受；推广到 agentic RL（10–100+ 轮、$10^5$–$10^6$ token）后，从**方差**、**粒度**、**问题结构**三条线索一起失效。

**梯度方差随 horizon 线性放大。** 在带 baseline $b$ 的 REINFORCE 估计量中，单个动作 $a_t$ 的策略梯度方差正比于 $(R(\tau)-b)^2$；同一 baseline 被 $T$ 个动作共享时，总方差按 $\mathcal O(T\cdot\mathrm{Var}[R])$ 放大。$T$ 从 $10$ 扩到 $100$，方差放大约 $10\times$，要维持相同梯度质量需成比例增 rollout；而 harness 环境下每条 rollout 的沙箱启动、代码执行、编译验证成本远高于 reasoning 任务，rollout 预算根本无法同比增长。[ArCHer](https://arxiv.org/abs/2402.19446) 实证了标准 PPO 在多轮任务上学不到有效策略；[RAGEN](https://arxiv.org/abs/2504.20073) 把这种退化归为"echo trap"——智能体在噪声梯度下塌缩到重复动作。

**Episode-level 粒度过粗，credit 方向与 turn 级事实不一致。** $\hat A^{\text{GRPO}}_i$ 把整条轨迹所有 token 的梯度方向钉死成同一符号：只要终端 $R(\tau_i)$ 高于组均值，**所有** turn（包括明显走错的中间 turn）都被加概率；反之，**所有** turn（包括中段正确的关键动作）都被减概率。长程轨迹里"前几 turn 错、靠最后自救成功"或"开局很好、结尾 off-by-one"的模式极为常见，episode-level 信用对它们同时给出单一正/负号，与事实相反的监督直接污染梯度。经典 RL 里 [Hindsight Credit Assignment](https://arxiv.org/abs/1912.02503) 事后投影终端回报、[RUDDER](https://arxiv.org/abs/1806.07857) 做 return decomposition，正是把 credit 从 "episode 级单一符号"细化回 "每步专属标量"的早期尝试——也是 agentic RL 中 hindsight CA 与 progress attribution 类方法的直接来源。

**Agentic RL 相对 reasoning RL 的四点结构性差异**，进一步决定了"加大 batch / 加深 PRM"不足以照搬 reasoning 的解法：

<p align="center"><img src="figures/challenges-agentic-rl.png" width="82%"/></p>

1. **随机环境转移**。Reasoning RL 的环境转移确定（字符串拼接），[VinePPO](https://arxiv.org/abs/2410.01679) 等可从中间状态廉价分叉做 MC value 估计；agentic RL 中工具调用、API、代码执行均带随机性，MC 重执行成本高甚至不可行，方法越来越依赖**事后（hindsight）分析**而非反事实重执行。
2. **部分可观测**。Agentic RL 是 POMDP——智能体看不到完整数据库 / 文件系统 / 他者内部状态。事后看似"错"的动作在当时信息下可能最优；理想的 CA 应能区分**决策错误**、**信息鸿沟**与**探索性动作**。
3. **异构动作**。同一轨迹混合规划、工具选择、参数填写、错误恢复、记账等本质不同的动作，责任分布高度不均：选错工具可能毁掉整条轨迹，格式不齐几乎无代价。Episode-level 信用对它们一视同仁，是 [CARL](https://arxiv.org/abs/2512.04949)、[HICRA](https://arxiv.org/abs/2509.03646) 的出发点。
4. **不可验证的中间状态**。Reasoning RL 的 PRM 范式（[Math-Shepherd](https://arxiv.org/abs/2312.08935)、[OmegaPRM](https://arxiv.org/abs/2406.06592)、[PURE](https://arxiv.org/abs/2504.15275)）依赖步骤级可验证性；agentic RL 中 `search(...)`、代码生成、navigation 的有效性只能事后或经环境反馈才知，驱动了 hindsight CA（[HCAPO](https://arxiv.org/abs/2603.08754)）、隐式 CA（[ITPO](https://arxiv.org/abs/2603.23550)、[iStar](https://arxiv.org/abs/2509.19199)）与特权 critic（[SWEET-RL](https://arxiv.org/abs/2503.15478)、[CriticSearch](https://arxiv.org/abs/2511.12159)）三类替代方案。

结论是：**agentic RL 不是 reasoning RL 的"更长版本"，而是结构上不同的信用分配问题**。下面四节按"在哪一层做、靠什么信号做"组织：Turn-level PO（直接在 turn 边界做优势估计）、PRM（把稀疏 outcome 稠密化）、Trajectory Management（聚焦关键 turn、过滤噪声样本）、Asymmetric AC（让 critic 用特权信息）。

## Optimization Directions for Agentic RL

下面六小节按"在哪一层做、靠什么信号做"组织：Turn-Level PO（直接在 turn 边界做优势估计）、PRM（把稀疏 outcome 稠密化）、Trajectory Management（聚焦关键 turn、过滤噪声样本）、Asymmetric AC（让 critic 用特权信息），并补充与 CA 正交的 Curriculum / Reward Shaping 与 Training Stability。

### Turn-Level Policy Optimization

本节只关心**算法骨架**——IS 在哪个粒度做、advantage 怎么从 $\{r^{i,k}\}$ 聚合——不讨论 reward 来源（留到 [PRM 章节](#process-reward-modeling)）、也不讨论任务指标。早期 [POAD](https://arxiv.org/abs/2405.15821)（把一次 LLM 响应视为单个语义动作以缩短 horizon）与 [StepAgent](https://arxiv.org/abs/2411.03817)（step-wise RL + 模仿–强化两阶段）确立了可行性；此后骨架分化集中在"IS 粒度 $u$ 选 token / chunk / turn，advantage 如何在 $u$ 上聚合"。

#### Unified Notation and Shared Objective

对 prompt $x$ 采样 $G$ 条 rollout $\{\tau^i\}_{i=1}^G$，第 $i$ 条分 $T^i$ 个 turn，turn $k$ 的动作为 $y^{i,k}$（token $y^{i,k,t}$），历史 $h^{i,k}$，outcome $R^i$。所有方法共享同一个 clipped 目标骨架：

$$
\mathcal L(\theta) = -\mathbb E\sum_{(i,u,t)}\min\!\bigl(\rho^{i,u,t}\hat A^{i,u},\ \mathrm{clip}(\rho^{i,u,t},1-\epsilon,1+\epsilon_{\text{hi}})\,\hat A^{i,u}\bigr) + \beta_{\text{KL}}\,\mathrm{KL}[\pi_\theta\|\pi_{\text{ref}}],
$$

其中 $u$ 是"advantage 单元"（token / chunk / turn / episode 之一），$\rho^{i,u,t}=\pi_\theta(y^{i,u,t}\mid\cdot)/\pi_{\text{old}}(y^{i,u,t}\mid\cdot)$，$u$ 内所有 token 共享同一标量 $\hat A^{i,u}$。方法差异只落在**两列**——IS 粒度 $u$、$\hat A^{i,u}$ 怎么聚合：

| Family | 代表算法 | IS 粒度 $u$ | $\hat A^{i,u}$ 聚合 |
|---|---|---|---|
| REINFORCE | RLOO | episode | 跨 rollout 的 LOO |
| REINFORCE | IPA | **chunk** | chunk-level REINFORCE baseline |
| GRPO | GiGPO | turn | episode 组 + anchor-state 组的加权 |
| GRPO | **Step-GRPO** | turn | 同 $k$ 列内跨 rollout 标准化 |
| PPO | Turn-PPO | turn | critic + turn-level GAE |

沿这张表从上到下方差控制代价递增、对 $r^{i,k}$ 尺度稳定性的要求也递增。

#### REINFORCE-family: RLOO / IPA

**RLOO** 是最朴素的 critic-free baseline：advantage 直接在 episode 粒度上用 leave-one-out 组比较，

$$
\hat A^i = R^i - \tfrac{1}{G-1}\sum_{j\neq i} R^j,\qquad u=\text{episode},
$$

$u$ 内所有 token 共享同一 $\hat A^i$。它和 [GRPO](https://arxiv.org/abs/2402.03300) 骨架唯一的差别是"LOO 均值 vs. 组标准化"，仍停留在 trajectory 层——下面两类方法的起点。

[IPA](https://arxiv.org/abs/2512.24873)（Interaction-Perceptive Agentic Policy Optimization, 2025.12）把 **IS 比例和 advantage 都从 token 抬到 semantic interaction chunk**——介于 token 与 turn 之间的语义单元（一次 reasoning-action segment 或一组紧密耦合的 tool-call + observation），不绑死 turn 边界。记第 $i$ 条 rollout 被切成 $\{c_1,\dots,c_{C^i}\}$，chunk $c$ 内 token 序列 $y^{i,c,t}$、历史 $h^{i,c}$：

$$
\rho^{i,c}=\prod_{t\in c}\frac{\pi_\theta(y^{i,c,t}\mid h^{i,c},y^{i,c,<t})}{\pi_{\text{old}}(\cdot)},\qquad \hat A^{i,c}=r^{i,c}-b(h^{i,c}),
$$

$$
\mathcal L_{\text{IPA}}(\theta)=-\mathbb E\sum_{i,c}\min\!\bigl(\rho^{i,c}\hat A^{i,c},\ \mathrm{clip}(\rho^{i,c},1-\epsilon,1+\epsilon)\,\hat A^{i,c}\bigr).
$$

<p align="center"><img src="figures/roll-token-chunk-sentence.png" width="72%"/></p>

与下文 Turn-PPO / GiGPO 的本质差异是**不把 turn 当天然原子单元**——琐碎 turn 合并、复杂 turn 切细；IS 累积也从 token 量级（$10^5$+）压到 chunk 量级。开放问题：chunk 边界如何鲁棒识别（现靠启发式或 LLM 判定）？

#### GRPO-family: GiGPO / Step-GRPO

GRPO 用组比较替代 critic，搬到 turn 粒度的难点是**怎么在 step 上定义组**。

<p align="center"><img src="figures/gigpo.png" width="76%"/></p>

**[GiGPO](https://arxiv.org/abs/2505.10978)**（NeurIPS'25）：episode + anchor-state 双层组。anchor 把前缀相似的状态聚成一类，组内按未来 return 归一化得 $\hat A^{\text{step}}_{\mathrm{cluster}(i,k)}$，再与 episode 组 $\hat A^{\text{epi},i}$ 加权：

$$
\hat A^{i,k}=\hat A^{\text{epi},i}+\alpha\,\hat A^{\text{step}}_{\mathrm{cluster}(i,k)}.
$$

弱点：harness 下 observation 是 stdout/stderr 文本，前缀匹配几乎失效；组内样本稀疏时退化不稳。软替代 [LaRe](https://arxiv.org/abs/2412.11120)（AAAI'25）用 LLM 从 episodic 轨迹抽 latent reward 投射每一步，绕过前缀匹配但加 LLM 评估成本。

<p align="center"><img src="figures/claw-rl.png" width="76%"/></p>

**Step-GRPO**（[OpenClaw-RL](https://arxiv.org/abs/2603.10165) 提出, 2026）：放弃状态聚类，改用 **step-index 列内标准化**——同 prompt 的 $G$ 条 rollout 在第 $k$ 步动作天然构成一组，

$$
\hat A^{i,k}=\frac{r^{i,k}-\mu^k}{\sigma^k+\epsilon},\quad \mu^k=\tfrac1G\sum_{i}r^{i,k},\ \sigma^k=\sqrt{\tfrac1G\sum_i(r^{i,k}-\mu^k)^2}.
$$

相比 GiGPO 显著简化：不需要状态相似度度量，只假设**同 $k$ 步的 rollout 大致可比**。开放问题：step-index grouping 隐含"轨迹对齐"假设——同 $k$ 步上不同 rollout 处于完全不同子任务（一条已开始测试、另一条还在 debug）时，列内标准化是否仍有意义？anchor 前缀匹配能否用语义 embedding 或 AST 替代？

#### PPO-family: Turn-PPO

[Turn-PPO](https://arxiv.org/abs/2512.17008)（EACL'26）把多轮交互显式重构为 Turn-Level MDP，以完整 turn 作宏观动作。critic $V_\phi(h^{i,k})$ 学 turn-level value（以历史 $h^{i,k}$ 为条件，与前文记号一致），TD 残差与 [GAE](https://arxiv.org/abs/1506.02438) 均在 turn 粒度：

$$
\delta^{i,k}=r^{i,k}+\gamma V_\phi(h^{i,k+1})-V_\phi(h^{i,k}),\qquad \hat A^{i,k}=\sum_{l\ge 0}(\gamma\lambda)^l\delta^{i,k+l}.
$$

IS ratio 与 value 都从 token-level 抬到 turn-level，避免跨 $\sim\!10^2$ 轮 token-level IS 的方差爆炸；代价是 critic 需要在 turn 这个更粗的粒度上稳定回归。开放问题：turn-level value 的容量与 actor backbone 是否共享？turn 长度悬殊（一次 `ls` vs. 一次 10K token 代码生成）时如何避免长 turn 被过度惩罚？


### Process Reward Modeling

上一节把 $r^{i,k}$ 当作外生输入；本节集中讨论它怎么来。我们只关心**过程奖励的数学形式**——给定一条轨迹片段，$r^{i,k}$ 或 token 级 $r^{i,k,t}$ 是如何被算出来的——不展开具体打分模型的训练 pipeline。reasoning 域里 [Math-Shepherd](https://arxiv.org/abs/2312.08935) / [OmegaPRM](https://arxiv.org/abs/2406.06592) / [PURE](https://arxiv.org/abs/2504.15275) 已经给出"用 MC rollout 估计 step value"的基线公式；下面是 agentic 场景下的几类变体。LLM-as-judge（[TARL](https://arxiv.org/abs/2505.11821)、[Tan et al., 2025](https://arxiv.org/abs/2509.14480)）本质是把 $r^{i,k}$ 外包给一个强模型，没有独立的数学结构，此处略过。

#### Agent-native PRM: AgentPRM

<p align="center"><img src="figures/agent-prm.png" width="72%"/></p>

[AgentPRM](https://arxiv.org/abs/2511.08325)（2025）同时训练两个 head，对应"未来可达性"与"已完成分量"：

$$
r^{i,k}_{\text{prom}}=\hat{\mathbb P}[\,\text{success}\mid h^{i,k}\,],\qquad r^{i,k}_{\text{prog}}=\hat{\mathbb E}\bigl[\,g(\tau^i_{1:k})\mid h^{i,k}\,\bigr],
$$

其中 promise 用"从 $h^{i,k}$ 继续 rollout 的成功率"以 MC 估计训练（Math-Shepherd 接口的 agent 版），progress $g(\cdot)$ 是任务定义的完成度标量（子目标数、测试通过比例等）。接入上层算法时常取 $r^{i,k}=\alpha\,r^{i,k}_{\text{prom}}+(1-\alpha)(r^{i,k}_{\text{prog}}-r^{i,k-1}_{\text{prog}})$——progress 差分使得"零和"直接对应"没进步"。

#### Information-gain reward: IGPO

<p align="center"><img src="figures/igpo.png" width="72%"/></p>

[IGPO](https://arxiv.org/abs/2510.14967) 把 turn-level 信用定义为 gold answer 的条件对数似然增量：

$$
r^{i,k}=\log P_{\pi_{\text{ref}}}(y^*\mid h^{i,k+1}) - \log P_{\pi_{\text{ref}}}(y^*\mid h^{i,k}),
$$

$y^*$ 是 gold answer，$\pi_{\text{ref}}$ 为固定参考模型。形式上是 KL 分解的逐步贡献——turn-aligned、可微、累加到 $R^i=\log P(y^*\mid h^{i,T})-\log P(y^*\mid\emptyset)$。因为需要 $y^*$，它在本质上是**特权 PRM**（与 asymmetric AC 思路相通）。

#### Implicit turn-level reward: ITPO

[ITPO](https://arxiv.org/abs/2603.23550)（2026.03）直接从策略自身的 log-prob 差取 per-turn 原始信号：

$$
\mathcal R_\phi^{i,k}=\log\pi_\phi(y^{i,k}\mid h^{i,k})-\log\pi_{\text{ref}}(y^{i,k}\mid h^{i,k}),
$$

再做**尺度归一化使得 per-turn 和严格等于 outcome**：

$$
\tilde{\mathcal R}_\phi^{i,k}=R^i\cdot\frac{\exp(\mathcal R_\phi^{i,k}/T)}{\sum_{k'}\exp(\mathcal R_\phi^{i,k'}/T)}.
$$

softmax 归一的两个作用：(i) $\sum_k\tilde{\mathcal R}_\phi^{i,k}=R^i$ 让它作为 $r^{i,k}$ 输入上一节任何 turn-level 算法（RLOO / Step-GRPO / Turn-PPO）都与 outcome-only 基线接口相容；(ii) 保持尺度稳定，尤其对需要 value 回归的 Turn-PPO 关键。[iStar](https://arxiv.org/abs/2509.19199) 走一条相关路线：用 DPO 目标训隐式 PRM，step-level reward 取两个策略 log-prob 差，再叠加 episode advantage 接入 PPO/GRPO。

#### Segment-level: AdaptSeg / SPO

当 turn 边界与语义边界不对齐时，把连续 token 聚合为 segment $s$ 再估 value：

$$
r^{i,s}=\hat V(h^{i,\text{end}(s)})-\hat V(h^{i,\text{start}(s)}),
$$

$\hat V$ 可以是 critic（[AdaptSeg](https://arxiv.org/abs/2411.00809), 2025，用 entropy / semantic-shift 切段）或 MC 估计（[SPO](https://arxiv.org/abs/2505.23564), 2025，GRPO-family、critic-free、用组内未来 return 均值当 segment baseline）。[Self-Guided PRO](https://arxiv.org/abs/2507.01551) 用同一思想重新定义 step-wise advantage。从公式看，segment 只是把 IPA 的 chunk 思想移到 reward 层——粒度选择本身就是一种 PRM 设计。

#### Token-level reward redistribution

把 outcome $R^i$ 重新分配回每个 token：

$$
r^{i,k,t}=w^{i,k,t}\cdot R^i,\qquad \sum_{k,t}w^{i,k,t}=1.
$$

权重 $w$ 的来源给出不同方法：[RED](https://arxiv.org/abs/2411.08302) 用 reward redistribution 网络拟合；[T-REG](https://arxiv.org/abs/2412.02685) 在 DPO/偏好优化框架内加 token-level 正则；[CAPO](https://arxiv.org/abs/2508.02298) 用 generative CA 网络直接生成 $w$。在 $10^5$+ token 的超长 agentic 轨迹上，$w$ 易被高频琐碎 token 稀释——这正是 IPA 跳到 chunk 粒度的动机。

### Trajectory Management

前两节给定了 $r^{i,k}$ 与 $\hat A^{i,u}$，默认把所有采样到的 token / turn / rollout 都灌进 loss。实际上很多样本**不该拿来训练**——被截断的残段、未成形的 tool-call、group 内全对或全错导致方差为 0 的 rollout、模型"自己打自己"的 echo-trap turn。本节就是在 loss 前加一层**样本门**：决定哪些 token / turn / 轨迹进入梯度，哪些被 mask 掉或整条丢弃。

#### Token/Turn-Level Masking: CARL / RAGEN

<p align="center"><img src="figures/carl.png" width="72%"/></p>

[CARL](https://arxiv.org/abs/2512.04949)（NeurIPS'25）用 token-level entropy 峰值识别 critical action，仅对这部分 token 回传梯度，非关键部分优势置 0——端到端性能不退、gradient update 量降约 72%。

<p align="center"><img src="figures/ragen-uncertainty.png" width="72%"/></p>

[RAGEN](https://arxiv.org/abs/2504.20073) 思路相反但形式类似：对信用估计方差高的 turn **降权**（而非保留），避免 echo trap（模型反复复读高奖励模式）。两者都是在已有 $\hat A$ 之上加软 mask：

$$
\hat A^{i,k,t}\leftarrow m^{i,k,t}\cdot \hat A^{i,k,t},\quad m\in[0,1].
$$

区别只在 $m$ 的取法（CARL: entropy 阈值；RAGEN: 1/方差）。开放问题：entropy 是关键性的必要非充分条件——有些关键动作模型其实"自信地选错"；过滤比例是否应随训练阶段动态调整？

#### Attribution-based variants

把"哪一步关键"从 entropy 代理换成显式归因。[Tran et al., 2025](https://arxiv.org/abs/2509.18314) 利用 rollout 的**树形结构**（共享前缀分支）在节点估优势，把组比较信号沉到 step；[Yin et al., 2025](https://arxiv.org/abs/2510.08899) 用 attribution score（类似 saliency）识别关键 step 并加权。信号更贴近因果贡献，代价是需要大量树形重执行或可靠的 attribution 估计器。

<p align="center"><img src="figures/tempo.png" width="72%"/></p>

#### Truncation-aware masking: MicroCoder-GRPO

[MicroCoder-GRPO](https://arxiv.org/abs/2603.07777)（2026）针对**长输出截断引入的虚假信用**：被 context / tool-call 限制提前截断的尾段其实不是"完整决策"，用它回传梯度会污染 advantage。核心是 **conditional truncation masking**——把截断 token 从 loss 排除（$m^{i,k,t}=0$ for truncated suffix）；外加 diversity-aware 温度与松弛 KL / clip。原文场景是单轮长输出代码生成，但同一 mask 直接适用于 harness 下的 turn 截断——与 CARL 互补：CARL 关注关键性，MicroCoder 关注完整性。

#### Rollout-Level Filtering

更粗一层的门：整条 rollout 是否进入这一轮更新。典型判据：(i) **group 方差为 0**——GRPO 组内全对或全错，advantage 恒为 0，留着只浪费显存，直接丢弃并重采；(ii) **信用估计不确定度过高**（RAGEN 的方差门也可用在 rollout 层）；(iii) **format/工具调用失败**直接 mask 出 advantage 计算。这类过滤不改 loss 形式，但对长程 agentic 的有效样本密度影响极大——rollout 本身昂贵时一条高质量样本胜过十条噪声。

### Asymmetric Actor-Critic

非对称 AC 让 critic 在训练时访问 actor 看不到的特权信息（ground truth、参考解、完整未来轨迹、编译器/单测输出），推理时只用 actor。这一思路在经典 RL 的 centralized-training-decentralized-execution 范式中已被验证；迁移到 LLM agent 的核心动机是：**长程任务的 value baseline 极难学，给 critic 一些"作弊"信号能显著降低梯度方差**。

#### SWEET-RL

[SWEET-RL](https://arxiv.org/abs/2503.15478)（Meta/FAIR, 2025）明确提出 privileged critic：训练时 critic 看到 reference solution，actor 仍只用标准观测。原文将其用于 [DPO](https://arxiv.org/abs/2305.18290) 风格的偏好优化——critic 直接生成 step-wise chosen/rejected 信号，而非接入 GAE。在 ColBench Backend 相对 MT-DPO 提升 6 个百分点。一个相关的理论线索是 [Rafailov et al., 2024](https://arxiv.org/abs/2404.12358)（"From r to Q*"）：DPO 式偏好差可被解释为隐式 Q 函数，意味着 privileged critic 即便不显式训练 $V$/$Q$，其 log-prob 差分也可作为 turn-level 价值的代理，这为"从 DPO 接口迁移到 PPO 接口"提供了形式化桥梁。

值得注意的开放接口：把同一 privileged critic 输出 scalar value、接入标准 PPO 的 GAE，是尚未充分验证的路径。

#### CriticSearch

[CriticSearch](https://arxiv.org/abs/2511.12159)（2025）面向 search agent 设计 **retrospective critic**：critic 是一个**冻结**的 LLM，在每一轮搜索结束后基于特权信息（标准答案、参考文档）事后给该轮 retrieval 打分。要点：

- Critic 不参与梯度更新，规避了非对称 AC 中 critic-actor 协同训练的不稳定。
- "Retrospective" 意味着看到 turn 之后的环境反馈再打分，比 on-policy critic 更准。
- 适合 search/tool-use 这类**单 turn 效用可独立判定**的任务。

#### Critic Capacity

经典 PPO 的惯例是配同尺寸 critic（7B actor + 7B critic），训练成本翻倍。在非对称 AC 中这一约定值得重新审视：

- [VinePPO](https://arxiv.org/abs/2410.01679) 完全去掉 critic，用 MC rollout 估计 value，证明在数学推理上小 actor 可稳定训练（前提是确定性环境）。
- 在非对称 AC 下，由于特权信息已包含大量答案相关结构，critic 理论上**只需学一个低维评估函数**，可能比 actor 更小。SWEET-RL、CriticSearch 都用了不大于 actor 的 critic。
- 反向考虑：长程 agentic 下特权上下文（完整 trace、单测日志）极长，critic 可能需要更大的 context window 而非更多参数。

开放问题：long-horizon agentic 下 privileged critic 的最小有效尺寸？harness 中的"特权信息"具体是什么——编译器输出、单测 pass/fail、git diff、文件系统快照——这些信号目前没有系统化的 ablation。

### Curriculum & Reward Shaping

CA 之外的另一条正交线：同样的算法，用不同的任务/奖励顺序也能显著影响信号质量。两项代表工作：


<p align="center"><img src="figures/in-context-rl.png" width="72%"/></p>

- **[ICRL](https://arxiv.org/abs/2603.08068)**（In-Context RL, 2026）把课程放在 **prompt scaffolding** 维度：跳过 SFT 冷启动直接 RL，但 rollout prompt 中先注入若干 in-context demonstration 教模型调用工具；训练推进时逐步抽减 demonstration，最终回到 zero-shot。把"难度"从任务侧搬到 prompt 侧——早期 demo 提供低成本成功 rollout 稳定初期 reward 信号，后期撤掉 scaffolding 强迫策略内化。对 harness 场景特别相关：SFT 合成成本高，而 demo prompt 可从单测、文档或既有轨迹自动构造。

- **[PRS + VSPO](https://arxiv.org/abs/2512.07478)**（2025）把 **Progressive Reward Shaping** 与 **Value-based Sampling Policy Optimization** 结合。PRS 是"稠密 → 稀疏"的奖励课程：训练早期用塑造奖励（子目标达成、格式正确等）稠密打分加速收敛，后期线性退化到只剩 outcome，避免模型长期依赖 shaping 而产生 reward hacking。VSPO 是配套的 rollout 采样策略——用当前 value 估计对候选 prompt 打分，优先采样**当前策略 value 方差大**（即"学得不稳、还有信息可挖"）的 prompt，而非无差别均匀采样。两者合起来既降前期噪声又降后期样本浪费。

<p align="center"><img src="figures/pilot-rl.png" width="72%"/></p>

- **[PilotRL](https://arxiv.org/abs/2508.00344)**（2025）**全局规划引导的渐进式 RL**：先用规划策略提供高层骨架，再逐步把执行子任务交还给 actor。从"易"（规划外给）过渡到"难"（全部自做），把 horizon 从第一个训练日开始就保持在可学习范围内。

这两项工作与 CA 算法是**相乘**关系：把 CA 方法换成更细粒度的 turn-level/PRM，curriculum 仍然是决定收敛速度与最终上限的独立维度，尤其在 harness 下 rollout 昂贵时更为关键。

### Training Stability

超长程 agentic RL 的梯度方差本身就大，再叠加 rollout 昂贵、off-policy 偏差累积，训练过程的工程稳定性比算法细节更常见地成为瓶颈。这一节的工作不是"提供新的 CA 范式"，而是让 CA 训练**能跑起来、能复现**。

- **[SORL](https://arxiv.org/abs/2511.20718)**（2025）专门处理 long-horizon LLM agent 的 **off-policy** 训练不稳定：通过 turn-level importance sampling 把跨轮的 IS ratio 聚合到 turn 粒度，并配合 **clipping-triggered normalization** 防止个别 turn 的极端 ratio 主导更新。在 harness 下 rollout 昂贵、必须复用历史轨迹的场景中，SORL 是让 off-policy replay 与 turn-level CA 协同工作的关键组件。
- **[Agent Lightning](https://arxiv.org/abs/2508.03680)**（Microsoft Research, 2025）不提出新算法，而是提供**解耦的训练架构**：把 agent 执行（rollout）与模型训练（gradient update）解耦，用轻量协议串联，使任意既有 agent 框架都能接入 RL 训练。价值在于让 CA 研究者把精力集中在算法上，而不必重复搭建 sandbox / 工具链桥接。

两者分别对应 agentic RL 工程现实的两面：off-policy replay 的算法稳定化（SORL）与执行-训练解耦的架构基建（Agent Lightning）。这类"非 CA 原创但必不可少"的工作中，哪一部分应由社区标准化、哪一部分留给具体项目，仍是悬而未决的问题。

## Discussion

把前面各节的方法放回"在哪一层做信用分配、靠什么信号做"这张坐标上：

| 类别 | CA 粒度 | 是否需要 critic | 是否需特权信息 | 主要代价 |
|---|---|---|---|---|
| Turn-PPO | turn | 是 | 否 | turn-level critic 训练成本 |
| GiGPO / LaRe / Step-GRPO | turn / step（前缀或 step-index 分组） | 否 | 否 | 前缀匹配 / LLM 评估 / rollout 步对齐假设 |
| IPA | semantic chunk | 否（REINFORCE） | 否 | chunk 边界识别 + off-policy 校正 |
| SWEET-RL / CriticSearch | turn | 是（asymmetric） | 是 | 推理时 critic 不可用；特权信号构造 |
| CARL / RAGEN / Tree-CA / Pinpointing | token / turn 软掩码或归因 | 与底层算法解耦 | 否 | 阈值调参或重执行/归因成本 |
| AgentPRM / IGPO / ITPO / iStar / AdaptSeg / SPO / SPA-RL / TARL | turn / segment（reward shaping） | 否 | 部分（IGPO 需 $y^*$） | judge 偏置、对齐假设或 MC 估计成本 |
| RED / T-REG / CAPO | token | 否 | 否 | 在 $10^5$+ token 轨迹下权重易被稀释 |
| ICRL / PilotRL / PRS+VSPO | 与 CA 正交（课程/塑造） | 视底层算法 | 否 | 阶段切换调度 |
| SORL / Agent Lightning | 与 CA 正交（稳定化/架构） | 视底层算法 | 否 | 工程复杂度 |

**几条可以看出来的共同趋势。** 一是**粒度在持续下沉，但落点不统一**：episode → turn → chunk → segment → token 各有代表工作，没有哪一层一致胜出，选择更多由任务结构（turn 边界是否天然）与 rollout 预算决定。二是**信号来源从"外部给"转向"内部挖"**：早期依赖独立 reward model 或 LLM-as-judge，近期的 ITPO / iStar / IGPO 都从策略自身 log-prob 或参考模型的似然差里榨出 turn-level 信号，不再加一个评分器。三是**特权信息被重新接受**：经典 AC 要求 actor-critic 对称观测，但 SWEET-RL、CriticSearch、IGPO 事实上都在训练时偷看了答案或参考解——这与 harness 场景"训练时有 ground truth、推理时没有"的天然不对称契合。四是**算法与工程被解耦**：SORL（off-policy 稳定化）、Agent Lightning（执行-训练分离）、curriculum 这些与 CA 正交的维度，经验上对最终性能的影响常常不逊于 CA 算法本身。

**尚未打通的几条接口。** 第一，**asymmetric critic 接入 turn-level GAE**——SWEET-RL 的 privileged critic 目前只喂给 DPO 式偏好差，是否能作为 $V(s)$ 插进标准 PPO 并在 long-horizon 上稳定，还没系统验证；[Rafailov et al., 2024](https://arxiv.org/abs/2404.12358) 的 $r \to Q^\star$ 给了形式化桥梁但缺实证。第二，**privileged critic 的 scaling law**——用 0.5B–1.5B critic 监督 7B+ actor 是否足够？harness 里的"特权信息"（单测日志、编译输出、git diff、文件系统快照）哪些真正有效、哪些只是噪声，目前没有系统 ablation。第三，**PRM 的横向基准**——LLM-judge / 隐式 log-prob / 信息增益 / 语义分段 / progress 这五类 turn-level 信号，谁在什么任务上更好，至今没有在同一 harness benchmark 上严格对比过；这既是方法学空白，也是社区基准的缺口。第四，**chunk / segment 边界识别**——IPA、AdaptSeg 都指向"语义自然单元"这个方向，但目前仍靠启发式或 LLM 判定，一个稳定、可训练的边界识别器是 turn-free 方法能否规模化的瓶颈。

**一条更大的判断。** Reasoning RL 的核心挑战是"怎么把终端奖励摊到数千 token"；agentic RL 真正困难的地方在于**环境随机、部分可观测、动作异构**——这三点决定了 reasoning 里行之有效的 MC value 估计和 step-level PRM 不能直接搬过来。与其把 agentic RL 当成 reasoning RL 的长程版本继续加 batch、加 PRM 头，不如承认它是一个结构上不同的问题：信用分配的信号既不必来自 reward model、也不必来自 critic，而可以来自策略自身的似然、来自事后的环境反馈、来自特权侧信道，甚至来自 curriculum 对 horizon 的主动控制。把这些异质信号在同一套 turn-level 目标下组合起来，可能才是长程 agentic RL 的真正形态。

## References

- Arjona-Medina, J. A., Gillhofer, M., Widrich, M., Unterthiner, T., Brandstetter, J., & Hochreiter, S. (2019). [RUDDER: Return Decomposition for Delayed Rewards](https://arxiv.org/abs/1806.07857). *NeurIPS*.
- Cao, M., Zhang, S., Chang, X.-W., & Precup, D. (2025). [SCAR: Shapley Credit Assignment for More Efficient RLHF](https://arxiv.org/abs/2505.20417). *arXiv:2505.20417*.
- Chen, Y., Sun, Y., Wang, H., Zhang, X., Shen, X., Li, W., & Zhang, W. (2026). [Contextual Counterfactual Credit Assignment for Multi-Agent Reinforcement Learning in LLM Collaboration](https://arxiv.org/abs/2603.06859) (**C3**). *arXiv:2603.06859*.
- Cheng, J., Xiong, G., Qiao, R., Li, L., et al. (2025). [Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning](https://arxiv.org/abs/2504.15275) (**PURE**). *ICML*.
- DeepSeek-AI. (2025). [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948). *arXiv:2501.12948*.
- Deng, Z., Dou, Z., Zhu, Y., Wen, J.-R., Xiong, R., Wang, M., & Chen, W. (2024). [From Novice to Expert: LLM Agent Policy Optimization via Step-Wise Reinforcement Learning](https://arxiv.org/abs/2411.03817) (**StepAgent**). *arXiv:2411.03817*.
- Fei, W., Kong, H., Liang, S., Lin, Y., et al. (2025). [Self-Guided Process Reward Optimization with Redefined Step-Wise Advantage for Process Reinforcement Learning](https://arxiv.org/abs/2507.01551). *arXiv:2507.01551*.
- Feng, L., Xue, Z., Liu, T., & An, B. (2025). [Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978) (**GiGPO**). *NeurIPS*.
- Feng, L., Zheng, L., He, S., Zhang, F., & An, B. (2026). [Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems](https://arxiv.org/abs/2602.08847). *arXiv:2602.08847*.
- Guo, Y., Xu, L., Liu, J., Ye, D., & Qiu, S. (2025). [Segment Policy Optimization: Effective Segment-Level Credit Assignment in RL for Large Language Models](https://arxiv.org/abs/2505.23564) (**SPO**). *arXiv:2505.23564*.
- Harutyunyan, A., Dabney, W., Mesnard, T., Azar, M. G., Piot, B., Heess, N., van Hasselt, H., Wayne, G., Singh, S., Precup, D., & Munos, R. (2019). [Hindsight Credit Assignment](https://arxiv.org/abs/1912.02503). *NeurIPS*.
- Hong, H., Yin, J., Wang, Y., Liu, J., et al. (2025). [Multi-Agent Deep Research: Training Multi-Agent Systems with M-GRPO](https://arxiv.org/abs/2511.13288). *arXiv:2511.13288*.
- Huang, M., Zhang, L., Li, Y., Wu, Y., & Liu, J. (2026). [SketchVL: Policy Optimization via Fine-Grained Credit Assignment for Chart Understanding and More](https://arxiv.org/abs/2601.05688). *arXiv:2601.05688*.
- Jiang, Y., & Ferraro, F. (2026). [SCRIBE: Structured Mid-Level Supervision for Tool-Using Language Models](https://arxiv.org/abs/2601.03555). *arXiv:2601.03555*.
- Kazemnejad, A., Aghajohari, M., Portelance, E., Sordoni, A., Reddy, S., Courville, A., & Le Roux, N. (2025). [VinePPO: Refining Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2410.01679). *ICML*.
- Li, C., Elmahdy, A., Boyd, A., et al. (2025a). [Stabilizing Off-Policy Training for Long-Horizon LLM Agent via Turn-Level Importance Sampling and Clipping-Triggered Normalization](https://arxiv.org/abs/2511.20718) (**SORL**). *arXiv:2511.20718*.
- Li, E., Ren, J., & Yan, C. (2026a). [Scaling Multiagent Systems with Process Rewards](https://arxiv.org/abs/2601.23228) (**MAPPA**). *arXiv:2601.23228*.
- Li, J., Li, L., Chang, T.-w., Kuang, K., et al. (2024a). [RED: Unleashing Token-Level Rewards from Holistic Feedback via Reward Redistribution](https://arxiv.org/abs/2411.08302). *arXiv:2411.08302*.
- Li, J., Zhou, P., Meng, R., Vadera, M. P., Li, L., & Li, Y. (2025b). [Turn-Level Optimized Policy Optimization for Multi-Turn LLM Agents](https://arxiv.org/abs/2512.17008) (**Turn-PPO**). *EACL 2026*.
- Li, Y., Zhang, X., Lu, W., Tang, Z., Wu, M., Luo, H., Wu, T., Peng, Z., Mi, H., Feng, Y., Tan, N., Huang, C., Chen, H., & Shen, L. (2026b). [Who Deserves the Reward? SHARP: Shapley Credit-Based Optimization for Multi-Agent System](https://arxiv.org/abs/2602.08335). *arXiv:2602.08335*.
- Li, Y., Xiong, S., Chen, G., Li, X., et al. (2024b). [Adaptive Segment-Level Reward: Bridging the Gap Between Action and Reward Space in Alignment](https://arxiv.org/abs/2411.00809) (**AdaptSeg**). *arXiv:2411.00809*.
- Li, Y., Jiang, Z., Zhang, B., Zhang, M., Zhao, J., & Xu, Z. (2025c). [Do We Really Need a Mixing Network for Credit Assignment in Multi-Agent Reinforcement Learning?](https://arxiv.org/abs/2504.12961) *arXiv:2504.12961*.
- Li, Z., Tian, W., Ban, Y., Chen, J., Zhang, H., Liu, Y., & Zhuang, F. (2026c). [Counterfactual Credit Policy Optimization for Multi-Agent Collaboration](https://arxiv.org/abs/2603.21563) (**CCPO**). *arXiv:2603.21563*.
- Liu, X., Wang, K., Wu, Y., Huang, F., et al. (2025). [Agentic Reinforcement Learning with Implicit Step Rewards](https://arxiv.org/abs/2509.19199) (**iStar**). *arXiv:2509.19199*.
- Lu, K., Chen, C., Wang, X., Cui, B., Liu, Y., & Zhang, W. (2025). [PilotRL: Training Language Model Agents via Global Planning-Guided Progressive Reinforcement Learning](https://arxiv.org/abs/2508.00344). *arXiv:2508.00344*.
- Luo, J., et al. (2026). [In-Context Reinforcement Learning for Tool Use in Large Language Models](https://arxiv.org/abs/2603.08068) (**ICRL**). *arXiv:2603.08068*.
- Luo, L., Xu, Y., Sahoo, A., Lu, C., Hsu, K., Li, H., Patel, R., & Wu, T.-W. (2024). [Improve Mathematical Reasoning in Language Models by Automated Process Supervision](https://arxiv.org/abs/2406.06592) (**OmegaPRM**). *arXiv:2406.06592*.
- Luo, X., Zhang, Y., He, Z., Wang, Z., Zhao, S., Li, D., Qiu, L. K., & Yang, Y. (2025). [Agent Lightning: Train Any AI Agents with Reinforcement Learning](https://arxiv.org/abs/2508.03680). *Microsoft Research, arXiv:2508.03680*.
- MicroCoder Team. (2026). [MicroCoder-GRPO: Stabilizing GRPO for Long-Output Code Generation via Conditional Truncation Masking and Diversity-Aware Sampling](https://arxiv.org/abs/2603.07777). *arXiv:2603.07777*.
- Nagpal, K., Dong, D., Bouvier, J.-B., & Mehr, N. (2025). [Leveraging Large Language Models for Effective and Explainable Multi-Agent Credit Assignment](https://arxiv.org/abs/2502.16863). *arXiv:2502.16863*.
- OpenClaw Team. (2026). [OpenClaw-RL: Train Any Agent Simply by Talking](https://arxiv.org/abs/2603.10165). *arXiv:2603.10165*.
- Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al. (2022). [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155) (**InstructGPT**). *NeurIPS*.
- Pignatelli, E., Ferret, J., Geist, M., Mesnard, T., van Hasselt, H., & Pietquin, O. (2023). [A Survey of Temporal Credit Assignment in Deep Reinforcement Learning](https://arxiv.org/abs/2312.01072). *arXiv:2312.01072*.
- Qu, Y., Jiang, Y., Wang, B., Mao, Y., Wang, C., Liu, C., & Ji, X. (2025). [Latent Reward: LLM-Empowered Credit Assignment in Episodic Reinforcement Learning](https://arxiv.org/abs/2412.11120) (**LaRe**). *AAAI*.
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). [Direct Preference Optimization: Your Language Model Is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (**DPO**). *NeurIPS*.
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2024). [From r to Q*: Your Language Model Is Secretly a Q-Function](https://arxiv.org/abs/2404.12358). *arXiv:2404.12358*.
- ROLL Team. (2025). [ROME: Training Long-Horizon LLM Agents with Interaction-Perceptive Agentic Policy Optimization](https://arxiv.org/abs/2512.24873) (**IPA**). *arXiv:2512.24873*.
- Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Hambro, E., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2024). [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761). *NeurIPS*.
- Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (**GAE**). *ICLR*.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (**PPO**). *arXiv:1707.06347*.
- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Li, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., & Guo, D. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (**GRPO**). *arXiv:2402.03300*.
- Shen, L., Zhang, Y., Ling, C. K., Zhao, X., & Chua, T.-S. (2025). [CARL: Focusing Agentic Reinforcement Learning on Critical Actions](https://arxiv.org/abs/2512.04949). *NeurIPS*.
- Su, J., Zeng, X., Liu, L., Luo, C., Chen, Y., & Zhuang, Z. (2025). [Enhancing Agentic RL with Progressive Reward Shaping and Value-Based Sampling Policy Optimization](https://arxiv.org/abs/2512.07478) (**PRS + VSPO**). *arXiv:2512.07478*.
- Tan, H.-Z., Yang, X.-W., Chen, H., Shao, J.-J., Wen, Y., Shen, Y., Luo, W., Du, X., Guo, L.-Z., & Li, Y.-F. (2026). [Hindsight Credit Assignment for Long-Horizon LLM Agents](https://arxiv.org/abs/2603.08754) (**HCAPO**). *arXiv:2603.08754*.
- Tan, W., Qu, X., Tu, M., et al. (2025). [Process-Supervised Reinforcement Learning for Interactive Multimodal Tool-Use Agents](https://arxiv.org/abs/2509.14480). *arXiv:2509.14480*.
- Tran, H., Yao, Z., & Yu, H. (2025). [Exploiting Tree Structure for Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2509.18314). *arXiv:2509.18314*.
- Wang, G., Dai, S., Ye, G., Gan, Z., et al. (2025a). [Information Gain-Based Policy Optimization: A Simple and Effective Approach for Multi-Turn Search Agents](https://arxiv.org/abs/2510.14967) (**IGPO**). *arXiv:2510.14967*.
- Wang, H., Leong, C. T., Wang, J., Wang, J., & Li, W. (2025b). [SPA-RL: Reinforcing LLM Agents via Stepwise Progress Attribution](https://arxiv.org/abs/2505.20732). *arXiv:2505.20732*.
- Wang, H., Chen, Y., Luo, L., et al. (2026). [Implicit Turn-Wise Policy Optimization for Proactive User-LLM Interaction](https://arxiv.org/abs/2603.23550) (**ITPO**). *arXiv:2603.23550*.
- Wang, H., Xu, Q., Liu, C., Wu, J., Lin, F., & Chen, W. (2025c). [Emergent Hierarchical Reasoning in LLMs through Reinforcement Learning](https://arxiv.org/abs/2509.03646) (**HICRA**). *arXiv:2509.03646*.
- Wang, P., Li, L., Shao, Z., Xu, R. X., Dai, D., Li, Y., Chen, D., Wu, Y., & Sui, Z. (2024). [Math-Shepherd: Verify and Reinforce LLMs Step-by-Step Without Human Annotations](https://arxiv.org/abs/2312.08935). *ACL*.
- Wang, Z., Wang, K., Wang, Q., Zhang, P., Li, L., Yang, Z., et al. (2025d). [RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning](https://arxiv.org/abs/2504.20073). *arXiv:2504.20073*.
- Wei, Q., Zeng, S., Li, C., Brown, W., et al. (2025). [Reinforcing Multi-Turn Reasoning in LLM Agents via Turn-Level Reward Design](https://arxiv.org/abs/2505.11821) (**TARL**). *NeurIPS*.
- Wen, M., Wan, Z., Zhang, W., Wang, J., & Wen, Y. (2024). [Reinforcing Language Agents via Policy Optimization with Action Decomposition](https://arxiv.org/abs/2405.15821) (**POAD**). *arXiv:2405.15821*.
- Xi, Z., Liao, C., Li, G., Yang, Y., et al. (2025). [AgentPRM: Process Reward Models for LLM Agents via Step-Wise Promise and Progress](https://arxiv.org/abs/2511.08325). *arXiv:2511.08325*.
- Xie, G., Shi, Y., Tian, H., Yao, T., & Zhang, X. (2025). [CAPO: Towards Enhancing LLM Reasoning Through Generative Credit Assignment](https://arxiv.org/abs/2508.02298). *arXiv:2508.02298*.
- Yang, M. Y. R., Bai, H., Wu, I., Yang, G., Setlur, A., & Kumar, A. (2026). [INT: Self-Proposed Interventions Enable Credit Assignment in LLM Reasoning](https://arxiv.org/abs/2601.14209). *arXiv:2601.14209*.
- Yao, J., Wang, R., & Zhang, T. (2026). [PRL: Process Reward Learning Improves LLMs' Reasoning Ability and Broadens the Reasoning Boundary](https://arxiv.org/abs/2601.10201). *arXiv:2601.10201*.
- Yin, J., Luo, H., Li, Z., Liu, Y., Liu, D., Li, Z., & Xu, X. (2025). [Pinpointing Crucial Steps: Attribution-Based Credit Assignment for Verifiable Reinforcement Learning](https://arxiv.org/abs/2510.08899). *arXiv:2510.08899*.
- Zhang, G., Zheng, L., Zhang, Z., Yu, G., Wen, Z., & Li, K. (2025a). [The Landscape of Agentic Reinforcement Learning for LLMs: A Survey](https://arxiv.org/abs/2509.02547). *arXiv:2509.02547*.
- Zhang, K., Zuo, Y., He, B., Sun, Y., et al. (2025b). [A Survey of Reinforcement Learning for Large Reasoning Models](https://arxiv.org/abs/2509.08827). *arXiv:2509.08827*.
- Zhang, Y., Huang, H., Song, Z., Zhu, Y., Zhang, Q., Zhao, Z., & Zhao, D. (2025c). [CriticSearch: Fine-Grained Credit Assignment for Search Agents via a Retrospective Critic](https://arxiv.org/abs/2511.12159). *arXiv:2511.12159*.
- Zhou, S., Xu, F. F., Zhu, H., Zhou, X., Lo, R., Sridhar, A., Cheng, X., Bisk, Y., Fried, D., Alon, U., et al. (2024a). [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854). *ICLR*.
- Zhou, W., Zhang, S., Zhao, L., & Meng, T. (2024b). [T-REG: Preference Optimization with Token-Level Reward Regularization](https://arxiv.org/abs/2412.02685). *arXiv:2412.02685*.
- Zhou, Y., Zanette, A., Pan, J., Levine, S., & Kumar, A. (2024c). [ArCHer: Training Language Model Agents via Hierarchical Multi-Turn RL](https://arxiv.org/abs/2402.19446). *ICML*.
- Zhou, Y., Jiang, S., Tian, Y., Weston, J., Levine, S., Sukhbaatar, S., & Li, X. (2025). [SWEET-RL: Training Multi-Turn LLM Agents on Collaborative Reasoning Tasks](https://arxiv.org/abs/2503.15478). *arXiv:2503.15478*.