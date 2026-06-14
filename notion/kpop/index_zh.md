# 𝑲𝑷𝒐𝒑：用自适应掩码区间驯服强化学习中的训练–推理不一致

[Jia Guo](https://x.com/Jia__Guo)⁍, [Yan Sun](https://yan-sun-x.github.io/)⁍, Zhenyu Huang⁍, Zihao Wang⁍, Zujie Wen⁍, Zhiqiang Zhang⁍, Jun Zhou⁍, [Stanley Kok](https://www.comp.nus.edu.sg/~skok/)⁍

⁍同等贡献  ⁍项目负责人  ⁍实习期间完成

⁍蚂蚁集团  ⁍新加坡国立大学

进行中 | 发布于 2026 年 5 月 26 日

> 𝑾𝒉𝒆𝒓𝒆 𝒕𝒓𝒖𝒔𝒕 𝒉𝒐𝒍𝒅𝒔, 𝒅𝒂𝒏𝒄𝒊𝒏𝒈 𝒘𝒊𝒕𝒉𝒐𝒖𝒕 𝒇𝒆𝒂𝒓 𝒂𝒏𝒅 𝒈𝒓𝒐𝒘𝒊𝒏𝒈 𝒖𝒏𝒇𝒐𝒍𝒅𝒔.

> 💡 

**核心要点**：

- 在 [**IcePop**](https://ringtech.notion.site/icepop) 中，我们提出了双侧掩码以提升 MoE 模型的 RL 训练稳定性。但我们观察到，统一的固定比例约束隐含地假设各 token 间的不一致是同质的，无法刻画不同 token 概率所导致的异质化训练–推理差异。
- 因此我们提出 **KPop**，用二元 KL 散度替代统一固定比例约束，更好地刻画高概率与低概率区间之间的异质 token 级不一致。
- 实验上，无需修改 RL 基础设施、也无需引入诸如 routing replay 之类的额外机制，**KPop** 能够稳定地优化 RL 训练，在混合复杂推理任务和长周期 coding agentic RL 上均带来一致的性能提升，使我们的 `Ring-2.6-1T` 仅依靠纯 RL 训练即可在 `SWE-bench-Verified` 上突破 *76* 分。

## 训练稳定性中被忽视的一面

🔍 在我们的[**前一篇博客**](https://ringtech.notion.site/icepop)中已经指出，训练大规模 MoE 模型时，训练–推理不一致问题会进一步恶化。为了缓解这种不稳定性，我们提出了 **IcePop**：在 token 级别上施加比例掩码，定义一个策略梯度更新的"接受区间"。具体来说，当训练引擎与推理引擎之间的概率比 ⁍ 超出预设范围 ⁍ 时，意味着对该 token 而言两个分布之间存在显著差异，这类 token 因此被排除在梯度更新之外，让优化只发生在差异相对较小的 token 上。然而，在后续研究和实验中，我们观察到一个出乎意料的现象：随着训练推进，IcePop 掩码的 token 越来越少，但训练–推理差距却持续扩大（见图 1 左与中）。这种不断加剧的不一致，伴随着新生成 token 的训练概率逐渐下降，最终让优化越发不稳定、效果越来越差（图 1 右）。

> 我们开始怀疑：这种简单的固定比例约束，真的足以保证强化学习的稳定训练吗？

<img src="images/c9e5592e-34c5-44b8-b393-c8d8440dfd51.png" alt="image.png" width="600" />

此外，实验中我们发现 RL 训练对传统的固定比例约束所选用的参数极其敏感、脆弱。从右图可以看到，当我们收紧所选 token 的接受区间（⁍）时，训练–推理差异会急剧扩大，说明不当的掩码同样会导致训练不稳定。

<img src="images/a5cc8e71-111d-4747-9420-6b34815c671d.png" alt="image.png" width="600" />

## 重新审视统一固定比例区间

回顾 IcePop 的公式，

$$
\small{\begin{align*}\mathcal{J}_{{\text{IcePop}}}(\theta) &= \mathbb{E}_{x \sim \mathcal{D}, \{y_i\}_{i=1}^G \sim \pi_{\textcolor{red}{\text{infer}}}(\cdot \mid x; \theta_{\rm old})} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \Big[\mathcal{M}\Bigl(\frac{\pi_{\textcolor{blue}{\text{train}}}(y_{i,t} \mid x, y_{i,<t};\theta_{\text{old}})}{\pi_{\textcolor{red}{\text{infer}}}(y_{i,t} \mid x, y_{i,<t}; \theta_{\mathrm{old}})}; \alpha, \beta\Bigr) \right. \\ &\left. \qquad \qquad \qquad \qquad \quad \qquad \cdot \min \left( r_{i,t}\widehat{A}_{i,t}, \text{clip} \left( r_{i,t}, 1 - \varepsilon, 1 + \varepsilon \right) \widehat{A}_{i,t} \right) \right]\Bigg] &\end{align*}}.
$$

IcePop 在策略概率比上施加了统一的固定比例约束，使其落在一个全局固定区间 ⁍ 之内，并配合双侧掩码。这种固定比例阈值对所有 token 一视同仁，不考虑它们各自的概率。但现实中，比值的噪声并非在所有 token 上都均匀——比值的偏离程度本身就依赖于 token 概率。

因此，**IcePop 倾向于过度掩码低概率 token。**

<img src="images/cfd53073-952d-4ab0-b185-b76b49a2676d.png" alt="image.png" width="600" />

<details><summary>**为什么 token 概率会影响噪声？**</summary>

</details>

<details><summary>**对低概率 token 而言，固有噪声水平更高。**</summary>

</details>

## *KPop*：用 KL 散度约束不一致

KPop 用**对称二元 KL** 准则替代了 IcePop 的固定比例上下界。对于每个输出 token ⁍，我们计算 ⁍ 与 ⁍ 之间的二元 KL 散度——把整个词表视作"该 token vs. 其他所有 token"的二元划分。

$$
\small{\begin{align*}D_{\text{KL}}^B\!\left(\pi_{\textcolor{blue}{\text{train}}}(y_t) \| \pi_{\textcolor{red}{\text{infer}}}(y_t)\right) &= \pi_{\textcolor{blue}{\text{train}}}(y_t) \log\frac{\pi_{\textcolor{blue}{\text{train}}}(y_t)}{\pi_{\textcolor{red}{\text{infer}}}(y_t)} + \bigl(1-\pi_{\textcolor{blue}{\text{train}}}(y_t)\bigr)\log\frac{1-\pi_{\textcolor{blue}{\text{train}}}(y_t)}{1-\pi_{\textcolor{red}{\text{infer}}}(y_t)}\end{align*}}
$$

非对称变体只检查单一方向，要么前向、要么反向。对称的 KPop 掩码要求二元 KL 在*两个*方向上都足够小。

$$
\mathcal{M}_{\text{KPop}}(t) = \mathbf{1}\!\left[D_{\text{KL}}^B\!\left(\pi_{\textcolor{blue}{\text{train}}}(y_t) \| \pi_{\textcolor{red}{\text{infer}}}(y_t)\right) \leq \phi\right] \cdot \mathbf{1}\!\left[D_{\text{KL}}^B\!\left(\pi_{\textcolor{red}{\text{infer}}}(y_t) \| \pi_{\textcolor{blue}{\text{train}}}(y_t)\right) \leq \phi \right]
$$

<img src="images/35cba8c5-88f2-4572-8ce5-894e9cb00545.png" alt="Clipboard_Screenshot_1779706947.png" width="600" />

整个机制只由一个超参数 ⁍ 控制。

<details><summary>**为什么这能给出自适应的容忍度？**</summary>

</details>

<details><summary>**为什么容忍稀有 token 对学习很重要？**</summary>

</details>

### **对称 KL vs. 非对称 KL**

如果我们只检查前向 KL（下方最左图），会出现一个 ⁍ 满足约束的区域。这些 token 是推理引擎远比训练引擎更"自信"的那些，会产生极端的重要性采样比、破坏梯度稳定。同时强制反向 KL 能消除这种"漏网之鱼"，得到一个以对角线 ⁍ 为中心的对称接受带。

<img src="images/4f0e410d-ba41-4a3d-9fe8-8f8f430327d3.png" alt="kpop_1x3.png" width="600" />

## 实验

### 数学、Coding、逻辑、STEM 上的高级推理

我们在 [**Ring-flash-2.0**](https://huggingface.co/inclusionAI/Ring-flash-2.0)（总参 100B、激活 6.1B）冷启动 SFT 之后，开展了 RLVR（基于可验证奖励的强化学习）训练。训练数据由复杂推理任务混合而成，涵盖数学、coding、逻辑、STEM，每个任务都通过领域特定的规则化奖励进行验证。我们的结果表明，KPop 能够支撑稳定一致的 RL 训练；与之相对的 SFT 则常常受到严重的领域冲突和灾难性遗忘的困扰，因此 KPop 在多个推理基准上都带来了明显增益。

#### 训练动态

图 8 验证了 KPop 能有效支撑 MoE 模型的长周期稳定 RL 训练，即便 token 偏离持续扰动训练过程。如图 8 中所示，KPop 将训练–推理概率差距控制在一个有界范围内，而 IcePop 在大约 400 步之后便无法抑制 token 偏离。这种失控的偏离会逐步劣化采样 token 的质量（图 8 右绿色曲线）。相比之下，KPop 始终保持着更高质量的 token 分布，整个训练过程中 token 概率相对稳定。

更进一步，KPop 对训练–推理不一致表现出很强的鲁棒性。即使在显著的 token 偏离下，训练奖励仍能在 1000 步以上持续稳步提升，没有崩溃也没有早期饱和。与此同时，约从第 800 步起训练–推理差距开始扩大，被掩码 token 的比例也明显上升。这些观察说明：KPop 不仅在分布漂移下稳定了优化，还能随着训练–推理差距的变化动态调整其掩码区域。

值得一提的是，基线 IcePop 几乎不做干预，只 clip 掉约 0.2% 的 token；而 KPop 施加的掩码比例显著更大，介于 10% ~ 30%+。即便在如此强约束下，KPop 仍然能够进行稳定有效的 RL 训练，这同时印证了它的鲁棒性以及策略优化本身具备的内在稀疏性。

<img src="images/5eb84a50-3d22-4284-8848-8c6523655284.png" alt="image.png" width="600" />

<img src="images/f3c9001e-616b-449c-a7c3-86fb17732f06.png" alt="image.png" width="600" />

#### 基准结果

我们在多个具有挑战性的推理基准上评估了模型，包括 AIME25、HMMT25-Nov、ARC-AGI-2 和 LiveCodeBench。结果显示，KPop 在广泛的推理任务上都持续超越 IcePop，并且性能随训练推进还在不断改进。我们进一步对比了不同的掩码策略——非对称 KL、对称 KL，并配合不同的参数设置。评估结果表明，KPop 对参数选择高度鲁棒，在各种设置下都稳定优于基线。具体而言：在数学和 coding 任务上，使用相对宽松约束的对称 KL 表现更好；在逻辑推理任务上，则是更紧的对称 KL 取得了更高分。这意味着最优掩码策略与目标任务的特性相关，我们鼓励读者在具体场景中进一步探索参数和掩码模式的选择。

<img src="images/feae3fe3-0aef-4465-b118-3ea86ffefa48.png" alt="image.png" width="600" />

#### 被掩码 Token 的可视化

为了更直观地理解我们的方法，我们将训练过程中的掩码行为可视化。如图 10(a) 所示，IcePop 会激进地掩掉低概率区域的 token——包括那些位于左下区域、其实只有轻微偏离的 token。而 KPop 则把被掩码的 token 更均匀地分布在接受边界上：对于偏离较大的 token（例如左上和右下区域的那些），KPop 会自适应地掩掉更高比例。我们还对比了不同超参数下的可视化情况。如图 10(b)(c) 所示，更紧的约束（⁍ = 0.1）会过滤掉更多 token。

<img src="images/c1bee285-aaaa-4954-b4be-bbf5831ff463.png" alt="image.png" width="600" />

<img src="images/14137e89-38bd-43dd-af69-f001007d6110.png" alt="image.png" width="600" />

<img src="images/c0f5f320-4843-4819-b722-f9e8ac8383e8.png" alt="image.png" width="600" />

### 把 Agentic RL 扩展到长周期 Coding 任务

长周期 coding 任务是软件工程（SWE）领域中颇具挑战的一类问题，要求 agent 通过多步推理和多轮工具调用来求解复杂编程任务。为此，我们基于 function-calling（FC）能力开发了一个轻量级 agent 框架。该 agent 配备三个核心工具：(1) **bash** 用于命令执行，(2) **search & replace** 用于文件编辑，(3) **task_done** 用于任务结束信号。

我们以基于 [Ring-2.6-1T](https://huggingface.co/inclusionAI/Ring-2.6-1T)（总参 1T，激活 63B）的冷启动模型作为 SFT 基线，开始强化学习训练。RL 阶段使用了大约 **2,500 个实例**，源自 **1,550 个仓库**，覆盖 **30 多种编程语言**，包括 Python、Java、C、Rust、JavaScript 等。训练数据经过严格筛选以保证质量与多样性。Agent 训练在 [**AEnvironment**](https://github.com/inclusionAI/AEnvironment) 提供的沙盒上进行。

为防止模型通过信息泄漏来"刷"奖励信号，我们采用了两种保护机制：

1. **限制 Git 历史访问**：从 `git log` 命令中移除 `-all` 标志，将模型的可见范围约束到当前分支的提交历史。
1. **实时监控**：部署持续监控以发现训练中的奖励作弊行为。我们的分析显示，约 **0.2%** 的轨迹出现了作弊模式，这一比例处于可接受范围内，对实际训练几乎可以忽略。

#### 训练动态

在 KPop 支撑下，Ring-2.6-1T 在 SWE 任务上的奖励曲线在整个训练过程中稳步上升，从 **0.54** 升至 **0.68**，体现了策略的持续改进。我们还观察到，被掩码 token 比例与新生成 token 的概率走势紧密耦合，说明我们的方法能够有效适配当前策略产出的内在 token 分布。

<img src="images/4281d90a-16c3-49a0-8721-696c7136e732.png" alt="image.png" width="600" />

#### 基准结果

<img src="images/2b5c1bc9-dd32-4971-9b75-523da0af2f3b.png" alt="image.png" width="600" />

我们用这个轻量级 agent 在 SWE-bench Verified 上完成了 agentic RL 的 scaling，验证了 KPop 在大规模 agentic RL 上的潜力（从 **70.8**% 提升到 **76.28**%）。所有评测结果都是三次独立运行的平均值。

#### 被掩码 Token 的可视化

与传统推理任务相比，agentic 任务的 token 偏离程度更大。在大约 250 步内，token 就迅速沿反对角线弥散开来，说明有相当一部分 token 受到训练–推理不一致的影响。随着训练推进，偏离愈发明显且分散，伴随而来的是任务执行中工具调用次数的增加。即便在如此严重的偏离下，KPop 仍然能在**万亿规模**的 MoE 模型上支撑稳定的长周期 agentic RL，使训练在 800 步以上稳步推进。这正体现了 KPop 仅靠算法层面的设计就能解决训练–推理不一致问题的有效性。

<img src="images/3c597b28-7ec7-41e2-a0f0-43c4c2756d03.png" alt="image.png" width="600" />

## 结语

- 在 agentic 任务上，clip 比例更高，进一步证实了 agentic RL 比标准推理任务面临更严重的概率不一致。
- 有意思的是，我们只更新了 **70**%~**80**% 的 token，训练依然收敛得很好。这说明很大一部分 token 级梯度其实是冗余或带噪的，有选择地丢弃它们并不会带来损失。
- 这些发现指向了 RL 训练效率方面的一些有趣方向——通过更聪明的 token 选择，有望在不牺牲学习效果的前提下减少计算开销。

## 引用

```plaintext
@misc{KPop2026,
  title = {KPop: Taming Training–Inference Mismatch in Reinforcement Learning with Adaptive Masking Regions},
  url = {https://ringtech.notion.site/kpop},
  author = {Jia Guo and Yan Sun and Zhenyu Huang and Zihao Wang and Zujie Wen and Zhiqiang Zhang and Jun Zhou and Stanley Kok},
  year = {2026},
  month = {May},
}
```