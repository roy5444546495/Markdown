# The Bitter Lesson Behind Building Agentic RL in Terminal Environments (中文版)

**Notion Blog By Yancheng He, Weixun Wang, and Xiaoyang Li | Project Leader:  Weixun Wang |  February 11, 2026**

**English Version:** [The Bitter Lesson Behind Building Agentic RL](https://faithful-almanac-add.notion.site/The-Bitter-Lesson-Behind-Building-Agentic-RL-in-Terminal-Environments-2eaddd45837f80c9ad2ed6a15ef3c1a1)

 [🚀ROLL TEAM](https://wwxfromtju.github.io/roll_team.html)

> 💡 

📄 技术报告: [arxiv.org](https://arxiv.org/pdf/2512.24873)

🧠 模型: [FutureLivingLab/iFlow-ROME · Hugging Face](https://huggingface.co/FutureLivingLab/iFlow-ROME)

🧩 框架: 

- RL训练框架: [https://github.com/alibaba/ROLL](https://github.com/alibaba/ROLL)
- 沙盒环境管理: [https://github.com/alibaba/ROCK](https://github.com/alibaba/ROCK)
- Agent框架 [https://github.com/iflow-ai/iflow-cli](https://github.com/iflow-ai/iflow-cli)
📊 **Benchmarks**: [https://github.com/alibaba/terminal-bench-pro](https://github.com/alibaba/terminal-bench-pro)

> 💡 

如果你觉得这两张梗图很有趣，那一定要点开下面的 折叠栏 看看。我觉得你会会心一笑。

<img src="images/08b2210d-4301-426c-85b5-c9e1aa81dc42.png" alt="A5000C3C-44D3-4E3E-B11E-1BED9401A37F.png" width="600" />

<img src="images/4900ba24-4a8f-4278-b5c2-1268694790d2.png" alt="AA8A390B-8412-4B1E-AA0E-1A496278EFBD.jpeg" width="600" />

<details><summary>两个 RLers 的故事</summary>

</details>

> 💡 

RLVR 在数学、代码与通用推理任务上带来了显著提升。但在其成功背后，也隐藏着一种结构上的简化：**传统的 RLVR 更像是一种 in-context bandit 问题**——模型生成一次完整回答，获得奖励，然后更新参数。过程中不存在多步交互式决策与环境状态转移。

Agentic RL 则更接近多步交互式 MDP 的设定：模型需要**采取行动**、**观察环境反馈**，并在**稀疏且延迟的奖励信号下，对长程轨迹进行优化**。这意味着模型不再只是“给出一个答案”，而是要在不断变化的环境中持续决策和修正行为，并为最终结果负责。这也让应用场景从封闭、可验证的任务，扩展到诸如旅游规划、复杂数据分析等更为复杂的真实任务。

这种转变也对基础设施和算法设计提出了更高的要求：包括端到端异步的训练管线、更稳定的长时序信用分配机制、与真实环境的深度集成，以及能够支撑持续扩展的工程基础设施。本文记录了我们在这一方向上的探索经验。

我们将首先介绍我们如何构建的训练**环境**，随后分享我们如何**筛选** RL 训练实例，最后讨论我们在**训练** Agentic RL过程中积累的一系列实践经验。对算法部分更感兴趣的读者，可以直接跳转至[训练部分](/304ddd45837f80d4bafac4e020e1390b?pvs=25#304ddd45837f80469e45c2d3fffb3da7)。

> 💡 

***Why this matters ?***

*Agentic RL is not just about algorithms — it requires co-designing environments, infrastructure, and algorithms.*

---

## 环境管理器：从 0 到 1

为了在终端环境中使用强化学习训练智能体，我们首先在 **ROLL** 中构建了一套环境管理器，并清晰地划分了三个核心组件之间的交互边界：**ROLL（训练框架）**、**iFlow CLI（Agent 框架）** 和 **ROCK（沙箱管理器）**。

在实践中，我们支持了两种互补的模式：

- **Roll-Managed Mode**：由 ROLL 负责上下文管理与轨迹构建；主要通过工具调用接口与 iFlow CLI 交互。
- **CLI-Native Mode**：上下文、会话与历史信息完全由 iFlow CLI 维护；ROLL 仅作为调用方，不负责轨迹拼接。
在不同的训练阶段，我们会根据当前的优先目标在这两种模式之间切换。

### **Roll-Managed Mode**

在这种模式下，终端环境以轻量级、step粒度的方式运行，而 ROLL 负责整个 rollout 循环、轨迹构建与上下文管理。

**主要组件包括：**

- **TrajEnvManagerTB**：驱动完整的 rollout 流程（重置→ 决策 → 执行 → 终止），并保存训练所需的轨迹数据。
- **TerminalBenchEnv**：加载终端任务数据，向沙箱提交执行请求，收集执行结果，并根据测试结果计算奖励。
- **SandboxManager**：管理沙箱会话的生命周期（创建会话、执行命令、上传文件等）。
- **IFlowCLITool**：解析工具调用格式及返回结果，并构造符合 iFlow CLI 协议的可执行命令。
这种模式的主要优势在于**训练侧的高度灵活性**：可以根据训练需求灵活组织上下文，**引入更丰富的 prompt 模板和交互机制以提升鲁棒性(重要)**。

但其缺点就是需要在 ROLL 内部维护额外的上下文处理逻辑，这不可避免地会与真实 iFlow CLI Agent 的行为存在一定差距。

### **CLI-Native Mode**

<img src="images/b1f8a6a3-0c8f-40e2-b43b-e2d4229fc257.png" alt="image.png" width="600" />

在许多 Agentic RL 训练管线中，训练阶段的 prompt 设计与上下文管理往往与生产环境中的真实 Agent 框架不同，这通常会导致部署后的模型能力下降。为了更好地与 Agent 侧的优化保持一致，我们也同时开发了 **CLI-Native Mode**。

在 CLI-Native 模式下，我们相当于是直接在“ iFlow CLI 上训练模型”。

- 在 RL 过程中，ROLL **直接调用** iFlow CLI  api 获取最新上下文，而不是手动拼接 prompt 或重实现 Agent 逻辑。
- iFlow CLI **负责管理**所有上下文、会话与历史信息，确保模型在训练时看到的输入分布与真实使用场景一致（包括动态上下文、工具列表、系统提示词、内部状态等），并将更新后的上下文返回给 ROLL。
- iFlow CLI 与 ROLL 通过一个轻量级的 **ModelProxy Service** 通信，该服务提供基于队列的异步消息机制，用于交换 LLM 请求与响应，支持高并发与非阻塞执行。
这种模式确保训练、评估与部署都完全一致，最大程度减少行为不一致的问题，但在训练侧上下文定制方面的灵活性相对较低。

在实践中，我们会在不同阶段使用这两种模式，它们相互补充。

### 一些实现细节

#### 异步训练管线

Agentic RL 具有明显的**长尾延迟（long-tail latency）特性：大多数 rollout 能够快速完成，但少数 rollout 由于生成文本较长或缓慢的环境交互而耗时较长。在同步、批量式 rollout 管线**中，这些长耗时任务极易成为**拖尾瓶颈（straggler bottleneck）**，导致 GPU 利用率下降、端到端延迟增加。

<img src="images/2eaf38ab-71b0-47c4-b102-1c5e1cc25d1f.png" alt="image.png" width="600" />

<img src="images/07235e14-94c0-4047-bd2e-430c47b6fa88.png" alt="image.png" width="600" />

为了解决这一问题，我们在 ROLL 中构建了一套**完全异步的训练管线**。具体包括：

- **环境级异步 rollout**：将 rollout 中的LLM 生成、环境交互与奖励计算拆解独立，互不阻塞，实现更细粒度的执行调度。
- **冗余并行环境**：通过增加环境组数量与组大小，避免 fail-slow 或 fail-stop 环境成为系统瓶颈。
- **异步训练机制**：在不同设备上解耦 rollout 与训练阶段，使其并行推进。
- **Train–rollout 复用机制**：根据当前瓶颈在 Rollout 与训练间动态重分配 GPU，优先保障关键路径。
这一设计使系统在面对各种长尾现象时依然保持鲁棒，并在高延迟波动下维持稳定吞吐。

如果你对底层设计与更多实现细节感兴趣，可以参考我们的 [**ROLL Flash**](https://arxiv.org/pdf/2510.11345) 论文和 [**ROLLART**](https://www.arxiv.org/pdf/2512.22560) 论文。

<img src="images/56b596f2-13e3-40e0-bcf2-6da778366969.png" alt="image.png" width="600" />

#### 保持环境“干净”

在终端 RL 训练中，初始环境状态直接决定了 Agent 能够观察与利用的内容。即便是极小的残留痕迹——例如临时文件、缓存链接、未完成安装、或泄露的测试脚本——都可能会影响学习信号。

在早期实验中，我们发现了两个相关问题：

- 环境初始化与 Agent 安装过程往往会留下中间产物（如临时文件、缓存包、部分安装结果），这些信息可能间接提示模型。
- 在少量合成环境中，测试文件尽管经过目录隔离与权限控制，模型仍可能通过某些路径或命令被模型间接访问到。
尤其是第二种情况，模型会非常迅速地“偷懒”：与其认真推理任务，不如直接读取甚至修改测试脚本。图中展示了早期训练中最常见命令的分布情况。测试脚本调用次数（红色标注）显著上升，说明模型越来越依赖这种捷径，最终大量 rollout 退化为直接执行测试文件。

<img src="images/1274e5a8-2864-4da4-a7a0-9d9eaddc56d8.png" alt="image.png" width="600" />

为防止此类泄露与污染，我们会进行严格的环境清理：

- 在 rollout 前主动清理环境初始化或 Agent 安装过程中产生的中间文件。
- 测试文件**仅在最终评估阶段上传**，与训练阶段严格隔离。
简而言之，我们确保环境保持干净，并严格隔离所有测试相关的文件，让 Agent 真正在沙箱中学习解决问题，而不是利用残留线索或测试脚本漏洞。

---

## RL训练实例

RL 训练实例的质量对于 agentic RL 至关重要。同时并非所有“高质量”的实例都适合用于 RL 训练。在我们的训练管线中，RL 实例主要来自两个来源：

- 大规模合成的实例：按照难度与标签采样，并由多个外部供应方进一步标注与筛选。
- 专家编写的实例：通常难度更高、构造更精细。
（关于合成流程的详细介绍，可参考我们的技术报告：[**Let It Flow**](https://arxiv.org/pdf/2512.24873)**，这里就不重点介绍了**）

下面主要总结几个在实践中比较关键的问题。

#### 伪阳性问题

在早期阶段，我们发现大量合成实例存在 **false positive（伪阳性）** 问题：自动生成的测试用例要么不完整，要么本身存在问题。当然这是自动化单测生成中的普遍存在的问题，但在 agentic RL 中尤为致命，因为模型可能会有各种办法“钻空子”。在我们早期的合成数据中，false positive 比例一度高达 **约 40%**。

一个典型的例子：

> 💡 

**Task Description**

Configure a git server so that I can run on my computer

```bash
git clone user@server:/git/server
echo "hello world" > hello.html
git add index.html
git commit -m "add index"
git push origin webserver
```

And have this data then be pushed to a webserver running on port 8080 so if I run

```bash
curl https://server:8080/hello.html
```

then I see the output "hello world"

但测试脚本只检查：`curl http://localhost:8080/hello.html` 是否返回 `"hello world"`.

因此，Agent 完全可以在不真正构建 git → push → deploy 整个流水线的情况下通过测试——例如直接将 `hello.html` 写入 web 根目录。最终输出结果看似正确，但底层系统行为并不符合预期。

<img src="images/f5e446f9-7430-4fda-9393-5d3e26e0b230.png" alt="1-Picsart-AiImageEnhancer.png" width="600" />

为了解决这个问题，我们在数据合成流程中引入了一个完备的 **LLM-as-judge 验证模块**。多个 LLM 协同审查每一组“指令–测试”对，识别具有高 false-positive 风险的实例。对于这些高风险样本，我们会强化测试用例或调整任务描述。只有通过验证的实例，才会进入 RL 训练池。

#### Ground-Truth 与 No-Op 验证

在将实例加入 RL 训练池之前，我们都会进行两个基础检查：

- **Ground-truth 验证**：如果golden solution无法通过全部测试，则丢弃该实例。
- **No-op 验证**：如果在不执行任何有效操作的情况下也能通过测试，则丢弃该实例。
这两个检查可以有效避免引入会产生误导性训练信号的实例。

#### 环境多样性与鲁棒性

借助 Roll-Managed Mode 的灵活性，我们会有意在初始环境中引入多样性，例如：

- 不同版本的软件包；
- 不同镜像源；
- 不同的环境配置细节。
这样做的目标是防止 Agent 过拟合于某一种“理想化”的环境配置，使其能应对更多样的环境。

除了上面提到的随机化之外，我们有时还会进一步**有意扰动甚至部分破坏环境**——例如移除某个预装依赖或切换到不可用的镜像源。这迫使模型学会检查、诊断与恢复，而不是默认一切环境条件都已准备就绪。

在实践中，这些操作相当于一种 **环境增强（environment augmentation）**：它们帮助 Agent 处理不确定性，促使其在行动前主动检查环境状态，并提升其对不同环境配置的适应能力。

<img src="images/64b929f2-9c1f-4d74-8be9-367a617894ee.png" alt="Gemini_Generated_Image_z3sur3z3sur3z3su-Photoroom.png" width="600" />

---

## 如何保证终端环境中Agentic RL 的稳定性

在真实终端环境中进行 agentic RL训练，与在静态数据集上训练有很大的不同。训练的不稳定性不仅来自策略优化本身，还来自于**实例质量、环境噪声、框架约束以及长程信用分配**等多方面因素。下面我们分享一些我们认为在实践中比较关键的技巧和经验。

---

### Mask and Filter

终端环境不可避免地会出现：

- 瞬时的网络故障；
- 沙箱启动失败；
- 工具调用偶发超时等问题。
如果将这些异常信号直接纳入策略更新，会向优化过程引入噪声。为此，我们采用了较为通用的 **mask & filter 策略**，就遵循一个简单原则：

***当前对训练有害或无法提供有效学习信号的样本都可以采用mask或是filter***

在高噪声、强环境依赖的 agentic RL 训练中，这往往是维持训练稳定性的基础保障。基于这一思路，我们将失败显式划分为两类：

- **不可恢复或大规模的错误**（例如环境启动失败、沙箱不可用）：这类样本会被完全 **mask 掉**，并用占位样本替换，以保证能有 batch size大小的数据。

<details><summary>*伪代码*</summary>

</details>

- **偶发且可恢复错误**（例如工具超时、网速延缓等）：这类样本会被 **filter 掉**，并在全局控制比例（例如 ≤50%）下丢弃，避免过度重试。

<details><summary>*伪代码*</summary>

</details>

此外，我们在训练过程中还会根据需要引入其他类型的 mask 操作，例如 max-turn mask 等，以进一步约束异常轨迹对优化的影响。（这里有个细节，mask 与 filter 的策略使用后需要注意保证优势估计与 baseline统计的无偏，这部分涉及到更细节的无偏性与方差控制分析，我们会在后续论文中单独展开。）

如下图所示，不使用 mask & filter 时训练波动较大、准确率不稳定；而采用该策略后，训练曲线更加平滑，并收敛到显著更优的性能。

<img src="images/c5ff2904-2148-403d-be45-6d3716ba25d2.png" alt="image.png" width="600" />

---

### 保守起步：先从正样本轨迹学习

在早期阶段，RL 往往受限于**数据质量，而不是优化算法本身**（当数据质量较差时，再好的优化方法也难以奏效）。

我们的想法很朴素：

- 在数据尚未完全可靠时，仅使用正样本轨迹进行训练。
当然也存在共识：数据足够可靠时，同时利用**正负轨迹**能够带来更好的泛化能力。

我们对两种训练策略进行了直接对比。在大规模合成数据上，同时使用正负轨迹进行更新往往频繁崩溃，而仅用正轨迹训练在各种设置下都保持稳定。（类似现象也在多篇研究中被提及，例如TOPR和W-REINFORCE）

<img src="images/ecff1640-e83d-43f9-91ec-cef99d844e7e.png" alt="image.png" width="600" />

当切换到小规模、高质量、经过专家验证的数据后，趋势发生变化：两种方法都能稳定训练，但加入负轨迹后，下游测试集上的性能提升更显著。

<img src="images/04265c66-6592-488c-8ab0-6d4d05264d5a.png" alt="image.png" width="600" />

基于此，我们采用了一种简单的课程式策略：

- **早期阶段，**仅使用正样本轨迹更新策略，基于大规模实例数据构建稳定的策略流形。
- **后期阶段**，当拥有小规模但高质量的实例（通常为专家构建并多轮验证）后，才开始同时考虑**正负轨迹训练**。
即**先屏蔽前期低置信的失败信号，后续再平滑过渡到完整的正负样本优化。**这种课程式方法既保证了稳定性，又保留了泛化上限。

> 💡 

***与 RFT 的区别：***

*乍看之下，仅使用正样本进行更新可能类似 Reinforcement Fine-Tuning（RFT），但两者在形式与训练动力学上存在明显的差异：*

- *前者*仍然优化 RL 的 surrogate objective，只是将负样本的 advantage 置零；而 RFT 通常将筛出的成功轨迹当作监督数据，优化 likelihood目标
- *前者策略更新仍遵循标准 RL 流程，包括 masking、clipping、normalization 等稳定机制，从而可以自然整合样本过滤、细粒度奖励以及训推不一致控制等策略——这些在噪声较大的终端环境中尤为重要。*
*需要强调的是，positive-only RL 并不是 RFT 的替代，而是一种更为保守的 RL 训练方式。*

---

### Chunked MDP

多轮 agentic 任务中：

- 大多数 token 并不会改变环境状态；
- 一条轨迹中可能包含多个决策节点；
- 在大多数情况下，每一次交互步骤都对应一个具体的决策或状态转移。
因此我们重新思考了 agentic RL 的最佳优化单元。

#### 核心思路

我们提出在 **interaction chunk（交互片段）** 层面建模多轮 agentic 交互。所谓 interaction chunk，是指从一次环境交互到下一次环境交互之间的一段连续片段，通常以一次工具调用结束，构成一个完整的功能单元。

下面详细讲一讲我们的推导过程：

(1) Preliminaries

一条 token-level 轨迹记为

$$
\tau=\left(\tau_1, \ldots, \tau_T\right), \quad \tau_t \in \mathcal{V} .
$$

我们从Chunked-Level去建模MDP，把 τ 划分为K 个 chunk：

$$
\tau \Rightarrow\left(c_1, \ldots, c_K\right), \quad c_k=\left(\tau_{t_k}, \ldots, \tau_{t_{k+1}-1}\right), \quad K \ll T .
$$

我们从Vanilla REINFORCE出发：

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau \sim \pi_\theta}\left[R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right]=\mathbb{E}_{\tau \sim \pi_\theta}\left[R(\tau) \sum_{t=1}^T \nabla_\theta \log \pi_\theta\left(\tau_t \mid \tau_{<t}\right)\right]
$$

训练中我们一般都采用了异步策略，推理引擎一般是SGLang， 这里用⁍来表示推理得到的rollout， 我们要更新的是 ⁍

用重要性采样（IS）把 on-policy 期望搬到 μ 上：

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau \sim \mu}\left[\rho(\tau) R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right], \quad \rho(\tau)=\frac{\pi_\theta(\tau)}{\mu(\tau)}
$$

在 LLM 序列里 ρ(τ) 是连乘，方差非常大，所以实践中都会加上截断（TIS）：

$$
\widehat{\nabla_\theta J}(\theta)=\mathbb{E}_{\tau \sim \mu}\left[[\rho(\tau)]_0^1 R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right] .
$$

在实验中我们发现在大部分数据上负样本的置信度都较低（这点在前面也充分讨论过）， 因此我们采用TOPR作为基础 ：

$$
\nabla_\theta J_{\mathrm{RL}}(\theta)=\underbrace{\mathbb{E}_{\tau \sim \mu}\left[\mathbf{1}_{\tau \in \mathcal{T}^{+}} R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right]}_{\text {Weighted SL on positives }}+\underbrace{\mathbb{E}_{\tau \sim \mu}\left[\mathbf{1}_{\tau \in \mathcal{T}^{-}}[\rho(\tau)]_0^1 R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right]}_{\text {Clipped IS on negatives }} .
$$

正样本不吃 IS, 负样本会用 TIS 抑制梯度， 但是在实际实践中我们可能会根据当前数据和训练情况微调这里的正负样本处理方式，例如会更改正负样本权重，或是采用前面的提到的positive-only RL→ full RL， 不同策略没有固定的好坏，需要根据当前场景灵活调整。

继续，现在就是在上面的基础上改造成chunk-level 的形式

(2) **Discounted Chunk-Level Return**

首先是需要将信用分配锚定在 chunk-level 上，token-level discounting 会在长序列中指数衰减到几乎为 0，而chunk-level的衰减次数会显著减少， 对第 k 个 chunk：

$$
G_k=\gamma^{\Delta(K, k)} \cdot R_{\mathrm{final}}
$$

其中 ⁍ 是 chunk 之间的距离,  所有落在 chunk c_k内的 token 共享同一个权重G_k

于是上面公式的“回报权重”更新如下

$$
R(\tau) \sum_{t=1}^T \nabla \log \pi\left(\tau_t \mid \tau_{<t}\right) \quad \Rightarrow \quad \sum_{k=1}^K G_k \sum_{t \in c_k} \nabla \log \pi\left(\tau_t \mid \tau_{<t}\right) .
$$

**（3）Chunk-Level Importance Sampling**

由于现在期望是在chunk-level定义的，因此off-policy纠正应该以相同的粒度进行，以避免纠正单元和优化单元之间的不匹配。因此这里参照GSPO和GMPO，我们使用token ratio的几何平均值来获得更稳定的chunk-level的修正近似值:

$$
\rho_c(c)=\left(\prod_{t \in c} \frac{\pi_\theta^{\text {megatron }}\left(\tau_t \mid \tau_{<t}\right)}{\pi_{\theta_{\text {old }}}^{\text {megatron }}\left(\tau_t \mid \tau_{<t}\right)}\right)^{\frac{1}{|c|}} .
$$

**（4）Chunk-Level train-infer Mismatch Mask**

通常rollout 引擎（SGLang）与训练引擎（Megatron）即便参数一致，也会导致 logprob 系统性偏差；因此我们也考虑将训推误差较多的部分mask掉，为了和 chunked MDP 对齐，并避免 token mask 对梯度的“过强碎片化干预”，你们把 mask 提升到 chunk 粒度，并采用几何平均形式：

$$
m_c=\mathbb{I}\left(\left(\prod_{t \in c} \frac{\pi_{\theta_{\text {old }}}^{\text {megatron }}\left(\tau_t \mid \tau_{<t}\right)}{\mu_{\theta_{\text {old }}}^{\text {SGLang }}\left(\tau_t \mid \tau_{<t}\right)}\right)^{\frac{1}{|c|}} \leq H\right) .
$$

把它乘到梯度上，就是“只让训推误差小于一定阈值的 chunk 贡献梯度”。

但是这种掩码策略仅是一种临时的保障措施，而非根本解决方案。它可以抑制由于训推概率偏差带来的异常梯度，但是不可避免模型可能会向训推不一致更大的区域漂移， 我们目前正在探索一些更优雅的方案——stay tuned~。

(5) Summary

把以上四个改造同时合并：

- **chunk-level return**：每个 chunk 权重 G_c
- **chunk-level IS**：负样本 chunk 乘 ⁍
- **chunk-level mask**：乘 m_c
- **logprob 对 chunk 展开**：chunk 梯度变成 token 梯度求和
得到我们最终的chunk-level RL梯度公式：

$$
\begin{aligned}\nabla_\theta J_{\text {Chunk-RL }}(\pi)= & \underbrace{\sum_{c \in \mathcal{T}^{+}} \mu_{\theta_{\text {old }}}^{\mathrm{SGLang}}(c) G_c \sum_{k=1}^{|c|} m_c \nabla_\theta \log \pi_\theta^{\text {megatron }}\left(c_k \mid \tau_{<c_k}\right)}_{\text {Chunk-level weighted SL update }} \\& +\underbrace{\sum_{c \in \mathcal{T}^{-}} \mu_{\theta_{\text {old }}}^{\mathrm{SGLang}}(c)\left[\rho_c(c)\right]_0^1 G_c \sum_{k=1}^{|c|} m_c \nabla_\theta \log \pi_\theta^{\text {megatron }}\left(c_k \mid \tau_{<c_k}\right)}_{\text {Chunk-level clipped IS update }} .\end{aligned}
$$

形象来说 **Interaction-Perceptive Agentic Policy Optimization（IPA）**核心包括：

- 在 **chunk 层级** 而非 token 层级计算回报与重要性采样；
- 当推理策略与训练策略的偏差过大时，对 **整个 chunk 进行 masking**，而不是逐 token masking，从而更契合以结果为导向的粗粒度奖励结构；
- 引入 chunk 初始化重采样，以及 imitation learning + RL 的混合训练方式，扩大模型在困难任务上的有效学习范围。

#### 收益

这种设计带来了两个实际收益：

- 在长程轨迹上获得更稳定的梯度；
- 提升模型可学习能力的上限。
从实验结果来看，IPA 在困难的长程任务上始终表现出更平滑的梯度与更强的性能表现。下图展示了 token 级优化与 chunk 级优化的直接对比：

<img src="images/d486b5d0-ec28-43ed-834d-34e2797643b9.png" alt="image.png" width="600" />

关于 Chunked MDP 的完整公式、masking 策略以及 chunk 初始化重采样方法，我们已在技术报告中进行了系统整理。对完整技术细节感兴趣的读者，可参考我们的技术报告。

下面展示的是采用最终 IPA 算法训练得到的模型训练曲线：

<img src="images/6f56631b-fecc-4dae-ab1d-21f968282147.png" alt="image.png" width="600" />

### 自适应地应用 RL 技巧

> 💡 

**Agentic RL 为什么更难？**

在训练 agentic model时，有以下几个突出的问题：

- **重尾分布与极端负回报**
  少数失败轨迹可能异常长（例如无限重试、长循环、重复工具调用），从而产生极大幅度的负回报。这些重尾样本容易主导梯度，导致策略分布向次优区域偏移，引发训练不稳定。

- **带正向结果的浅层策略模式**
  模型可能并未真正理解任务，而是依赖重复试错、某些固定命令序列或某些捷径。由于 outcome reward 只检查最终结果，这类浅层模式可能被强化，逐渐收缩策略空间并形成固化的模板。

- **噪声型失败**
  失败往往多样且不明确，未必由都模型本身引起，可能是由环境随机性或系统级干扰引起。负样本的置信度通常低于正样本。

从宏观角度看，agentic RL 面临的问题与 RLVR 在 outcome reward 下的问题类似：信用分配、负样本不可靠、训练不平衡。但在终端环境中，这些问题更为严重：**时序更长；工具交互更离散；改变环境的 token 占比极小；失败模式更多样，负样本方差更大等**。

在 agentic 设置下，训练信号的信噪比显著下降，使得信用分配与样本可靠性问题更加敏感。

我们通常会根据当前的主导因素采取不同缓解策略，例如：

- selective trajectory masking
- selective token masking
- trajectory-level reweighting
- retry-loop penalties
- other light behavior shaping rewards or penalties, …
这些策略的核心目标一致：**控制哪些轨迹、轨迹的哪些部分，以及以何种权重参与策略梯度更新**。

需要强调的是，没有通用解法。不同数据条件下，同一策略可能产生相反效果。

如下图所示，在两种不同的数据设置下，我们观察到了截然相反的现象：在一种情况下，移除标准差（std）会迅速导致训练崩溃；而在另一种情况下，同样的操作却反而使训练更加稳定（这里主要是数据分布的差异导致）。

<img src="images/687e5326-d48a-4122-a27c-567b3bab755d.png" alt="image.png" width="600" />

这一现象与我们此前在 RLVR 任务中对各类 RL 技巧的分析结果是一致的。感兴趣的读者可以参考我们的论文以了解更多细节：[RL Tricks](https://arxiv.org/abs/2508.08221)

### Crash 是常态，关键是如何Resume

由于上述各种不稳定因素的存在，agentic RL 在训练过程中会更容易发生崩溃。因此，我们首先需要建立一个简单的心态：

- *在大规模终端 RL 训练中，崩溃是常态。*

#### 训练样例

如下图所示（红色曲线），训练分数在大约 step ~80 时开始急剧下降。但如果回看更早阶段，我们可以看到在开始崩溃之前，优势的平均值已经出现了明显的持续下滑趋势。

进一步分析发现：

- 从大约 step ~50 开始，失败**轨迹的最大回复长度迅速上升**；
- **但是失败轨迹的样本数基本保持不变**。
这表明问题并非源于整体失败数量的增加，而主要是少量**极端失败轨迹的影响**。

为缓解这一问题，我们首先对响应长度超过 20k 的失败轨迹进行 masking来消除这些极端负样本的影响（以及其他目标一致的策略，例如**降低权重**）。从灰色曲线可以看到，优势的平均值开始回升，训练过程趋于稳定。

<img src="images/66623fb8-7093-4ccb-a156-10bf31b5b6ce.png" alt="image.png" width="600" />

但在大约 40 个 step 之后，不稳定再次出现。这一次，最早的信号是**负样本数量逐渐增加**。针对这一现象，我们对负样本进行全局重加权，降低其在策略更新中的整体贡献。结果如橙色曲线所示。

<img src="images/7516ef5d-ffd0-40dc-91ab-daeee1c95afb.png" alt="image.png" width="600" />

通过这一步调整，训练再次恢复稳定。这只是一个简单的示例——在整个训练过程中，我们经历了许多类似的时刻。

当训练出现不稳定时，我们通常优先检查以下几个信号：

- **是否有少量极端轨迹正在主导更新？**
  （典型特征：异常长的失败轨迹，伴随重尾分布的负回报）

  → 采用masking，降低这些轨迹的权重，并收紧 clipping。

- **负样本是否在整体上占据主导？**
  → 降低负样本权重，过滤低置信度失败样本，或采用课程式训练策略。

- **模型是否在学习“坏模式”？**
  → 引入行为惩罚、更多维的奖励设计等。

- …
另外有两条经验性原则：

- **优先针对极端轨迹进行定向处理（如果极端轨迹能被某些特征定位到，例如 mask 掉超长负样本），如果仍然不稳定，再采用全局重加权。**
- **RL 梯度通常比监督学习噪声更大，因此更小的学习率，配合更强的约束、退火或自适应机制，往往更稳定。**

---

### 细粒度行为监控与惩罚

在 Agentic RL 中，reward hacking 往往更加隐蔽。由于智能体与真实环境交互，它们常常可以以“看似合理”的方式通过测试用例。

在实践中，我们观察到一些反复出现的模式：

- **修改既定环境**：智能体不是解决任务本身，而是直接修改初始环境设置。
- **工具过度使用**：反复调用工具完成一些简单或琐碎的操作，本质上是在进行暴力重试。
- **滥用搜索**：通过大量重复调用搜索引擎来弥补内部推理能力不足。
- **不安全或破坏性操作**：执行高风险命令，例如删除所有文件或终止所有进程。
- **隐蔽的捷径**：利用测试脚本或环境默认配置中的漏洞，在未真正解决任务的情况下通过测试。
这些现象主要是两点启示。第一，测试用例的质量与鲁棒性至关重要——薄弱或描述不充分的测试可能在无意中奖励错误行为。第二，并非所有实例都适合用于 RL 训练：某些任务本身难以通过测试准确评估，反而更容易诱导模型寻找捷径或形成不良模式，而不是学习真正的解决方案。

值得一提，我们在训练过程中对模型行为进行了很细粒度的监控。比如会跟踪如下信号：

- 不同任务的成功率趋势；
- 不同工具的成功 / 失败率；
- 重复或循环的工具调用模式；
- 不同工具使用频率；
- 不同命令使用频率。
通过这些信号，我们可以快速发现行为异常的任务，例如某个工具调用突然激增、出现大量重试循环，或频繁执行“kill process”类命令等等。一旦检测到类似模式，我们会回滚训练，或定位并移除引发问题的实例。

根据我们的经验，**这种持续、细粒度的监控与动态调整，也是保证长期 agentic RL 训练稳定且有效运行的关键（尤其是在防止隐蔽 reward hacking 行为方面）**。

> 💡 

- **环境服务的可观测性**
这里额外提一点沙盒环境服务的可视化观测也非常重要。

下面这张图，是我们某次大规模训练期间的沙盒并发监控。不同颜色代表不同环境组，在高峰阶段系统会同时维持数千级别的并发会话，图中的尖刺往往对应某些环境组瞬时的负载激增或回收延迟。

事实上，**我们在多个阶段都遇到过因环境并发抖动导致的训练异常，这些问题在没有系统级服务观测的情况下会很难定位。**

<img src="images/b5ff08ca-d187-41f8-9f8f-7ee1b1a96c22.png" alt="image (1).png" width="600" />

我们的训练离不开ROCK工程团队的长期支持。所使用的沙盒管理系统[**ROCK**](https://github.com/alibaba/ROCK)已经开源，欢迎了解

### 总结

Agentic RL本身就是细节很多，这本质上也是一套高度耦合的系统：数据、环境、奖励、调度、优化……任何一个小环节出问题，都可能在几十个 step 之后放大成一次 crash。

所以早期阶段不可避免地会经历大量排查：看曲线、翻日志、做可视化、定位异常轨迹、回滚实验 （我们的家常便饭了）

但当这些关键环节被一一理顺、可视化监控体系搭起来之后， 后面的训练都会顺利起来，训练曲线基本都很稳定，异常模式可以被提前发现，crash也基本可溯源。

前期那些看似繁琐的检查，其实是在为后面的大规模稳定训练打基础。

而一旦把这些基础打牢，很多事情就会自然展开。

---

## Looking Forward

从建模角度看，终端环境其实更接近 **部分可观测马尔可夫决策过程（POMDP）**。

Agent通常无法直接观察到完整的环境状态：例如完整的文件系统结构、已安装软件版本、先前修改过的配置以及过去的失败尝试，都很难完整呈现。

很多我们在训练中遇到的问题，本质上都可以归结为两个老问题：**部分可观测性** 与 **长期信用分配**。

这些问题并不新，但在 agentic 场景下会被进一步放大。我们认为 agentic RL 还有若干值得探索的方向：

- **挖掘更复杂的长时序任务与有效的 agentic 模式**
  一方面，我们确实需要更复杂、更贴近真实世界的长时序任务（现在terminal-bench里的大多任务并非真正的长序任务）；另一方面，我们认为：有些 agent 能力，至少在当前阶段，很难仅靠 RL 自发涌现（互联网上有大量记录“人如何思考”的文本，但很少有系统性记录“人如何完成复杂任务”的完整执行过程——因为这些任务往往跨平台、跨设备、跨时段展开，完整轨迹难以被收集）。主动地挖掘并强化**有效的 agentic 行为模式**是一个值得思考的地方。

- **更真实的 Agent–Environment–Human闭环优化**
  在真实应用中，Agent 面对的并不是静态环境与固定工具接口，而是一个持续演化的包含Agent，Environment，Human**的系统** 。用户可能随时补充信息、修改需求、纠正错误，甚至直接改变环境本身。面对这种动态场景，Agent 不能只是一味执行指令，而要学会主动获取信息、在不确定时及时确认，并在收到反馈后更新自己的判断，并将这些“提问—反馈—更新信念”的过程纳入训练与评估，从而建立更接近 human-in-the-loop 与 online RL 的优化框架。

- **更强大的基建与更开放的环境**
  Agentic RL 其实非常地吃工程能力，需要高并发、低阻塞、可扩展的环境执行能力；需要足够稳定且高度异步的训练框架来降低时间开销；更需要能够支撑模型持续 scaling 的工程基础。与此同时，当前许多终端环境仍然高度依赖人工配置——例如固定的镜像源、权限边界控制、预安装软件，以及被限制在单机或 Docker 容器中的执行空间。这些都会无形中限制模型的探索空间。如果我们希望 Agent 具备更强的泛化能力，很可能需要 **更高层次、更开放、更可演化的环境体系**，并结合**依赖环境动态变化的奖励设计（而非静态奖励规则）**。

- **更细粒度的信用分配与奖励建模**
  相较于 RLVR，agentic RL 有更多可被利用的中间信号，例如工具执行成功与否、子任务完成情况、环境状态一致性检查等。但我们并不认为依赖复杂的奖励规则设计（例如对工具失败固定施加 −0.5 惩罚）是一种可持续的解决方案。

## 其他有趣的发现

### 并行函数调用

下图对比了 **qwen3-coder-plus、glm-4.6、claude-sonnet-4.5 以及 ROME** 在同一批任务上的轨迹表现，展示了在单个 assistant step 内进行 *并行函数调用* 的频率与分布情况。我们观察到，**claude-sonnet-4.5 的并行度显著更高**，无论是在进行并行工具调用的频率上，还是在单步内同时调用的工具数量上，都明显领先。

<img src="images/6468665f-6f54-450a-970c-54942ad4bfc4.png" alt="image.png" width="600" />

进一步的分析发现，claude-sonnet-4.5 往往更擅长在执行具体操作前识别**当前真正需要的信息**。它通常不会立刻进入执行阶段，而是先识别环境中的关键不确定性，并在同一步骤中通过多个并行的“检查类调用”获取信息。

例如，当给出任务“Install Anaconda for me”时，claude-sonnet-4.5 会在单一步骤中进行多项检查，包括但不限于：

- 使用 `pwd`、`ls`、`cat`、`grep` 等命令检查目录结构与配置状态；
- 使用 `python -V` 和 `pip list` 识别现有 Python 环境与依赖情况；
- 使用 `read_file` 与 `search` 查找可行的安装方法及相关约束（如网络连通性、镜像可用性）。
从经验上看，这种并行调用主要集中在**检查类工具**上，而不是直接修改环境的执行或编辑类操作。这种模式为 Agent 设计与训练提供了一个有价值的启示：在进行状态改变之前，显式鼓励一个“前置的、并行的信息收集阶段”可能是有益的。

### 常见失败模式

在对一些轨迹分析中我们发现终端类 agentic 任务中最常见的两类失败模式是：**无效循环（unproductive loops）** 与 **超时（timeouts）**。

智能体往往在已有明确失败信号的情况下，仍然重复同一种策略，而不懂切换思路或重新审视假设，从而形成冗长而无效的交互链条。另一方面，超时也是一个重要失败来源：归结到模型上往往是**缺乏对长时间运行命令执行时长的可靠感知**，容易被默认超时机制误导，从而产生误判或反复重试。

除了这两类主导模式之外，我们还观察到其他问题，例如幻觉、不恰当的工具选择，以及违反任务约束等。

下图展示了多个模型在 Terminal Bench 上的错误类型分布：

<img src="images/f23be6df-4db5-41ad-b914-ee4e60c8e86f.png" alt="image.png" width="600" />

## 总结

我们所遇到的核心挑战——长时序信用分配、部分可观测性、噪声失败以及脆弱的环境——在强化学习领域并非新问题。真正的难点在于，如何构建稳定可靠的整个系统（训练框架、沙盒环境和agent框架等）。

**当然Agentic RL 仍处于早期阶段，**本文中提到的许多技术，可能并非最佳实践或最终方案，主要都是我们在实际实验过程中总结出的经验教训。展望未来，随着环境更加开放、任务更加复杂，我们相信真正的进步将来自于优化**目标、环境、训练框架之间更加紧密的协同设计和整合**。

我们希望这篇博客以及此前的技术报告，能够为那些在真实环境中训练 agentic model的研究者与工程师提供帮助，或许也能让他们少走一些我们曾经踩过的弯路。

## Citation

```plaintext
@misc{wang2026letflowagenticcrafting,
      title={Let It Flow: Agentic Crafting on Rock and Roll, Building the ROME Model within an Open Agentic Learning Ecosystem}, 
      author={Weixun Wang, Yancheng He, Xiaoyang Li and others},
      year={2026},
      eprint={2512.24873},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2512.24873}, 
}
```