<!-- arxiv: 2605.24220 | source: https://arxiv.org/html/2605.24220 -->
<!-- 中文翻译版,英文原文见 index.md -->

# Polar: 面向任意 Harness 的可扩展 Agent 强化学习

_Binfeng Xu、Hao Zhang、Shaokun Zhang、Songyang Han、Mingjie Liu、Jian Hu、Shizhe Diao、Zhenghui Jin、Yunheng Zou、Michael Demoret、Jan Kautz、Yi Dong_

## 摘要

语言 Agent 的强化学习越来越依赖于自定义 harness 来管理长上下文、多轮工具使用以及多 Agent 编排。然而把这些 harness 接入 RL 环境接口仍然很困难,而且常常会丢失重要的训练信号。我们用 Polar 来弥合这一鸿沟——一个面向任意 Agent harness、可扩展的异步 RL rollout 框架。Polar 把 Agent harness 当作黑盒:它代理 LLM API 调用,记录 token 级别的模型交互,并为训练重建 token 级保真的轨迹。每个 rollout 节点高效地并行管理运行时预热、Agent 执行、轨迹重建与评估,对外暴露异步服务端点,可以被独立的训练器大规模消费。这种解耦的设计让 Polar 与 Agent harness、训练基础设施、RL 算法都解耦,并提升长时 Agent 工作负载的算力利用率。我们用流行的代码 harness 在软件工程任务上训练 Agent,验证了 Polar 的有效性。仅使用简单的 GRPO,Polar 就把 Qwen3.5-4B 在 SWE-Bench Verified 上的得分分别提升了 22.6、4.8、0.6、6.2 个点(对应 Codex、Claude Code、Qwen Code、Pi 四个 harness)。我们进一步演示了 Polar 用于自定义 harness 之上的离线数据生成,并对轨迹重建策略做了消融。Polar 重写了其前作 ProRL Agent[^1],并已注册为 NeMo Gym 环境之一。

<img src="images/2605.24220_polar_arch.png" alt="Refer to caption" width="600" />

*图 1:Polar 架构概览。Polar 在隔离的运行时中跑一个已有的 Agent harness,并在 harness 与推理服务器之间放置一个模型 API 代理。代理转发模型调用、记录 token 级请求与响应数据并重建 RL 轨迹;rollout 网关则异步处理运行时预热、harness 执行、评估与训练器回调。这种解耦设计让 Polar 把 Agent 当作黑盒环境,在不同训练框架之间无缝扩展。*

## 1 引言

大语言模型的强化学习正在从短的单步任务转向 Agent 设定 ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026); [rllm2025](https://scholar.google.com/scholar?q=rllm2025)),这类设定需要与外部环境持续交互,例如代码仓库 ([swebench2024](https://scholar.google.com/scholar?q=swebench2024); [swegym2024](https://scholar.google.com/scholar?q=swegym2024))、网页浏览器 ([zhou2023webarena](https://scholar.google.com/scholar?q=zhou2023webarena); [deng2023mind2web](https://scholar.google.com/scholar?q=deng2023mind2web))、甚至完整的操作系统 ([xie2024osworld](https://scholar.google.com/scholar?q=xie2024osworld); [wang2025opencua](https://scholar.google.com/scholar?q=wang2025opencua)),并通过反复的工具调用 ([shao2024deepseekmath](https://scholar.google.com/scholar?q=shao2024deepseekmath); [guo2025deepseek](https://scholar.google.com/scholar?q=guo2025deepseek); [patil2025the](https://scholar.google.com/scholar?q=patil2025the)) 实现。这类设定常常产生数十步交互、数万 token 的长程轨迹。

<img src="images/2605.24220_rollout_style_vs.png" alt="Refer to caption" width="600" />

*图 2:Polar 把模型 API 代理作为 rollout 边界。传统 rollout 框架通常要求把 Agent 或 harness 逻辑改写到框架自有的环境 API 之后,这让训练器依赖于 harness 的特定集成代码,并可能错过原生执行路径的细节。Polar 反过来——保持 harness 不变,在 LLM API 边界放置一个兼容 provider 协议的代理;代理记录 prompt、采样 token、log probability 与响应,然后在 harness 之外重建可供训练器使用的轨迹。*

这一转变让训练目标本身成为 Agent RL 的核心系统问题。传统 RL 通常假设训练目标可以通过一个简单的标准化接口 ([brockman2016openai](https://scholar.google.com/scholar?q=brockman2016openai)) 暴露,从而让研究者主要关注 RL 算法本身。然而在 Agent RL 中,训练目标往往是一个复杂的软件系统 ([openai_codex_2026](https://scholar.google.com/scholar?q=openai_codex_2026); [anthropic_claude_code_2026](https://scholar.google.com/scholar?q=anthropic_claude_code_2026)):它可能涉及异构环境 ([nemo-gym](https://scholar.google.com/scholar?q=nemo-gym))、各种外部工具 ([zhang2026nemotronresearchtooln](https://scholar.google.com/scholar?q=zhang2026nemotronresearchtooln); [zhang2024offline](https://scholar.google.com/scholar?q=zhang2024offline))、长时工作流 ([swebench2024](https://scholar.google.com/scholar?q=swebench2024)),可能用不同语言实现,甚至以闭源二进制的形式分发 ([anthropic_claude_code_2026](https://scholar.google.com/scholar?q=anthropic_claude_code_2026))。

这就带来了巨大的集成负担。例如在构建 Agent RL 系统时,SkyRL-Agent ([skyrlagent2025](https://scholar.google.com/scholar?q=skyrlagent2025)) 和 PRIME-RL ([primerl2026](https://scholar.google.com/scholar?q=primerl2026)) 把 Agent 执行直接集成进 RL 流水线,要求用户把 Agent 适配到 RL 基础设施,而不是反过来让基础设施适应已有的 Agent 实现。这让设计变得不灵活:每一个新 Agent 或新 harness 通常都要做一次框架特定的集成。一些近期的系统试图让这种集成不那么侵入。比如 Agent Lightning ([agentlightning2025](https://scholar.google.com/scholar?q=agentlightning2025)) 与 rLLM ([rllm2025](https://scholar.google.com/scholar?q=rllm2025)) 通过引入标准化的 tracing 接口和 LLM 调用捕获机制来减轻这种负担,但仍要求 Agent 服从规定好的接口。所以这些系统降低了集成成本,却并未完全消除它。随着 Agent harness 愈发复杂,有些甚至不暴露内部实现,这些问题会越来越严重,让传统的 RL 集成变得困难甚至不可行。基于这些动因,我们探索一个核心问题:

*我们能否在不打开盒子的前提下,用 RL 训练 Agent?*

也就是说,既不动它们的 harness,也不强迫它们去适配某个 RL 框架。关键的观察是:虽然各种 Agent 在内部实现上千差万别,但每一个基于 LLM 的 Agent 都必须和模型对话。模型 API 这条边界提供了一个存在于 Agent 之外的通用接口。我们不再去集成 Agent harness,而是通过倾听 Agent 的 LLM 调用来训练它——捕获它的 prompt、采样 token、log probability、响应,把它们转成 RL 轨迹。在这种视角下,Agent 既能被当作黑盒,又能被训练。

基于这个直觉,我们提出 Polar:一个能把**任意** Agent 当作黑盒来训练的 Agent RL 基础设施。Polar 这个名字既呼应它源自 **P**r**O**r**L** **A**gent serv**R** ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026)),也象征它连接了 Agent 训练与部署的两个"极":训练环境与产品 harness。Polar 不再把 Agent harness 当作 RL 接口,而是把 Agent 的 LLM API 流量当作接口;它通过代理倾听模型调用,把它们转成训练用的轨迹与奖励,而 Agent 本身保持原样运行。

此外,Polar 把运行时启动、Agent 执行、轨迹重建、评估与训练器回调都隔离在异步服务边界之后。这让缓慢且长尾的 Agent rollout 能独立于 GPU 训练扩展,对外暴露一个与训练器无关的 rollout-as-a-service 接口,用于扩展高效的 RL 基础设施 ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026))。本工作的主要贡献概括如下:

- **基于代理的 rollout 与跨 Agent harness 的轨迹重建。** 我们提出一种范式:用 Agent 的 LLM API payload 作为 RL rollout 接口,让现有 harness 不改任何内部代码就能直接作为 RL 环境使用。
- **可扩展 RL 基础设施的 rollout-as-a-service 架构。** Polar 把任务提交、运行时启动、harness 执行、轨迹重建、评估与训练器回调都放在异步服务边界之后,天然契合现代 RL 基础设施的扩展方式。
- **Token 级保真的轨迹重建。** Polar 把原始模型请求转成 token 级保真的训练轨迹。我们提供保守的 per-request 重建,以及面向重型 rollout 的 prefix merging,并保留基于 registry 的可扩展接口。
- **真实代码 harness 上的端到端验证。** 我们在多个流行的代码 harness 上对 Polar 做了 RL 训练验证,并进一步演示了在自定义代码 harness 上的离线 SFT 数据生成。

## 2 相关工作

附录中的 Tab. 3 给出了 rollout 系统设计选择的简明清单。本节聚焦于这一对比背后的定性差异。

### 2.1 Agent RL 系统

第一波 LLM RL 基础设施基本假设 rollout 生成是训练器拥有的一个 Python 函数。多轮 Agent 让这一假设越来越站不住脚——多轮 Agent 的交互跨越大量模型调用与环境动作。ProRL Agent ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026)) 引入了多轮 Agent rollout 的服务边界,把沙箱启动、Agent 执行、奖励计算与训练过程分离。Polar 继承了"rollout 应当是一种服务"这一高层思路,但改变了集成契约:用户不再在 rollout 服务内部实现 Agent handler,而是提供一个 harness adapter 来准备配置并启动原生可执行程序;模型代理则从外部观察 harness。

SkyRL-Agent ([skyrlagent2025](https://scholar.google.com/scholar?q=skyrlagent2025)) 是一套面向多轮长程 Agent 的高效 RL 训练与评估全栈系统,SkyRL-Gym 通过 Gymnasium 风格的接口提供工具使用环境。SkyRL 的优势是在任务被表达为它的环境与 Agent 抽象之后,能高效训练。Polar 与之互补:它瞄准的是更早一步的系统问题——如何运行一个已存在的 harness,而其内部事件循环、工具格式、上下文策略都保持不变。

PRIME-RL ([primerl2026](https://scholar.google.com/scholar?q=primerl2026)) 关注大规模异步 RL,做了训练-推理分离、stale-policy 步长语义,以及 verifier 环境支持。Slime ([slime2025](https://scholar.google.com/scholar?q=slime2025); [sglang2024](https://scholar.google.com/scholar?q=sglang2024)) 类似地把 Megatron 训练和 SGLang rollout 引擎连接起来,并提供可定制的数据生成接口。这些系统解决的是流水线中的策略优化与推理扩展那一侧。Polar 不是替代型训练器,它是一个 rollout 底座,可以为异步训练器喂入来自比典型 verifiable-reward 函数更重的 harness 的轨迹。

### 2.2 低侵入的 Agent 仪器化

Agent Lightning ([agentlightning2025](https://scholar.google.com/scholar?q=agentlightning2025)) 提出了"训练-Agent 解耦"架构和一个统一的数据接口,把 Agent 执行转成可训练的 transition。rLLM ([rllm2025](https://scholar.google.com/scholar?q=rllm2025)) 类似地希望以最小代码改动跨框架训练 Agent,使用受跟踪的 client、装饰器、workflow 抽象与代理支持来收集 token id 与 log probability。两个系统都意识到:研究者不应该为了训练它们而重写整套应用。

Polar 在最小集成点的选择上有所不同。对许多代码与终端 Agent 来说,最可靠的接口不是 SDK 回调图,而是 harness 已经在用的 provider API 端点。因此网关代理就成了观测装置:它接受 Anthropic、OpenAI Chat、OpenAI Responses 与 Google 风格的请求,把它们翻译给本地推理后端,并记录训练所需的 token 级字段。这种选择比通用的可观测性仪器化更窄,但对实现为命令行程序、包管理工具或二进制的 harness 都更稳健。

### 2.3 SWE 任务评估与基准

Harbor ([harbor2026](https://scholar.google.com/scholar?q=harbor2026)) 评估了 Claude Code、OpenHands、Codex CLI 等系统,在容器化环境中运行,通过本地与云 provider 支持并行执行,并把原生 Agent 日志转成评估轨迹。这种评估优先的设计与 Polar 的"原生 harness"动机高度一致。差别在于模型边界与训练数据契约:Harbor 用 provider 特定的配置启动每一个 harness,并不提供一个能翻译 provider 协议、调度 harness 模型流量的网关;因此模型替换受限于原生 harness 与外部端点已经支持的范围——比如让 Qwen checkpoint 跑在 Claude Code 上,需要在 Harbor 之外有一个兼容 Anthropic 的端点。Polar 则在这条边界放上代理,让同样的 harness 执行能产出可被 RL 训练器直接消费的 token id、log probability、loss mask 与奖励。

SWE-bench ([swebench2024](https://scholar.google.com/scholar?q=swebench2024)) 把真实 GitHub issue 解决建立为一个需要仓库理解、编辑与可执行验证的基准。SWE-Gym ([swegym2024](https://scholar.google.com/scholar?q=swegym2024)) 沿这条线进一步提供了软件工程 Agent 的训练环境、verifier 与轨迹。这些工作负载是 rollout 基础设施的天然压力测试,因为它们组合了昂贵的运行时启动、稀疏的补丁级奖励、长尾的执行时间,以及很多让 harness 端状态偏离干净 evaluator 状态的机会。

### 2.4 Token 保真度与重 tokenize 漂移

Agent RL 中的训练信号只有在它附着于 behavior policy 实际采样的 token 上时才是正确的。但这在 Agent harness 中很难做到:provider API 可能返回的是文本、tool-call JSON、推理字段或流式事件,而不是推理后端实际使用的 token id 与 log probability。vLLM 与 Agent Lightning 关于"重 tokenize 漂移"的讨论强调:把一段对话解码再重新编码,可能产生与原生成不同的 token id ([vllmretokenization2025](https://scholar.google.com/scholar?q=vllmretokenization2025))。Polar 遵循同样的 token 保真原则,但把它推广到任意 harness rollout:生成的 assistant token 从推理响应中复制,非生成的间隙 token 从规范 prompt tokenization 中取,loss mask 只把 behavior policy token 标为可训练。

## 3 Polar

我们针对的是这样一类 Agent RL 任务:策略是通过一个已有的 harness 来执行的,而不是一个自定义的 rollout 循环。一个任务从一条指令和一个运行时开始;harness 会一边调用模型端点,一边使用工具、编辑文件、派生子 Agent、或管理上下文(压缩、注入、替换等)。执行结束后,evaluator 给出结果级或轨迹级奖励。rollout 系统必须把这些原生模型交互保留为训练器可用的轨迹:prompt 上下文、采样的 assistant token、可选的 behavior policy log probability、loss mask、奖励、出处信息。

### 3.1 架构

Polar 有两个核心组件:rollout 服务器与网关节点。rollout 服务负责协调任务和全局调度;网关节点执行 session、托管模型代理、构建轨迹、运行评估。这种切分让持久的任务管理与每个 session 的执行/捕获过程相互独立。

<img src="images/2605.24220_async_staging.png" alt="Refer to caption" width="600" />

*图 3:**Polar 中网关级的异步分阶段执行。一个网关把运行时初始化、就绪缓冲、harness 执行、运行后轨迹与评估工作分到隔离的 worker 池里。运行时准备与 evaluator 预热从关键路径上挪走,这样 CPU 重的运行时启动与长尾的评估就不会阻塞正在跑的 GPU 受限 Agent。***

##### Rollout 服务器。

rollout 服务接受一个 `TaskRequest`,并把它扩展成 `num_samples` 个独立的 session。Session 是调度单位:它有 session id、task id、超时预算、运行时规格、Agent 规格、轨迹构建器、evaluator 与回调 URL。服务把 session 分发给网关节点,持久化紧凑的终态结果,通过轮询暴露任务状态,并在 session 结束时接收网关回调。Sec. A.3 给出了一份代表性的 payload。

##### 网关节点。

一个网关拥有每个 session 的生命周期:它启动运行时、准备 harness、运行 harness 命令、从捕获的 completion 构建轨迹、评估输出、拆解资源、并返回结果。同一个网关也托管 harness 用于模型调用的代理端点。这种共置让 completion 捕获与 session registry 紧密绑定,避免再单独搭一套 trace 收集服务。

训练框架与 Polar 服务器是相互独立的。这些服务边界天然支持大规模高效的异步 RL。图 5(a) 给出了一个与 Slime 配合的例子:一个后台 worker 提交 Polar 任务,接收任务完成回调,把 trace 转成 Slime 的 `Sample` 对象,并做轨迹感知的奖励后处理。

### 3.2 Harness 与代理捕获

Polar 通过把原生 harness 的模型调用路由到网关代理来观察它们。Harness 通过它惯用的环境变量或配置文件来配置,使其模型 base URL 指向网关。

对每一个进来的模型请求,网关执行四个步骤。

1. **检测 provider API。** 通过请求路径与 header 区分 Anthropic Messages、OpenAI Chat Completions、OpenAI Responses 与 Google `generateContent` 风格的调用。
2. **规范化请求。** Provider transformer 把 role、content part、工具定义、工具选择、停止控制与生成参数转成本地推理服务器使用的 OpenAI Chat Completions 形态。Transformer 还会加上训练所需的字段,比如 `logprobs=true`。
3. **捕获 token 级数据。** 网关把规范化后的请求转给推理服务器,并存储一条 completion 记录,内容包括请求消息、响应消息、prompt token id、采样的响应 token id、终止原因,以及来自推理后端的 log probability。
4. **返回 provider 形态。** 响应被转回 harness 期望的 schema。对于流式请求,我们的实现先拿到一个非流式的上游响应,再发出一个合成的、与 provider 形态一致的流。这在保证忠实 token 捕获的同时,也保留了对依赖 server-sent events 的 harness 的兼容性。

代理边界刻意位于 Agent 框架之下。它不需要理解 harness 如何规划、如何管理工具、何时停止;它只需要保持 API 兼容,并记录足够的信息来重建训练样本。

#### 3.2.1 Harness Adapter

Polar 中的 harness adapter 在设计上很小。它可以安装配置、注册 MCP server 或 skill、写入 provider 设置,然后返回运行 Agent 的 shell 命令。一个通用的 `shell` 命令 harness 可以用于包装式的 Agent 执行。我们也把流行的 Agent harness 集成成快捷方式,比如 `claude_code`、`codex`、`gemini_cli`、`qwen_code`、`opencode` 与 `pi`。

#### 3.2.2 运行时接口

各种运行时实现一套通用接口:`start`、`stop`、`exec`、上传、下载与取消。第一版发布支持 Docker 与无 root Apptainer(用于 HPC)。由于网关代码只依赖运行时接口,任务可以无摩擦地切换隔离后端。

### 3.3 异步 Rollout 分阶段

长程 harness rollout 混合了多种成本:运行时启动、依赖准备、harness 执行、evaluator 启动、测试执行、补丁应用与拆解。Polar 在每个网关内部用阶段隔离的执行(图 3),让这些成本互不阻塞。

#### 3.3.1 节点内 worker 池。

每个网关使用 `INIT`、`RUNNING`、`POSTRUN` 三个隔离 worker 池,加上一个有界的 `READY` 缓冲。`INIT` 启动运行时并执行准备动作。`READY` 把已初始化的运行时缓存起来,直到有运行槽位可用。`RUNNING` 执行 harness。`POSTRUN` 构建轨迹、运行 evaluator、执行运行后 hook、发回调、拆解资源。这个 ready 缓冲让 CPU 重的运行时准备能在后台继续推进,不阻塞 GPU 受限的 Agent 执行。

#### 3.3.2 Evaluator 预热与超时。

当 evaluator 需要一个干净运行时时,网关在 Agent 跑步过程中就开始准备这个运行时。每个 session 还携带一个共享 deadline——如果 harness 在模型调用已被捕获之后超时,网关仍然会进入 post-run,这样部分轨迹可以被以"超时终态"的形式恢复出来。

<img src="images/2605.24220_traj_build.png" alt="Refer to caption" width="600" />

*图 4:**轨迹重建示例。可视化的 session 包含一个三轮主 Agent,经历了一次 harness 级别的上下文压缩,并派生出一个子 Agent。Per-request 构建器把每一次捕获的模型调用都保留为一条独立 trace。Prefix merging 在合法处恢复"只追加"的对话链,而压缩与子 Agent 的边界自然形成不同的链。在每条合并 trace 内,Polar 的 prefix merging 算法只把采样的 assistant token 拷贝为可训练 token,并屏蔽规范的间隙 token,在保留 behavior policy 保真度的同时减少送给训练器的样本数量。***

<img src="images/2605.24220_async_rl_gpu_utilization.png" alt="Refer to caption" width="600" />

<img src="images/2605.24220_prefix_merging_vs_per_request_gpu.png" alt="Refer to caption" width="600" />

*(a) 异步 RL。*

### 3.4 轨迹重建

轨迹构建器接口把一个有序的 `CompletionSession` 转成一个 `Trajectory`。一个 completion session 是一个 harness session 中所有被代理捕获的模型调用的有序序列。一个 trajectory 包含一个或多个 `Trace` 对象,每个 trace 含 prompt token id、响应 token id、loss mask、prompt 消息、响应消息、工具定义、log probability、奖励与元数据。Sec. A.4 给出了一个代表性的、面向训练器的 trace。自定义轨迹策略可以无缝加进 registry,我们提供两种策略——per-request 与 prefix merging,在图 4 中作了对比。

#### 3.4.1 Per Request

`per_request` 构建器是保守基线,如图 4 左下所示:每一个 completion 都成为一条 trace。它对单次调用是无损的,但会把一个连贯的多轮 Agent session 切碎成许多短样本。对复杂的代码 harness 来说,解决一个编码问题就可能产生几百条这样的 trace,加重了下游训练器的负担。

#### 3.4.2 Token 保真的 Prefix Merging

`prefix_merging` 构建器在 harness session 的某些片段保留了"只追加"的对话历史时(如图 4 右下所示),重建出更长的 trace。它并不假设整个 session 就是一段连贯对话。具体来说,对一个含 completions $C_{1},\ldots,C_{T}$ 的 session,其中 $C_{i}$ 有 prompt token 序列 $p_{i}$、原始采样响应 token 序列 $a_{i}$、响应 log probability $\ell_{i}$,以及 prompt/响应消息 $m_{i}$,Polar 把这些 completion 划分成有序链:

$$
\mathcal{G}=\{G_{1},\ldots,G_{J}\},\qquad G_{j}=(C_{i^{j}_{1}},C_{i^{j}_{2}},\ldots,C_{i^{j}_{K_{j}}}),
$$

其中 $i^{j}_{1}<i^{j}_{2}<\cdots<i^{j}_{K_{j}}$。一个新 completion 只有在两个条件同时满足时,才能加入一条已有的链:一个标准化的消息级分组 key 把它认作候选续接;同时它对该链最后一个 prompt 的严格 token 前缀关系成立。对一条链内相邻的两个 completion $C_{i_{m}}$ 与 $C_{i_{m+1}}$,这一检查写为:

$$
p_{i_{m+1}}[1:|p_{i_{m}}|]=p_{i_{m}}.
$$

这样,子 Agent、并行 Agent 分支、上下文压缩、prompt 重写,以及独立工具中介对话,都自然地形成新的链,而不会被强行塞进同一条全局 trace 中。

合并是对每条链独立应用的。考虑一条链 $G=(C_{i_{1}},\ldots,C_{i_{K}})$,记 $p_{m}=p_{i_{m}}$、$a_{m}=a_{i_{m}}$、$\ell_{m}=\ell_{i_{m}}$。主要的难点在于:$p_{m+1}$ 包含了上一轮 assistant 的服务器规范化渲染,加上 harness 在下一次生成 prompt 之前插入的间隙上下文。上一轮 assistant 的内容**不能**从这份规范渲染中复制——因为 behavior policy token 是原始采样得到的 $a_{m}$。设 $e$ 为 end-of-turn token id。对链内相邻两个 completion,定义规范尾部:

$$
t_{m}=p_{m+1}[|p_{m}|+1:].
$$

我们在 $t_{m}$ 中定位第一个 $e$:如果 $a_{m}$ 已经以 $e$ 结尾,则间隙 $u_{m}$ 是这个 $e$ 之后的后缀;否则 $u_{m}$ 从该 $e$ 开始,以保证 assistant 这一轮在下一段 prompt 上下文之前被正确闭合。这条链所代表的 token 序列为:

$$
z^{(j)}=p_{1}\;||\;a_{1}\;||\;u_{1}\;||\;a_{2}\;||\;u_{2}\;||\cdots||\;a_{K}.
$$

因此输出的 trajectory 中,每条链对应一条 trace $\tau^{(j)}$,第一个 prompt $p_{1}$ 作为 trace 的 prompt 存储,剩余的后缀 $a_{1}||u_{1}||\cdots||a_{K}$ 作为 trace 的 response 存储。显式 loss mask 在从采样响应 $a_{m}$ 拷贝来的 token 上为 1,在从规范间隙 $u_{m}$ 拷贝来的 token 上为 0。$a_{m}$ 这部分 token 复制真实的响应 log probability;间隙位置则填入合成的 log probability,以保证 `response_logprobs` 与 `response_ids` 对齐;可训练性通过 `loss_mask` 控制。

这种构造在每一条输出 trace 中给出了一个简洁的正确性不变式:

*所有可训练 token 都与 rollout 时的 behavior policy 一致,所有非生成 token 都被屏蔽。*

图 5(b) 在相同配置下对比了上述两种策略的 GPU 利用率。

### 3.5 评估与奖励传播

Evaluator 是 registry 支持的自定义策略,在轨迹构建之后运行。它接收 trajectory、session 产物,以及可选的、刷新过的运行时上下文。内置 evaluator 包括 session 完成奖励、可配置的 test-on-output evaluator,以及 SWE-Bench/SWE-Gym harness evaluator。一个结果级奖励可以广播给所有 trace,而带有过程奖励的任务则可能需要逐 trace 赋值。Evaluator registry 支持向自定义规则验证、agent-as-judge 评分,以及任务特定的奖励整形进行直接扩展。

## 4 实验

我们在两个设定下验证 Polar:在线 RL rollout 与离线 SFT 数据生成。实验测试不改动的 harness 能否同时为奖励驱动训练与监督训练产出可用的 trace。

### 4.1 在编码 harness 上做 SWE-Gym GRPO

<img src="images/2605.24220_swegym_grpo_training_curves.png" alt="Refer to caption" width="600" />

*图 6:**SWE-Gym GRPO 训练曲线。每个面板展示四个被评估编码 harness 之一在每一步的结果奖励(等同于 rollout pass@1)。RL 在所有 harness 上都提升了奖励,在涉及复杂 prompt、编排或不熟悉工具 schema 的执行路径上提升尤其明显。***

我们用 Polar 在四个具有代表性的编码 harness 上跑标准 GRPO。从同一个 Qwen3.5-4B 基础 checkpoint 出发,在 `SkyRL-v0-293-data` SWE-Gym 数据集[^2] 上用 Polar 与 Slime 进行标准 GRPO 训练。我们用训练 split 做策略优化,把 SWE-Bench Verified ([swebench2024](https://scholar.google.com/scholar?q=swebench2024)) 留作评估集。所有实验都用 `prefix_merging` 把 harness 的 LLM 流量转成可训练的 trace,并用 `swebench_harness` 在干净运行时中给最终的编辑补丁打分。主要训练超参列在 Tab. 4。

图 6 展示了 Codex、Claude Code、Qwen Code、Pi 上的训练奖励。Codex 一开始几乎是零奖励,在训练中稳步上升,最后十步平均 pass@1 奖励 54.5%,而最初十步只有 9.5%。Claude Code 也大幅提升,从最初十步的 28.8% 升到最后十步的 67.0%。Qwen Code 与 Pi 的原生 harness 先验本来就更强:Qwen Code 噪声更大,但从 61.6% 升到 66.0%,而 Pi 在相同的"前十步 vs 后十步"窗口下从 61.6% 更明显地升到 76.2%。这些曲线与 Tab. 1 中的基准结果一致——Polar 在四个被评估 harness 下都提升了同一个 4B 基础模型,绝对增益最大的出现在 Codex,这很可能是因为它的工具 schema 不熟悉。

| **Harness** | **Base** | Polar RL | **Gain** |
| --- | --- | --- | --- |
| Codex | 3.8% | **26.4%** | **22.6 $\uparrow$** |
| Claude Code | 29.8% | **34.6%** | **4.8 $\uparrow$** |
| Qwen Code | 34.6% | **35.2%** | **0.6 $\uparrow$** |
| Pi | 34.2% | **40.4%** | **6.2 $\uparrow$** |

*Table 1:**SWE-Bench Verified 评估结果。** 所有行都从同一个 Qwen3.5-4B 基础模型出发,在所列 harness 上训练。分数是整个基准上的 pass@1,在对应 harness 上跑出。*

这一评估剥离出了"原生 harness RL"的价值。在 Codex 下,4B 基础模型训练前只有 3.8% pass@1,而 Polar 训练后的 checkpoint 达到 26.4%——绝对增益 22.6 点。这一巨大跳跃在意料之中:Codex 给一个本来不是按 Codex 原生策略训练的 Qwen 模型呈现了不熟悉的动作协议、上下文策略和补丁提交风格。Polar 不动这个 harness,把奖励直接附加到流经 Codex 执行路径的真实采样 token 上,所以 GRPO 优化的就是模型在评估时必须使用的行为本身。在原生 Qwen Code 下,基础模型本来就强得多——34.6%,Polar 仍然把它提升到 35.2%,涨 0.6 点。Claude Code 也从 29.8% 升到 34.6%,涨 4.8 点;Pi 从 34.2% 升到 40.4%,涨 6.2 点。这些结果说明:对不熟悉的执行路径,原生 harness RL 能带来很大的适应增益;而对已经与 harness 高度对齐的基础 checkpoint,它仍能保持增益。

##### 轨迹构建器消融。

我们在相同模型、硬件、拓扑设置下做轨迹构建器消融,只改变捕获的 completion 是按 `per_request` trace 输出,还是被 `prefix_merging` 合并。图 5(b) 给出了一段利用率剖面。在相同的三步训练中,`prefix_merging` 把训练器流从 1,185 条请求级更新降到 218 条合并 trace 更新,把 wall-clock 时间从 189.5 分钟降到 35.2 分钟(快 5.39$\times$)。`prefix_merging` 让 rollout GPU 在同一时段保持 87.7% 的平均利用率,而 `per_request` 只有 20.4%。

我们还试过 `per_request` 配合"把结果奖励广播到每条 trace"的做法,但观察到明显的 reward hacking。问题出在噪声信用分配:请求级 trace 在没有合适的 session 归一化或更高级过程奖励模型的情况下,会拿到 session 级别的信用。这些机制超出了本工作范围,但提供 session 归一化与 PRM 风格信用分配的示例与工具,在我们的 roadmap 上。

### 4.2 离线数据生成

除了为在线 RL rollout 服务,Polar 还可以被复用为分布式*离线*数据生成服务:固定一个 checkpoint 与 harness,在集群上扇出执行,每一个 session 都被记录到磁盘,生成的 trace 被过滤和后处理用于下游训练。让 Polar 适合 RL 的那些原语——单 session 容器隔离、自动重试、网关介导的调度——同样适合这个用途。

##### 案例研究:SWE-Gym SFT 轨迹。

我们用 Polar 生成了一份 Agent 软件工程轨迹的监督微调语料。配置刻意保持简洁:一个 8$\times$H100 SGLang serve 任务托管 Qwen3.5-122B-A10B(TP$=$8、`max_model_len$=$`32,768),驱动 `pi-coding-agent` v0.67.68 harness 跑七个 SWE-Gym 仓库下的 1,638 个实例。每个任务都跑在自己的 Apptainer SIF 中,镜像基于 SWE-Gym 参考镜像、上面叠 Node.js 22 与 harness——这样 Agent 的工具调用 (`bash`、`read`、`edit`、`write`) 跑在目标 commit 的全新 checkout 上。提交时使用 `max_concurrent`=5–8、`max_retries`=1,单任务超时 3,600 秒;以 `empty_generation` 结束的轨迹会重试一次,其余按现状接受。

一条轨迹被纳入 SFT 语料,当且仅当 SWE-Bench 评估 harness 报告 Agent 的最终补丁解决了所有 `FAIL_TO_PASS` 测试,同时所有 `PASS_TO_PASS` 测试保持绿色。在这个单 bit 过滤器下,Polar 从 1,638 次尝试中产出了 **504 条被接受的轨迹**(接受率 30.8%),代价大约是交互分区 64 GPU 小时。各仓库的接受率随任务难度差异很大(Table 2):像 `getmoto/moto` 这种 bug-fix 重的仓库接受率超过 50%,而 dataframe 与 dataflow 这类带长测试套件的负载接受率低于 20%。

| **Repo** | **Attempts** | **Accepted** | **Rate** |
| --- | --- | --- | --- |
| `getmoto/moto` | 343 | 184 | 53.6% |
| `python/mypy` | 257 | 101 | 39.3% |
| `conan-io/conan` | 71 | 27 | 38.0% |
| `pydantic/pydantic` | 81 | 24 | 29.6% |
| `iterative/dvc` | 219 | 45 | 20.5% |
| `pandas-dev/pandas` | 477 | 98 | 19.7% |
| `dask/dask` | 141 | 25 | 17.7% |
| **Total** | **1,638** | **504** | **30.8%** |

*Table 2:Polar 配合 Qwen3.5-122B-A10B 与 `pi` harness 在 SWE-Gym 上生成 SFT 数据的逐仓库接受率。"Accepted" 指 Agent 的补丁通过了 SWE-Bench evaluator 的 `FAIL_TO_PASS` 与 `PASS_TO_PASS` 两项测试。*

##### 发布格式。

每一条被接受的样本含有 SWE-Gym 实例元数据(`instance_id`、`repo`、`problem_statement`、`base_commit`、`version`),以及完整的多轮对话——表示为 OpenAI 风格的消息列表,字段包括 `role`、`content`、`tool_calls`、`tool_call_id`,以产出被接受补丁的 assistant 轮结尾。轨迹很长:平均每个 session 104 条消息、51 个 assistant 轮,长尾超过 200 轮。语料以 HuggingFace dataset 在 Apache-2.0 许可下发布,90/10 train/test split 按仓库分层,确保每个仓库都同时出现在两侧 split 中[^3]。

我们刻意把过滤器收得很窄——一个来自现有 SWE-Bench harness 的二值 verifier——以便案例研究可复现。同一套 Polar 部署不改运行时即可被复用为更丰富的离线流水线:rejection sampling 通过对每个 prompt 多次生成、只保留通过 verifier 的样本得到;verifier 训练数据通过同时保留被接受与被拒绝的轨迹得到;偏好数据通过把同一 prompt 下被接受与被拒绝的 trace 配对得到。把当前规模扩到全部 2,438 个 SWE-Gym 实例、换更强的 teacher,或加入额外的 harness(比如 `codex`、`claude_code`),都不需要改编排代码——只需要更多 submitter 分片以及对应的 checkpoint。

## 5 结论

Polar 把 Agent 测试时环境视为 RL 系统的一等成员,而不是一个需要被移植到训练器中的实现细节。它的核心设计选择是把集成边界推到模型端点:harness 正常运行,代理观察 token 级模型流量,rollout 服务把执行结果转成可训练的轨迹与奖励。这种分离让 rollout 能独立于训练与推理扩展,同时保留那些价值往往就在工程细节中的非标准 harness 的行为。我们认为 Polar 为现代 Agent RL 基础设施的扩展开启了一种新范式;随着生态演进,我们也在持续开发与维护这一框架。

## References

## 附录 A 附录

### A.1 框架对比

| **System** | **Async RL** **Support** | **Async** **Rollout Staging** | **Rollout as** **Service** | **Agent Harness** **Agnostic** |
| --- | --- | --- | --- | --- |
| Polar | ✓ | ✓ | ✓ | ✓ |
| ProRL Agent ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026)) | ✓ | ✓ | ✓ | ✗ |
| SkyRL-Agent ([skyrlagent2025](https://scholar.google.com/scholar?q=skyrlagent2025)) | ✓ | ✓ | ✗ | ⚫ |
| PRIME-RL ([primerl2026](https://scholar.google.com/scholar?q=primerl2026)) | ✓ | ✗ | ✗ | ✗ |
| Agent Lightning ([agentlightning2025](https://scholar.google.com/scholar?q=agentlightning2025)) | ⚫ | ✗ | ⚫ | ⚫ |
| rLLM ([rllm2025](https://scholar.google.com/scholar?q=rllm2025)) | ⚫ | ✗ | ✗ | ✗ |
| OpenClaw-RL ([openclawrl2026](https://scholar.google.com/scholar?q=openclawrl2026)) | ✓ | ✗ | ✗ | ⚫ |

*Table 3:**Rollout 系统设计选择对比。我们认为现代 rollout 基础设施应满足以下几条:async RL support 表示训练能在生成持续的同时消费 rollout,且对策略版本或陈旧度有显式处理;async rollout staging 表示 rollout 执行被分解为可独立调度的运行时准备、执行、运行后重建/评估、清理几个阶段;rollout as service 表示具有一个与具体训练循环可分离的、持久的任务 API;native-harness agnosticism 表示一个 CLI、SDK 或应用 harness 不必被重写为框架自有的环境就能被训练。✓ 表示一等支持,⚫ 表示部分或计划中支持,✗ 表示我们没有在所引用代码或文档中找到该属性作为主要设计契约。***

Tab. 3 中的 partial 标记是为了避免把"邻近机制"当成"缺失"。SkyRL 暴露了自定义 generator 与 Harbor 集成,但原生 harness 不是其默认 rollout 单位。Agent Lightning 提供了 rollout store、队列、runner 控制平面与广泛的框架仪器化,但它的主边界是 trace/workflow 可观测性,而不是把不透明 harness 进程作为分阶段执行单位。rLLM 包含全异步训练以及一个能捕获 token id 与 log probability 的模型网关,但其 rollout 服务抽象比一个分布式运行时生命周期服务窄。OpenClaw-RL 把真实 Agent 场景下的 serving、rollout 收集、judging、训练解耦,但其支持是围绕 OpenClaw 与具体的终端、GUI、SWE、tool-call 配方组织的,而不是面向任意原生 harness 提交。

### A.2 SWE-Gym GRPO 超参数

| **Hyperparameter** | **Value** |
| --- | --- |
| Base checkpoint | `Qwen/Qwen3.5-4B` |
| Training data | `NovaSky-AI/SkyRL-v0-293-data`, train split, 293 tasks |
| Trainer | Slime asynchronous GRPO |
| Epochs | 1 |
| Rollout batch size | 4 |
| Samples per prompt | 16 |
| Trace construction | `prefix_merging` |
| Optimizer | Adam |
| Learning rate | $1\times 10^{-6}$ |
| Weight decay | 0.1 |
| TIS | Enabled |

*Table 4:**SWE-Gym GRPO 实验的训练超参数。** 表中报告的是 `examples/swegym_slime_grpo` 中常规的策略优化与 rollout 参数;集群拓扑与 worker 摆放被省略。*

### A.3 代表性任务 Payload

---

## 脚注

[^1]: 代码见 [https://github.com/NVIDIA-NeMo/ProRL-Agent-Server](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server)

[^2]: [https://huggingface.co/datasets/NovaSky-AI/SkyRL-v0-293-data](https://huggingface.co/datasets/NovaSky-AI/SkyRL-v0-293-data)

[^3]: 见 [https://huggingface.co/datasets/nvidia/polar-swegym-pi-qwen35-122b-a10b-trajectories](https://huggingface.co/datasets/nvidia/polar-swegym-pi-qwen35-122b-a10b-trajectories)。