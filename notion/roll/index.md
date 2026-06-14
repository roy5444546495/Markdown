# The Bitter Lesson Behind Building Agentic RL in Terminal Environments

**Notion Blog By Yancheng He, Weixun Wang, and Xiaoyang Li | Project Leader:  Weixun Wang |  February 11, 2026**

***Chinese Version:*** [*Agentic RL*](https://faithful-almanac-add.notion.site/The-Bitter-Lesson-Behind-Building-Agentic-RL-in-Terminal-Environments-304ddd45837f80d4bafac4e020e1390b)

 [🚀ROLL TEAM URL](https://wwxfromtju.github.io/roll_team.html)

> 💡 

📄 **Technical Report**: [arxiv.org](https://arxiv.org/pdf/2512.24873)

🧠 **Model**: [FutureLivingLab/iFlow-ROME · Hugging Face](https://huggingface.co/FutureLivingLab/iFlow-ROME)

🧩 **Framework**: 

- Distributed RL Training Infrastructure: [https://github.com/alibaba/ROLL](https://github.com/alibaba/ROLL)
- Sandbox Management & Orchestration Service: [https://github.com/alibaba/ROCK](https://github.com/alibaba/ROCK)
- RL-Native Environment Command-Line Tool: [https://github.com/iflow-ai/iflow-cli](https://github.com/iflow-ai/iflow-cli)
📊 **Benchmarks**: [https://github.com/alibaba/terminal-bench-pro](https://github.com/alibaba/terminal-bench-pro)

> 💡 

**If these two memes are your vibe, you should definitely check out the toggle below. I think you'll get a kick out of them!**

<img src="images/08b2210d-4301-426c-85b5-c9e1aa81dc42.png" alt="A5000C3C-44D3-4E3E-B11E-1BED9401A37F.png" width="600" />

<img src="images/4900ba24-4a8f-4278-b5c2-1268694790d2.png" alt="AA8A390B-8412-4B1E-AA0E-1A496278EFBD.jpeg" width="600" />

<details><summary>***It’s Not a Bandit Anymore: A Tale of Two RLers***</summary>

</details>

> 💡 

The RL paradigm for LLMs is at an inflection point. RLVR has driven impressive gains in math, code, and formal reasoning. Yet beneath its success lies a structural simplification: **vanilla RLVR operates more like an in-context bandit**, the model generates a single response, receives an immediate reward, and updates. There is no temporal depth, no sequential decision-making across states.

Agentic RL operates in a multi-step, interactive MDP setting: the model **take actions**, **observe environment feedback**, and **optimize over extended trajectories** with sparse, delayed rewards. This means the model is no longer simply “producing an answer,” but must continuously make decisions, reflect on its state, refine its actions, and take responsibility for the final outcome. As a result, the scope of applications naturally extends beyond closed, verifiable tasks to more complex real-world scenarios, such as travel planning, complex data analysis, and other open-ended tasks without explicit verification signals.

This shift demands fundamentally different infrastructure: trajectory-lev**el credit assignment, tight environment integration, and training pipelines built for long-horizon optimization**. This blog documents our exploration in this direction: building the infrastructure foundations for agentic RL training, and developing algorithmic improvements that address its unique challenges.

Such a shift also places higher demands on both infrastructure and algorithm design. It requires end-to-end asynchronous training pipelines, more stable long-horizon credit assignment, deep integration with environments, and engineering infrastructure capable of supporting sustained model scaling. In this post, we document our practical experiences and lessons learned behind building Agentic RL in terminal environments.

We start by introducing our **environment manager**, followed by how we **curate RL instances**. We then discuss **training strategies for stabilizing agentic RL**. Readers mainly interested in algorithm can skip ahead to the [**training sections**](/2eaddd45837f80c9ad2ed6a15ef3c1a1?pvs=25#2ebddd45837f80798103e9ae2c87feb8).

> 💡 

***Why this matters ?***

*Agentic RL is not just about algorithms — it requires co-designing environments, infrastructure, and algorithms.*

---

## Env Manager: from 0  to 1

To train terminal agents with RL, we first built an environment manager in **ROLL**, and carefully defined the interaction boundaries among three components: **ROLL (training framework)**, **iFlow CLI (agent framework)**, and **ROCK (sandbox manager)**.

In practice, we support two complementary modes:

- **Roll-Managed Mode**: context management and trajectory construction are handled by ROLL; the training loop interacts with iFlow CLI mainly through the tool call interface.
- **CLI-Native Mode**: context/session/history are fully maintained inside iFlow CLI; ROLL acts only as a caller and does not construct trajectories.
We switch between these two modes at different phases of training, depending on what we want to prioritize.

### **Roll-Managed Mode**

In this mode, The terminal environment is run in a lightweight, step-based way, while ROLL owns the rollout loop, trajectory construction, and context management.

**Main components：**

- **TrajEnvManagerTB**: drives the full rollout loop (reset → decide → execute → stop), and saves trajectories for training.
- **TerminalBenchEnv**: loads terminal tasks, submits requests to the sandbox, collects execution results, and computes rewards based on test outcomes.
- **SandboxManager**: manages the lifecycle of sandbox sessions (create session, execute commands, upload files, etc.).
- **IFlowCLITool**: parses tool-call format and tool results, and constructs executable tool commands aligned with the iFlow CLI protocol.
The main advantage of this mode is the high degree of flexibility on the training side: context organization can be easily adjusted based on training needs, and more diverse prompt templates can be introduced to improve robustness. The downside is that it requires extra context-handling logic inside ROLL, which inevitably introduces some gap from the real iFlow CLI agent behavior.

### **CLI-Native Mode**

<img src="images/b1f8a6a3-0c8f-40e2-b43b-e2d4229fc257.png" alt="image.png" width="600" />

In many agentic RL pipelines, training-time prompt engineering and context management may differ from the real agent framework used in production, often leading to capability drops after deployment. To better align with optimizations on the agent side, we also developed a **CLI-Native Mode**. 

In CLI-Native mode,  we directly train our model on the *real iFlow CLI*, rather than a simulated scaffold.

- During RL, ROLL **calls iFlow CLI directly** to retrieve the latest context, rather than manually constructing prompts or reimplementing agent logic.
- **iFlow CLI manages** all context, session, and history, ensuring the model sees the same input distribution as in real usage (dynamic context, tool lists, system prompts, internal states, etc.) and returns the updated context to ROLL.
- iFlow CLI and ROLL communicate via a lightweight **ModelProxy Service**, which provides a queue-based, asynchronous messaging layer for exchanging LLM requests and responses, enabling high concurrency and non-blocking execution.
This mode ensures training, evaluation, and deployment share the same execution chain, minimizing behavior mismatch, but offers less flexibility for training-side context customization.

In practice, we use both modes at different stages of training, and they complement each other well.

### Some Implementation Details

#### Asynchronous Pipeline

Agentic RL exhibits pronounced **long-tail latency**: while most rollouts complete quickly, a small fraction take significantly longer due to long-form generation or slow environment interactions. In **synchronous, batched rollout pipelines**, these long-running rollouts easily lead to **straggler bottlenecks**, resulting in low GPU utilization and inflated end-to-end latency.

<img src="images/2eaf38ab-71b0-47c4-b102-1c5e1cc25d1f.png" alt="image.png" width="600" />

<img src="images/07235e14-94c0-4047-bd2e-430c47b6fa88.png" alt="image.png" width="600" />

We address this by developing **an asynchronous pipeline in ROLL**, which enables a fully asynchronous training. In practice, this is achieved through:

- **Environment-level asynchronous rollout:** enables fine-grained execution by decomposing the rollout stage into three phases—LLM generation, environment interaction, and reward computation.
- **Redundant parallel environments:** increasing the number of environment groups and group size helps prevent fail-slow or fail-stop environments from becoming system bottlenecks.
- **Asynchronous training:** decouples rollout and training stages across different devices, allowing them to proceed in parallel.
- **Train–rollout multiplexing:** dynamically reassigns GPUs between rollout and training based on the current bottleneck, prioritizing the critical path to maximize throughput.
This design removes global synchronization barriers, makes the system robust to slow environments, and keeps training throughput stable even under high latency variance.

If you’re interested in the underlying design and more implementation details, feel free to check out our **ROLL Flash** paper: [https://arxiv.org/pdf/2510.11345](https://arxiv.org/pdf/2510.11345)  and **ROLLART** paper: [https://arxiv.org/pdf/2512.22560](https://arxiv.org/pdf/2512.22560).

<img src="images/56b596f2-13e3-40e0-bcf2-6da778366969.png" alt="image.png" width="600" />

#### Keeping the Environment Clean

In terminal-based RL, the initial environment state directly determines what the agent can observe and exploit. Even minor artifacts—such as temporary files, cached links, partial installations, or leaked test scripts—can severely distort learning signals.

For example, we did not realize two related issues in early experiment:

- Environment initialization and agent installation often leave behind intermediate artifacts (e.g., temporary files, cached packages, or partial installs), which may hint the model.
- In a small fraction of synthesized environments, test-related files became indirectly visible to the model through certain paths or commands, despite directory separation and permission control.
Especially for the latter, agents adapt very quickly: instead of reasoning about the task, they start reading or directly modifying those artifacts—especially test scripts. The figure below shows the distribution of the most frequent commands in early training runs. The sharp increase of test-script invocations (highlighted in red) indicates that models increasingly relied on this shortcut, and eventually most rollouts degenerated into executing the test file itself.

<img src="images/1274e5a8-2864-4da4-a7a0-9d9eaddc56d8.png" alt="image.png" width="600" />

To prevent such leakage and contamination, we enforce a strict environment hygiene policy:

- Problematic intermediate files produced during initialization or agent installation are proactively cleaned before rollouts.
- Test files are uploaded **only at the final evaluation stage**.
In short, we keep the environment clean and strictly isolate all test artifacts, so the agent learns to solve the task in the real sandbox—not to follow leftover clues or exploit test scripts.

---

## RL Instance

The quality of RL instances is critical for agentic RL. At the same time, not every high-quality instance is suitable for RL training. In our pipeline, RL instances mainly come from two sources:

- Large-scale synthesized instances, sampled by difficulty and tags, and further annotated by multiple external suppliers.
- Expert-authored instances, which are typically harder and more carefully constructed.
(Details of the synthesis pipeline are described in our technical report: [Let It Flow](https://arxiv.org/pdf/2512.24873))

Below we summarize several issues that turned out to be especially important in practice.

#### False Positive

Early on, we found that a large fraction of synthesized instances suffered from **false positive**: the generated test cases were either incomplete or incorrect. This is a general challenge in automatic test generation, but it becomes particularly harmful in agentic RL. In our early synthetic data, false positives reached **~40%**.

A representative example comes from Terminal-Bench:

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

The test script only checks: `curl http://localhost:8080/hello.html` returns `"hello world"`.

As a result, an agent can pass without building a real *git → push → deploy* pipeline—by directly writing `hello.html` into the web root. The final output looks correct, but the underlying system behavior is wrong, which is a typical agentic false positive.

<img src="images/f5e446f9-7430-4fda-9393-5d3e26e0b230.png" alt="1-Picsart-AiImageEnhancer.png" width="600" />

To address this, we introduce a multi-agent LLM-as-judge verification module in the synthesis pipeline. LLMs collaboratively inspect each instruction–test pair and flag instances with high false-positive risk. We then strengthen tests or adjust instructions for these high-risk cases. Only instances that pass verification are admitted into the RL pool.

#### Ground-Truth and No-Op Validation

Before an instance is admitted into the RL pool, we apply two basic checks:

- **Ground-truth validation**: the instance is discarded if the golden solution fails to pass all tests.
- **No-op validation**: the instance is discarded if the tests can be passed without taking any action.
These checks help avoid instances that would otherwise provide misleading training signals.

#### Environment Diversity for Robustness

Leveraging the flexibility of the Roll-Managed Mode, we intentionally introduce diversity into the initial environment, for example:

- different package versions,
- different mirror sources,
- different minor environment configurations.
The goal is to prevent the agent from overfitting to a single **idealized** environment and to encourage it to handle a wider range of environmental issues.

Beyond mild randomization, we sometimes go one step further by **intentionally perturbing or partially breaking the environment**—for example, removing a preinstalled dependency or switching to an unavailable mirror source. This forces the model to learn how to inspect, diagnose, and recover, rather than assuming everything is already set up correctly.

In practice, these variations act as **environment augmentation**: they help the agent handle uncertainty, encourage it to inspect the environment before acting, and improve its ability to adapt to new setups.

<img src="images/64b929f2-9c1f-4d74-8be9-367a617894ee.png" alt="Gemini_Generated_Image_z3sur3z3sur3z3su-Photoroom.png" width="600" />

---

## How to Ensure the Stability of RL Training in Terminal

Agentic reinforcement learning  in real terminal environments is very different from training on static datasets. Instability does not only come from policy optimization itself, but also from **instance quality, environment noise, framework constraints, and long-horizon credit assignment**. Below we share a few principles and practical tricks that have been especially important for making terminal-based RL training stable and scalable in practice.

---

### Mask and Filter

Terminal environments inevitably suffer from:

- transient network failures,
- sandbox startup errors,
- occasional tool execution timeouts, etc.
Feeding these signals directly into policy updates destabilizes the training process. 

To mitigate this, we adopt a relatively general **mask & filter strategy**, guided by a simple principle:

> **Any trajectory that are harmful to training or does not provide valid learning signals can be masked or filtered.**

In high-noise, environment-dependent agentic RL settings, such mechanisms often serve as a fundamental safeguard for maintaining training stability. To handle this, we adopt a simple **mask-and-filter strategy**, where we explicitly separate failures into two categories:

- unrecoverable or widespread errors (e.g., environment startup failure, sandbox unavailable). These samples are completely **masked out** from training and replaced with placeholders to preserve batch size.

<details><summary>*pseudocode*</summary>

</details>

- sporadic and recoverable errors (e.g., tool timeouts, network latency). These samples are **filtered**—dropped at a controlled global rate (e.g., ≤50%)—to avoid excessively prolonging step time.

<details><summary>*pseudocode*</summary>

</details>

In addition, we introduce other masking mechanisms when necessary during training, such as max-turn masking, to further constrain the influence of abnormal trajectories on optimization. (*One subtle but important detail is that mask and filter must be implemented carefully to preserve the statistical properties of policy optimization. We will provide a more formal analysis of unbiasedness and variance control in a forthcoming paper.*)

As shown in the figure below, training **without** mask & filter exhibits high variance and unstable accuracy, while **with** mask & filter the training curve becomes much smoother and converges to substantially better performance.

<img src="images/c5ff2904-2148-403d-be45-6d3716ba25d2.png" alt="image.png" width="600" />

---

### Start Conservative: Learn from Positive Trajectories First

In the early stage, terminal RL is often bottlenecked by **data quality rather than the optimization algorithm (when data quality is poor, optimization algorithm rarely helps)**.

Our method is straightforward:

- when data quality is not yet fully reliable, use only positive-sample trajectories for training.
At the same time, it is well known that learning from **both positive and negative trajectories** leads to better generalization—*once the data is good enough*.

We directly compare these two training strategies. When training on large-scale synthetic datasets, training with both positive and negative trajectories frequently crashes, while positive-only training remains stable across all settings：

<img src="images/ecff1640-e83d-43f9-91ec-cef99d844e7e.png" alt="image.png" width="600" />

Once we switch to a small set of high-quality expert-validated data, the trend changes. Both strategies train stably, but incorporating negative trajectories now consistently improves validation performance on downstream benchmarks:

<img src="images/04265c66-6592-488c-8ab0-6d4d05264d5a.png" alt="image.png" width="600" />

Based on this, we adopt a simple curriculum:

- **Early on, we update the policy using only positive trajectories**, using a large pool of instance data to establish a stable policy manifold.
- **Later,** once we have a small set of reliable, high-quality instances (typically expert-authored and verified through multiple validation rounds), we train on **both positive and negative trajectories**.
Concretely, we first suppress low-confidence negative trajectories in the early stage, then smoothly transition to full optimization over both positive and negative trajectories. This curriculum-like strategy ensures stability while preserving high generalization potential.

> 💡 

***Different to RFT:***
*At first glance, updating the model using only positive trajectories may resemble Reinforcement Fine-Tuning (RFT). However, the two are fundamentally different in both formulation and training dynamics.*

- *the loss is still a true RL objective, which is known to exhibit stronger generalization than behavior cloning–style objectives.*
- *Policy updates still follow a standard RL pipeline, including masking, clipping, and normalization, among other stabilization and control mechanisms. This design allows us to naturally integrate sample filtering, fine-grained reward, and training–inference mismatch control, which are critical in noisy terminal environments.*
*Note,  positive-only RL is not a substitute for RFT, but a conservative RL training method.*

---

### Modelling Multi-Turn Agentic Task as Chunked MDP

Multi-turn agentic tasks differ fundamentally from single-turn reasoning: decisions are interleaved with tool calls, environment feedback, and intermediate reasoning. Optimizing at the token level or treating the entire trajectory as a single unit both lead to severe mismatches:

- Most tokens do not directly affect the environment.
- Single trajectories may contain multiple meaningful decision nodes.
- In most cases, each interaction step corresponds to a concrete decision or state transition, making it a more natural optimization unit than raw tokens.
These observations motivate us to rethink the basic optimization unit for agentic RL.

#### Core Idea

We propose modeling multi-turn agentic interaction at the level of **interaction chunks**—spans from one environmental interaction to the next that form a complete functional unit, typically ending with a tool invocation. Instead of optimizing over individual tokens or entire trajectories, we treat each chunk as a semantic action unit. Below we describe the derivation of our method in detail：

(1) Preliminaries

A token-level trajectory is denoted as

$$
\tau=\left(\tau_1, \ldots, \tau_T\right), \quad \tau_t \in \mathcal{V} .
$$

We model the MDP at the chunk level, where the trajectory τ is partitioned into K chunks:

$$
\tau \Rightarrow\left(c_1, \ldots, c_K\right), \quad c_k=\left(\tau_{t_k}, \ldots, \tau_{t_{k+1}-1}\right), \quad K \ll T .
$$

We start from **REINFORCE**:

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau \sim \pi_\theta}\left[R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right]=\mathbb{E}_{\tau \sim \pi_\theta}\left[R(\tau) \sum_{t=1}^T \nabla_\theta \log \pi_\theta\left(\tau_t \mid \tau_{<t}\right)\right]
$$

In practice, training is usually **asynchronous**. The rollout engine is typically **SGLang**, and we denote trajectories generated during inference as ⁍, while the policy we update during training is ⁍.

We can move the on-policy expectation to the behavior distribution μ via importance sampling:

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau \sim \mu}\left[\rho(\tau) R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right], \quad \rho(\tau)=\frac{\pi_\theta(\tau)}{\mu(\tau)}
$$

For long sequences, ρ(τ) is a product over tokens, which leads to extremely high variance. In practice, truncated importance sampling (TIS) is widely used:

$$
\widehat{\nabla_\theta J}(\theta)=\mathbb{E}_{\tau \sim \mu}\left[[\rho(\tau)]_0^1 R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right] .
$$

In our experiments, we observe that **most negative samples tend to have low confidence** (as discussed earlier). Therefore, we adopt **TOPR** as the foundation:

$$
\nabla_\theta J_{\mathrm{RL}}(\theta)=\underbrace{\mathbb{E}_{\tau \sim \mu}\left[\mathbf{1}_{\tau \in \mathcal{T}^{+}} R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right]}_{\text {Weighted SL on positives }}+\underbrace{\mathbb{E}_{\tau \sim \mu}\left[\mathbf{1}_{\tau \in \mathcal{T}^{-}}[\rho(\tau)]_0^1 R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right]}_{\text {Clipped IS on negatives }} .
$$

Positive samples do not use IS, while negative samples use TIS to suppress unstable gradients.

In practice, the treatment of positive and negative samples may be adjusted depending on the dataset and training stage. For example, we may modify the relative weighting between positives and negatives, or adopt strategies such as **positive-only RL followed by full RL**. Different strategies have different trade-offs, and the best choice often depends on the specific scenario.

Next, we extend the formulation above to the **chunk level**.

(2) **Discounted Chunk-Level Return**

First, we anchor credit assignment at the **chunk level**. Token-level discounting decays exponentially along long sequences and quickly approaches zero, while chunk-level discounting significantly reduces th number of decay steps. For the k-th chunk:

$$
G_k=\gamma^{\Delta(K, k)} \cdot R_{\mathrm{final}}
$$

Here ⁍denotes the distance between chunk k and the final chunk K. All tokens within chunk

c_k share the same weight G_k. Thus, the return-weighted gradient term becomes:

$$
R(\tau) \sum_{t=1}^T \nabla \log \pi\left(\tau_t \mid \tau_{<t}\right) \quad \Rightarrow \quad \sum_{k=1}^K G_k \sum_{t \in c_k} \nabla \log \pi\left(\tau_t \mid \tau_{<t}\right) .
$$

**（3）Chunk-Level Importance Sampling**

Since the expectation is now defined at the chunk level, the off-policy correction should operate at the same granularity to avoid a mismatch between the correction unit and the optimization unit.

Following GSPO and GMPO, we compute a stable approximation of the chunk-level importance ratio using the **geometric mean of token ratios**:

$$
\rho_c(c)=\left(\prod_{t \in c} \frac{\pi_\theta^{\text {megatron }}\left(\tau_t \mid \tau_{<t}\right)}{\pi_{\theta_{\text {old }}}^{\text {megatron }}\left(\tau_t \mid \tau_{<t}\right)}\right)^{\frac{1}{|c|}} .
$$

**（4）Chunk-Level train-infer Mismatch Mask**

In practice, the rollout engine (**SGLang**) and the training engine (**Megatron**) may produce slightly different log-probabilities even when using identical model parameters. Such discrepancies can introduce unstable gradients.

To mitigate this issue, we mask out chunks with excessive train–inference mismatch. To align with the chunked MDP formulation and avoid overly fragmented gradients, the mask is defined at the **chunk level** using the geometric mean of probability ratios:

$$
m_c=\mathbb{I}\left(\left(\prod_{t \in c} \frac{\pi_{\theta_{\text {old }}}^{\text {megatron }}\left(\tau_t \mid \tau_{<t}\right)}{\mu_{\theta_{\text {old }}}^{\text {SGLang }}\left(\tau_t \mid \tau_{<t}\right)}\right)^{\frac{1}{|c|}} \leq H\right) .
$$

Multiplying this mask into the gradient ensures that **only chunks with limited train–inference discrepancy contribute to the update**.

However, this masking strategy should be viewed as a **temporary safeguard rather than a fundamental solution**. While it suppresses abnormal gradients caused by probability discrepancies, the model may still gradually drift toward regions with larger train–inference mismatch during training. We are currently exploring more principled approaches to address this issue — stay tuned~.

**(5) Summary**

Combining the modifications above:

- **chunk-level return**：each chunk has weight G_c
- **chunk-level IS**：negative chunks are multiplied by ⁍
- **chunk-level mask**：multiplied by m_c
- **Chunk-level logprob**：chunk gradients are expanded into token-level log-probability gradients
We obtain the final **chunk-level RL gradient**:

$$
\begin{aligned}\nabla_\theta J_{\text {Chunk-RL }}(\pi)= & \underbrace{\sum_{c \in \mathcal{T}^{+}} \mu_{\theta_{\text {old }}}^{\mathrm{SGLang}}(c) G_c \sum_{k=1}^{|c|} m_c \nabla_\theta \log \pi_\theta^{\text {megatron }}\left(c_k \mid \tau_{<c_k}\right)}_{\text {Chunk-level weighted SL update }} \\& +\underbrace{\sum_{c \in \mathcal{T}^{-}} \mu_{\theta_{\text {old }}}^{\mathrm{SGLang}}(c)\left[\rho_c(c)\right]_0^1 G_c \sum_{k=1}^{|c|} m_c \nabla_\theta \log \pi_\theta^{\text {megatron }}\left(c_k \mid \tau_{<c_k}\right)}_{\text {Chunk-level clipped IS update }} .\end{aligned}
$$

Intuitively, the core idea of **Interaction-Perceptive Agentic Policy Optimization (IPA)** is:

- Computes returns and importance sampling at the **chunk level** rather than the token level.
- Masks **entire chunks** when the inference–training policy mismatch is too large, rather than masking individual tokens, which better matches the coarse, outcome-driven nature of the reward.
- Apply chunk-initialized resampling and hybrid imitation learning + RL training to expand the model’s effective learning range on difficult tasks.

#### Why It Matters

It brings two practical benefits:

- More stable gradients on long-horizon trajectories.
- Raise the ceiling of what the model can learn.
Empirically, IPA consistently yields smoother grad norm and stronger performance on hard long-horizon tasks.

Below we show a direct comparison between token-level optimization and chunk-level optimization:

<img src="images/d486b5d0-ec28-43ed-834d-34e2797643b9.png" alt="image.png" width="600" />

Chunk-level optimization produces significantly more stable gradient norms (no large spikes), while also improving both training performance and validation generalization.

We have organized the full formulation of Chunked MDP, masking strategies, and chunk-level initialized resampling in our technical report. For readers interested in the full technical details, please refer to our report: [https://arxiv.org/abs/2512.24873](https://arxiv.org/abs/2512.24873)

Here are the training curves of the model trained with the final IPA algorithm：

<img src="images/6f56631b-fecc-4dae-ab1d-21f968282147.png" alt="image.png" width="600" />

---

### Apply RL Tricks Adaptively

> 💡 

**What Makes Agentic RL Hard?**

When training agentic model, several recurring factors dominate:

- **Heavy-tailed and extreme negative returns** :
  A small number of failed trajectories can be *much longer* than normal (e.g., endless retries, long loops, repeated tool calls), which produces **extremely large-magnitude negative returns / advantages**. These heavy-tail samples easily dominate the gradient, and can abruptly push the policy into bad regions.

- **Undesirable bad patterns with positive outcome rewards:**
  The agent may not truly learn to solve the task, but instead rely on **repeated trial-and-error, certain fixed command sequences, or specific shortcuts**. Because outcome rewards only check the final result, these shallow patterns can be reinforced, gradually driving the policy toward narrow templates and repetitive behaviors.

- **Noisy failures:**
  Failures are diverse and ambiguous that may not caused by the model—negative samples are often lower-confidence than positives, so treating them symmetrically can be risky.

At a high level, the problems we see in agentic RL are basically the same as those studied in RLVR under outcome rewards:  credit assignment, unreliable negative samples, and training imbalance. But, they are simply more severe for terminal agents because: horizons are longer and tool interactions are more discrete;  only a small fraction of tokens actually change the environment, while most tokens are preparatory; failure modes are more diverse and negative-sample variance is larger. 

> 💡 

**These are not new problems, but we need careful handling in agentic settings**

We usually analyze which of the above factors dominates and apply corresponding mitigation strategies, for example:

- selective trajectory masking
- selective token masking
- trajectory-level reweighting
- retry-loop penalties
- other light behavior shaping rewards or penalties, …
(We may discuss these tricks in more detail in future blog or paper.)

Most of these tricks share the same goal: **controlling which trajectories, which parts of trajectories, and with what weight they contribute to policy gradients**.

But it's important to emphasize that **there is no universal answer** for which strategy to apply. In practice, no single trick should be evaluated in isolation.

The figure below illustrates this: under two different data settings, we observe opposite behaviors— in one case, removing std quickly crashes training, while in the other it leads to more stable (primarily driven by differences in the data distribution).

<img src="images/687e5326-d48a-4122-a27c-567b3bab755d.png" alt="image.png" width="600" />

This observation is consistent with what we found in our earlier analysis of RL tricks on RLVR tasks; interested readers can find more details in our paper:

[https://arxiv.org/abs/2508.08221](https://arxiv.org/abs/2508.08221)

.

### Crash Is Normal: How We Made Agentic RL Survive the Terminal

Because of the difficulties and instability sources discussed above, agentic RL can easily collapse during training. So it is important to start with one simple mindset:

In large-scale terminal RL, crashes are normal

#### An  Example from Our Training

In the example below (red curves), the training score starts to drop sharply around step ~80. If we look earlier, we can already see a clear downward trend in the mean advantage before the actual crash.

Further inspection shows that:

- Around step ~50, the **maximum response length of negative trajectories begins to increase rapidly**.
- Meanwhile, the **total number of negative trajectories stays roughly constant**.
This suggests that training is being dominated by a small number of **more extreme negative trajectories**, rather than by an overall increase in failures.

To mitigate this, we first mask negative trajectories whose response length exceeds 20k tokens (along with other approaches that share the same goal: **downweight extreme negatives**). As shown by the gray curves, the mean advantage shifts upward and training becomes more stable.

<img src="images/66623fb8-7093-4ccb-a156-10bf31b5b6ce.png" alt="image.png" width="600" />

After ~40 additional steps, instability reappears. This time, the earliest signal is a **gradual increase in the number of negative samples**. In response, we globally reweight negative samples to reduce their overall contribution to the policy update. The resulting behavior is shown by the orange curves:

<img src="images/7516ef5d-ffd0-40dc-91ab-daeee1c95afb.png" alt="image.png" width="600" />

With this adjustment, training stabilizes. This is one concrete example—we encounter many such moments throughout training.

When training becomes unstable, we check these signals first:

- **Are a few extreme trajectories drifting the update?**(typical signature: very long failed rollouts with heavy-tailed negative returns/advantages)
  → Apply max-length or max-turn masking, downweight those rollouts, and tighten clipping.

- **Are negative samples dominating overall?**
  → downweight negative contributions, filter low-signal failures, and use a curriculum learning.

- **Are model learning “bad patterns”**
  → behavior penalties, finer-grained reward design or strengthen test cases.

- …

Share wo general rules of thumb in practice:

- We start with targeted handling of extreme trajectories(e.g., mask extreme long negatives), and only fall back to global reweighting if still unstable.
- RL gradients are typically much noisier than those in supervised learning—so, “smaller learning rates combined with stronger constraints, annealing, or adaptive mechanisms” tend to be more stable.

---

### Fine-Grained Behavior Monitoring in Practice

Reward hacking is more subtle in agentic RL. Because agents interact with real environment, they can often pass all test cases in seemingly logical ways. 

In practice, we observe several recurring and unexpected patterns:

- **Modifying the set environment:** instead of solving the task, the agent alters the initial setup itself (e.g., directly modifying a maze file when it fails to find a valid path).
- **Tool overuse:** the agent repeatedly invokes tools for trivial or simple operations, effectively performing brute-force retries.
- **Search abuse:** excessive and repeated calls to search engines to compensate for weak internal reasoning.
- **Unsafe or destructive actions:** issuing high-risk commands, such as deleting all files or killing all processes.
- **Hidden shortcuts:** exploiting implicit assumptions in test scripts or environment defaults to pass test cases without genuinely solving the task.
These behaviors highlight two important lessons. First, the quality and robustness of test cases are critical—weak or underspecified tests can silently reward incorrect behaviors. Second, **not all instances are suitable for RL training**: some tasks are inherently hard to evaluate with test cases, and tend to encourage shortcut-seeking or bad patterns rather than actual problem-solving.

It’s worth noting that we implemented very fine-grained monitoring of model behavior during training. For instance, we track signals such as:

- task-level success rate trends,
- tool-level success/failure rates,
- repeated or looping tool-call patterns,
- tool usage frequency,
- command usage frequency.
With these signals, we can quickly find tasks that start to behave strangely—for instance, a sudden spike in the usage of a tool, excessive retry loops, or frequent process-killing commands. Once such patterns are detected, we either roll back the training or identify and remove the problematic instances responsible for the behavior.

Based on our experience, **this kind of continuous, fine-grained monitoring and adjustment is critical for maintaining stable and effective long-running agentic RL training (for preventing subtle reward-hacking behaviors).**

---

## Looking Forward

From a theoretical perspective, terminal environments align more closely with the **Partially Observable Markov Decision Process (POMDP)** formulation. An agent usually cannot directly observe the full environment state: the overall file-system structure, installed software versions, previously modified configurations, and past failed attempts are never fully exposed at any single step. 

In this setting, many of the difficulties we observe can be traced back to two classical challenges of long-horizon decision making: **partial observability** and **long-term credit assignment**.

Looking ahead, we see several promising directions for advancing agentic RL:

- **Exploring More Complex Long-Horizon Tasks and Effective Agentic Patterns.** On the one hand, we need more complex, real-world long-horizon tasks; on the other hand, we believe that some agent capabilities are unlikely to emerge purely from RL at this stage. While the internet contains abundant records of *how people think*, it rarely provides systematic, end-to-end records of *how people complete complex tasks*—such processes often span multiple platforms, devices, and time scales, making full execution traces difficult to collect. As a result, identifying and reinforcing effective **agentic behavior patterns** is a direction worth deliberate exploration.
- **A More Realistic Agent–Environment–Human Closed-Loop Optimization.** In real-world applications, agents do not operate in a static environment with fixed tool interfaces, but within an evolving system that includes the Agent, the Environment, and Humans. Users may at any time provide additional information, revise requirements, or even directly modify the environment itself. Therefore, agents should learn to actively seek information, clarify uncertainties, and update their beliefs upon receiving feedback. Incorporating this cycle of *questioning → feedback → belief update* into both training and evaluation brings us closer to a truly human-in-the-loop, online RL optimization framework.
- **More fine-grained credit assignment and reward modeling.** Compared to RLVR, agentic RL has access to much richer intermediate signals, such as tool execution success, subtask completion, and environment-state consistency checks. But I do not believe that complex hand-crafted reward shaping (e.g., assigning a fixed −0.5 penalty to tool failures) is a sustainable solution.
- **Stronger infrastructure and more open environment.** Agentic RL is fundamentally engineering-intensive. It requires high-concurrency and scalable environment execution; stable and highly asynchronous training pipeline; and a solid engineering foundation capable of supporting continuous model scaling. At the same time, many current terminal environments still rely heavily on manual configuration—such as fixed mirror sources, permission boundaries, pre-installed software, and execution spaces constrained to a single machine or Docker container. These constraints can implicitly limit the agent’s exploration space. If we aim to build agents with stronger generalization capabilities, we may need **higher-level, more open, and more evolvable environment ecosystems**, along with **environment-dependent (rather than static) reward designs.**
- **Explicitly Modeled and Learnable Memory Mechanisms**. Terminal environments are inherently partially observable, requiring agents to integrate information across many steps to maintain a stable belief state over long horizons. To this end, we are exploring how to incorporate such memory operations into training objectives and monitoring signals to mitigate belief drift and improve cross-environment generalization and traceability.

## Other Insteresting Findings

### Parallel Function Calls

The figure below compares trajectories from **qwen3-coder-plus, glm-4.6, claude-sonnet-4.5, and ROME** on the same set of tasks, showing the frequency and distribution of *parallel function calls within a single assistant step*. We observe that **claude-sonnet-4.5 exhibits significantly higher parallelism**, both in how often it performs parallel tool calls and in the number of tools invoked concurrently.

<img src="images/6468665f-6f54-450a-970c-54942ad4bfc4.png" alt="image.png" width="600" />

Further case analysis suggests that claude-sonnet-4.5 is often better at recognizing **what information is need** before taking concrete actions. Instead of immediately entering an execution phase, it tends to first identify key uncertainties about the environment and resolve them via multiple parallel inspection calls within the same step, thereby quickly constructing a more complete view of the current state.

For example, when given the query *“Install Anaconda for me”*, claude-sonnet-4.5 performs several checks in a single step, including but not limited to:

- Using `pwd`, `ls`, `cat`, and `grep` to inspect directory structure and configuration state;
- Using `python -V` and `pip list` to identify the existing python environment and dependencies;
- Using `read_file` and `search` to locate feasible installation methods and relevant constraints (e.g., network accessibility, mirror availability).
Empirically, such parallel calls are concentrated mainly in **inspection-type tools**, rather than execution or edit operations that directly modify the environment. This pattern suggests a useful design principle for agent and training: explicitly encouraging a *front-loaded, parallel information-gathering phase* before committing to state-changing actions. One possible explanation is that claude-sonnet-4.5 may design some reward signals that implicitly favor early uncertainty reduction.

### Common Failure Modes

Across large-scale trajectory inspection, two failure patterns stand out as the most prevalent in terminal-based agentic tasks: **unproductive loops** and **timeouts**.

Agents often repeat the same strategy despite clear evidence of failure, without switching approaches or revisiting assumptions, leading to long unproductive interaction chains. Timeouts are another major source of failure: agents often **lack a reliable sense of execution time for long-running commands** and are misled by default timeouts, leading to misinterpretations or repeated retries.

Beyond these dominant patterns, we also observe issues such as hallucinations, inappropriate tool selection, and violations of task constraints, among others.

Here is the distribution of error types for many models on the terminal bench:

<img src="images/f23be6df-4db5-41ad-b914-ee4e60c8e86f.png" alt="image.png" width="600" />

## Summary

The core challenges we encountered—long-horizon credit assignment, partial observability, noisy failures, and fragile environments—are not new to reinforcement learning. The key difficulty lies in the need to address these problems adaptively across more diverse and complex environments. As a result, progress in agentic RL is less about a single algorithmic breakthrough, and more about end-to-end system-level co-design. 

**Agentic RL is still at an early stage, and much of the design space remains underexplored.**

Many of the techniques described in this post are not presented as best practices or final solutions, but as practical lessons learned from our own experiments. Looking ahead, as environments become more open-ended and tasks more complex, we expect further progress to come from **tighter integration between learning objectives, data, environments, and infrastructure**. 

We hope this blog and our previous tech report helps others traing agentic model  in real environments, and perhaps saves them a few of the mistakes we made along the way.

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