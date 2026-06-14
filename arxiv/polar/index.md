<!-- arxiv: 2605.24220 | source: https://arxiv.org/html/2605.24220 -->

# Polar: Agentic RL on Any Harness at Scale

_Binfeng Xu Hao Zhang Shaokun Zhang Songyang Han Mingjie Liu Jian Hu Shizhe Diao Zhenghui Jin Yunheng Zou Michael Demoret Jan Kautz Yi Dong_

## Abstract

Reinforcement learning for language agents increasingly depends on custom harnesses that manage long-running context, multi-turn tool use and multi-agent orchestration. However, porting these harnesses into RL environment interfaces remains difficult and often loses important training signals. We bridge this gap with Polar, a rollout framework for scalable asynchronous RL over arbitrary agent harnesses. Polar treats the agent harness as a black box: it proxies LLM API calls, records token-level model interactions, and reconstructs token-faithful trajectories for training. Each rollout node efficiently manages runtime prewarming, agent execution, trajectory reconstruction, and evaluation in parallel, exposing asynchronous service endpoints that can be consumed by independent trainers at scale. This decoupled design makes Polar agnostic to agent harnesses, training infrastructure, and RL algorithms while improving compute utilization for long-running agent workloads. We validate Polar by training agents on software-engineering tasks with popular coding harnesses. Using simple GRPO, Polar improves Qwen3.5-4B by 22.6, 4.8, 0.6 and 6.2 points on SWE-Bench Verified with the Codex, Claude Code, Qwen Code and Pi harnesses, respectively. We further demonstrate Polar for offline data generation over custom harnesses and ablate trajectory reconstruction strategies. Polar rewrites its preceding work, ProRL Agent[^1] and has been registered as one of NeMo Gym environments.

<img src="images/2605.24220_polar_arch.png" alt="Refer to caption" width="600" />

*Figure 1: Polar architecture overview. Polar runs an existing agent harness inside an isolated runtime and places a model API proxy between the harness and the inference server. The proxy forwards model calls, records token-level request and response data, and reconstructs RL trajectories, while rollout gateways asynchronously handle runtime prewarming, harness execution, evaluation, and trainer callbacks. This decoupled design allows Polar to treat agents as a black-box environment, seamlessly scaling across different training frameworks.*

## 1 Introduction

Reinforcement learning for large language model is moving beyond short, single-step tasks toward agentic settings ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026); [rllm2025](https://scholar.google.com/scholar?q=rllm2025)) that require sustained interaction with external environments, such as code repositories ([swebench2024](https://scholar.google.com/scholar?q=swebench2024); [swegym2024](https://scholar.google.com/scholar?q=swegym2024)), web browsers ([zhou2023webarena](https://scholar.google.com/scholar?q=zhou2023webarena); [deng2023mind2web](https://scholar.google.com/scholar?q=deng2023mind2web)), and even full operating systems ([xie2024osworld](https://scholar.google.com/scholar?q=xie2024osworld); [wang2025opencua](https://scholar.google.com/scholar?q=wang2025opencua)), through iterative tool use ([shao2024deepseekmath](https://scholar.google.com/scholar?q=shao2024deepseekmath); [guo2025deepseek](https://scholar.google.com/scholar?q=guo2025deepseek); [patil2025the](https://scholar.google.com/scholar?q=patil2025the)). These settings often produce long-horizon trajectories with dozens of interaction steps and tens of thousands of tokens.

<img src="images/2605.24220_rollout_style_vs.png" alt="Refer to caption" width="600" />

*Figure 2: Polar uses the model API proxy as the rollout boundary. Traditional rollout frameworks usually require the agent or harness logic to be rewritten behind a framework-owned environment API. This makes the trainer depend on harness-specific integration code and can miss details of the native execution path. Polar instead keeps the harness unchanged and places a provider-compatible proxy at the LLM API boundary; the proxy records prompts, sampled tokens, log probabilities, and responses, then reconstructs trainer-ready trajectories outside the harness.*

This shift makes the training target itself a central systems challenge for agentic RL. Traditional RL often assumes the training target can be exposed through a simple, standardized interface ([brockman2016openai](https://scholar.google.com/scholar?q=brockman2016openai)), allowing researchers to focus mainly on the RL algorithm. In agentic RL, however, the training target is often a complex software system ([openai_codex_2026](https://scholar.google.com/scholar?q=openai_codex_2026); [anthropic_claude_code_2026](https://scholar.google.com/scholar?q=anthropic_claude_code_2026)). It may involve heterogeneous environments ([nemo-gym](https://scholar.google.com/scholar?q=nemo-gym)), various external tools ([zhang2026nemotronresearchtooln](https://scholar.google.com/scholar?q=zhang2026nemotronresearchtooln); [zhang2024offline](https://scholar.google.com/scholar?q=zhang2024offline)), and long-running workflows ([swebench2024](https://scholar.google.com/scholar?q=swebench2024)), and may be implemented in different languages or even distributed as a closed-source binary ([anthropic_claude_code_2026](https://scholar.google.com/scholar?q=anthropic_claude_code_2026)).

This creates substantial integration burdens. For example, in building agentic RL systems, SkyRL-Agent ([skyrlagent2025](https://scholar.google.com/scholar?q=skyrlagent2025)) and PRIME-RL ([primerl2026](https://scholar.google.com/scholar?q=primerl2026)) integrate agent execution directly into the RL pipeline, requiring users to adapt their agents to the RL infrastructure rather than allowing the infrastructure to accommodate existing agent implementations. This makes the design less flexible: every new agent or harness often requires one framework-specific integration. Some recent systems attempt to make this integration less intrusive. For instance, Agent Lightning ([agentlightning2025](https://scholar.google.com/scholar?q=agentlightning2025)) and rLLM ([rllm2025](https://scholar.google.com/scholar?q=rllm2025)) reduce this burden by introducing standard tracing interfaces and LLM-call capture mechanisms, but still require agents to conform to prescribed interfaces. Thus, these systems lower the cost of integration but do not fully eliminate it. These issues are likely to become more severe as agent harnesses grow increasingly complex and, in some cases, even do not expose their internal implementation, making conventional RL integration difficult or even infeasible. Motivated by these issues, we explore the following central question:

*Can we train agents with RL without opening the box?*

That is, without touching their harnesses or forcing them to conform to an RL framework. The key observation is that, although agents differ widely in their internal implementations, every LLM-based agent must talk to a model. This model API boundary provides a common interface that exists outside the agent itself. Instead of integrating with the agent harness, we can train by listening to the agent’s LLM calls: capturing its prompts, sampled tokens, log probabilities, and responses, and converting them into RL trajectories. In this view, an agent can be treated as a black box while still becoming trainable.

Building on this intuition, we present Polar: an agentic RL infrastructure that could train **any** agents as black boxes. The name Polar reflects both its roots in **P**r**O**r**L** **A**gent serv**R** ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026)) and its role in connecting the two “poles” of agent training and deployment: the training environment and the product harness. Instead of treating the agent harness as the RL interface, Polar uses the agent’s LLM API traffic as the interface. Through listening to its model calls through a proxy and converts them into trajectories and rewards for training, the agent runs unchanged.

In addition, Polar separates runtime setup, agent execution, trajectory reconstruction, evaluation, and trainer callbacks behind asynchronous service boundaries. This allows slow and long-tail agent rollouts to scale independently from GPU training, exposing a trainer-agnostic rollout-as-a-service interface for scaling efficient RL infrastructures ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026)). In summary, the main contributions of this work are:

- **Proxy based rollout and reconstruction over agent harnesses.** We propose a paradigm using the agent’s LLM API payloads as the RL rollout interface, allowing existing harnesses to serve directly as RL environments without internal code change.
- **Rollout-as-a-service architecture for scaling RL infrastructures.** Polar separates task submission, runtime setup, harness execution, trajectory reconstruction, evaluation, and trainer callbacks behind asynchronous service boundaries, natively scaling with modern RL infrastructures.
- **Token-faithful trajectory reconstruction.** Polar converts raw model requests into token-faithful traces for training. We provide conservative per-request reconstruction and prefix merging for heavy rolllouts, while leaving registry-based extensible interfaces.
- **End-to-end validation on real-world coding harnesses.** We validate Polar with RL training on various popular harnesses for software-engineering tasks, and further demonstrate offline SFT data generation with a custom coding harness.

## 2 Related Work

A compact checklist of rollout-system design choices is provided in Tab. 3 in the appendix. This section focuses on the qualitative differences behind that comparison.

### 2.1 Agent RL Systems

The first wave of LLM RL infrastructure largely assumed that rollout generation was a Python function owned by the trainer. This assumption is increasingly strained by multi-turn agents, where interaction spans many model calls and environment actions. ProRL Agent ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026)) introduced a service boundary for multi-turn agent rollouts, separating sandbox setup, agent execution, and reward computation from the training process. Polar inherits the same high-level idea that rollout should be a service, but changes the integration contract. Instead of implementing an agent handler inside the rollout service, the user supplies a harness adapter that prepares configuration and launches the native executable. The model proxy then observes the harness from outside.

SkyRL-Agent ([skyrlagent2025](https://scholar.google.com/scholar?q=skyrlagent2025)) is a full-stack system for efficient RL training and evaluation of multi-turn, long-horizon agents, with SkyRL-Gym providing tool-use environments through a Gymnasium-style interface. SkyRL’s strength is efficient training once tasks are represented in its environment and agent abstractions. Polar is complementary: it targets the earlier systems problem of running a pre-existing harness whose internal event loop, tool formatting, and context policy should remain unchanged.

PRIME-RL ([primerl2026](https://scholar.google.com/scholar?q=primerl2026)) focuses on large-scale asynchronous RL with trainer-inference separation, stale-policy step semantics, and support for verifiers environments. Slime ([slime2025](https://scholar.google.com/scholar?q=slime2025); [sglang2024](https://scholar.google.com/scholar?q=sglang2024)) similarly connects Megatron training with SGLang rollout engines and exposes customizable data-generation interfaces. These systems address the policy-optimization and inference-scaling side of the pipeline. Polar is not a replacement trainer. It is a rollout substrate that can feed asynchronous trainers with trajectories from heavier harnesses than typical verifiable-reward functions.

### 2.2 Low-Intrusion Agent Instrumentation

Agent Lightning ([agentlightning2025](https://scholar.google.com/scholar?q=agentlightning2025)) proposes a training-agent disaggregation architecture and a unified data interface for converting agent execution into trainable transitions. rLLM ([rllm2025](https://scholar.google.com/scholar?q=rllm2025)) similarly aims to train agents across frameworks with minimal code changes, using tracked clients, decorators, workflow abstractions, and proxy support to collect token IDs and log probabilities. Both systems recognize that researchers should not have to rewrite complete applications to train them.

Polar differs in the chosen minimum integration point. For many coding and terminal agents, the most reliable interface is not an SDK callback graph but the provider API endpoint already used by the harness. The gateway proxy therefore becomes the observation device: it accepts Anthropic, OpenAI Chat, OpenAI Responses, and Google-style requests; translates them to the local inference backend; and records the token-level fields needed by the trainer. This choice is narrower than general observability instrumentation, but it is robust to harnesses implemented as command-line programs, package-managed tools, or binaries.

### 2.3 SWE Task Evaluation and Benchmark

Harbor ([harbor2026](https://scholar.google.com/scholar?q=harbor2026)) evaluates agents such as Claude Code, OpenHands, Codex CLI, and related systems in containerized environments, supports parallel execution through local and cloud providers, and converts native agent logs into evaluation trajectories. This evaluation-first design is highly aligned with Polar’s harness-native motivation. The difference is the model boundary and training data contract. Harbor launches each harness with provider-specific configuration and does not provide a gateway that translates model-provider protocols or mediates the harness’s model traffic. As a result, model substitution is limited by what the native harness and external endpoint already support: for example, evaluating a Qwen checkpoint through Claude Code requires an Anthropic-compatible endpoint outside Harbor. Polar instead places a proxy at this boundary, so the same style of harness execution can yield token IDs, log probabilities, loss masks, and rewards that are directly consumable by an RL trainer.

SWE-bench ([swebench2024](https://scholar.google.com/scholar?q=swebench2024)) established real GitHub issue resolution as a benchmark requiring repository understanding, editing, and executable validation. SWE-Gym ([swegym2024](https://scholar.google.com/scholar?q=swegym2024)) extends this direction with training environments, verifiers, and trajectories for software-engineering agents. These workloads are a natural stress test for rollout infrastructure because they combine expensive runtime setup, sparse patch-level rewards, long-tail execution time, and many opportunities for harness-side state to diverge from a clean evaluator state.

### 2.4 Token Fidelity and Retokenization Drift

The training signal in agent RL is only correct if it is attached to the tokens sampled by the behavior policy. This is difficult in agent harnesses because provider APIs may return text, tool-call JSON, reasoning fields, or streamed events rather than the exact token IDs and log probabilities used by the inference backend. The vLLM and Agent Lightning discussion of retokenization drift emphasizes that decoding and re-encoding a transcript can produce different token IDs from the original generation ([vllmretokenization2025](https://scholar.google.com/scholar?q=vllmretokenization2025)). Polar follows the same token-fidelity principle but applies it to arbitrary harness rollouts: generated assistant tokens are copied from inference responses, non-generated interstitial tokens are taken from canonical prompt tokenization, and the loss mask marks only behavior-policy tokens as trainable.

## 3 Polar

We target agentic RL tasks where a policy is exercised through an existing harness rather than a custom rollout loop. A task starts from an instruction and a runtime; the harness calls a model endpoint while using tools, editing files, spawning sub-agents, or managing context (compaction, injection, replacement, etc.). After execution, an evaluator assigns an outcome or trace-level reward. The rollout system must preserve the native model interactions as trainer-ready traces: prompt context, sampled assistant tokens, optional behavior-policy log probabilities, loss masks, rewards, and provenance.

### 3.1 Architecture

Polar has two core components: a rollout server and gateway nodes. The rollout service coordinates tasks and global scheduling. Gateway nodes execute sessions, host the model proxy, construct trajectories, and run evaluation. This split keeps durable task management separate from per-session execution and capture.

<img src="images/2605.24220_async_staging.png" alt="Refer to caption" width="600" />

*Figure 3: **Gateway-level asynchronous staging in Polar. A gateway separates runtime initialization, ready buffering, harness execution, and post-run trajectory and evaluation work into isolated worker pools. Runtime preparation and evaluator prewarm proceed off the critical path, so CPU-heavy runtime setup and long-tail evaluation do not block active GPU-bound agent run.***

##### Rollout server.

The rollout service accepts a `TaskRequest` and expands it into `num_samples` independent sessions. A session is the scheduling unit: it has a session ID, task ID, timeout budget, runtime specification, agent specification, trajectory builder, evaluator, and callback URL. The service dispatches sessions to gateway nodes, persists compact terminal results, exposes task status through polling, and accepts gateway callbacks when sessions finish. Sec. A.3 gives a representative payload.

##### Gateway node.

A gateway owns the lifecycle of each session. It starts the runtime, prepares the harness, runs the harness commands, builds trajectories from captured completions, evaluates the output, tears down resources, and returns the result. The same gateway also hosts the proxy endpoint used by the harness for model calls. This co-location keeps completion capture tied to the session registry and avoids a separate trace-collection service.

Training frameworks are independent from Polar servers. And the service boundaries natively supports efficient asynchronous RL at scale. Fig. 5(a) shows one such example with Slime: a background worker submits Polar tasks, receives task-completion callbacks, converts traces into Slime `Sample` objects, and applies trajectory-aware reward post-processing.

### 3.2 Harness and Proxy Capture

Polar observes native harnesses by routing their model calls through the gateway proxy. A harness is configured through its normal environment variables or config files so that its model base URL points to the gateway.

For each incoming model request, the gateway performs four steps.

1. **Detect the provider API.** Detection uses the request path and headers to distinguish Anthropic Messages, OpenAI Chat Completions, OpenAI Responses, and Google `generateContent`-style calls.
2. **Normalize the request.** A provider transformer converts roles, content parts, tool definitions, tool choices, stop controls, and generation parameters into the OpenAI Chat Completions shape consumed by local inference servers. The transformer also adds fields needed for training, such as `logprobs=true`.
3. **Capture token-level data.** The gateway forwards the normalized request to the inference servers and stores a completion record containing the request messages, response messages, prompt token IDs, sampled response token IDs, finish reason, and log probabilities from inference backends.
4. **Return the provider shape.** The response is transformed back to the schema expected by the harness. For streaming requests, our implementation obtains a non-streaming upstream response and emits a synthetic provider-shaped stream. This simplifies faithful token capture while preserving compatibility with harnesses that expect server-sent events.

The proxy boundary is intentionally below the agent framework. It does not need to understand how the harness plans, manages tools, or decides when to stop. It only needs to preserve API compatibility and record enough information to reconstruct training samples.

#### 3.2.1 Harness Adapter

A harness adapter in Polar is small by design. It may install configuration, register MCP servers or skills, write provider settings, and return the shell commands that run the agent. A generic `shell` command harness can be used for wrapped agent execution. We also integrate popular agent harnesses as shortcuts like `claude_code`, `codex`, `gemini_cli`, `qwen_code`, `opencode` and `pi`.

#### 3.2.2 Runtime Interface

Runtimes implement a common interface for `start`, `stop`, `exec`, upload, download, and cancellation. Our first release supports Docker and rootless Apptainer for HPC setup. Because gateway code only depends on the runtime interface, a task can change isolation backend without friction.

### 3.3 Asynchronous Rollout Staging

Long-horizon harness rollouts mix several different costs: runtime startup, dependency preparation, harness execution, evaluator setup, test execution, patch application, and teardown. Polar keeps these costs from blocking one another through stage-isolated execution inside each gateway (Fig. 3).

#### 3.3.1 In-node worker pools.

Each gateway uses isolated worker pools for `INIT`, `RUNNING`, and `POSTRUN`, plus a bounded `READY` buffer. `INIT` starts the runtime and executes prepare actions. `READY` holds initialized runtimes until a run slot is available. `RUNNING` executes the harness. `POSTRUN` builds trajectories, runs evaluators, executes post-run hooks, sends callbacks, and tears down resources. The ready buffer allows CPU-heavy runtime preparation to proceed in the background without blocking GPU-bound agent execution.

#### 3.3.2 Evaluator prewarm and timeouts.

When an evaluator requests a clean runtime, the gateway begins preparing that runtime during the agent run. Each session also carries one shared deadline; if a harness times out after model calls have been captured, the gateway still enters post-run so partial traces can be recovered with terminal timeout status.

<img src="images/2605.24220_traj_build.png" alt="Refer to caption" width="600" />

*Figure 4: **Trajectory reconstruction example. The visualized session contains a three-turn main agent that undergoes one harness-level context compaction and spawns one subagent. The per-request builder keeps each captured model call as an independent trace. Prefix merging instead recovers append-only conversation chains where valid, while compaction and subagent boundaries naturally form separate chains. Within each merged trace, Polar prefix merging algorithm copies only sampled assistant tokens as trainable tokens and masks canonical interstitial tokens, preserving behavior-policy fidelity while reducing trainer-facing samples.***

<img src="images/2605.24220_async_rl_gpu_utilization.png" alt="Refer to caption" width="600" />

<img src="images/2605.24220_prefix_merging_vs_per_request_gpu.png" alt="Refer to caption" width="600" />

*(a) Async RL.*

### 3.4 Trajectory Reconstruction

The trajectory builder interface converts an ordered `CompletionSession` into a `Trajectory`. A completion session is the stored sequence of proxy-captured model calls for one harness session. A trajectory contains one or more `Trace` objects, each with prompt token IDs, response token IDs, a loss mask, prompt messages, response messages, tool definitions, log probabilities, reward, and metadata. Sec. A.4 shows a representative trainer-facing trace. Custom trajectory strategies can be seamlessly added to the registry, and we provide two strategies, per request and prefix merging, compared in Fig. 4.

#### 3.4.1 Per Request

The `per_request` builder is the conservative baseline as shown in the bottom left of Fig. 4: every completion becomes one trace. This is lossless with respect to individual calls, but it can fragment a coherent multi-turn agent session into many short samples. For complex coding harnesses, solving a single coding problem can produce hundreds of such traces, which increases the burden on downstream trainers.

#### 3.4.2 Token Faithful Prefix Merging

The `prefix_merging` builder reconstructs longer traces when parts of a harness session preserve append-only conversation histories as shown in the bottom right of Fig. 4. It does not assume that the whole session is a single conversation. Instead, for a session with completions $C_{1},\ldots,C_{T}$, where completion $C_{i}$ has prompt token sequence $p_{i}$, raw sampled response token sequence $a_{i}$, response log probabilities $\ell_{i}$, and prompt/response messages $m_{i}$, Polar partitions the completions into ordered chains

$$
\mathcal{G}=\{G_{1},\ldots,G_{J}\},\qquad G_{j}=(C_{i^{j}_{1}},C_{i^{j}_{2}},\ldots,C_{i^{j}_{K_{j}}}),
$$

with $i^{j}_{1}<i^{j}_{2}<\cdots<i^{j}_{K_{j}}$. A new completion can join an existing chain only when a normalized message-level grouping key identifies it as a candidate continuation and the strict token-prefix relation holds against the last prompt in that chain. For adjacent completions $C_{i_{m}}$ and $C_{i_{m+1}}$ inside one chain, this check is

$$
p_{i_{m+1}}[1:|p_{i_{m}}|]=p_{i_{m}}.
$$

Thus sub-agents, parallel agent branches, context compaction, prompt rewriting, or independent tool-mediated conversations naturally form additional chains rather than being forced into one global trace.

Merging is then applied independently to each chain. Consider one chain $G=(C_{i_{1}},\ldots,C_{i_{K}})$ and write $p_{m}=p_{i_{m}}$, $a_{m}=a_{i_{m}}$, and $\ell_{m}=\ell_{i_{m}}$. The main challenge is that $p_{m+1}$ contains a canonical server rendering of the previous assistant turn plus the interstitial context inserted by the harness before the next generation prompt. The previous assistant body must not be copied from this canonical rendering, because the behavior-policy tokens are the raw sampled tokens $a_{m}$. Let $e$ denote the end-of-turn token ID. For two adjacent completions in the chain, define the canonical tail

$$
t_{m}=p_{m+1}[|p_{m}|+1:].
$$

We locates the first $e$ in $t_{m}$. If $a_{m}$ already ends with $e$, the interstitial $u_{m}$ is the suffix after that $e$; otherwise $u_{m}$ starts at that $e$ so the assistant turn is still closed before the next prompt context. The token sequence represented by this chain is

$$
z^{(j)}=p_{1}\;||\;a_{1}\;||\;u_{1}\;||\;a_{2}\;||\;u_{2}\;||\cdots||\;a_{K}.
$$

The emitted trajectory therefore contains one trace $\tau^{(j)}$ per chain, with the first prompt $p_{1}$ stored as the trace prompt and the remaining suffix $a_{1}||u_{1}||\cdots||a_{K}$ stored as the trace response. The explicit loss mask is one on tokens copied from sampled responses $a_{m}$ and zero on tokens copied from canonical interstitials $u_{m}$. Real response log-probability entries are copied for $a_{m}$ tokens. Interstitial slots receive synthetic log-probability entries so `response_logprobs` stays aligned with `response_ids`; trainability is controlled by `loss_mask`.

This construction gives a simple correctness invariant in every emitted trace:

*Every trainable token matches the behavior policy during rollout, and any non-generated tokens are masked out.*

Fig. 5(b) compares the GPU utilizations of the 2 strategies above with the same configurations.

### 3.5 Evaluation and Reward Propagation

Evaluators are registry-backed custom strategies that run after trajectory construction. They receive the trajectory, session artifacts, and optionally refreshed runtime context. Built-in evaluators include a session-completion reward, a configurable test-on-output evaluator, and a SWE-Bench/SWE-Gym harness evaluator. An outcome reward can be broadcast to every trace, whereas tasks with process rewards may need per-trace assignment. The evaluator registry allows straightforward extension to custom rule-based verification, agent-as-judge scoring, and task-specific reward shaping.

## 4 Experiments

We validate Polar in two settings: online RL rollout and offline SFT data generation. The experiments test whether unchanged harnesses can produce trainable traces for both reward-driven and supervised training.

### 4.1 SWE-Gym GRPO on Coding Harnesses

<img src="images/2605.24220_swegym_grpo_training_curves.png" alt="Refer to caption" width="600" />

*Figure 6: **SWE-Gym GRPO training curves. Each panel shows the per-step outcome reward, equivalent to rollout pass@1, for one of four evaluated coding harnesses. RL improves reward across harnesses, with the clear gains on execution paths involving complex prompting, orchestration, or unfamiliar tool schemas.***

We run standard GRPO over four representative coding harnesses with Polar. Starting from the same Qwen3.5-4B base checkpoint, we run standard GRPO training on the `SkyRL-v0-293-data` SWE-Gym dataset,[^2] with Polar and Slime. We use the training split for policy optimization and reserve evaluation for SWE-Bench Verified ([swebench2024](https://scholar.google.com/scholar?q=swebench2024)). All experiments use `prefix_merging` to convert llm traffics from harnesses into trainable traces. And we use `swebench_harness` to score the final edition patch in a fresh runtime. The main training hyperparameters are listed in Tab. 4.

Fig. 6 shows the training reward for Codex, Claude Code, Qwen Code, and Pi. The Codex run begins near zero reward and rises steadily over training, with the last ten steps averaging 54.5% pass@1 reward compared with 9.5% over the first ten steps. Claude Code also improves substantially, rising from 28.8% over the first ten steps to 67.0% over the last ten steps. Qwen Code and Pi start from stronger native-harness priors: Qwen Code is noisier but rises from 61.6% to 66.0%, while Pi improves more clearly from 61.6% to 76.2% over the same first and last ten-step windows. These curves are consistent with the benchmark result in Tab. 1: Polar improves the same 4B base model under all four evaluated harnesses. The largest absolute gain appear in Codex, likely due to unfamiliar tool schemas.

| **Harness** | **Base** | Polar RL | **Gain** |
| --- | --- | --- | --- |
| Codex | 3.8% | **26.4%** | **22.6 $\uparrow$** |
| Claude Code | 29.8% | **34.6%** | **4.8 $\uparrow$** |
| Qwen Code | 34.6% | **35.2%** | **0.6 $\uparrow$** |
| Pi | 34.2% | **40.4%** | **6.2 $\uparrow$** |

*Table 1: **SWE-Bench Verified evaluation.** All rows start from the same Qwen3.5-4B base model and are trained over listed harnesses. Scores are pass@1 over the full benchmark, running on corresponding harnesses.*

The evaluation isolates the value of harness-native RL. Under Codex, the 4B base model reaches only 3.8% pass@1 before training, but the Polar-trained checkpoint reaches 26.4%, a 22.6 point absolute gain. This large jump is expected: Codex presents an unfamiliar action protocol, context policy, and patch-submission style to a Qwen model that was not originally trained as a Codex-native policy. Polar keeps that harness unchanged and attaches the reward to the actual sampled tokens flowing through the Codex execution path, so GRPO optimizes the behavior the model must use at evaluation time. Under the native Qwen Code harness, the base model is already much stronger at 34.6%, and Polar still improves it to 35.2%, a 0.6 point gain. Claude Code also improves from 29.8% to 34.6%, adding 4.8 points, and Pi improves from 34.2% to 40.4%, adding 6.2 points. These results show that harness-native RL can deliver large adaptation gains for unfamiliar execution paths while still preserving gains when the base checkpoint is already well aligned with the harness.

##### Trajectory builder ablation.

We ablate the trajectory builder under identical model, hardware, and topology settings, changing only whether captured completions are emitted as `per_request` traces or merged by `prefix_merging`. Fig. 5(b) shows a partial utilization profile. Over same three training steps, `prefix_merging` reduces the trainer stream from 1,185 request-level updates to 218 merged-trace updates, cutting wall-clock time from 189.5 to 35.2 minutes (5.39$\times$). `prefix_merging` keeps rollout GPUs active with 87.7% average rollout utilization, compared with 20.4% average utilization for `per_request` over the same period.

We also tried `per_request` with outcome-reward broadcasting to every emitted trace, but observed significant reward hacking. The issue is noisy credit assignment: request-level traces can receive session-level credit without proper session normalization or an advanced process reward model. Those mechanisms are outside the scope of this work, but providing examples and tools for session normalization and PRM-style credit assignment is on our roadmap.

### 4.2 Offline Data Generation

Beyond serving online RL rollouts, Polar can be repurposed as a distributed *offline* data-generation service: a fixed checkpoint and harness are fanned out across the cluster, every session is journaled to disk, and the resulting traces are filtered and post-processed for downstream training. The same primitives that make Polar useful for RL—per-session container isolation, automatic retry, and gateway-mediated scheduling.

##### Case study: SWE-Gym SFT trajectories.

We used Polar to generate a supervised fine-tuning corpus of agentic software-engineering trajectories. The setup is intentionally minimal: a single 8$\times$H100 SGLang serve job hosting Qwen3.5-122B-A10B (TP$=$8, `max_model_len$=$`32,768) drives the `pi-coding-agent` v0.67.68 harness against 1,638 instances drawn from seven SWE-Gym repositories. Each task runs in its own Apptainer SIF built from the SWE-Gym reference image with Node.js 22 and the harness layered on top, so the agent’s tool calls (`bash`, `read`, `edit`, `write`) execute against a fresh checkout of the target commit. Submission uses `max_concurrent`=5–8, `max_retries`=1, and a per-task timeout of 3,600 seconds; trajectories that finished with `empty_generation` are retried once and the rest accepted as-is.

A trajectory is accepted into the SFT corpus if and only if the SWE-Bench evaluation harness reports the agent’s final patch as resolving every `FAIL_TO_PASS` test while leaving every `PASS_TO_PASS` test green. With this single-bit filter, Polar produced **504 accepted trajectories from 1,638 attempts** (30.8% acceptance), at a cost of roughly 64 GPU-hours on the interactive partition. Per-repository acceptance varies substantially with task difficulty (Table 2): bug-fix heavy repositories like `getmoto/moto` accept at over 50%, while data-frame and dataflow workloads with longer test suites accept below 20%.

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

*Table 2: Per-repository acceptance rates for SFT data generated by Polar with Qwen3.5-122B-A10B and the `pi` harness on SWE-Gym. “Accepted” means the agent’s patch passed both `FAIL_TO_PASS` and `PASS_TO_PASS` tests in the SWE-Bench evaluator.*

##### Released format.

Each accepted row contains the SWE-Gym instance metadata (`instance_id`, `repo`, `problem_statement`, `base_commit`, `version`) and the full multi-turn conversation as a list of OpenAI-style messages with `role`, `content`, `tool_calls`, and `tool_call_id` fields, terminated by the assistant turn that produced the accepted patch. Trajectories are long: an average of 104 messages per session and 51 assistant turns, with a long tail above 200 turns. The corpus is released as a HuggingFace dataset under an Apache-2.0 license, with a 90/10 train/test split stratified by repository so that every repo is represented in both splits.[^3]

We deliberately kept the filter narrow—a single binary verifier from the existing SWE-Bench harness—to keep the case study reproducible. The same Polar deployment can be re-used for richer offline pipelines without changing the runtime: rejection sampling falls out of running multiple completions per prompt and keeping only those that pass the verifier; verifier-training data falls out of retaining the rejected trajectories alongside the accepted ones; preference data falls out of pairing accepted and rejected traces from the same prompt. Scaling the present run to the full 2,438-instance SWE-Gym set, swapping in stronger teachers, or adding additional harnesses (e.g. `codex` or `claude_code`) requires no changes to the orchestration code—only additional submitter shards and the corresponding checkpoint.

## 5 Conclusion

Polar treats agent test-time environments as a first-class part of the RL system rather than an implementation detail to be ported into the trainer. Its central design choice is to move the integration boundary to the model endpoint: the harness runs normally, the proxy observes token-level model traffic, and the rollout service turns completed executions into trainable trajectories and rewards. This separation lets rollout scale independently from training and inference, while preserving the behavior of non-standard harnesses whose value often lies in their engineering details. We believe Polar opens a new paradigm for scaling agentic RL infrastructure in the modern era, and we are actively developing and maintaining the framework as the ecosystem evolves.

## References

## Appendix A Appendix

### A.1 Framework Comparison

| **System** | **Async RL** **Support** | **Async** **Rollout Staging** | **Rollout as** **Service** | **Agent Harness** **Agnostic** |
| --- | --- | --- | --- | --- |
| Polar | ✓ | ✓ | ✓ | ✓ |
| ProRL Agent ([prorlagent2026](https://scholar.google.com/scholar?q=prorlagent2026)) | ✓ | ✓ | ✓ | ✗ |
| SkyRL-Agent ([skyrlagent2025](https://scholar.google.com/scholar?q=skyrlagent2025)) | ✓ | ✓ | ✗ | ⚫ |
| PRIME-RL ([primerl2026](https://scholar.google.com/scholar?q=primerl2026)) | ✓ | ✗ | ✗ | ✗ |
| Agent Lightning ([agentlightning2025](https://scholar.google.com/scholar?q=agentlightning2025)) | ⚫ | ✗ | ⚫ | ⚫ |
| rLLM ([rllm2025](https://scholar.google.com/scholar?q=rllm2025)) | ⚫ | ✗ | ✗ | ✗ |
| OpenClaw-RL ([openclawrl2026](https://scholar.google.com/scholar?q=openclawrl2026)) | ✓ | ✗ | ✗ | ⚫ |

*Table 3: **Comparing rollout-system design choices. We find that modern rollout infrastructures should meet following criteria: async RL support means training can consume rollouts while generation continues under explicit policy-version or staleness handling; async rollout staging means rollout execution is decomposed into independently scheduled runtime-preparation, execution, post-run reconstruction/evaluation, and cleanup stages; rollout as service means a durable task API that is separable from a specific trainer loop; and native-harness agnosticism means a CLI, SDK, or application harness can be trained without being reimplemented as the framework’s environment. ✓ denotes first-class support, ⚫ denotes partial or planned support, and ✗ denotes that we did not find the property as a primary design contract in the referenced code or documentation.***

The partial marks in Tab. 3 avoid treating adjacent mechanisms as absent. SkyRL exposes custom generators and Harbor integration, but native harnesses are not the default unit of rollout. Agent Lightning provides a rollout store, queue, runner control plane, and broad framework instrumentation, while its main boundary is trace/workflow observability rather than staged execution of opaque harness processes. rLLM includes fully asynchronous training and a model gateway that captures token IDs and log probabilities, but its rollout service abstraction is narrower than a distributed runtime lifecycle service. OpenClaw-RL decouples serving, rollout collection, judging, and training for real-world agent settings; its support is organized around OpenClaw and specific terminal, GUI, SWE, and tool-call recipes rather than arbitrary native harness submission.

### A.2 SWE-Gym GRPO Hyperparameters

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

*Table 4: **Training hyperparameters for the SWE-Gym GRPO experiments.** The table reports ordinary policy-optimization and rollout parameters from `examples/swegym_slime_grpo`; cluster topology and worker placement are omitted.*

### A.3 Representative Task Payload

---

## Footnotes

[^1]: Code available at [https://github.com/NVIDIA-NeMo/ProRL-Agent-Server](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server)

[^2]: [https://huggingface.co/datasets/NovaSky-AI/SkyRL-v0-293-data](https://huggingface.co/datasets/NovaSky-AI/SkyRL-v0-293-data)

[^3]: Available at [https://huggingface.co/datasets/nvidia/polar-swegym-pi-qwen35-122b-a10b-trajectories](https://huggingface.co/datasets/nvidia/polar-swegym-pi-qwen35-122b-a10b-trajectories).