# 𝑲𝑷𝒐𝒑: Taming Training–Inference Mismatch in Reinforcement Learning with Adaptive Masking Regions

[Jia Guo](https://x.com/Jia__Guo)⁍, [Yan Sun](https://yan-sun-x.github.io/)⁍, Zhenyu Huang⁍, Zihao Wang⁍, Zujie Wen⁍, Zhiqiang Zhang⁍, Jun Zhou⁍, [Stanley Kok](https://www.comp.nus.edu.sg/~skok/)⁍

⁍Equal Contribution  ⁍Project Leads  ⁍Work Done During Internship

⁍Ant Group  ⁍National University of Singapore

Work In Progress | Published on May 26, 2026

> 𝑾𝒉𝒆𝒓𝒆 𝒕𝒓𝒖𝒔𝒕 𝒉𝒐𝒍𝒅𝒔, 𝒅𝒂𝒏𝒄𝒊𝒏𝒈 𝒘𝒊𝒕𝒉𝒐𝒖𝒕 𝒇𝒆𝒂𝒓 𝒂𝒏𝒅 𝒈𝒓𝒐𝒘𝒊𝒏𝒈 𝒖𝒏𝒇𝒐𝒍𝒅𝒔.

> 💡 

**Highlights**:

- In [**IcePop**](https://ringtech.notion.site/icepop), we proposed double-sided masking to improve the RL training stability for MoE models. However, we observe that a uniform constant-ratio constraint implicitly assumes disproportional mismatch across tokens, which fails to reflect the heterogeneous training-inference discrepancy induced by different token probabilities.
- We therefore introduce **KPop**, which replaces the uniform fixed-ratio constraint with binary KL divergence to better capture heterogeneous token-level mismatch across high- and low-probability regions.
- Empirically, without requiring modifications to the RL infrastructure or additional mechanisms such as routing replay, **KPop** consistently stabilizes RL optimization and improves performance across mixed complex reasoning tasks and long-horizon coding agentic RL, allowing our `Ring-2.6-1T` to achieve over *76* on `SWE-bench-Verified` using pure RL training alone.

## Something Overlooked in Training Stability

🔍 In our [**previous blog post**](https://ringtech.notion.site/icepop), we showed that the training–inference mismatch problem becomes worse when training large-scale MoE models. To mitigate this instability, we introduced **IcePop**, which applies a token-level ratio mask to define an acceptance region for policy gradient updates. Specifically, when the probability ratio between the training and inference engines ⁍ exceeds a predefined range of ⁍, it indicates a substantial discrepancy between the two distributions for a given token, such tokens are therefore excluded from gradient updates, restricting optimization to tokens with relatively small divergence. However, in our subsequent research and experiments, we observed an unexpected phenomenon: as training progresses, IcePop masks fewer tokens while the training–inference gap continues to widen (see the left and middle in Fig. 1). This growing mismatch is accompanied by a gradual decline in the training probability of newly generated tokens, ultimately making optimization increasingly unstable and less effective (i.e., the right in Fig. 1).

> We start to wonder: Is this simple fixed ratio constraint sufficient to guarantee stable training in reinforcement learning? 

<img src="images/c9e5592e-34c5-44b8-b393-c8d8440dfd51.png" alt="image.png" width="600" />

Moreover, in our experiments, we find that RL training is very sensitive and vulnerable to the parameter selection for traditional constant-ratio-based constraints. From the right picture, we can see that as we shrink the acceptance region ( ⁍) for selected tokens, the training-inference difference grows dramatically, which shows improper masking will also result in training instability.

<img src="images/a5cc8e71-111d-4747-9420-6b34815c671d.png" alt="image.png" width="600" />

## Revisiting Uniform Constant Ratio Region

Recall IcePop’s formulation, 

$$
\small{\begin{align*}\mathcal{J}_{{\text{IcePop}}}(\theta) &= \mathbb{E}_{x \sim \mathcal{D}, \{y_i\}_{i=1}^G \sim \pi_{\textcolor{red}{\text{infer}}}(\cdot \mid x; \theta_{\rm old})} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \Big[\mathcal{M}\Bigl(\frac{\pi_{\textcolor{blue}{\text{train}}}(y_{i,t} \mid x, y_{i,<t};\theta_{\text{old}})}{\pi_{\textcolor{red}{\text{infer}}}(y_{i,t} \mid x, y_{i,<t}; \theta_{\mathrm{old}})}; \alpha, \beta\Bigr) \right. \\ &\left. \qquad \qquad \qquad \qquad \quad \qquad \cdot \min \left( r_{i,t}\widehat{A}_{i,t}, \text{clip} \left( r_{i,t}, 1 - \varepsilon, 1 + \varepsilon \right) \widehat{A}_{i,t} \right) \right]\Bigg] &\end{align*}}.
$$

IcePop adopts a uniform constant-ratio constraint on the policy probability ratio within a fixed global range ⁍, with additional double-sided masking, where a constant-ratio threshold treats all tokens the same way, regardless of their probability. But in reality, the noise in the ratio is not uniform across tokens, as the ratio divergence depends on token probability. 

Thus, **IcePop tends to over-mask the low-probability tokens.** 

<img src="images/cfd53073-952d-4ab0-b185-b76b49a2676d.png" alt="image.png" width="600" />

<details><summary>**Why does token probability affect the noise?**</summary>

</details>

<details><summary>**For the low-probability tokens, the inherent noise level is higher.**</summary>

</details>

## *KPop*: Bounding Mismatch with KL Divergence

KPop replaces IcePop's constant ratio bound with a **symmetric binary KL** criterion. For each output token ⁍ we compute the binary KL divergence between ⁍ and ⁍, which views the full vocabulary as a two-event partition, *this token* vs. *everything else.*

$$
\small{\begin{align*}D_{\text{KL}}^B\!\left(\pi_{\textcolor{blue}{\text{train}}}(y_t) \| \pi_{\textcolor{red}{\text{infer}}}(y_t)\right) &= \pi_{\textcolor{blue}{\text{train}}}(y_t) \log\frac{\pi_{\textcolor{blue}{\text{train}}}(y_t)}{\pi_{\textcolor{red}{\text{infer}}}(y_t)} + \bigl(1-\pi_{\textcolor{blue}{\text{train}}}(y_t)\bigr)\log\frac{1-\pi_{\textcolor{blue}{\text{train}}}(y_t)}{1-\pi_{\textcolor{red}{\text{infer}}}(y_t)}\end{align*}}
$$

An asymmetric variant checks only one direction, which is either forward or reverse. The symmetric KPop mask requires the binary KL to be small in *both* directions.

$$
\mathcal{M}_{\text{KPop}}(t) = \mathbf{1}\!\left[D_{\text{KL}}^B\!\left(\pi_{\textcolor{blue}{\text{train}}}(y_t) \| \pi_{\textcolor{red}{\text{infer}}}(y_t)\right) \leq \phi\right] \cdot \mathbf{1}\!\left[D_{\text{KL}}^B\!\left(\pi_{\textcolor{red}{\text{infer}}}(y_t) \| \pi_{\textcolor{blue}{\text{train}}}(y_t)\right) \leq \phi \right]
$$

<img src="images/35cba8c5-88f2-4572-8ce5-894e9cb00545.png" alt="Clipboard_Screenshot_1779706947.png" width="600" />

The entire mechanism is controlled by a single hyperparameter ⁍. 

<details><summary>**Why does this give adaptive tolerance?**</summary>

</details>

<details><summary>**Why does tolerating rare tokens matter for learning**?</summary>

</details>

### **Symmetric KL v.s. Asymmetric KL**

If we only checked the forward KL (in the leftmost figure below), there would be a region where ⁍ that passes the criterion. These are tokens where the inference engine is far more confident than the training engine, and they produce extreme importance-sampling ratios that destabilize gradients. Enforcing the reverse KL as well eliminates this leakage and produces a symmetric acceptance band centered on the diagonal ⁍

<img src="images/4f0e410d-ba41-4a3d-9fe8-8f8f430327d3.png" alt="kpop_1x3.png" width="600" />

## Experiments

### Advanced Reasoning for Math, Coding, Logic, and STEM

We conducted reinforcement learning with verifiable reward (RLVR) on [**Ring-flash-2.0**](https://huggingface.co/inclusionAI/Ring-flash-2.0) (total 100B parameters, 6.1B activated) after cold-start SFT. Our training data consists of a mixture of complex reasoning tasks, including math, coding, logic, and STEM data. Each task is verified using domain-specific rule-based rewards. We show that KPop supports stable and consistent RL training, in contrast to SFT, which often suffers from severe domain conflicts and catastrophic forgetting, leading to noticeable gains across multiple reasoning benchmarks.

#### Training Dynamics

Figure 8 validates that KPop effectively supports stable long-term RL training for MoE models, despite token divergence continuously perturbing the training process. As shown in the middle of Figure 8, KPop maintains the training–inference probability gap within a controlled range, whereas IcePop fails to suppress token divergence after around 400 steps. This uncontrolled divergence gradually degrades the quality of sampled tokens, as indicated by the green curve in the right of Figure 8. In contrast, KPop consistently preserves a higher-quality token distribution, with token probabilities remaining comparatively stable throughout training.

Furthermore, KPop shows strong robustness to training–inference mismatch. Even under noticeable token divergence, the training reward continues to improve steadily for more than 1000 steps without collapse or early saturation. Meanwhile, the masked token ratio increases significantly as the training–inference gap widens around step 800. These observations suggest that KPop not only stabilizes optimization under distributional shifts, but also dynamically adjusts its masking region as the training–inference gap changes over time.

Importantly, while the baseline IcePop relies on minimal intervention, clipping only around 0.2% of tokens, KPop applies a substantially larger masking ratio ranging from 10% to over 30%. Despite this significantly stronger constraint, KPop still enables stable and effective RL training, demonstrating its robustness and the intrinsic sparsity of policy optimization.

<img src="images/5eb84a50-3d22-4284-8848-8c6523655284.png" alt="image.png" width="600" />

<img src="images/f3c9001e-616b-449c-a7c3-86fb17732f06.png" alt="image.png" width="600" />

#### Benchmark Results

We evaluate our model across several challenging reasoning benchmarks, i.e., AIME25, HMMT25-Nov, ARC-AGI-2, and LiveCodeBench. The results show that KPop consistently outperforms IcePop on a wide range of reasoning tasks, with performance continuing to improve as training progresses. We further compare different masking strategies, including asymmetric KL and symmetric KL, with varying parameter settings. The evaluation results indicate that KPop is highly robust to parameter choices, consistently achieving superior performance over the baseline across diverse settings. Specifically, for mathematical and coding tasks, symmetric KL with relatively looser constraints achieves stronger performance, whereas for logical reasoning tasks, symmetric KL with tighter constraints yields higher scores. These results imply that the optimal masking strategy depends on the characteristics of the target task, and we encourage more exploration of the choice of parameters and masking modes in specific settings.

<img src="images/feae3fe3-0aef-4465-b118-3ea86ffefa48.png" alt="image.png" width="600" />

#### Masked Token Visualization

To provide a more intuitive understanding of our method, we visualize the masking behavior during training. As shown in Figure 10(a), IcePop aggressively masks tokens in low-probability regions, including tokens with only mild divergence located in the lower-left region of the figure. In contrast, KPop distributes masked tokens more uniformly along the acceptance boundary. For tokens associated with larger divergence (e.g., those in the upper-left and lower-right regions), KPop adaptively masks a greater proportion of tokens. We further compare the visualizations under different hyperparameter settings. As illustrated in Figure 10(b) and (c), tighter constraints (⁍ = 0.1) lead to more tokens being filtered out.

<img src="images/c1bee285-aaaa-4954-b4be-bbf5831ff463.png" alt="image.png" width="600" />

<img src="images/14137e89-38bd-43dd-af69-f001007d6110.png" alt="image.png" width="600" />

<img src="images/c0f5f320-4843-4819-b722-f9e8ac8383e8.png" alt="image.png" width="600" />

### Scaling Agentic RL to Long-Horizon Coding Tasks

Long-horizon coding tasks represent a challenging class of problems in software engineering (SWE), requiring agents to solve complex programming tasks through multi-step reasoning and multi-turn tool use. For this task, we developed a lightweight agent framework built upon function-calling (FC) capabilities. The agent is equipped with three core tools: (1) **bash** for command execution, (2) **search & replace** for file editing, and (3) **task_done** for task termination signaling.

We initialized our reinforcement learning training from a cold-start model based on [Ring-2.6-1T](https://huggingface.co/inclusionAI/Ring-2.6-1T) (1T total parameters, 63B activated) as the SFT baseline. The RL stage was conducted on approximately **2,500 instances** sourced from **1,550 repositories** spanning over **30 programming languages**, including Python, Java, C, Rust, and JavaScript. The training data underwent rigorous filtering to ensure both quality and diversity. The agent training was conducted on the sandbox supported by [**AEnvironment**](https://github.com/inclusionAI/AEnvironment).

To prevent the model from exploiting reward signals through information leakage, we adopt two safeguard mechanisms:

1. **Restricted Git History Access**: We removed the `-all` flag from `git log` commands, constraining the model's visibility to the current branch's commit history only. 
1. **Real-time Monitoring**: We deployed continuous monitoring to detect reward hacking behaviors during training. Our analysis reveals that approximately **0.2%** of trajectories exhibited cheating patterns, which remains within acceptable bounds and can be considered negligible for practical purposes.

#### Training Dynamics

Supported by KPop, the reward curve of Ring-2.6-1T on the SWE task shows a steady upward trend throughout training, increasing from **0.54** to **0.68**, indicating continuous policy improvement. We also observe that the masked token ratio closely tracks the trend of newly generated token probabilities, suggesting that our method effectively adapts to the intrinsic token distribution produced by the current policy.

<img src="images/4281d90a-16c3-49a0-8721-696c7136e732.png" alt="image.png" width="600" />

#### Benchmark Results

<img src="images/2b5c1bc9-dd32-4971-9b75-523da0af2f3b.png" alt="image.png" width="600" />

We achieve agentic RL scaling on the benchmark results for SWE-bench Verified with our lightweight agent, demonstrating the potential of KPop on large-scale agentic RL (from **70.8**% to **76.28**%). All evaluation results reported are averaged over three independent runs.

#### Masked Token Visualization

Compared with traditional reasoning tasks, agentic tasks exhibit a larger degree of token divergence. Within around 250 steps, tokens quickly disperse along the anti-diagonal, indicating that a substantial proportion suffer from training–inference mismatch. As training progresses, the divergence becomes increasingly pronounced and scattered, accompanied by a growing number of tool calls during task execution. Nevertheless, even under such severe divergence, KPop still enables stable long-horizon agentic RL on **trillion-scale** MoE models, supporting steady training for more than 800 steps. This reflects the effectiveness of KPop in addressing training–inference mismatch through a sole algorithmic design.

<img src="images/3c597b28-7ec7-41e2-a0f0-43c4c2756d03.png" alt="image.png" width="600" />

## Final Notes

- On agentic tasks, the clip ratio is even higher, confirming that agentic RL suffers from a more severe probability mismatch than standard reasoning tasks.
- Interestingly, we only update **70**%~**80**% of tokens, and the training still converges well. This suggests that a large fraction of token-level gradients are either redundant or noisy, and selectively dropping them does no harm.
- These findings open up interesting directions around RL training efficiency, where smart token selection could reduce compute without sacrificing learning.

## Citation

```plaintext
@misc{KPop2026,
  title = {KPop: Taming Training–Inference Mismatch in Reinforcement Learning with Adaptive Masking Regions},
  url = {https://ringtech.notion.site/kpop},
  author = {Jia Guo and Yan Sun and Zhenyu Huang and Zihao Wang and Zujie Wen and Zhiqiang Zhang and Jun Zhou and Stanley Kok},
  year = {2026},
  month = {May},
}
```