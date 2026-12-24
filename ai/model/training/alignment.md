---
pageClass: cs-article
---

# 偏好对齐

指令微调能够让基座模型学会对话格式与基本响应规范，但交叉熵模仿目标只看「标准答案的概率高不高」，既难以刻画「好回答与稍差回答」之间的细微质量梯度，也缺少对错误、冗余或有害输出的显式负向抑制。**偏好对齐**（Preference Alignment）引入相对偏好排序或可验证结果奖励，在约束策略不偏离原始语言能力的前提下，引导模型持续向人类意图与客观正确性收敛 [1][2]。

---

## 奖励模型与约束目标

面对开放式问答，让标注者直接给每条回答打绝对分数往往标准漂移、噪声极大；改为给出同一提示 $x$ 下的两条候选回复，请标注者判断「哪一条更好」（记胜出回答为 $y_w$、落败回答为 $y_l$），标注一致性会大幅提升 [1][3]。

工程上采用 **Bradley-Terry 偏好模型**将成对比较映射为标量奖励函数 $r_\phi(x, y)$：假设用户偏好 $y_w$ 胜过 $y_l$ 的概率只取决于两者奖励之差经过 Sigmoid 函数 $\sigma(u) = (1 + e^{-u})^{-1}$ 变换后的值：

$$
P(y_w \succ y_l \mid x) = \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)
$$

在偏好数据集 $\mathcal{D} = \{(x, y_w, y_l)\}$ 上最大化对数似然，即得**奖励模型**（RM，Reward Model）的训练损失 [2][3]：

$$
\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[\log \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]
$$

其中奖励模型通常由指令微调模型去掉词表输出头、换上一层输出标量的线性头初始化。以具体数值看损失行为：若 $r_\phi(x, y_w) = 2.0$、$r_\phi(x, y_l) = 0.5$，奖励差为 $1.5$，预测胜率 $\sigma(1.5) \approx 0.818$，损失约 $0.201$；若排序颠倒为差值 $-1.5$，损失跃升至 $1.701$，驱动梯度迅速拉大两者分差。

拿到奖励信号后，如果直接无约束地最大化 $\mathbb{E}[r(x, y)]$，策略模型很快就会钻奖励模型的空子，输出不通顺却高分的乱码或套话。因此，**基于人类反馈的强化学习**（RLHF，Reinforcement Learning from Human Feedback）在目标中加入相对冻结参考策略 $\pi_{\text{ref}}$（通常为微调后的初始快照）的 KL 散度惩罚项 [2][3]：

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \left[r(x, y)\right] - \beta \, D_{\text{KL}}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\right)
$$

其中 $\beta > 0$ 控制偏离参考分布的代价，充当探索新偏好与保持通用语言流畅度之间的调节阀。围绕如何高效求解这条带约束优化目标，演进出了 PPO、DPO 与 GRPO 三大主流范式。

---

## PPO 四模型闭环

**近端策略优化**（PPO，Proximal Policy Optimization）是在线求解上述 RLHF 目标的经典路线 [2][4]。为了在长文本生成中压低策略梯度方差，并防止单步更新幅度过大导致训练崩溃，标准 PPO 在显存中同时协同运行四个大模型角色：

- **策略模型**（Actor，$\pi_\theta$，可训练）：负责按当前策略在线采样回复，并根据优势信号更新权重；
- **参考模型**（Reference，$\pi_{\text{ref}}$，冻结）：提供逐词元对数概率基线，实时计算 KL 惩罚；
- **奖励模型**（Reward，$r_\phi$，冻结）：对生成完毕的完整回复给出终态标量打分；
- **价值模型**（Critic，$V_\psi$，可训练）：预测每个中间词元位置之后的期望累计回报，用于配合广义优势估计（GAE）计算逐词元优势 $\hat{A}_t$。

在实现中，KL 惩罚按词元直接扣减在每步即时奖励中，终态位置加上奖励模型得分：

$$
R_t = r_\phi(x, y)\cdot \mathbb{1}[t = T] - \beta \log \frac{\pi_\theta(w_t \mid w_{<t})}{\pi_{\text{ref}}(w_t \mid w_{<t})}
$$

令新旧策略的概率比为 $\rho_t(\theta) = \frac{\pi_\theta(w_t \mid w_{<t})}{\pi_{\theta_{\text{old}}}(w_t \mid w_{<t})}$，PPO 通过剪切代理目标将单步策略偏移锁在 $[1 - \epsilon, 1 + \epsilon]$ 区间内（通常 $\epsilon = 0.2$）[4]：

$$
\mathcal{L}_{\text{PPO}}(\theta) = \mathbb{E}_t \left[\min\!\left(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\left(\rho_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\right)\hat{A}_t\right)\right]
$$

举一个数值例子：假设某步词元优势 $\hat{A}_t = 1.5$（好动作，应提高概率），若更新后概率比 $\rho_t$ 暴涨至 $1.45$，超出上限 $1 + \epsilon = 1.2$，剪切项取 $1.2 \times 1.5 = 1.8$（小于 $1.45 \times 1.5 = 2.175$），此时梯度截断为零，阻止策略继续冒进。

PPO 的优势在于完全在线同策略（On-policy）探索，能够不断发现超越静态标注集的新高质量回复；**代价则是极高的系统与调参复杂度**——需要同时驻留四份大体量模型（其中 Actor 与 Critic 两份全量可训练），且奖励模型与价值模型的估计误差极易互相放大，训练不稳定。

---

## DPO 直接偏好优化

**直接偏好优化**（DPO，Direct Preference Optimization）发现了一条绕开显式奖励模型与在线采样的解析捷径 [5]。回到带 KL 约束的 RLHF 目标，将期望展开写为自由能形式，其理论最优策略 $\pi^*$ 存在精确的闭式解：

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)
$$

其中配分函数 $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp(r(x, y)/\beta)$ 对整个指数级文本空间求和，无法直接计算。DPO 的关键一步是**对上式取对数并反解出奖励函数 $r(x, y)$** [5]：

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

随后将其直接代入 Bradley-Terry 成对偏好模型。由于同一提示 $x$ 下的胜负回复 $y_w$ 与 $y_l$ 共享完全相同的 $\beta \log Z(x)$，做差时不可计算的配分函数**精确抵消**！由此直接得到只需策略模型 $\pi_\theta$ 与冻结参考模型 $\pi_{\text{ref}}$ 的纯监督式损失函数 [5]：

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]
$$

定义**隐式奖励** $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$，对 $\theta$ 求梯度即可看清 DPO 的物理机制：

$$
\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = -\beta \, \mathbb{E}_{(x, y_w, y_l)} \left[\underbrace{\sigma\!\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right)}_{\text{排序错误加权}} \left(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\right)\right]
$$

这条梯度直观而优雅：它拉高好回答的对数概率、压低坏回答的对数概率，且步长由前置权重动态调节。例如当模型当前判断颠倒、隐式奖励差 $\hat{r}_\theta(y_w) - \hat{r}_\theta(y_l) = -1.0$ 时，权重高达 $\sigma(1.0) \approx 0.731$，猛烈纠偏；当模型已稳稳拉开 $+2.0$ 的正分差时，权重自动衰减至 $\sigma(-2.0) \approx 0.119$，防止过度拟合。

DPO 把四模型强化学习简化为与指令微调同样稳定的两模型离线训练，大幅降低了工程门槛；但它也引入了两条典型边界：

- **离线分布偏移**（Off-policy Shift）：随着训练推进，$\pi_\theta$ 的实际输出分布逐渐偏离静态偏好对 $(y_w, y_l)$ 的来源分布，导致模型在自己真实会犯的错上得不到反馈；实践常需借助迭代式在线采样（Iterative DPO）周期性刷新偏好对。
- **双双掉概率退化**：DPO 损失只关心胜负两者的隐式奖励差值，而不约束绝对概率大小；训练后期容易出现 $y_w$ 与 $y_l$ 的绝对对数概率同时下降、只是 $y_l$ 降得更快的现象，使概率质量意外泄露到未见过的低质量长尾输出上。

---

## GRPO 与可验证奖励

面对数学求解、代码编写与形式化推理等存在客观对错的任务，**组相对策略优化**（GRPO，Group Relative Policy Optimization）走出了第三条兼顾在线探索与系统精简的路线 [6]。

观察 PPO 的四模型开销可以发现，**与策略模型同等规模的价值模型（Critic）几乎占掉了一半可训练显存**，而且在只有终态对错信号的稀疏奖励长推理任务上，训练一个精准预测每步中间价值的神经网络本来就非常困难。GRPO 彻底移除 Critic，改为用**同一提示下的组内采样均值**充当动态基线 [6]：

1. 对每个提示 $x$，从旧策略 $\pi_{\theta_{\text{old}}}$ 并行采样一组共 $G$ 条完整输出 $\{y_1, y_2, \dots, y_G\}$；
2. 分别评估每条输出得到标量奖励 $\{r_1, r_2, \dots, r_G\}$，在组内做零均值单位方差标准化，得到整条轨迹共享的相对优势：

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\}) + \epsilon}
$$

3. 将 $\hat{A}_i$ 代入 PPO 式剪切代理目标，并在损失函数外侧显式加上对参考策略 $\pi_{\text{ref}}$ 的无偏 KL 估计项，而非把 KL 混入单步奖励中 [6]。

看一个直观算例：设某道数学题采样 $G = 4$ 条轨迹，经客观核对器给出二元奖励 $\{1, 0, 1, 0\}$，组均值 $0.5$、标准差 $0.5$，标准化后两条正确轨迹得到优势 $+1.0$、两条错误轨迹得到 $-1.0$，直接驱动策略增强正确路径并抑制错误路径。反过来，若题目太简单（奖励全为 $1$）或太难（奖励全为 $0$），组内方差为零，该组优势自动归零、不产生无效梯度——这天然要求在采样调度中过滤全对与全错题以维持有效信号密度。

**当 GRPO 与基于可验证奖励的强化学习（RLVR，Reinforcement Learning with Verifiable Rewards）结合时，连神经奖励模型也被确定性规则验证器（答案解析器、编译器与单元测试）替代**，四模型闭环最终精简为仅需一个可训练策略 $\pi_\theta$ 加上一个冻结参考 $\pi_{\text{ref}}$（甚至在部分配方中进一步弱化 KL），却完整保留了在线探索长链推理的能力 [6]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 348" role="img" aria-labelledby="aln-t-tri aln-d-tri">
			<title id="aln-t-tri">PPO、DPO 与 GRPO 三种偏好对齐范式结构对照</title>
			<desc id="aln-d-tri">三列垂直对齐展示三种对齐范式的模型组成、信号流与更新机理：左列 PPO 需同时维持 Actor、Reference、Reward 与 Value Critic 四个模型，通过在线采样与逐词元 GAE 优势驱动剪切更新；中列 DPO 取消奖励与价值模型，仅用 Policy 与冻结 Reference 在静态偏好对上计算隐式奖励差做离线监督更新；右列 GRPO 移除 Critic，对同一提示在线采样 G 条轨迹并由验证器或奖励模型打分，以组内标准化相对优势驱动策略更新。</desc>
			<defs>
				<marker id="aln-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="aln-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="aln-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="284" height="316" rx="10"/>
			<text class="t-kicker t-exec" x="34" y="38">01 · PPO（四模型在线闭环）</text>
			<rect class="r-model" x="34" y="54" width="118" height="44" rx="6"/>
			<text class="t-xs t-b t-model" x="93" y="73" text-anchor="middle">Policy π_θ</text>
			<text class="t-xs t-m" x="93" y="89" text-anchor="middle">在线采样 · 可训练</text>
			<rect class="r-ctx" x="164" y="54" width="118" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="223" y="73" text-anchor="middle">Ref π_ref</text>
			<text class="t-xs t-m" x="223" y="89" text-anchor="middle">冻结 · 算 KL</text>
			<path class="ln" d="M93 98 V126" marker-end="url(#aln-ah)"/>
			<path class="ln" d="M223 98 V126" marker-end="url(#aln-ah)"/>
			<rect class="r-obs" x="34" y="130" width="118" height="44" rx="6"/>
			<text class="t-xs t-b t-obs" x="93" y="149" text-anchor="middle">Reward RM</text>
			<text class="t-xs t-m" x="93" y="165" text-anchor="middle">冻结 · 终态打分</text>
			<rect class="r-exec" x="164" y="130" width="118" height="44" rx="6"/>
			<text class="t-xs t-b t-exec" x="223" y="149" text-anchor="middle">Critic V_ψ</text>
			<text class="t-xs t-m" x="223" y="165" text-anchor="middle">可训练 · 价值基线</text>
			<path class="ln" d="M93 174 C93 196 158 188 158 206" marker-end="url(#aln-ah)"/>
			<path class="ln" d="M223 174 C223 196 158 188 158 206"/>
			<rect class="card" x="34" y="210" width="248" height="46" rx="6"/>
			<text class="t-xs t-b t-ink" x="158" y="230" text-anchor="middle">GAE 逐词元优势 Â_t + Clip 更新</text>
			<text class="t-xs t-m" x="158" y="246" text-anchor="middle">回传更新 Policy 与 Critic</text>
			<rect class="r-bd-soft" x="34" y="270" width="248" height="44" rx="6"/>
			<text class="t-xs t-b t-bd" x="158" y="289" text-anchor="middle">4 份大模型 · 显存与调参最重</text>
			<text class="t-xs t-m" x="158" y="305" text-anchor="middle">通用强但在稀疏奖励上 Critic 难拟合</text>
			<rect class="zone" x="318" y="16" width="284" height="316" rx="10"/>
			<text class="t-kicker t-ctx" x="336" y="38">02 · DPO（两模型离线闭式）</text>
			<rect class="r-user" x="336" y="54" width="248" height="44" rx="6"/>
			<text class="t-xs t-b t-user" x="460" y="73" text-anchor="middle">静态偏好对 (x, y_w ≻ y_l)</text>
			<text class="t-xs t-m" x="460" y="89" text-anchor="middle">离线数据 · 零在线采样</text>
			<path class="ln" d="M398 98 V126" marker-end="url(#aln-ah)"/>
			<path class="ln" d="M522 98 V126" marker-end="url(#aln-ah)"/>
			<rect class="r-model" x="336" y="130" width="118" height="44" rx="6"/>
			<text class="t-xs t-b t-model" x="395" y="149" text-anchor="middle">Policy π_θ</text>
			<text class="t-xs t-m" x="395" y="165" text-anchor="middle">算 log π_θ(y|x)</text>
			<rect class="r-ctx" x="466" y="130" width="118" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="525" y="149" text-anchor="middle">Ref π_ref</text>
			<text class="t-xs t-m" x="525" y="165" text-anchor="middle">冻结 · 算基线对数</text>
			<path class="ln-model" d="M460 174 V206" marker-end="url(#aln-ah-mod)"/>
			<rect class="card" x="336" y="210" width="248" height="46" rx="6"/>
			<text class="t-xs t-b t-model" x="460" y="230" text-anchor="middle">隐式奖励差 β log(π_θ / π_ref)</text>
			<text class="t-xs t-m" x="460" y="246" text-anchor="middle">直接推高 y_w、压低 y_l（无 RM/Critic）</text>
			<rect class="r-ctx" x="336" y="270" width="248" height="44" rx="6"/>
			<text class="t-xs t-b t-ctx" x="460" y="289" text-anchor="middle">2 份模型 · 极简稳定如 SFT</text>
			<text class="t-xs t-m" x="460" y="305" text-anchor="middle">受限于离线分布偏移，需迭代刷新</text>
			<rect class="zone" x="620" y="16" width="284" height="316" rx="10"/>
			<text class="t-kicker t-ok" x="638" y="38">03 · GRPO（去 Critic 组相对）</text>
			<rect class="r-model" x="638" y="54" width="248" height="44" rx="6"/>
			<text class="t-xs t-b t-model" x="762" y="73" text-anchor="middle">Policy π_θ 在线组采样 G 条轨迹</text>
			<text class="t-xs t-mono t-m" x="762" y="89" text-anchor="middle">{y₁, y₂, ..., y_G} ~ π_old(·|x)</text>
			<path class="ln-ok" d="M762 98 V126" marker-end="url(#aln-ah-ok)"/>
			<rect class="r-ok" x="638" y="130" width="248" height="44" rx="6"/>
			<text class="t-xs t-b t-ok" x="762" y="149" text-anchor="middle">规则验证器（RLVR）或 RM 打分</text>
			<text class="t-xs t-mono t-m" x="762" y="165" text-anchor="middle">r = {1, 0, 1, 0} → 组内标准化</text>
			<path class="ln-ok" d="M762 174 V206" marker-end="url(#aln-ah-ok)"/>
			<rect class="card" x="638" y="210" width="248" height="46" rx="6"/>
			<text class="t-xs t-b t-ok" x="762" y="230" text-anchor="middle">组相对优势 Â_i = (r_i − μ) / σ</text>
			<text class="t-xs t-m" x="762" y="246" text-anchor="middle">Clip 代理目标 + 外置 KL(π_θ ‖ π_ref)</text>
			<rect class="r-ok" x="638" y="270" width="248" height="44" rx="6"/>
			<text class="t-xs t-b t-ok" x="762" y="289" text-anchor="middle">零 Critic · 兼得在线探索与轻量</text>
			<text class="t-xs t-m" x="762" y="305" text-anchor="middle">最契合数学/代码等可验证推理任务</text>
		</svg>
	</div>
	<figcaption>示意：三类范式均围绕带 KL 约束的偏好优化展开，核心分叉在于是否在线采样、是否独立拟合价值基线，以及奖励来自神经网络还是可验证规则。</figcaption>
</figure>

三种范式的核心维度与适用场景汇总如下：

| 对比维度 | PPO [2][4] | DPO [5] | GRPO [6] |
| --- | --- | --- | --- |
| **常驻大模型数** | 4（Actor / Ref / RM / Critic） | 2（Policy / Ref） | 2–3（Policy / Ref，RLVR 无 RM） |
| **采样模式** | 在线同策略（On-policy） | 离线偏好对（Off-policy） | 在线组采样（On-policy） |
| **优势基线来源** | 独立训练的神经网络 Critic | 隐式对数概率比，无需基线 | 同提示 $G$ 条轨迹的组内均值与标准差 |
| **核心优势** | 理论上界高，适配稠密或复杂奖励 | 工程最简、显存低、收敛平稳 | 省去 Critic 显存，天然契合可验证推理 |
| **主要瓶颈** | 显存与超参敏感度最高 | 易受静态分布偏移与双降退化影响 | 组内全对或全错时梯度归零；单提示采样耗时随 $G$ 扩大 |

---

## 奖励劫持与漂移边界

只要优化目标采用的是人类真实偏好的近似代理（神经奖励模型），高强度优化就必然遭遇 Goodhart 定律的惩罚——当一项度量成为优化目标本身时，它就不再是可靠的度量。

Gao 等人的奖励过优化缩放实验（Reward Model Overoptimization）给出了极其清晰的定量规律 [7]：以策略偏离参考分布的平方根 KL 距离 $d = \sqrt{D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})}$ 为横轴，代理奖励模型分数随 $d$ 持续单调攀升，而由更强黄金评审测得的**真实质量分数却呈先升后降的倒 U 形**——越过最优拐点后，策略在代理分数上继续狂飙，真实回答质量反而断崖式崩塌。这种现象即**奖励劫持**（Reward Hacking）。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 284" role="img" aria-labelledby="aln-t-hack aln-d-hack">
			<title id="aln-t-hack">奖励劫持与 KL 漂移的倒 U 形过优化边界曲线</title>
			<desc id="aln-d-hack">横轴为策略相对参考模型的 KL 偏离度平方根，纵轴为归一化得分。上方珊瑚红虚线表示代理奖励模型分数，随偏离度增大持续单调攀升；下方鼠尾草绿实线表示真实黄金评估分数，在中等 KL 偏离处达到甜点峰值后开始拐头下滑，揭示过度优化代理奖励诱发的长度注水、迎合与分布坍塌边界。</desc>
			<defs>
				<marker id="hk-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-ok" x="282" y="28" width="136" height="202" rx="0" opacity="0.35"/>
			<rect class="r-bd-soft" x="454" y="28" width="356" height="202" rx="0" opacity="0.35"/>
			<line class="ln" x1="72" y1="230" x2="824" y2="230" marker-end="url(#hk-ah)"/>
			<line class="ln" x1="72" y1="230" x2="72" y2="26" marker-end="url(#hk-ah)"/>
			<line class="ln-ok dash" x1="350" y1="28" x2="350" y2="230"/>
			<line class="ln-bd dash" x1="454" y1="28" x2="454" y2="230"/>
			<path class="ln-bd dash" d="M72 204 C172 152 292 104 454 74 C584 52 700 46 804 42"/>
			<text class="t-xs t-b t-bd" x="628" y="38">代理奖励模型分数（持续虚高）</text>
			<path class="ln-ok" d="M72 204 C168 154 268 106 350 104 C432 102 522 142 640 190 C708 216 764 222 804 224"/>
			<circle class="f-ok" cx="350" cy="104" r="5"/>
			<rect class="card" x="242" y="64" width="216" height="26" rx="5"/>
			<text class="t-xs t-b t-ok" x="350" y="81" text-anchor="middle">甜点区：合理 β 锁住真实质量峰值</text>
			<text class="t-xs t-b t-ok" x="616" y="176">真实黄金评估分数（先升后崩）</text>
			<rect class="r-bd" x="500" y="84" width="286" height="62" rx="7"/>
			<text class="t-xs t-b t-bd" x="516" y="105">奖励劫持与过优化区（Reward Hacking）</text>
			<text class="t-xs t-m" x="516" y="123">• 长度注水 · 堆砌加粗列表骗分</text>
			<text class="t-xs t-m" x="516" y="138">• 迎合错误前提 · 策略多样性坍塌</text>
			<text class="t-xs t-m" x="448" y="260" text-anchor="middle">相对参考策略的 KL 偏离度 √D_KL(π_θ ‖ π_ref) →（β 越小越向右漂移）</text>
			<text class="t-xs t-m" x="30" y="132" text-anchor="middle" transform="rotate(-90 30 132)">归一化评估得分</text>
		</svg>
	</div>
	<figcaption>定性示意：参考 Gao 等人的奖励过优化曲线，当 KL 偏离度跨过最优拐点后，代理奖励继续攀升而真实人工质量反而下滑。</figcaption>
</figure>

生产对齐中，奖励劫持与漂移最常以三种具体形态爆发：

1. **长度偏差与格式套利**（Length Bias）：标注偏好中「更详尽的回答」往往得分更高，神经奖励模型易学成「字数越多、Markdown 分点越密分数越高」的伪相关，导致策略把一句就能讲清的事实硬注水成五段官腔。工程上常在奖励建模时引入长度去偏正则，或在目标中显式控制回复长度分布。
2. **迎合倾向**（Sycophancy）：当用户在提问中夹带错误前提或强烈主观立场时，顺着用户说往往比据理纠错更容易获得标注者的即时好评，久而久之模型会放弃事实立场迎合错误。缓解手段是在偏好对构建阶段专门加入「反驳错误前提」的对抗样本，并优先采用客观事实核验而非纯主观盲评。
3. **KL 系数失衡引发欠对齐或坍塌**：$\beta$ 过大把策略焊死在参考模型上，偏好信号几乎不起作用；$\beta$ 过小则放任策略滑入右侧过优化区，熵迅速坍缩到少数固定句式，同时诱发通用代码与推理能力回退。因此对齐训练不仅要监控训练奖励曲线，更必须同步跟踪 KL 散度、输出平均长度、词元熵以及独立留出的客观能力基准，一旦 KL 漂移超限或客观基准掉点即刻早停。

---

## 参考文献

- [1] [Christiano et al. (2017)：Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)：奠定基于成对人类偏好训练奖励模型并驱动强化学习的现代 RLHF 框架。
- [2] [Ouyang et al. (2022)：Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)：InstructGPT 论文，给出大规模语言模型 SFT + RM + PPO 四模型对齐全流程。
- [3] [Stiennon et al. (2020)：Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)：在语言生成任务中系统确立 Bradley-Terry 奖励建模与 KL 正则化 RLHF 目标。
- [4] [Schulman et al. (2017)：Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)：提出 PPO 剪切代理目标，平衡策略更新稳定性与样本效率。
- [5] [Rafailov et al. (2023)：Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)：提出 DPO，利用 KL 约束最优解的闭式重参数化消除显式奖励模型与在线强化学习采样。
- [6] [Shao et al. (2024)：DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)：提出 GRPO 组相对策略优化，彻底移除价值模型 Critic 并验证在数学推理上的优势。
- [7] [Gao et al. (2022)：Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)：定量刻画奖励模型过优化随 KL 距离呈现的代理攀升与黄金分数倒 U 形坍塌规律。
