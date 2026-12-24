---
pageClass: cs-article
---

# 知识蒸馏

大模型在预训练与推理强化中积累了深厚的表征与解题能力，但在真实线上业务里往往受限于延迟、显存与单次调用成本。**知识蒸馏（Knowledge Distillation）**通过让参数更小的学生模型模仿大型教师模型的输出分布或推理轨迹，把强模型的泛化边界压缩进轻量部署体积中 [1][2]。在相同参数规模下，经高质量蒸馏得到的小模型通常显著优于直接在原始硬标签上从头训练的同尺寸模型。

---

## 温度软标签与 KL 目标

标准有监督训练使用独热（One-hot）硬标签：只给标准答案词元赋予概率 $1$，其余全部 $|\mathcal{V}| - 1$ 个词元一律置 $0$。这种极端监督丢掉了大量关于**类别间相对相似性**的宝贵信息——例如在语境「她把文件存进了___」之后，教师模型会给「硬盘」最高概率、给「云端」「目录」次高概率、给「苹果」接近零的概率；非目标候选之间的相对高低排序，正是 Hinton 等人所称的**暗知识（Dark Knowledge）**[1]。

然而在常规温度 $\tau = 1$ 下，训练充分的大模型输出分布极为尖锐，正确词元的概率往往超过 $0.99$，其余次高候选全被压在 $10^{-4}$ 量级以下，几乎无法提供有效梯度。为把尾部结构抬出数值下溢区，知识蒸馏在 Softmax 中引入**温度参数 $\tau > 1$** 对未归一化打分（Logits）$z \in \mathbb{R}^{|\mathcal{V}|}$ 进行平滑缩放 [1]：

$$
p_i^{(\tau)} = \frac{\exp(z_i / \tau)}{\sum_{j=1}^{|\mathcal{V}|} \exp(z_j / \tau)}
$$

看一组 3 个候选词元的数值算例：设教师输出的未归一化打分为 $z = (6.0,\, 4.0,\, 1.0)$：

- 当 $\tau = 1$ 时，$p^{(1)} \approx (0.876,\, 0.119,\, 0.006)$，主词元占据绝对主导，第三候选几乎被压平；
- 升温至 $\tau = 3$ 时，$z / \tau = (2.0,\, 1.33,\, 0.33)$，软概率变为 $p^{(3)} \approx (0.588,\, 0.302,\, 0.111)$，次高候选与远处干扰项之间的层次关系清晰浮现，为学生提供比独热标签密集得多的梯度约束。

经典的**混合蒸馏目标**将硬标签交叉熵损失与温度软标签之间的 KL 散度按权重 $\lambda \in [0, 1]$ 结合 [1]：

$$
\mathcal{L}_{\text{KD}} = (1 - \lambda)\,\mathcal{L}_{\text{CE}}\!\left(y,\; p_S^{(1)}\right) + \lambda \, \tau^2 \, D_{\text{KL}}\!\left(p_T^{(\tau)} \,\|\, p_S^{(\tau)}\right)
$$

其中 $p_T^{(\tau)}$ 与 $p_S^{(\tau)}$ 分别为教师与学生在同一高温 $\tau$ 下的软概率分布，硬标签项始终在 $\tau = 1$ 下计算以确保推理期输出锋利度。

**公式中必须显式乘上的 $\tau^2$ 并非经验凑数，而是来自精确的梯度尺度守恒推导**：对学生 Logit $z_{S,i}$ 求软标签散度导数可得：

$$
\frac{\partial \, D_{\text{KL}}\!\left(p_T^{(\tau)} \,\|\, p_S^{(\tau)}\right)}{\partial z_{S,i}} = \frac{1}{\tau}\left(p_{S,i}^{(\tau)} - p_{T,i}^{(\tau)}\right)
$$

在高温极限（$|z_i| \ll \tau$）下对指数做一阶展开，$p_i^{(\tau)} \approx \frac{1}{|\mathcal{V}|}\left(1 + \frac{z_i}{\tau}\right)$，因此概率差本身也带有 $1 / \tau$ 因子，导致未补偿的软标签梯度整体按 $1 / \tau^2$ 剧烈萎缩 [1]。乘回 $\tau^2$ 后，无论如何调节温度 $\tau$，软硬两项梯度的相对量级始终稳定，权重系数 $\lambda$ 无需随温度反复重调。

---

## 白盒蒸馏与散度方向

当教师模型开放权重或完整输出层 Logits，且师生双方共享同一套分词器与词表时，可以直接在逐词元概率分布层面实施**白盒蒸馏（White-Box / Logit-Level Distillation）**。

在大语言模型这类高维自回归生成任务中，白盒蒸馏最核心的设计决策并非温度本身，而是 **KL 散度的不对称方向选择** [3]：

- **前向 KL（Forward KL，$D_{\text{KL}}(p_T \parallel p_S)$）——均值覆盖（Mode-Covering）**：展开为 $\sum_i p_{T,i} \log(p_{T,i} / p_{S,i})$。只要教师赋予了非零概率（$p_{T,i} > 0$），学生就绝对不能给接近零的概率，否则损失趋向无穷。面对复杂的多峰分布，参数受限的小学生为了勉强覆盖教师的所有长尾与次要表述，被迫把概率质量摊得过于平缓，反而把大量概率漏进了两个合理峰之间的低质量谷底，推理期容易吐出语法别扭或前后矛盾的幻觉词元。
- **反向 KL（Reverse KL，$D_{\text{KL}}(p_S \parallel p_T)$）——众数聚焦（Mode-Seeking）**：展开为 $\sum_i p_{S,i} \log(p_{S,i} / p_{T,i})$。它的惩罚逻辑恰好相反——只要教师判定某词元不可行（$p_{T,i} \approx 0$），学生给出任何非零概率都会遭受重罚；而如果小学生战略性放弃教师的部分次要表述模式（令 $p_{S,i} \approx 0$），对应的损失项直接归零。**MiniLLM 等研究证实，在生成式大模型蒸馏中，反向 KL 能迫使小容量学生把有限参数集中在教师最高质量的主峰上，显著减少幻觉与重复退化 [3]。**

除了散度方向，白盒蒸馏还面临**暴露偏差（Exposure Bias）**：如果只在固定语料的真值前缀上对齐师生 Logits，学生在训练中从未见过自己犯错后的上下文；一旦上线自回归生成走偏一步，就会落入教师从未指导过的陌生分布。**广义知识蒸馏（GKD，On-Policy Distillation）**在训练循环中直接让学生自己采样生成输出序列，再由教师针对学生真实走出的每一步上下文给出逐词元软分布反馈（可灵活搭配反向 KL 或 Jensen-Shannon 散度），彻底打通训练分布与推理分布 [4]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 306" role="img" aria-labelledby="dst-t-kl dst-d-kl">
			<title id="dst-t-kl">温度软标签释放暗知识与 Forward KL、Reverse KL 拟合形态对比</title>
			<desc id="dst-d-kl">左侧对比同一组 Logits 在硬标签、τ=1 与 τ=3 下的候选词元概率柱高度变化，直观呈现升温如何抬起次高候选释放暗知识。右侧展示双峰教师分布下小容量学生的两种拟合形态：Forward KL 为了同时盖住双峰被拉成宽平单峰并填满中间低质量谷底，而 Reverse KL 紧贴教师主峰放弃次峰，避免生成落入无效谷区。</desc>
			<rect class="zone" x="16" y="16" width="424" height="274" rx="10"/>
			<text class="t-kicker t-ctx" x="34" y="38">01 · SOFT TARGETS · 升温抬出非目标相对排序</text>
			<text class="t-xs t-b t-ink" x="86" y="64" text-anchor="middle">硬标签</text>
			<line class="ln-soft" x1="36" y1="226" x2="138" y2="226"/>
			<rect class="bar-p-hi" x="48" y="86" width="22" height="140" rx="2"/>
			<rect class="tok-muted" x="76" y="222" width="22" height="4" rx="1"/>
			<rect class="tok-muted" x="104" y="222" width="22" height="4" rx="1"/>
			<text class="t-xs t-m" x="86" y="246" text-anchor="middle">1.0 / 0 / 0</text>
			<text class="t-xs t-b t-ink" x="228" y="64" text-anchor="middle">软标签 τ = 1</text>
			<line class="ln-soft" x1="178" y1="226" x2="280" y2="226"/>
			<rect class="r-ctx-hi" x="190" y="104" width="22" height="122" rx="2"/>
			<rect class="r-obs" x="218" y="209" width="22" height="17" rx="2"/>
			<rect class="tok-muted" x="246" y="224" width="22" height="2" rx="1"/>
			<text class="t-xs t-m" x="228" y="246" text-anchor="middle">.88 / .12 / .01</text>
			<text class="t-xs t-b t-ok" x="370" y="64" text-anchor="middle">软标签 τ = 3</text>
			<line class="ln-soft" x1="320" y1="226" x2="422" y2="226"/>
			<rect class="r-ok" x="332" y="144" width="22" height="82" rx="2"/>
			<rect class="r-exec" x="360" y="184" width="22" height="42" rx="2"/>
			<rect class="r-wn" x="388" y="210" width="22" height="16" rx="2"/>
			<text class="t-xs t-ok t-sb" x="370" y="246" text-anchor="middle">.59 / .30 / .11</text>
			<text class="t-xs t-m" x="228" y="272" text-anchor="middle">高温将次高候选抬出数值下溢区，梯度乘 τ² 维持量级</text>
			<rect class="zone-subtle" x="460" y="16" width="444" height="274" rx="10"/>
			<text class="t-kicker t-model" x="478" y="38">02 · KL DIRECTION · 双峰教师分布下的小容量学生拟合</text>
			<line class="ln-soft" x1="484" y1="226" x2="880" y2="226"/>
			<path class="ln-ctx" d="M494 226 C530 226 550 76 586 76 C622 76 642 214 684 214 C724 214 746 116 780 116 C816 116 836 226 870 226"/>
			<text class="t-xs t-b t-ctx" x="586" y="66" text-anchor="middle">教师双峰 p_T</text>
			<path class="ln-bd dash" d="M500 226 C550 226 590 132 684 132 C778 132 818 226 866 226"/>
			<rect class="r-bd-soft" x="646" y="146" width="76" height="62" rx="4" opacity="0.65"/>
			<text class="t-xs t-b t-bd" x="684" y="172" text-anchor="middle">低质谷区</text>
			<text class="t-xs t-bd" x="684" y="188" text-anchor="middle">易出幻觉</text>
			<path class="ln-ok" d="M512 226 C546 226 560 92 586 92 C612 92 628 226 660 226"/>
			<rect class="card" x="484" y="238" width="194" height="38" rx="5"/>
			<text class="t-xs t-b t-bd" x="581" y="254" text-anchor="middle">虚线：Forward KL（均值覆盖）</text>
			<text class="t-xs t-m" x="581" y="269" text-anchor="middle">强盖双峰却在谷底堆出高概率</text>
			<rect class="card" x="688" y="238" width="196" height="38" rx="5"/>
			<text class="t-xs t-b t-ok" x="786" y="254" text-anchor="middle">实线：Reverse KL（众数聚焦）</text>
			<text class="t-xs t-m" x="786" y="269" text-anchor="middle">舍弃次峰，紧贴教师高质主峰</text>
		</svg>
	</div>
	<figcaption>示意：左侧呈现高温软标签释放非目标相对层次的机理；右侧对比小容量学生面对多峰教师分布时，前向 KL 与反向 KL 截然不同的拟合形态。</figcaption>
</figure>

---

## 黑盒轨迹与思维链蒸馏

在大量工业实践中，最强教师模型往往只通过接口提供文本采样（不开放 Logits），或者教师与学生分属不同架构家族、词表互不兼容。此时白盒逐词元 KL 无法直接对齐，工程上转向**黑盒蒸馏（Black-Box / Sequence-Level Distillation）**。

Kim 与 Rush 的经典工作证明，**序列级知识蒸馏（Sequence-Level KD）**——先用教师模型针对训练集输入 $x$ 通过束搜索或采样生成完整输出序列 $\hat{y}$，再用标准交叉熵在这些合成输出上微调学生——本质上是用单点蒙特卡洛样本近似最小化整条序列空间的散度 [2]。

在推理模型时代，黑盒蒸馏进一步演进为**合成思维链轨迹蒸馏（Reasoning Trajectory Distillation）**。教师不再只输出干瘪的最终答案，而是输出包含问题拆解、中间验算与回溯纠错的完整长推理轨迹（如 `<think>...</think>` 区块加最终答复）[5]。DeepSeek-R1 的公开实证揭示了一项关键规律：把超大规模强化学习推理模型产出的精选轨迹蒸馏给 $1.5\text{B} \sim 70\text{B}$ 的中小稠密模型，其数学与代码基准成绩**大幅领先于直接在同等小模型上从零运行大规模强化学习** [5]。原因在于，小模型自身的探索半径很窄，在稀疏奖励下很难凭空撞出复杂解题策略；强教师的完整思考轨迹相当于把昂贵的探索成本提前折现成了密集步骤监督。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 296" role="img" aria-labelledby="dst-t-dual dst-d-dual">
			<title id="dst-t-dual">白盒 Logit 蒸馏与黑盒思维链轨迹蒸馏双轨对比</title>
			<desc id="dst-d-dual">上下两条平行轨道对比两类蒸馏范式：上轨白盒蒸馏要求同词表教师与学生同步前向，直接对整张词表的温度软分布计算 Forward 或 Reverse KL 散度回传更新学生；下轨黑盒轨迹蒸馏不限架构与词表，强教师离线批量采样带思考过程的候选轨迹，经客观验证器与拒绝采样滤网拦下错误与幻觉样本，仅放行验证通过的高质量轨迹对学生执行有监督微调。</desc>
			<defs>
				<marker id="du-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="du-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="du-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="888" height="120" rx="10"/>
			<text class="t-kicker t-ctx" x="34" y="38">TRACK A · 白盒 Logit 蒸馏（同词表 · 逐词元软分布对齐）</text>
			<rect class="r-ctx" x="34" y="54" width="164" height="64" rx="7"/>
			<text class="t-xs t-b t-ink" x="116" y="80" text-anchor="middle">冻结教师（开放权重）</text>
			<text class="t-xs t-mono t-m" x="116" y="100" text-anchor="middle">z_T → p_T^(τ)</text>
			<path class="ln" d="M198 86 H254" marker-end="url(#du-ah)"/>
			<rect class="r-model" x="258" y="54" width="214" height="64" rx="7"/>
			<text class="t-xs t-b t-model" x="365" y="79" text-anchor="middle">逐词元分布散度对齐</text>
			<text class="t-xs t-mono t-m" x="365" y="99" text-anchor="middle">τ²·D_KL(p_T ‖ p_S) 或反向 KL</text>
			<path class="ln" d="M528 86 H476" marker-end="url(#du-ah)"/>
			<rect class="r-ok" x="532" y="54" width="164" height="64" rx="7"/>
			<text class="t-xs t-b t-ok" x="614" y="80" text-anchor="middle">学生模型（可训练）</text>
			<text class="t-xs t-mono t-m" x="614" y="100" text-anchor="middle">z_S → p_S^(τ)</text>
			<rect class="card-soft" x="716" y="54" width="170" height="64" rx="7"/>
			<text class="t-xs t-b t-ink" x="801" y="79" text-anchor="middle">信息带宽极高</text>
			<text class="t-xs t-m" x="801" y="99" text-anchor="middle">须词表一致 · 显存较重</text>
			<rect class="zone-subtle" x="16" y="154" width="888" height="126" rx="10"/>
			<text class="t-kicker t-exec" x="34" y="176">TRACK B · 黑盒轨迹蒸馏（跨架构跨词表 · 拒绝采样防幻觉护栏）</text>
			<rect class="r-exec" x="34" y="192" width="164" height="68" rx="7"/>
			<text class="t-xs t-b t-exec" x="116" y="216" text-anchor="middle">强推理教师采样</text>
			<text class="t-xs t-mono t-m" x="116" y="236" text-anchor="middle">&lt;think&gt; + 最终答案</text>
			<path class="ln" d="M198 226 H254" marker-end="url(#du-ah)"/>
			<rect class="r-obs" x="258" y="192" width="194" height="68" rx="7"/>
			<text class="t-xs t-b t-obs" x="355" y="215" text-anchor="middle">验证器 / 拒绝采样滤网</text>
			<text class="t-xs t-m" x="355" y="235" text-anchor="middle">答案核对 · 单测 · 过滤幻觉</text>
			<path class="ln-ok" d="M452 214 H528" marker-end="url(#du-ah-ok)"/>
			<text class="t-xs t-ok t-sb" x="490" y="206" text-anchor="middle">放行 ✓</text>
			<path class="ln-bd dash" d="M452 246 H502" marker-end="url(#du-ah-bd)"/>
			<text class="t-xs t-bd" x="488" y="264" text-anchor="middle">错解丢弃 ✕</text>
			<rect class="r-ok" x="532" y="192" width="164" height="68" rx="7"/>
			<text class="t-xs t-b t-ok" x="614" y="216" text-anchor="middle">异构学生 SFT</text>
			<text class="t-xs t-m" x="614" y="236" text-anchor="middle">仅需标准交叉熵微调</text>
			<rect class="card-soft" x="716" y="192" width="170" height="68" rx="7"/>
			<text class="t-xs t-b t-ink" x="801" y="216" text-anchor="middle">支持任意架构迁移</text>
			<text class="t-xs t-m" x="801" y="236" text-anchor="middle">依赖过滤切断错误传递</text>
		</svg>
	</div>
	<figcaption>示意：白盒蒸馏在词表对齐前提下传递完整逐词元暗知识；黑盒轨迹蒸馏打破架构与词表束缚，但必须依靠验证与拒绝采样滤网拦截教师幻觉。</figcaption>
</figure>

两类蒸馏路线的工程选型对照如下：

| 对比维度 | 白盒 Logit 蒸馏 [1][3][4] | 黑盒序列 / 轨迹蒸馏 [2][5] |
| --- | --- | --- |
| **每步信息带宽** | 极高（整张词表数万维软分布） | 较低（每位置仅 1 个采样词元，靠长推理链弥补） |
| **架构与词表限制** | 必须共享分词器与词表，需开放教师前向 | 完全解耦，可跨模型家族与闭源接口迁移 |
| **训练期显存开销** | 高（须同时装载教师或预存海量 Top-K Logits） | 低（采样离线完成，学生侧等同普通 SFT） |
| **核心风险与对策** | 暴露偏差与均值模糊 → 改用反向 KL + 在线 GKD | 教师幻觉与模板化 → 强依赖拒绝采样与客观验证器 |

---

## 容量差距与幻觉传递

### 容量鸿沟与中间助教

直觉上往往以为「请越强的教师，学生就能学得越好」，但实证结果却存在明显的**容量鸿沟（Capacity Gap）**[6]：当教师与学生的参数规模相差过于悬殊（例如直接拿数百亿参数模型去白盒蒸馏数亿参数小模型）时，学生的最终表现反而可能不如由中等规模教师指导的结果。

根因在于两方面：一方面，超大教师的预测分布更确信、更尖锐，隐含了复杂的长程组合特征，小学生有限的隐藏宽度与层数根本无法在参数空间中复现这些细节；另一方面，强行最小化前向 KL 会让小模型在无法同时满足所有模式时陷入欠拟合。工程上通常组合三条路径弥合鸿沟：适当提高蒸馏温度平滑分布、将散度切换为允许舍弃次要模式的反向 KL [3]，或引入中等规模的**助教模型（Teacher Assistant，TAKD）**分阶段接力蒸馏（「大教师 → 助教 → 小学生」），把单次跨度拆小 [6]。

### 教师幻觉与拒绝采样护栏

无论白盒还是黑盒，蒸馏本质上都在复制教师的决策边界，带来两条绕不开的可靠性红线：

1. **能力天花板与偏差原样继承**：单纯模仿教师的输出很难让学生系统性突破教师自身的知识上限；更棘手的是，教师在冷门事实上的自信幻觉、安全拒答盲区、偏见乃至固定口头禅，都会顺着蒸馏样本被学生高保真吸收，甚至在容量压缩后以更僵硬的方式爆发。
2. **拒绝采样（Rejection Sampling）是轨迹蒸馏的必选门禁**：在构建合成思维链训练集时，绝不能把教师生成的全部原始文本直接灌给学生。标准流水线会对同一题目让教师采样多条轨迹，依次穿过答案真值核对、代码执行单测、重复度检测与语言纯净度规则，只放行结论正确且过程无逻辑跳步的样本 [5]；对于没有客观真值的开放领域，则须结合多教师交叉验证或人工抽检兜底，防止把上游模型幻觉固化成下游小模型的出厂缺陷。

---

## 参考文献

- [1] [Hinton et al. (2015)：Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)：提出温度软标签、暗知识概念及含 $\tau^2$ 梯度补偿因子的经典知识蒸馏目标。
- [2] [Kim & Rush (2016)：Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)：提出序列级知识蒸馏，建立教师采样序列微调学生与序列分布近似的理论联系。
- [3] [Gu et al. (2023)：MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)：揭示生成式大模型白盒蒸馏中前向 KL 的均值模糊问题，提出基于反向 KL 的众数聚焦蒸馏。
- [4] [Agarwal et al. (2024)：On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)：提出 GKD 在线同策略蒸馏，在学生自生成前缀上引入教师反馈以消除暴露偏差。
- [5] [DeepSeek-AI (2025)：DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)：系统验证将长思维链推理轨迹经拒绝采样过滤后蒸馏至中小稠密模型的显著增益。
- [6] [Mirzadeh et al. (2019)：Improved Knowledge Distillation via Teacher Assistant](https://arxiv.org/abs/1902.03393)：剖析师生参数差距过大引发的容量鸿沟，提出经中等规模助教接力的多阶段蒸馏框架。
