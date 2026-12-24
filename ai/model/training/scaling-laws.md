---
pageClass: cs-article
---

# 缩放定律与预训练

大语言模型（LLM，Large Language Model）的预训练在给定总算力预算下，同时面临模型规模、数据规模、语料配比与优化稳定性四重约束。**缩放定律（Scaling Laws）**以简洁的幂律形式刻画了测试损失随参数量、训练词元（Token）数与计算量平滑下降的经验规律，使团队能够在投入大规模集群训练前，用小模型实验预测最终效果并分配算力预算 [1][2]。

算力规划只决定理论上限，能否在真实训练中逼近这条下界，还取决于数据清洗去重、分阶段质量退火以及优化器与稳定护栏的协同配合。

---

## 算力最优的幂律分配

### Kaplan 与 Chinchilla

对于标准稠密 Decoder-only Transformer，忽略注意力长度平方项后，每个训练词元在前向传播约需 $2N$ 次浮点运算，反向传播约需 $4N$ 次浮点运算，因此总训练算力 $C$（单位 FLOPs）与非嵌入参数量 $N$、训练词元总量 $D$ 满足近似关系 [1][2]：

$$
C \approx 6 N D
$$

在受限参数与有限数据的双重瓶颈下，预训练交叉熵损失 $L(N, D)$ 可分解为三项之和 [2]：

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

其中 $E$ 代表自然语言本身的不可约熵下界（即便模型无限大、数据无限多也无法消除的固有不确定性），$A / N^\alpha$ 度量有限模型容量带来的逼近误差，$B / D^\beta$ 度量有限训练步数与数据覆盖带来的估计误差，$\alpha, \beta > 0$ 为对应的幂律衰减指数。

在固定总算力 $C = 6 N D$ 的约束下，利用拉格朗日乘子法求 $L(N, D)$ 的极小值，可得算力最优的模型参数量与训练词元数均随算力呈幂律增长：

$$
N_{\text{opt}}(C) \propto C^a, \qquad D_{\text{opt}}(C) \propto C^b, \qquad a = \frac{\beta}{\alpha + \beta}, \qquad b = \frac{\alpha}{\alpha + \beta}
$$

显然满足 $a + b = 1$。**早期研究与后续复现的核心分歧，就落在指数 $a$ 与 $b$ 的相对大小上**：

- **Kaplan 规律（2020）偏重扩大参数量**：在早期实验中拟合出 $a \approx 0.73$、$b \approx 0.27$，认为算力每扩大 10 倍，参数量应扩大约 5.4 倍，而训练数据只需扩大约 1.9 倍 [1]。这一结论直接催生了 GPT-3（175B 参数仅训练 300B 词元）和 Gopher（280B 参数训练 300B 词元）等超大模型。
- **Chinchilla 规律（2022）指向参数与数据等比例扩张**：DeepMind 团队发现早期实验对所有规模固定了相同的学习率衰减周期，导致较小模型在数据未充分训练、学习率尚未退火到底时就被截断；在为每个算力档位单独匹配余弦衰减周期后，拟合出 $\alpha \approx 0.34$、$\beta \approx 0.28$（经等算力包络线综合校准后 $a \approx 0.50, b \approx 0.50$），结论转变为**参数量与训练词元数应以近似相同比例同步扩大**，算力最优比例约为每参数对应 $20$ 个训练词元（$D \approx 20 N$）[2]。

按 Chinchilla 口径对比同一算力档位（约 $5.8 \times 10^{23}\text{ FLOPs}$）：Gopher 用 $280\text{B}$ 参数训练 $300\text{B}$ 词元（仅约 $1.1$ 词元/参数），而 Chinchilla 将参数缩减至 $70\text{B}$、数据扩充至 $1.4\text{T}$ 词元（恰好 $20$ 词元/参数），两者消耗的总训练算力几乎一致，但 Chinchilla 在语言建模与下游评测上全面领先，同时推理成本直接降为四分之一 [2]。

### 推理感知的过训练

Chinchilla 定律的优化目标严格限定在**单次预训练算力最小化**，并未把模型上线后服务海量用户所消耗的推理算力算入总账。对于预期调用量极高的基础模型，全生命周期总算力应写为训练算力与推理算力之和 [3]：

$$
C_{\text{total}} = C_{\text{train}} + C_{\text{infer}} \approx 6 N D_{\text{tr}} + 2 N D_{\text{inf}}
$$

其中 $D_{\text{tr}}$ 为预训练词元数，$D_{\text{inf}}$ 为模型整个生命周期内累计处理的推理词元总量（每次前向近似消耗 $2N$ 次浮点运算）。

**当部署规模满足 $D_{\text{inf}} \gg D_{\text{tr}}$ 时，推理总成本远超训练成本，经济最优解不再落在 Chinchilla 曲线上，而是系统性地向「更小参数 $N$ + 更多训练数据 $D_{\text{tr}}$」偏移，即过训练（Over-training）[3]。**

以达到相近目标能力的两个开源配置做一笔算力总账对照：假设一个 $70\text{B}$ 模型按 Chinchilla 比例训练 $1.4\text{T}$ 词元，其训练算力约 $5.88 \times 10^{23}\text{ FLOPs}$；若改用一个 $8\text{B}$ 模型过训练至 $15\text{T}$ 词元（约 $1\,875$ 词元/参数，接近 Llama 3 8B 的真实配方 [4]），其训练算力约 $7.20 \times 10^{23}\text{ FLOPs}$，反而高出约 $22\%$。但一旦模型上线累计处理 $D_{\text{inf}} = 50\text{T}$ 推理词元：

- $70\text{B}$ 模型的推理算力高达 $2 \times 7 \times 10^{10} \times 5 \times 10^{13} = 7.0 \times 10^{24}\text{ FLOPs}$，全生命周期总算力约 $7.59 \times 10^{24}\text{ FLOPs}$；
- $8\text{B}$ 模型的推理算力仅 $8.0 \times 10^{23}\text{ FLOPs}$，全生命周期总算力约 $1.52 \times 10^{24}\text{ FLOPs}$，**总算力节省接近 $80\%$**，且单卡即可低延迟部署。

过训练并非没有尽头。固定 $N$ 持续增大 $D_{\text{tr}}$ 时，数据项 $B / D_{\text{tr}}^\beta$ 不断衰减，总损失最终撞上模型容量下界 $E + A / N^\alpha$，单位额外词元带来的收益急剧收窄；同时，高质量互联网文本总量有限，重复轮次过高会触发记忆效应而非泛化提升。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 344" role="img" aria-labelledby="scl-t-chinchilla scl-d-chinchilla">
			<title id="scl-t-chinchilla">算力最优下包络线、Kaplan 偏移与计入推理成本的过训练权衡</title>
			<desc id="scl-d-chinchilla">左侧为双对数坐标下的训练损失随计算量变化示意：三条不同参数规模模型的训练曲线构成一条光滑的 Chinchilla 下包络线（约每参数 20 词元）；固定较小参数曲线向右继续延伸代表过训练，在多花少量训练算力后逼近更大模型的损失。右侧展示同一目标损失下的最优配置偏移：Kaplan 偏向大参数欠训练，Chinchilla 处于单次训练算力极小点，计入海量推理算力后最优点向小参数、高词元/参数比方向迁移。</desc>
			<defs>
				<marker id="scl-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="scl-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="scl-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="516" height="312" rx="10"/>
			<text class="t-kicker t-model" x="34" y="38">01 · ISO-COMPUTE FRONTIER · 双对数坐标定性示意</text>
			<line class="ln" x1="68" y1="276" x2="504" y2="276" marker-end="url(#scl-ah)"/>
			<line class="ln" x1="68" y1="276" x2="68" y2="56" marker-end="url(#scl-ah)"/>
			<text class="t-xs t-m" x="286" y="308" text-anchor="middle">训练总算力 C ≈ 6ND（对数坐标）</text>
			<text class="t-xs t-m" x="34" y="166" text-anchor="middle" transform="rotate(-90 34 166)">测试损失 L（对数坐标）</text>
			<path class="ln-ctx" d="M96 86 C132 146 196 172 340 184"/>
			<text class="t-xs t-ctx t-sb" x="346" y="188">小模型 N₁（过训练延伸）</text>
			<path class="ln-model" d="M188 102 C226 168 278 202 392 216"/>
			<text class="t-xs t-model t-sb" x="398" y="220">中模型 N₂</text>
			<path class="ln-soft" d="M292 128 C332 194 378 232 480 246"/>
			<text class="t-xs t-m" x="444" y="264">大模型 N₃</text>
			<path class="ln-ok" d="M124 128 L434 252"/>
			<text class="t-xs t-ok t-b" x="266" y="256" text-anchor="middle">Chinchilla 下包络线（D ≈ 20N）</text>
			<circle class="f-ok" cx="176" cy="149" r="4.5"/>
			<circle class="f-ok" cx="272" cy="187" r="4.5"/>
			<circle class="f-ok" cx="378" cy="230" r="4.5"/>
			<line class="ln-exec dash" x1="68" y1="184" x2="340" y2="184"/>
			<circle class="f-exec" cx="328" cy="184" r="5"/>
			<path class="ln-exec" d="M276 184 H318" marker-end="url(#scl-ah-ex)"/>
			<text class="t-xs t-exec t-b" x="296" y="174" text-anchor="middle">多花训练换小 N</text>
			<rect class="zone-subtle" x="548" y="16" width="336" height="312" rx="10"/>
			<text class="t-kicker t-exec" x="566" y="38">02 · OPTIMUM SHIFT · 目标能力相近时的取舍</text>
			<rect class="r-bd-soft" x="568" y="60" width="296" height="68" rx="8"/>
			<text class="t-xs t-b t-bd" x="584" y="82">Kaplan 配方（欠训练大参数）</text>
			<text class="t-xs t-m" x="584" y="100">大 N · 小 D（约 1–2 Token / 参数）</text>
			<text class="t-xs t-m" x="584" y="117">训练未达包络底，推理显存与带宽开销最高</text>
			<path class="ln" d="M716 128 V146" marker-end="url(#scl-ah)"/>
			<rect class="r-ok" x="568" y="150" width="296" height="68" rx="8"/>
			<text class="t-xs t-b t-ok" x="584" y="172">Chinchilla 配方（训练算力最优）</text>
			<text class="t-xs t-m" x="584" y="190">中 N · 中 D（约 20 Token / 参数）</text>
			<text class="t-xs t-m" x="584" y="207">单次预训练 FLOPs 最低，适合离线研究基准</text>
			<path class="ln-exec" d="M716 218 V236" marker-end="url(#scl-ah-ex)"/>
			<rect class="r-exec" x="568" y="240" width="296" height="72" rx="8"/>
			<text class="t-xs t-b t-exec" x="584" y="262">推理感知过训练（生产部署主流）</text>
			<text class="t-xs t-m" x="584" y="280">小 N · 超大 D（150–2000 Token / 参数）</text>
			<text class="t-xs t-m" x="584" y="297">用可控训练增量大幅削减全生命周期推理成本</text>
		</svg>
	</div>
	<figcaption>定性示意：左侧三条曲线的下包络线代表单次训练算力最优前沿；右侧展示随部署推理占比升高，工程配方如何从大参数欠训练逐步转向小参数过训练。</figcaption>
</figure>

---

## 数据配比与退火

在固定算力下，缩放定律中的系数 $B$ 与指数 $\beta$ 并非自然常数，而是强烈依赖训练语料的信息密度与分布结构。同等词元量下，清洗得当、配比均衡的语料可以让模型在更少步数内达到更低损失。

### 领域混合与去重

原始互联网抓取语料充斥样板文本、机器翻译重复页与自动生成垃圾内容，直接送入预训练会带来两重损耗：

- **去重决定有效词元规模**：重复文档不仅浪费算力，还会诱导模型死记高频片段而非归纳语言规律。实证表明，对训练语料执行精确子串去重与局部敏感哈希（MinHash）近似去重后，模型在相同训练步数下困惑度更低、逐字记忆泄漏减少约十倍，且能缓解多轮重复带来的缩放指数退化 [5]。
- **领域配比塑造能力谱系**：通用网页提供世界知识与语言流畅度，代码与数学语料显著提升结构化推理与长程符号跟踪能力，多语种与科学论文补足专业深度 [4]。由于不同领域的边际收益差异很大，现代预训练常用小模型在多个候选配比上做代理实验，按验证集在核心能力维度上的损失敏感度动态调整采样权重，而非按原始抓取体积自然分布。

### 质量退火与课程迁移

高质量稀缺语料（如精选教科书、清洗后的数学推导、高质量代码库与合成解题样本）通常只占总语料库的一小部分。如果在预训练最早期就大幅提高其采样权重，这些文档会在数万亿词元的训练中被反复采样几十遍，很快过拟合；反之若全程按极低比例稀释，模型末期又难以充分吸收其高密度分布。

**现代大模型的通行解法是在训练中后期引入分阶段数据课程（Mid-training）与质量退火（Annealing）[4][6]**：

1. **主预训练阶段**：以大批量通用网页、书籍与基础代码语料为主，配合较高学习率建立宽广的知识底座与语言表征；同时逐步拉长训练序列上下文窗口（如从 $4\text{k}$ 扩至 $32\text{k}$ 或 $128\text{k}$）。
2. **退火收尾阶段**：在训练最后 $5\% \sim 10\%$ 的词元预算内，随着学习率快速衰减，显著上调高密度数学、代码、推理与精选问答语料的混合比例。

由于退火阶段学习率已处于低位，模型既不会破坏前期学到的通用语言能力，又能把精细的权重更新集中在高价值分布上。在 Llama 3 与 MiniCPM 等公开报告中，仅在末期数百亿至数千亿词元上执行高质量数据退火，就能在数学与代码基准上带来跨档位的跃升 [4][6]。

---

## 优化器与训练稳定

千亿级词元的预训练往往横跨数周甚至数月，梯度分布、激活尺度与局部脏数据随时可能把训练推向发散。模型侧的训练配方核心由优化器更新规则、学习率调度曲线与异常尖峰护栏三部分组成。

### AdamW 与学习率调度

预训练几乎清一色采用**解耦权重衰减的自适应矩估计优化器（AdamW，Decoupled Weight Decay Regularization）**[7]。给定第 $t$ 步的梯度 $g_t$、一阶动量系数 $\beta_1$（常用 $0.9$）、二阶矩系数 $\beta_2$（大模型常收紧至 $0.95$ 以更快遗忘异常尖峰梯度）、学习率 $\eta_t$ 与权重衰减系数 $\lambda$，单步参数更新为：

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t, & \hat{m}_t &= \frac{m_t}{1 - \beta_1^t} \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t \odot g_t, & \hat{v}_t &= \frac{v_t}{1 - \beta_2^t} \\
\theta_t &= (1 - \eta_t \lambda)\,\theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
\end{aligned}
$$

其中 $\odot$ 表示逐元素乘法，$\epsilon$（如 $10^{-8}$）防止除零。标准 Adam 若把 $L_2$ 正则项直接加在损失中，衰减项 $\lambda \theta_{t-1}$ 会被分母 $\sqrt{\hat{v}_t}$ 缩放，导致大梯度参数的正则强度远弱于小梯度参数；AdamW 将权重衰减与自适应步长解耦，使所有参数按统一比例 $(1 - \eta_t \lambda)$ 收缩，显著改善泛化性与超参可迁移性 [7]。通常仅对二维线性投影权重施加衰减，而对归一化缩放参数与偏置项关闭权重衰减。

学习率调度主要采用两条路线：

| 调度策略 | 曲线形态 | 核心优势 | 主要局限 |
| --- | --- | --- | --- |
| **Warmup-Cosine** | 线性预热至峰值 $\eta_{\max}$，随后按余弦函数衰减至 $\eta_{\min} \approx 0.1\eta_{\max}$ | 经典稳健，收敛曲线平滑 | 必须提前锁死总词元预算 $D$；中途扩训会偏离最优轨 |
| **WSD（Warmup-Stable-Decay）** [6] | 线性预热 → 恒定学习率平台期 → 末期陡降退火 | 可在平台期任意检查点无限续训，随时拉出分支接高质量数据退火 | 平台期验证损失下降偏慢，真实能力需进入退火段后才充分释放 |

以余弦衰减为例，在预热步数 $T_w$ 之后到总步数 $T_{\text{total}}$ 之间，第 $t$ 步学习率写作：

$$
\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{t - T_w}{T_{\text{total}} - T_w}\right)\right)
$$

例如设 $\eta_{\max} = 3 \times 10^{-4}$、$\eta_{\min} = 3 \times 10^{-5}$、$T_w = 2\,000$、$T_{\text{total}} = 202\,000$，训练走到中点 $t = 102\,000$ 时，$\cos(\pi / 2) = 0$，学习率恰好平滑降至中值 $1.65 \times 10^{-4}$。WSD 调度则把这条衰减过程压缩进末尾 $10\%$ 的步数内，并与高质量数据退火严格同步，彻底解除了「训练前必须赌定总数据量」的束缚 [6]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 320" role="img" aria-labelledby="scl-t-recipe scl-d-recipe">
			<title id="scl-t-recipe">学习率 WSD/余弦调度、Loss Spike 护栏与分阶段数据退火协同时间轴</title>
			<desc id="scl-d-recipe">上下双轨沿同一训练进度横轴对齐：上轨对比 Warmup-Cosine 余弦衰减虚线与 WSD 预热-平台-陡降实线，并在平台期标出一次受梯度裁剪护栏拦截的瞬时 Loss Spike；下轨对齐展示数据配方演变，预热与主预训练阶段以通用网页和基础代码数学为主，进入末期陡降退火窗口后迅速切换为高密度精选代码、数学与推理语料。</desc>
			<defs>
				<marker id="scl-r-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-model" x="28" y="28">01 · LR SCHEDULE &amp; STABILITY · 学习率调度与异常尖峰护栏</text>
			<line class="ln" x1="68" y1="168" x2="868" y2="168" marker-end="url(#scl-r-ah)"/>
			<line class="ln" x1="68" y1="168" x2="68" y2="44" marker-end="url(#scl-r-ah)"/>
			<text class="t-xs t-m" x="58" y="64" text-anchor="end">η_max</text>
			<text class="t-xs t-m" x="58" y="168" text-anchor="end">0</text>
			<line class="ln-soft dash" x1="148" y1="44" x2="148" y2="278"/>
			<line class="ln-soft dash" x1="704" y1="44" x2="704" y2="278"/>
			<path class="ln-ctx dash" d="M68 168 L148 64 C320 64 560 156 844 156"/>
			<text class="t-xs t-ctx" x="392" y="132">Warmup-Cosine 衰减线</text>
			<path class="ln-model" d="M68 168 L148 64 L704 64 C746 64 786 154 844 162"/>
			<text class="t-xs t-model t-b" x="276" y="54">WSD 恒定平台期（可随时延续与分支退火）</text>
			<path class="ln-bd" d="M472 96 L496 96 L504 60 L512 94 L536 96"/>
			<circle class="f-bd" cx="504" cy="60" r="4"/>
			<rect class="r-bd-soft" x="524" y="76" width="166" height="44" rx="6"/>
			<text class="t-xs t-b t-bd" x="607" y="95" text-anchor="middle">瞬时 Loss Spike 拦截</text>
			<text class="t-xs t-m" x="607" y="111" text-anchor="middle">梯度裁剪 + QK-Norm 稳态</text>
			<rect class="r-ok" x="720" y="78" width="128" height="38" rx="6"/>
			<text class="t-xs t-b t-ok" x="784" y="95" text-anchor="middle">学习率陡降退火</text>
			<text class="t-xs t-m" x="784" y="110" text-anchor="middle">末期 5%–10% 词元</text>
			<text class="t-kicker t-ctx" x="28" y="206">02 · DATA CURRICULUM · 同步数据配比与质量退火轨</text>
			<rect class="r-user" x="68" y="220" width="80" height="44" rx="5"/>
			<text class="t-xs t-b t-user" x="108" y="239" text-anchor="middle">预热期</text>
			<text class="t-xs t-m" x="108" y="255" text-anchor="middle">1%–2%</text>
			<rect class="r-ctx" x="152" y="220" width="548" height="44" rx="5"/>
			<text class="t-xs t-b t-ink" x="426" y="239" text-anchor="middle">主预训练混合语料：去重网页 + 书籍 + 基础代码与多语种</text>
			<text class="t-xs t-m" x="426" y="255" text-anchor="middle">宽分布建立通用知识底座，逐步扩展上下文窗口</text>
			<rect class="r-ok" x="708" y="220" width="136" height="44" rx="5"/>
			<text class="t-xs t-b t-ok" x="776" y="239" text-anchor="middle">高质量退火配比</text>
			<text class="t-xs t-m" x="776" y="255" text-anchor="middle">精选 STEM/代码/推理</text>
			<text class="t-xs t-m" x="456" y="298" text-anchor="middle">累计训练词元进度 D →</text>
		</svg>
	</div>
	<figcaption>示意：WSD 调度把学习率平台期与末期陡降退火拆开，使高密度精选语料恰好在学习率下降窗口集中发力，同时依靠梯度裁剪与归一化护栏压制中途尖峰。</figcaption>
</figure>

### 梯度裁剪与尖峰抑制

在大批量预训练中，即便整体损失平稳下降，偶尔仍会出现单步损失骤升数十倍的 **Loss Spike（损失尖峰）**。其常见诱因包括单批次中混入极端异常样本（如超长重复符号串）、深层注意力点积绝对值持续膨胀导致 Softmax 熵坍塌，以及低精度计算下的数值上溢。

工程上围绕「单步防爆、结构降噪、事后兜底」三道机制维持稳定：

1. **全局梯度范数裁剪（Global Gradient Norm Clipping）**：每步更新前计算全模型参数梯度的整体 $L_2$ 范数 $\|g\|_2$，超过阈值 $\tau_{\text{clip}}$（LLM 预训练通常固定为 $1.0$）时按比例整体缩放，保留梯度方向但截断异常幅值：

$$
g \leftarrow g \cdot \min\!\left(1,\; \frac{\tau_{\text{clip}}}{\|g\|_2}\right)
$$

例如某异常批次触发 $\|g\|_2 = 12.5$、设定 $\tau_{\text{clip}} = 1.0$，裁剪因子为 $1 / 12.5 = 0.08$，将整步参数位移强行压缩至安全范围内，避免单步把前期数千步积累的权重推离收敛盆地。

2. **架构与损失侧数值护栏**：在注意力投影后对 Query 与 Key 施加归一化（QK-Norm）可直接封顶注意力打分增长；在输出层交叉熵中附加 $z$-loss 正则项 $\lambda_z \log^2 Z$（$Z = \sum_i \exp(z_i)$ 为未归一化打分的配分函数），可将输出 Logits 稳定在零附近，防止 Softmax 数值漂移 [8]。
3. **异常批次跳过与检查点回滚**：当连续出现难以自行恢复的尖峰时（如 PaLM 540B 预训练记录的约 20 次剧烈尖峰 [8]），标准做法是回退到尖峰前约 100 步的健康检查点，并跳过引发异常的数据切片，防止损坏后的二阶矩估计 $v_t$ 持续污染后续更新。

---

## 参考文献

- [1] [Kaplan et al. (2020)：Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)：首次系统刻画语言模型交叉熵损失随参数量、数据量与算力变化的幂律缩放规律。
- [2] [Hoffmann et al. (2022)：Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)：Chinchilla 论文，提出三项参数化损失模型与参数和数据等比例扩展（约 20 词元/参数）的算力最优配方。
- [3] [Sardana et al. (2024)：Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448)：将全生命周期推理算力纳入缩放优化，定量推导面向高频部署的过训练最优区间。
- [4] [Grattafiori / Dubey et al. (2024)：The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)：披露 15T 词元过训练、领域数据配比、长上下文扩展与末期数据退火的工业级预训练配方。
- [5] [Lee et al. (2022)：Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)：实证验证精确与近似去重对困惑度下降、记忆泄漏抑制与有效词元利用率的提升。
- [6] [Hu et al. (2024)：MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395)：系统提出 WSD（Warmup-Stable-Decay）学习率调度与末期高质量数据退火配方。
- [7] [Loshchilov & Hutter (2017)：Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)：提出 AdamW，阐明权重衰减与自适应二阶矩解耦的理论原因与泛化收益。
- [8] [Chowdhery et al. (2022)：PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)：记录超大规模预训练中的 Loss Spike 现象、回滚跳批处理与输出层 z-loss 稳定方案。
