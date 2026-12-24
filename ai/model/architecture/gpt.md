---
pageClass: cs-article
---

# GPT 与因果解码器

**GPT（Generative Pre-trained Transformer）** 系列确立了 Decoder-only 架构加因果下一词预测的统一范式 [1][2][3]。它移除编码器与交叉注意力，将系统指令、对话历史、少样本示例与待续写正文全部拼接为单一词元流，凭借同一个自回归语言建模目标同时覆盖理解与生成任务。现代开源与闭源解码器常在此骨架上替换 RMSNorm、RoPE、门控 FFN 与分组查询注意力，但底层的因果接口一脉相承。

---

## 因果建模与并行训练

给定长度为 $T$ 的词元序列 $x_1, \ldots, x_T$，因果语言模型将联合概率严格分解为从左到右的条件概率连乘，训练最小化全序列交叉熵损失 [1]：

$$
P_\theta(x_1, \ldots, x_T) = \prod_{t=1}^{T} P_\theta(x_t \mid x_{<t}), \qquad
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})
$$

在 Decoder-only 主干中，输入序列依次穿过 $L$ 层带下三角因果掩码的 Transformer Block、末层归一化与词表线性投影（部分实现与输入嵌入矩阵共享权重），一次性输出每个位置的下一词分布。

以句子「`<BOS>` 天空 是 蓝色 `<EOS>`」为例，构造右移一位的输入—标签对齐：

| 位置索引 | 模型可见前缀 | 监督目标 | 假设预测概率 |
| ---: | --- | --- | ---: |
| 1 | `<BOS>` | `天空` | $0.80$ |
| 2 | `<BOS>` `天空` | `是` | $0.60$ |
| 3 | `<BOS>` `天空` `是` | `蓝色` | $0.70$ |
| 4 | `<BOS>` `天空` `是` `蓝色` | `<EOS>` | $0.90$ |

一次前向并行产出全部 $4$ 个位置的打分，因为因果掩码确保位置 $2$ 只能看到「`<BOS>` 天空」而绝不泄露天机「蓝色」。整句联合概率为 $0.8 \times 0.6 \times 0.7 \times 0.9 = 0.3024$，平均负对数似然为 $-\frac{1}{4}\log 0.3024 \approx 0.299$，对应困惑度 $\exp(0.299) \approx 1.35$。大规模预训练通常将多篇文档以结束符分隔后拼接填满上下文窗口，对填充位或无需计算梯度的前缀位（如指令微调中的用户输入段）施加损失掩码。

---

## 模板与上下文学习

### 聊天模板序列化

对话系统呈现给用户的「系统提示、用户提问、助手回复、工具返回」多层结构，在进入模型前都会由**聊天模板（Chat Template）** 展平成一条带特殊角色定界符的一维词元序列，例如：

```text
<|im_start|>system
你是一位严谨的架构师。<|im_end|>
<|im_start|>user
解释因果掩码的作用。<|im_end|>
<|im_start|>assistant
```

角色标记本身就是词表中的普通控制词元。模型底层依然只执行「给定左侧前缀预测下一个词元」这一件事，只不过在监督微调与偏好对齐之后，看到 `<|im_start|>assistant\n` 便会以助手口吻组织回答，并在完成时输出 `<|im_end|>` 触发停止 [4]。如果推理端错配了与训练期不一致的模板符号，即使自然语言内容一字不差，回答质量与停止行为也会明显退化。

### 上下文学习与后训练

早期 GPT-1 采用「无监督预训练 + 下游任务微调」两阶段范式 [1]；GPT-2 展示仅凭自然语言提示即可执行零样本任务 [2]；GPT-3 则在千亿参数规模下系统揭示了**上下文学习（ICL，In-Context Learning）**：无需更新任何模型权重，只需在前缀里放入任务说明与少量输入—输出示例，模型即可动态调整后续词元的条件分布完成新任务 [3]。

必须区分上下文学习与梯度微调的本质边界：上下文示例只在当前窗口前向激活中生效，既不改变模型参数，又对示例顺序、措辞与格式高度敏感。为了把通用续写模型转化为可靠听从指令的对话系统，现代解码器通常依次经历三类不同目标的训练阶段 [4]：

1. **大规模因果预训练**：在海量文本与代码上学习通用语言规律与世界知识；
2. **监督指令微调（SFT）**：在高质量问答与推理轨迹上训练，使模型习得助手角色与格式遵循；
3. **偏好优化（如 RLHF）**：借助人类或模型成对偏好比较信号，对齐有用性、诚实性与安全边界。

架构主干与因果接口在三个阶段完全不变，但训练数据与优化目标决定了模型究竟是「接着续写网页文本」还是「审慎回答用户问题」。

---

## 自回归与采样控制

推理期分为两个阶段：第一阶段 **Prefill** 并行编码完整提示词，将所有前缀位置的键和值写入各层 KV 缓存；第二阶段 **Decode** 每次只输入最新生成的 $1$ 个词元，计算其查询向量并与不断追加的缓存 $K_{\le t} = [K_{<t}; k_t]$、$V_{\le t} = [V_{<t}; v_t]$ 交互，直至产出停止符或触达最大长度。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 356" role="img" aria-labelledby="gpt-t-loop gpt-d-loop">
			<title id="gpt-t-loop">GPT 聊天模板因果磁带、Prefill/Decode KV 缓存循环与采样截断示意</title>
			<desc id="gpt-d-loop">上半区展示经聊天模板序列化后的单一词元磁带，系统、用户与助手片段共享同一条因果前缀；下半区左半部分展示 Prefill 并行建缓存并进入 Decode 逐词追加闭环，右半部分用高低概率柱直观呈现温度缩放与 Top-p 核采样截断长尾候选的过程。</desc>
			<defs>
				<marker id="gpt-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="gpt-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="gpt-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="gpt-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="848" height="106" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">01 · 聊天模板序列化（多角色消息展平为单一因果词元流）</text>
			<rect class="r-ctx" x="32" y="54" width="152" height="38" rx="6"/><text class="t-xs t-b t-ctx" x="108" y="77" text-anchor="middle">&lt;|system|&gt; 规则</text>
			<rect class="r-user" x="190" y="54" width="196" height="38" rx="6"/><text class="t-xs t-b t-user" x="288" y="77" text-anchor="middle">&lt;|user|&gt; 解释因果掩码</text>
			<rect class="r-model" x="392" y="54" width="124" height="38" rx="6"/><text class="t-xs t-b t-model" x="454" y="77" text-anchor="middle">&lt;|assistant|&gt;</text>
			<rect class="r-ok" x="522" y="54" width="76" height="38" rx="6"/><text class="t-xs t-b t-ok" x="560" y="77" text-anchor="middle">因果</text>
			<rect class="r-ok" x="604" y="54" width="76" height="38" rx="6"/><text class="t-xs t-b t-ok" x="642" y="77" text-anchor="middle">掩码</text>
			<rect class="r-exec dash" x="686" y="54" width="158" height="38" rx="6"/><text class="t-xs t-b t-exec" x="765" y="77" text-anchor="middle">预测下一步 → 直到 EOS</text>
			<text class="t-xs t-m" x="440" y="110" text-anchor="middle">← Prefill 一次并行写入 KV Cache（1..516） | Decode 逐词追加（每步仅算新词元）→</text>
			<rect class="zone-subtle" x="16" y="138" width="496" height="202" rx="10"/>
			<text class="t-kicker t-model" x="32" y="160">02 · PREFILL 与 DECODE 增量闭环</text>
			<rect class="r-ctx" x="34" y="180" width="128" height="54" rx="8"/>
			<text class="t-xs t-b t-ctx" x="98" y="202" text-anchor="middle">Prefill 阶段</text>
			<text class="t-xs t-m" x="98" y="220" text-anchor="middle">整段并行建缓存</text>
			<path class="ln-ctx" d="M166 207H204" marker-end="url(#gpt-ah-ctx)"/>
			<rect class="r-ctx-hi" x="210" y="176" width="116" height="62" rx="8"/>
			<text class="t-xs t-b t-ctx" x="268" y="199" text-anchor="middle">KV Cache</text>
			<text class="t-xs t-mono t-m" x="268" y="218" text-anchor="middle">K≤ₜ , V≤ₜ</text>
			<text class="t-xs t-m" x="268" y="232" text-anchor="middle">逐轮向右追加</text>
			<path class="ln-model" d="M330 207H368" marker-end="url(#gpt-ah-mod)"/>
			<rect class="r-model" x="374" y="180" width="122" height="54" rx="8"/>
			<text class="t-xs t-b t-model" x="435" y="202" text-anchor="middle">Decode 步</text>
			<text class="t-xs t-m" x="435" y="220" text-anchor="middle">仅新 qₜ 读全缓存</text>
			<path class="ln-ok" d="M435 238 V288 H268 V244" marker-end="url(#gpt-ah-ok)"/>
			<rect class="lbl-chip" x="282" y="276" width="142" height="24" rx="4"/>
			<text class="t-xs t-ok t-sb" x="353" y="292" text-anchor="middle">采得 xₜ₊₁ 回填下一步</text>
			<text class="t-xs t-m" x="36" y="324">命中 &lt;|im_end|&gt; 或达最大长度即终止循环并返回完整输出</text>
			<rect class="zone" x="528" y="138" width="336" height="202" rx="10"/>
			<text class="t-kicker t-exec" x="544" y="160">03 · 温度缩放与 TOP-P 截断采样</text>
			<text class="t-xs t-m" x="544" y="178">按累积概率阈值 p=0.90 截断长尾噪声</text>
			<line class="ln-soft" x1="548" y1="288" x2="844" y2="288"/>
			<rect class="r-ok" x="560" y="196" width="40" height="92" rx="4"/><text class="t-xs t-b t-ok" x="580" y="190" text-anchor="middle">0.66</text><text class="t-xs t-ink" x="580" y="306" text-anchor="middle">w₁</text>
			<rect class="r-ok" x="612" y="246" width="40" height="42" rx="4"/><text class="t-xs t-b t-ok" x="632" y="240" text-anchor="middle">0.25</text><text class="t-xs t-ink" x="632" y="306" text-anchor="middle">w₂</text>
			<line class="ln-bd dash" x1="664" y1="192" x2="664" y2="306"/>
			<text class="t-xs t-b t-bd" x="664" y="324" text-anchor="middle">Top-p 切面</text>
			<rect class="tok-muted" x="676" y="274" width="40" height="14" rx="3"/><text class="t-xs t-m" x="696" y="268" text-anchor="middle">0.06</text><text class="t-xs t-m" x="696" y="306" text-anchor="middle">w₃</text>
			<rect class="tok-muted" x="728" y="280" width="40" height="8" rx="2"/><text class="t-xs t-m" x="748" y="274" text-anchor="middle">0.02</text><text class="t-xs t-m" x="748" y="306" text-anchor="middle">w₄</text>
			<rect class="tok-muted" x="780" y="283" width="40" height="5" rx="2"/><text class="t-xs t-m" x="800" y="277" text-anchor="middle">0.01</text><text class="t-xs t-m" x="800" y="306" text-anchor="middle">···</text>
			<text class="t-xs t-bd" x="756" y="232" text-anchor="middle">长尾置零剔除 ✕</text>
		</svg>
	</div>
	<figcaption>示意：对话经聊天模板展平为因果词元流，推理通过 Prefill 建缓存与 Decode 增量循环推进，每步经温度缩放和核采样截取高概率集合生成下一词元。</figcaption>
</figure>

每一步得到词表打分 $z_t$ 后，采样超参数决定了从分布中选取词元的确定性与多样性 [5]：

- **温度（Temperature，$\tau > 0$）**：通过缩放打分控制分布陡峭度（工程中 $\tau = 0$ 是直接取最大值的贪心约定，不执行除零）：

$$
P_\tau(w) = \frac{\exp(z_w / \tau)}{\sum_{v \in \mathcal{V}} \exp(z_v / \tau)}
$$

以三个候选词元的打分 $(2, 1, 0)$ 为例，温度变化如何重塑分布一目了然：

| 温度 $\tau$ | 候选 1（$z=2$） | 候选 2（$z=1$） | 候选 3（$z=0$） | 分布形态 |
| ---: | ---: | ---: | ---: | --- |
| $0.5$ | $0.867$ | $0.117$ | $0.016$ | 高度尖锐，趋近贪心 |
| $1.0$ | $0.665$ | $0.245$ | $0.090$ | 原始模型概率 |
| $2.0$ | $0.506$ | $0.307$ | $0.186$ | 趋于平坦，多样性增强 |

- **Top-k 与核采样（Top-p / Nucleus Sampling）**：仅调温度仍可能意外抽中词表长尾里的离谱词元。Top-k 只保留概率最高的 $k$ 个候选；**Top-p** 则按概率降序累加，动态保留总概率首次达到阈值 $p$（如 $0.9$）的最小候选集合并重新归一化 [5]。当上下文确定性高时，Top-p 自动缩窄为寥寥数词；当续写空间开放时，它自然放宽候选范围，避免固定 $k$ 过宽或过窄。

---

## 结构对照与边界

将 GPT 路线与双向编码器路线并列对照，可以看出两者的核心分歧在于**可见性与接口形态**，而非绝对的「理解」与「生成」二元对立：

| 维度 | 双向编码器（BERT 路线） | 因果解码器（GPT 路线） |
| --- | --- | --- |
| 主干与掩码 | Encoder-only，双向全可见 | Decoder-only，下三角因果掩码 |
| 预训练目标 | 恢复被遮蔽词元或检测替换 | 逐位置预测下一个词元 |
| 原生推理形态 | 单次前向产出表示或标签 | Prefill + 增量 KV 缓存逐词生成 |
| 多任务适配 | 挂载任务头监督微调 | 提示工程、上下文示例或指令微调 |

因果语言模型归根结底拟合的是训练语料上的条件概率分布，而非可验证的真理数据库。它天然伴随四条需要靠外部系统补齐的边界：可能生成语流通顺却无事实依据的幻觉；输出对提示措辞与信息排布敏感；自回归串行生成中早期错误会沿后续上下文持续放大；静态权重无法自动吸收训练截止日之后的新事实。在生产系统中，这正是检索增强（RAG）、外部工具执行与验证循环不可替代的原因。

---

## 参考文献

- [1] [Radford et al. (2018) · Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)：提出 GPT-1，确立因果 Decoder-only 预训练加任务微调范式。
- [2] [Radford et al. (2019) · Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)：提出 GPT-2，证明大规模因果语言模型可通过自然语言提示零样本执行多类任务。
- [3] [Brown et al. (2020) · Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)：提出 GPT-3，系统揭示大参数规模下不更新权重的上下文学习（ICL）能力。
- [4] [Ouyang et al. (2022) · Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)：系统建立监督微调与人类反馈强化学习（RLHF）三阶段指令对齐范式。
- [5] [Holtzman et al. (2020) · The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)：揭示纯最大化解码引发的重复退化现象，正式提出核采样（Top-p / Nucleus Sampling）。
