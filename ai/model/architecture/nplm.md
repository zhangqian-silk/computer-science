---
pageClass: cs-article
---

# 神经概率语言模型

**神经概率语言模型（NPLM，Neural Probabilistic Language Model）** 保留固定长度上下文窗口，但用连续词向量查找表和共享参数的前馈神经网络取代离散计数表 [1]。它首次将词的分布式表示与下一词概率估计放进同一个端到端可微网络，使语义相近的未见词组能够通过相近的向量计算路径自然泛化。

---

## 模型结构与参数共享

给定固定词表 $\mathcal{V}$ 与上下文窗口长度 $m$，NPLM 根据目标词左侧最近的 $m$ 个词元预测第 $t$ 个词元 $w_t$。首先通过共享嵌入矩阵 $E \in \mathbb{R}^{|\mathcal{V}| \times d}$ 查出每个上下文词的 $d$ 维连续向量，再**按位置顺序拼接**为单一输入向量：

$$
x_t = \bigl[E[w_{t-m}]^\top;\; \ldots;\; E[w_{t-1}]^\top\bigr] \in \mathbb{R}^{md}
$$

拼接后的上下文向量经过非线性隐藏层（宽度 $d_h$）提取组合特征，再线性投影至词表维度得到未归一化打分（Logits）$z_t \in \mathbb{R}^{|\mathcal{V}|}$ 并经 Softmax 归一化为条件分布 [1]：

$$
h_t = \tanh(W_h x_t + b_h), \qquad z_t = W_o h_t + b_o + W_{\text{direct}} x_t
$$

$$
P(w_t = v \mid w_{t-m:t-1}) = \frac{\exp(z_{t, v})}{\sum_{u \in \mathcal{V}} \exp(z_{t, u})}
$$

其中 $W_h \in \mathbb{R}^{d_h \times md}$、$W_o \in \mathbb{R}^{|\mathcal{V}| \times d_h}$ 为核心隐藏与输出权重；$W_{\text{direct}} \in \mathbb{R}^{|\mathcal{V}| \times md}$ 为原始论文中可选的输入到输出直连线性项，置零即退化为标准单隐层前馈网络。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 324" role="img" aria-labelledby="nplm-t-flow nplm-d-flow">
			<title id="nplm-t-flow">NPLM 的共享嵌入查表、位置拼接与参数共享泛化路径</title>
			<desc id="nplm-d-flow">左侧展示已见上下文「猫 正在」与未见上下文「狗 正在」分别进入同一张共享嵌入矩阵，按位置顺序拼接为 md 维连续向量；在嵌入空间中猫与狗距离相近，使两条拼接向量流经共享隐藏层与输出投影后均赋予「睡觉」较高 Softmax 概率。</desc>
			<defs>
				<marker id="nplm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nplm-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nplm-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="30">01 · 固定窗口输入（m=2）</text>
			<rect class="r-user" x="24" y="48" width="60" height="36" rx="5"/>
			<text class="t-s t-b t-ink" x="54" y="71" text-anchor="middle">猫</text>
			<rect class="r-user" x="92" y="48" width="68" height="36" rx="5"/>
			<text class="t-s t-sb t-ink" x="126" y="71" text-anchor="middle">正在</text>
			<text class="t-xs t-m" x="92" y="102" text-anchor="middle">已见训练组合</text>
			<rect class="r-ok" x="24" y="176" width="60" height="36" rx="5"/>
			<text class="t-s t-b t-ok" x="54" y="199" text-anchor="middle">狗</text>
			<rect class="r-user" x="92" y="176" width="68" height="36" rx="5"/>
			<text class="t-s t-sb t-ink" x="126" y="199" text-anchor="middle">正在</text>
			<text class="t-xs t-ok" x="92" y="230" text-anchor="middle">未见测试组合</text>
			<path class="ln" d="M164 66H212" marker-end="url(#nplm-ah-m)"/>
			<path class="ln-ctx" d="M164 194H212" marker-end="url(#nplm-ah-ctx)"/>
			<rect class="r-ctx" x="216" y="44" width="160" height="216" rx="10"/>
			<text class="t-kicker t-ctx" x="232" y="66">02 · 共享嵌入表 E</text>
			<text class="t-xs t-mono t-m" x="232" y="84">|V| × d 查表</text>
			<rect class="tok-hi" x="232" y="100" width="128" height="28" rx="4"/>
			<text class="t-xs t-ctx t-sb" x="296" y="118" text-anchor="middle">E[猫] ≈ (0.8, 0.4)</text>
			<rect class="tok-ok" x="232" y="134" width="128" height="28" rx="4"/>
			<text class="t-xs t-ok t-sb" x="296" y="152" text-anchor="middle">E[狗] ≈ (0.7, 0.5)</text>
			<text class="t-xs t-m" x="296" y="182" text-anchor="middle">↕ 连续空间近邻</text>
			<rect class="tok" x="232" y="198" width="128" height="28" rx="4"/>
			<text class="t-xs t-ink" x="296" y="216" text-anchor="middle">E[正在] = (−0.2, 0.9)</text>
			<text class="t-xs t-m" x="296" y="248" text-anchor="middle">按槽位拼接 → xₜ ∈ Rᵐᵈ</text>
			<path class="ln" d="M380 128H428" marker-end="url(#nplm-ah-m)"/>
			<path class="ln-ctx" d="M380 184H428" marker-end="url(#nplm-ah-ctx)"/>
			<rect class="r-model" x="432" y="68" width="176" height="172" rx="10"/>
			<text class="t-kicker t-model" x="448" y="92">03 · 共享前馈网络</text>
			<rect class="card" x="448" y="106" width="144" height="44" rx="6"/>
			<text class="t-xs t-sb t-ink" x="520" y="125" text-anchor="middle">隐藏层 tanh(W_h xₜ)</text>
			<text class="t-xs t-mono t-m" x="520" y="142" text-anchor="middle">Rᵐᵈ → Rᵈʰ</text>
			<rect class="card" x="448" y="164" width="144" height="44" rx="6"/>
			<text class="t-xs t-sb t-ink" x="520" y="183" text-anchor="middle">输出投影 W_o hₜ + b_o</text>
			<text class="t-xs t-mono t-m" x="520" y="200" text-anchor="middle">Rᵈʰ → R^|V|</text>
			<text class="t-xs t-model" x="520" y="228" text-anchor="middle">相似输入共享激活路径</text>
			<path class="ln-model" d="M612 154H656" marker-end="url(#nplm-ah-mod)"/>
			<rect class="zone" x="660" y="44" width="196" height="216" rx="10"/>
			<text class="t-kicker t-ok" x="676" y="66">04 · Softmax 分布</text>
			<text class="t-xs t-m" x="676" y="84">P(wₜ | 狗, 正在)</text>
			<line class="ln-soft" x1="680" y1="216" x2="836" y2="216"/>
			<rect class="r-ok" x="692" y="108" width="38" height="108" rx="4"/>
			<text class="t-xs t-b t-ok" x="711" y="100" text-anchor="middle">0.62</text>
			<text class="t-xs t-ink" x="711" y="236" text-anchor="middle">睡觉</text>
			<rect class="r-ctx" x="742" y="170" width="38" height="46" rx="4"/>
			<text class="t-xs t-ctx" x="761" y="162" text-anchor="middle">0.24</text>
			<text class="t-xs t-m" x="761" y="236" text-anchor="middle">吃饭</text>
			<rect class="tok-muted" x="792" y="196" width="38" height="20" rx="4"/>
			<text class="t-xs t-m" x="811" y="188" text-anchor="middle">0.14</text>
			<text class="t-xs t-m" x="811" y="236" text-anchor="middle">其他</text>
			<text class="t-xs t-m" x="440" y="298" text-anchor="middle">两层共享：词元无论出现在窗口哪个槽位都共享嵌入表 E；所有上下文组合共享同一组 W_h 与 W_o</text>
		</svg>
	</div>
	<figcaption>示意：NPLM 将离散上下文词元查表拼接后送入共享前馈网络，使连续空间中邻近的词自然共享未见组合的概率泛化能力。</figcaption>
</figure>

**NPLM 包含两层正交的参数共享。** 第一层是词元级共享：同一个词无论出现在窗口的第 $1$ 个位置还是第 $m$ 个位置，都读取嵌入矩阵 $E$ 的同一行。第二层是函数级共享：所有可能的离散上下文不再各自维护独立计数表，而是统一经由同一组 $W_h$ 与 $W_o$ 计算条件分布。

需要特别注意，窗口内各词向量采用**按位置拼接**而非取平均，因此「猫 追 狗」与「狗 追 猫」对应不同的输入槽位，词序信息被完整保留；代价是第一层权重维度 $d_h \times md$ 随窗口长度 $m$ 线性膨胀。

---

## 连续表示与泛化

在离散 N-gram 中，「猫 在 沙发 上」「狗 在 地毯 上」「猫 正在 睡觉」彼此独立计数，测试时遇到未见过的「狗 正在 睡觉」只能退回低阶统计。NPLM 将条件概率写成连续嵌入的平滑函数 $P(w_t \mid h) = f_\theta(E[h])$。只要训练语料中「猫」与「狗」频繁出现在相似语境里，梯度更新就会把 $E[\text{猫}]$ 与 $E[\text{狗}]$ 推向嵌入空间的邻近区域；随后「猫 正在 睡觉」带来的权重调整会自动抬高「狗 正在 睡觉」的预测概率 [1]。

设一个极简数值算例：$m=2$、$d=2$，学得 $E[\text{猫}]=(0.8, 0.4)$、$E[\text{狗}]=(0.7, 0.5)$、$E[\text{正在}]=(-0.2, 0.9)$，拼接后两条输入仅差 $(0.1, -0.1, 0, 0)$。由于线性变换与 $\tanh$ 均为连续光滑映射，微小的输入偏移只会引起微小的隐层激活偏移，输出分布自然保持接近。

**连续平滑并不保证泛化永远正确。** Softmax 为词表内所有词分配正概率，但「正概率」与「语义合理」是两回事：若语料未能把相关词拉近，或者模型把高频搭配的偏置错误类推到反义词上，仍会在未见组合上给出高置信度错判，最终必须由独立测试集的困惑度检验。

---

## 滑窗训练与输出瓶颈

给定句子「`<BOS>` 我 爱 学习 `<EOS>`」和窗口长度 $m=2$，沿序列向右滑动即可构造彼此独立的监督样本：

| 样本序号 | 上下文输入（长度 $m=2$） | 预测目标 $w_t$ |
| --- | --- | --- |
| 1 | `<BOS>` `<BOS>` | `我` |
| 2 | `<BOS>` `我` | `爱` |
| 3 | `我` `爱` | `学习` |
| 4 | `爱` `学习` | `<EOS>` |

对一个包含 $B$ 条样本的小批量 $\mathcal{B}$，训练最小化平均交叉熵损失：

$$
\mathcal{L} = -\frac{1}{|\mathcal{B}|} \sum_{(h, y) \in \mathcal{B}} \log P_\theta(y \mid h)
$$

对单个目标词 $y$，交叉熵与 Softmax 复合后对输出 Logits 的梯度具有极简形式：

$$
\frac{\partial \ell}{\partial z_v} = P(v \mid h) - \mathbb{1}[v = y]
$$

正确词 $y$ 的打分被向上推高，所有其他候选词按当前预测概率被成比例压低。梯度随后穿过 $W_o$ 与 $W_h$ 反向传回输入层，仅更新本窗口内被查表访问到的嵌入矩阵行 $E[w_{t-m}], \ldots, E[w_{t-1}]$。

**输出层词表归一化是 NPLM 最大的计算瓶颈。** 前向计算 $z_t = W_o h_t + b_o$ 与 Softmax 分母求和都需要遍历完整词表 $\mathcal{V}$，单步复杂度为 $O(|\mathcal{V}| d_h)$。当 $|\mathcal{V}| = 100\,000$、$d_h = 512$ 时，仅输出层矩阵乘法就需要超过 $5.1 \times 10^7$ 次乘加运算，远超隐藏层本身。后续工作提出两类不同性质的加速思路：

- **分层 Softmax（Hierarchical Softmax）**：将词表组织成二叉树，每个词的概率转化为从根到叶路径上的二分类连乘，单步复杂度降至 $O(\log_2 |\mathcal{V}| \cdot d_h)$ [2][3]。它改变了概率模型的参数化结构本身，而非近似原 Softmax。
- **采样近似（如重要性采样或噪声对比估计）**：训练时只抽取少量负样本估算归一化梯度，推理时若需完整概率仍须遍历词表。

---

## 推理与架构定位

推理阶段，NPLM 不维护跨步隐藏状态。给定前缀文本后，按与训练完全一致的分词与补齐规则截取末尾 $m$ 个词元，经一次前馈计算输出下一词分布；自回归生成时把选出的词元追加至末尾并向右滑动窗口。

例如窗口 $m=2$ 时，已生成「我 爱 学习」，下一步实际送入网络的只有「爱 学习」，「我」已经滑出窗口且无法再影响后续预测。训练期所有滑窗样本彼此独立、可整批并行；生成期每步依赖刚采样的词元，串行性源于自回归任务而非网络内部循环。

| 架构 | 上下文载体 | 跨组合泛化方式 | 核心瓶颈 |
| --- | --- | --- | --- |
| N-gram | 固定窗口（$n-1$ 词） | 折扣回退与插值 | 离散计数维数爆炸 |
| NPLM | 固定窗口（$m$ 词） | 连续词嵌入与共享网络 | 窗口长度固定、大词表 Softmax 昂贵 |
| 循环神经网络 | 递推隐藏状态 | 时间步共享状态转移 | 时间串行与长链梯度衰减 |
| Transformer | 全局或因果注意力 | 任意位置按内容直接读取 | 注意力计算与缓存随长度增长 |

NPLM 的历史地位在于打通了「分布式词向量」与「概率语言建模」的统一训练范式 [1]。它未能突破固定窗口对长距离依赖的硬截断，却直接启发了后续专门化的词向量学习方法以及基于循环状态和注意力的深层神经语言模型。

---

## 参考文献

- [1] [Bengio et al. (2003) · A Neural Probabilistic Language Model](https://jmlr.org/papers/v3/bengio03a.html)：提出神经概率语言模型，首次以端到端方式联合学习词嵌入与固定窗口条件分布。
- [2] [Morin & Bengio (2005) · Hierarchical Probabilistic Neural Network Language Model](https://proceedings.mlr.press/r5/morin05a.html)：提出基于树形分解的分层 Softmax，将输出层复杂度从 $O(|\mathcal{V}|)$ 降至 $O(\log |\mathcal{V}|)$。
- [3] [Mnih & Hinton (2008) · A Scalable Hierarchical Distributed Language Model](https://proceedings.neurips.cc/paper/2008/hash/1e056d2b0ebd5c878c550da6ac5d3724-Abstract.html)：利用数据驱动方式自动构建分层词树，进一步提升神经语言模型的大词表训练效率。
