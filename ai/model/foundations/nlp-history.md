---
pageClass: cs-article
---

# NLP 方法演化

自然语言处理（NLP，Natural Language Processing）数十年的演进围绕两条紧密耦合的主线展开：**离散语言单位怎样表示**，以及**当前预测怎样读取上下文**。表示形态从稀疏符号计数走向静态稠密向量，再走向依赖语境的动态隐藏状态；上下文读取则从固定长度窗口、串行递归压缩，演进为按需软对齐与全局并行自注意力。

---

## 主线与范式总览

不同时期的代表方法在表示方式、上下文载体、训练信号与推理状态上同步演进：

| 范式阶段 | 表示形态 | 上下文载体 | 核心训练信号 | 推理期关键操作与状态 | 遗留的核心瓶颈 |
| --- | --- | --- | --- | --- | --- |
| 统计语言模型（N-gram） | 离散词元与频次表 | 固定 $n-1$ 阶局部窗口 | 语料计数与平滑参数估计 | 查概率表并逐级回退 | 组合爆炸、语义零共享 |
| 分布式静态表示（NPLM / word2vec） | 稠密静态词向量 | 固定上下文窗口或局部共现 | 窗口预测或负采样对比目标 | 查嵌入表与向量相似度 | 一词一向量，无法消解多义 |
| 递归网络（RNN / LSTM） | 动态隐藏状态向量 | 沿时间步递推的状态 $h_t$ | 随时间反向传播序列损失 | 逐词更新固定维度递归状态 | 时间串行不可并行、长链压缩失真 |
| Seq2Seq + Attention | 编码器全序列状态 | 解码步按需加权读取源端 | 教师强制下的条件序列损失 | 编码源句并逐步软对齐解码 | 主干仍常含循环串行瓶颈 |
| Transformer | 上下文化词元表示 | 全序列并行自注意力 | 因果或掩码序列损失 | Prefill 并行编码与增量 KV 缓存 | 密集注意力呈 $O(T^2)$ 长度开销 |
| 预训练基础模型 | 大规模通用上下文表示 | 统一预训练与指令微调接口 | 海量自监督预训练加偏好对齐 | 上下文条件生成、检索与工具协同 | 事实可靠性、推理成本与评测复杂化 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 330" role="img" aria-labelledby="nh-t-evo nh-d-evo">
			<title id="nh-t-evo">NLP 表示粒度与上下文读取范式的四阶段演进对照</title>
			<desc id="nh-d-evo">自左向右四栏分别以微缩拓扑呈现四代上下文读取方式：第一栏固定窗口仅截取最近两个历史词元查表或拼接；第二栏循环网络将全部历史沿单向箭头串行压入滚动状态 h_t；第三栏编码器-解码器配合注意力由解码步发出动态加权弧线回读源端多个位置；第四栏自注意力在词元之间建立直接并行交互并辅以大规模预训练。底部两条平行标尺对应标明表示粒度从离散计数到上下文化向量、并行度从局部查表与串行链到全序列并行的演进方向。</desc>
			<defs>
				<marker id="nh-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nh-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nh-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nh-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="26">PARADIGM EVOLUTION · 上下文读取拓扑的四次跃迁</text>
			<rect class="zone" x="24" y="42" width="204" height="192" rx="10"/>
			<text class="t-xs t-b t-user" x="126" y="64" text-anchor="middle">01 · 固定窗口（N-gram / 词向量）</text>
			<rect class="tok-muted" x="40" y="96" width="32" height="28" rx="4"/><text class="t-xs t-mono t-m" x="56" y="114" text-anchor="middle">w₁</text>
			<rect class="r-user" x="80" y="96" width="32" height="28" rx="4"/><text class="t-xs t-mono t-ink" x="96" y="114" text-anchor="middle">w₂</text>
			<rect class="r-user" x="120" y="96" width="32" height="28" rx="4"/><text class="t-xs t-mono t-ink" x="136" y="114" text-anchor="middle">w₃</text>
			<rect class="r-ok" x="180" y="96" width="32" height="28" rx="4"/><text class="t-xs t-mono t-ok" x="196" y="114" text-anchor="middle">w₄</text>
			<path class="ln-wn" d="M80 132 V140 H152 V132"/>
			<path class="ln" d="M154 110 H176" marker-end="url(#nh-ah-m)"/>
			<text class="t-xs t-m" x="116" y="158" text-anchor="middle">截断为最近 k 词</text>
			<text class="t-xs t-m" x="126" y="198" text-anchor="middle">词外历史不可见</text>
			<text class="t-xs t-m" x="126" y="216" text-anchor="middle">静态映射无语境变化</text>
			<rect class="zone" x="246" y="42" width="204" height="192" rx="10"/>
			<text class="t-xs t-b t-ctx" x="348" y="64" text-anchor="middle">02 · 串行递归（RNN / LSTM）</text>
			<rect class="r-ctx" x="262" y="96" width="34" height="28" rx="5"/><text class="t-xs t-mono t-ctx" x="279" y="114" text-anchor="middle">h₁</text>
			<rect class="r-ctx" x="308" y="96" width="34" height="28" rx="5"/><text class="t-xs t-mono t-ctx" x="325" y="114" text-anchor="middle">h₂</text>
			<rect class="r-ctx" x="354" y="96" width="34" height="28" rx="5"/><text class="t-xs t-mono t-ctx" x="371" y="114" text-anchor="middle">h₃</text>
			<rect class="r-ok" x="400" y="96" width="34" height="28" rx="5"/><text class="t-xs t-mono t-ok" x="417" y="114" text-anchor="middle">h₄</text>
			<path class="ln-ctx" d="M296 110 H305" marker-end="url(#nh-ah-ctx)"/>
			<path class="ln-ctx" d="M342 110 H351" marker-end="url(#nh-ah-ctx)"/>
			<path class="ln-ctx" d="M388 110 H397" marker-end="url(#nh-ah-ctx)"/>
			<text class="t-xs t-ctx" x="348" y="158" text-anchor="middle">单向量递推压缩全史</text>
			<text class="t-xs t-m" x="348" y="198" text-anchor="middle">突破固定窗口限制</text>
			<text class="t-xs t-m" x="348" y="216" text-anchor="middle">时间步严格串行难并行</text>
			<rect class="zone" x="468" y="42" width="204" height="192" rx="10"/>
			<text class="t-xs t-b t-exec" x="570" y="64" text-anchor="middle">03 · 动态对齐（Seq2Seq+Attn）</text>
			<rect class="r-ctx" x="492" y="84" width="32" height="24" rx="4"/><text class="t-xs t-mono t-ink" x="508" y="100" text-anchor="middle">s₁</text>
			<rect class="r-ctx" x="534" y="84" width="32" height="24" rx="4"/><text class="t-xs t-mono t-ink" x="550" y="100" text-anchor="middle">s₂</text>
			<rect class="r-ctx" x="576" y="84" width="32" height="24" rx="4"/><text class="t-xs t-mono t-ink" x="592" y="100" text-anchor="middle">s₃</text>
			<rect class="r-ctx" x="618" y="84" width="32" height="24" rx="4"/><text class="t-xs t-mono t-ink" x="634" y="100" text-anchor="middle">s₄</text>
			<path class="ln-exec" d="M508 110 C508 134 558 130 564 148"/>
			<path class="ln-exec" d="M550 110 C550 130 568 130 570 148"/>
			<path class="ln-soft dash" d="M592 110 C592 130 576 130 574 148"/>
			<path class="ln-soft dash" d="M634 110 C634 134 584 130 578 148"/>
			<rect class="r-exec" x="546" y="150" width="48" height="26" rx="5"/><text class="t-xs t-mono t-exec t-b" x="570" y="167" text-anchor="middle">y_t</text>
			<text class="t-xs t-m" x="570" y="198" text-anchor="middle">每步按需加权读取源端</text>
			<text class="t-xs t-m" x="570" y="216" text-anchor="middle">缓解单一瓶颈向量失真</text>
			<rect class="zone" x="690" y="42" width="206" height="192" rx="10"/>
			<text class="t-xs t-b t-model" x="793" y="64" text-anchor="middle">04 · 并行交互（Transformer）</text>
			<rect class="r-model" x="708" y="144" width="32" height="26" rx="4"/><text class="t-xs t-mono t-model" x="724" y="161" text-anchor="middle">x₁</text>
			<rect class="r-model" x="754" y="144" width="32" height="26" rx="4"/><text class="t-xs t-mono t-model" x="770" y="161" text-anchor="middle">x₂</text>
			<rect class="r-model" x="800" y="144" width="32" height="26" rx="4"/><text class="t-xs t-mono t-model" x="816" y="161" text-anchor="middle">x₃</text>
			<rect class="r-ok" x="846" y="144" width="32" height="26" rx="4"/><text class="t-xs t-mono t-ok" x="862" y="161" text-anchor="middle">x₄</text>
			<path class="ln-model" d="M724 142 Q793 74 862 142" marker-end="url(#nh-ah-mod)"/>
			<path class="ln-model" d="M770 142 Q816 96 862 142" marker-end="url(#nh-ah-mod)"/>
			<path class="ln-model" d="M816 142 Q839 116 862 142" marker-end="url(#nh-ah-mod)"/>
			<text class="t-xs t-m" x="793" y="198" text-anchor="middle">任意位置直连 · O(1) 路径</text>
			<text class="t-xs t-m" x="793" y="216" text-anchor="middle">整句并行训练 + 通用预训练</text>
			<rect class="r-ctx-hi" x="24" y="252" width="872" height="28" rx="6"/>
			<text class="t-xs t-ctx t-sb" x="40" y="270">表示演进：离散符号计数 ───→ 静态稠密词向量 ───→ 递归滚动隐状态 ───→ 上下文化词元表示（随语境动态改变）</text>
			<rect class="r-ok" x="24" y="288" width="872" height="28" rx="6"/>
			<text class="t-xs t-ok t-sb" x="40" y="306">计算特征：局部查表 O(1) ───→ 串行压缩 O(T) ───→ 源端软对齐读取 ───→ 并行矩阵乘 + O(T²) 密集交互</text>
		</svg>
	</div>
	<figcaption>示意：NLP 主干演化的每一步都在放松前一代对上下文读取或语义共享的约束，同时引入新的计算与内存权衡。</figcaption>
</figure>

---

## 计数与连续表示

早期统计语言模型用概率链式法则分解整句联合概率，再引入有限阶马尔可夫假设，把条件历史截断为最近 $n-1$ 个词元：

$$
P(w_1, \ldots, w_T) \approx \prod_{t=1}^{T} P(w_t \mid w_{t-n+1:t-1})
$$

N-gram 模型的优势在于概率估计直接来自语料计数、误差可解释、推理仅需查表；其根本瓶颈也源于离散独立计数。假设词表规模 $|\mathcal{V}| = 50\,000$，仅 3-gram 的潜在词组合数就高达 $50\,000^3 = 1.25 \times 10^{14}$，绝大多数合法句子在训练语料中从未出现过，必须依赖平滑与逐级回退。更关键的是，离散符号之间毫无几何关联——模型见过「黑猫在睡觉」，却无法将统计强度迁移到「白狗在睡觉」。

**神经概率语言模型（NPLM，Neural Probabilistic Language Model）** [1] 首次用连续词嵌入缓解了这一稀疏困局：先把窗口内的词元映射为低维实数向量，再拼接入共享前馈网络预测下一词。语义相近的词在向量空间里彼此靠近，天然共享平滑的概率曲面。

随后 **word2vec** [2][3] 将重心从完整的句子概率建模转向高效学习通用词表示。通过连续词袋（CBOW）、跳字模型（Skip-gram）配合负采样（Negative Sampling），在百亿级语料上快速塑形出蕴含语义与句法关系的词向量几何，确立了现代深度学习把离散 ID 映射为可微连续表示的嵌入层接口。然而静态词向量为词表中的每个词只分配**唯一固定向量**，无法随上下文切换语义：英文「bank」出现在河岸与银行两类语境下，查出的向量完全相同。

---

## 递归与门控状态

为了摆脱固定窗口长度限制，循环神经网络（RNN，Recurrent Neural Network）引入随时间步滚动更新的隐藏状态 $h_t \in \mathbb{R}^{d_h}$：

$$
h_t = f(x_t, h_{t-1})
$$

理论上，$h_t$ 可以吸收任意长度的历史输入 $x_{1:t}$。但实际训练中，早期词元的信息与梯度必须连续穿越 $t - 1$ 次相同的递归权重矩阵变换才能影响远端输出。如连乘雅可比矩阵的特征值持续偏离 $1$，反向梯度便沿时间轴指数级衰减或爆炸，使原始 RNN 极难稳定记住数十步之前的远程依赖。

**长短期记忆网络（LSTM，Long Short-Term Memory）**（由 Hochreiter 与 Schmidhuber 于 1997 年提出，现代工程中广泛采用的带遗忘门变体在系统综述 [4] 中给出了完整消融）在递归单元内增加了一条**可加性细胞状态通道** $c_t$，配合输入门、遗忘门与输出门动态调节记忆保留、写入与读出：

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t
$$

当遗忘门 $f_t \approx 1$ 时，梯度可以近乎无损地沿细胞状态长距离回传，显著改善了长序列训练稳定性。但无论是普通 RNN、LSTM 还是门控循环单元（GRU），第 $t$ 步的状态计算都严格依赖第 $t-1$ 步的结果，时间维上的串行依赖使现代 GPU 难以在同一条长序列内部大规模并行。

---

## 条件生成与对齐

机器翻译、摘要等输入与输出长度不相等的任务，由 **Seq2Seq（Sequence-to-Sequence）** [5] 架构统一抽象为编码器—解码器（Encoder-Decoder）条件生成模型：

$$
P(Y \mid X) = \prod_{t=1}^{m} P(y_t \mid y_{<t}, X)
$$

其中源序列 $X = (x_1, \ldots, x_T)$，目标序列 $Y = (y_1, \ldots, y_m)$。最初的 Seq2Seq 将整个变长源句压缩为编码器末步的**单个定长向量**再交给解码器展开。随着源句拉长，这个定长瓶颈向量被迫塞进过多细节，翻译质量在长句上急剧下滑。

**Bahdanau 注意力机制（Attention）** [6] 打破了「一次性压缩」的限制：编码器保留所有源端隐藏状态 $h_1, \ldots, h_T$，解码器在生成每个目标词 $y_t$ 时，用当前解码状态与全部源端状态动态计算软对齐权重 $\alpha_{tj}$，实时加权拼出该步专属的上下文向量 $c_t = \sum_{j=1}^{T} \alpha_{tj} h_j$。上下文读取从此由静态压缩升级为**按步动态寻址**。

---

## 自注意力与预训练

注意力最初是挂在循环网络主干上的辅助模块，直到 **Transformer** [7] 彻底移除循环与卷积结构，仅用**自注意力（Self-Attention）**、显式位置编码、残差连接、层归一化与逐位置前馈网络拼出完整序列主干。

这一重构带来了结构性的计算跃迁：序列中任意两个相距 $T$ 步的词元，不再需要经过 $O(T)$ 步串行递归传递，而是通过单层自注意力在 **$O(1)$ 步路径长度**内直接交换信息；训练阶段整段序列的所有位置可以同时送入矩阵乘法高度并行。相应地，标准密集自注意力把代价转移到了成对交互上——计算与原始分数矩阵随序列长度呈 $O(T^2)$ 增长，且需要显式位置编码（或因果掩码）来引入词序信息。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 258" role="img" aria-labelledby="nh-t-path nh-d-path">
			<title id="nh-t-path">循环网络串行传递与自注意力一步直连的路径长度对照</title>
			<desc id="nh-d-path">左右分栏对比从词元 w1 传递信息到远端词元 w5 的结构路径：左栏循环网络必须经过 h1 到 h5 连续四次串行状态压缩（最大路径长度 O(T)，梯度经多次乘法衰减且时间步不可并行）；右栏自注意力在单层内直接计算 q5 与 k1 的点积完成一步直连（最大路径长度 O(1)，所有位置并行计算，代价为 O(T^2) 两两成对交互）。</desc>
			<defs>
				<marker id="nh-ah-p-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nh-ah-p-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nh-ah-p-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="24" y="20" width="410" height="218" rx="10"/>
			<text class="t-kicker t-bd" x="44" y="44">RNN / LSTM · 串行路径长度 O(T)</text>
			<path class="ln-bd" d="M96 126 H122" marker-end="url(#nh-ah-p-bd)"/>
			<path class="ln-bd" d="M174 126 H200" marker-end="url(#nh-ah-p-bd)"/>
			<path class="ln-bd" d="M252 126 H278" marker-end="url(#nh-ah-p-bd)"/>
			<path class="ln-bd" d="M330 126 H356" marker-end="url(#nh-ah-p-bd)"/>
			<rect class="r-user" x="48" y="106" width="48" height="40" rx="6"/><text class="t-xs t-mono t-b t-user" x="72" y="130" text-anchor="middle">w₁</text>
			<rect class="tok-muted" x="126" y="106" width="48" height="40" rx="6"/><text class="t-xs t-mono t-m" x="150" y="130" text-anchor="middle">h₂</text>
			<rect class="tok-muted" x="204" y="106" width="48" height="40" rx="6"/><text class="t-xs t-mono t-m" x="228" y="130" text-anchor="middle">h₃</text>
			<rect class="tok-muted" x="282" y="106" width="48" height="40" rx="6"/><text class="t-xs t-mono t-m" x="306" y="130" text-anchor="middle">h₄</text>
			<rect class="r-bd" x="360" y="106" width="48" height="40" rx="6"/><text class="t-xs t-mono t-b t-bd" x="384" y="130" text-anchor="middle">w₅</text>
			<text class="t-xs t-bd t-sb" x="228" y="88" text-anchor="middle">必须串行穿越 4 次状态覆盖与梯度连乘</text>
			<text class="t-xs t-m" x="228" y="186" text-anchor="middle">单步状态显存 O(1) · 训练时间维串行</text>
			<text class="t-xs t-m" x="228" y="206" text-anchor="middle">长距依赖衰减快，硬件利用率受限</text>
			<rect class="zone" x="466" y="20" width="410" height="218" rx="10"/>
			<text class="t-kicker t-ok" x="486" y="44">SELF-ATTENTION · 任意两点直连 O(1)</text>
			<path class="ln-ok" d="M514 114 C514 60 826 60 826 114" marker-end="url(#nh-ah-p-ok)"/>
			<path class="ln-soft dash" d="M592 114 C592 82 820 82 820 114"/>
			<path class="ln-soft dash" d="M670 114 C670 94 814 94 814 114"/>
			<path class="ln-soft dash" d="M748 114 C748 104 808 104 808 114"/>
			<rect class="r-user" x="490" y="118" width="48" height="40" rx="6"/><text class="t-xs t-mono t-b t-user" x="514" y="142" text-anchor="middle">w₁</text>
			<rect class="r-ctx" x="568" y="118" width="48" height="40" rx="6"/><text class="t-xs t-mono t-ctx" x="592" y="142" text-anchor="middle">w₂</text>
			<rect class="r-ctx" x="646" y="118" width="48" height="40" rx="6"/><text class="t-xs t-mono t-ctx" x="670" y="142" text-anchor="middle">w₃</text>
			<rect class="r-ctx" x="724" y="118" width="48" height="40" rx="6"/><text class="t-xs t-mono t-ctx" x="748" y="142" text-anchor="middle">w₄</text>
			<rect class="r-ok" x="802" y="118" width="48" height="40" rx="6"/><text class="t-xs t-mono t-b t-ok" x="826" y="142" text-anchor="middle">w₅</text>
			<text class="t-xs t-ok t-sb" x="670" y="64" text-anchor="middle">单步点积 q₅ · k₁ 直达（路径恒为 1 跳）</text>
			<text class="t-xs t-m" x="670" y="186" text-anchor="middle">训练整句全并行 · 推理保留历史 KV 状态</text>
			<text class="t-xs t-m" x="670" y="206" text-anchor="middle">代价：密集注意力交互呈 O(T²) 复杂度</text>
		</svg>
	</div>
	<figcaption>示意：自注意力把长距离信息传递从 O(T) 步串行压缩缩短为 O(1) 步直接寻址，但将复杂度转移至成对打分矩阵。</figcaption>
</figure>

在并行主干成熟之后，NLP 进入了**大规模预训练迁移**时代，Transformer 也按任务接口分化出三条主路线：

- **Encoder-only 双向编码**：以 **BERT** [8] 为代表，在海量文本上执行掩码语言建模，产出的上下文化表示让多义词随语境动态变化，下游只需接入轻量任务头微调；
- **Decoder-only 因果生成**：以 **GPT** 系列 [9][10] 为代表，用统一的下一词元预测目标持续放大数据与参数规模，将分类、翻译、代码编写与逻辑推理收拢进同一自然语言生成接口，并涌现出零样本与少样本上下文学习能力；
- **Encoder-decoder 条件变换**：保留源端双向编码与目标端因果生成，持续服务翻译、摘要等经典序列到序列任务。

当预训练模型接入外部向量检索、工具调用与持久化状态管理后，能力边界从单个静态网络进一步延伸为完整的智能系统。同时，早期范式并未彻底退出历史舞台：N-gram 依然是可解释、极低延迟的基线；状态空间与循环架构在端侧流式与超长线性复杂度场景重新焕发活力；轻量词向量仍广泛用于推荐与离散实体索引。

---

## 演进脉络与判读

技术演化不是简单的单向替代链，而是一系列**用新折中置换旧瓶颈**的过程。先按被松动的约束来梳理，更能看清不同工作的真实位置：

| 约束轴 | 既有瓶颈 | 后续改造 | 保留或新引入的代价 |
| --- | --- | --- | --- |
| 统计共享 | 离散上下文独立计数稀疏 | NPLM / word2vec 连续词向量 | 仍受固定窗口与静态多义限制 |
| 长程记忆 | 普通 RNN 梯度沿时间连乘衰减 | LSTM 可加细胞状态与门控 [4] | 时间步仍串行，单向量容量有限 |
| 条件读取 | Seq2Seq 源端压缩为单个定长向量 | Bahdanau 动态软对齐注意力 [6] | 每解码步需扫描全部源端状态 |
| 位置交互 | 循环链导致路径长达 $O(T)$ | Transformer 自注意力与位置编码 [7] | 密集两两打分产生 $O(T^2)$ 成本 |
| 迁移范式 | 每个下游任务从零训练独立模型 | 预训练加微调或提示适配 [8][9][10] | 预训练语料分布偏差波及所有下游 |
| 解码显存 | 标准多头为每个头独立保存 KV | 多查询与分组查询头共享 | 在显存带宽与表达容量之间折中 |
| 外部知识 | 仅依赖静态权重中的参数记忆 | 检索增强动态注入可更新文档 | 引入召回漏检、引用忠实度与权限边界 |

按逻辑线索梳理时，还需警惕**概念顺序不等于发表时间顺序**：例如 LSTM 初版发表于 1997 年，早于 2003 年的 NPLM [1]；先讲 NPLM 再讲 LSTM 是为了从「固定窗口」自然过渡到「变长状态」。同样，Bahdanau 注意力（2014 年预印本、2015 年 ICLR 正式发表）[6] 与 BERT（2018 年预印本、2019 年 NAACL 正式发表）[8] 在不同资料中常出现年份差，查证时应区分预印本日期与会议录用年份。

阅读经典论文与新架构主张时，可做一个反事实检验：如果一项工作同时扩大了参数量、清洗了更多训练数据并引入了新模块，端到端评测分数上升只证明**整套配方有效**；唯有控制变量后的消融实验，才能把增益归因到具体结构改动，且仍需结合任务类型、算力预算与随机波动范围共同判读。

---

## 参考文献

- [1] [Bengio et al. (2003) A Neural Probabilistic Language Model](https://jmlr.org/papers/v3/bengio03a.html)：提出连续词向量与神经概率语言模型，以分布式表示缓解离散计数稀疏性。
- [2] [Mikolov et al. (2013) Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)：提出 CBOW 与 Skip-gram 结构，展示大规模语料下的高效词向量学习。
- [3] [Mikolov et al. (2013) Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546)：引入负采样、高频词子采样与短语表示扩展。
- [4] [Greff et al. (2017) LSTM: A Search Space Odyssey](https://arxiv.org/abs/1503.04069)：系统梳理 Hochreiter 与 Schmidhuber 提出的 LSTM 及其遗忘门、耦合门等八种核心变体的消融分析。
- [5] [Sutskever, Vinyals & Le (2014) Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)：确立基于编码器—解码器的端到端变长条件序列生成范式。
- [6] [Bahdanau, Cho & Bengio (2015) Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)：提出解码期动态软对齐注意力机制，打破源端定长向量压缩瓶颈。
- [7] [Vaswani et al. (2017) Attention Is All You Need](https://arxiv.org/abs/1706.03762)：提出完全基于自注意力的并行序列架构 Transformer。
- [8] [Devlin et al. (2019) BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/)：以双向掩码语言建模确立上下文化表示与预训练—微调范式。
- [9] [Radford et al. (2018) Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)：提出基于 Decoder-only 因果语言模型的生成式预训练框架（GPT）。
- [10] [Brown et al. (2020) Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)：展示大规模因果语言模型在不更新参数条件下的上下文少样本迁移能力（GPT-3）。
