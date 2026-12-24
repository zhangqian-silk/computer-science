---
pageClass: cs-article
---

# Tokenization

Tokenizer 负责把原始字符串映射为有限词表中的离散编号序列（Token ID），并在生成阶段把编号还原为可读文本。它是模型对外暴露的正式协议层，而不是无关紧要的文本预处理步骤：词表映射、Unicode 正规化、特殊控制符号与对话模板只要有一项与训练权重错位，模型收到的就是另一套输入信号。

---

## 接口与编解码边界

设有限词表为 $\mathcal{V}$，其规模为 $|\mathcal{V}|$。一次完整的文本编码与解码可抽象为一对映射：

$$
\operatorname{encode} : \text{text} \rightarrow \mathcal{V}^{*},
\qquad
\operatorname{decode} : \mathcal{V}^{*} \rightarrow \text{text}
$$

其中 $\mathcal{V}^{*}$ 表示由词表元素组成的有限长度序列。工程实现中，$\operatorname{decode}(\operatorname{encode}(s))$ 未必与原始字符串 $s$ 逐字节相等。Unicode 正规化（如将全角字符或组合变音符折算为统一形式）、空白折叠、非法字节替换以及特殊符号剥离，都会改变往返结果。

线上系统必须守住五条接口不变量：

- **词表与权重绑定**：Tokenizer 制品、嵌入矩阵行索引与输出投影层词表顺序保持同一版本。
- **特殊符号语义固定**：`<BOS>`、`<EOS>`、`<PAD>`、`<UNK>` 与角色分隔符的 ID 和屏蔽规则在训练与推理两端完全一致。
- **正规化策略可追踪**：明确记录是否执行大小写折叠、NFKC 正规化或空白压缩，避免线上静默篡改代码与专有名词。
- **流式解码状态缓冲**：多字节 UTF-8 字符可能横跨多个连续 Token，增量输出时必须暂存未闭合的字节片段，防止向客户端推送乱码替换符。
- **按真实分词器计量**：上下文长度校验、计费与限流一律调用实际部署的 Tokenizer，不能按字符数或词数粗略估算。

---

## 四类子词切分机制

按整词构建词表会把低频词与形态变体拆成大量极少更新的独立参数行，遇到词表外词（OOV，Out-of-Vocabulary）只能统一折叠为 `<UNK>`；按单个字符切分虽然覆盖率高，却会大幅拉长序列，抬高注意力计算与显存开销。子词切分（Subword Tokenization）折中了两种极端：高频完整词保留单个编号，低频组合词拆为可复用的常见片段。

不同子词方法在「基础符号粒度、词表构造准则、推理编码算法」三个维度上存在本质差异：

| 方法 | 词表构造方向 | 训练选择准则 | 推理编码方式 | 典型边界 |
| --- | --- | --- | --- | --- |
| **BPE** [1] | 自底向上合并 | 反复合并语料中出现频率最高的相邻符号对 | 按训练记录的合并优先级表逐步重放 | 依赖预切分与基础字符表，罕见字符仍可能回退 `<UNK>` |
| **Byte-level BPE** [2] | 自底向上合并 | 以 256 个原始字节为基础表执行高频合并 | 先转 UTF-8 字节流再按合并优先级重放 | 彻底消除字符级 OOV，但非拉丁文字的字节展开偏长 |
| **WordPiece** [3][4] | 自底向上合并 | 按合并后对训练语料语言模型似然的增益选对 | 贪心最长前缀匹配，词内片段带 `##` 标记 | 推理不重放合并顺序，词内任一段失配则整词退回 `[UNK]` |
| **Unigram** [5] | 自顶向下删减 | 从大候选词表起步，按删词对语料对数似然的损失裁剪 | 动态规划（Viterbi）求负对数概率和最小的最优路径 | 天然支持多候选切分与训练期正则化采样 |

### BPE 与合并优先级

字节对编码（BPE，Byte Pair Encoding）最初用于数据压缩，后被引入神经机器翻译以缓解罕见词瓶颈 [1]。训练从基础符号集合出发，每轮统计语料中所有相邻符号对的加权频次，选出最高频对合并为新符号并写入有序合并表，直至词表达到目标规模。

以手工小语料为例（仅为机理演示，非线上词表）：假设语料仅包含出现 5 次的 `low` 与出现 2 次的 `lower`，初始按字符切分且不跨词合并：

| 迭代轮次 | 当前语料切分 | 加权相邻对频次 | 本轮决策 |
| --- | --- | --- | --- |
| 初始状态 | `l o w`（×5）；`l o w e r`（×2） | `(l, o)`: 7，`(o, w)`: 7，`(w, e)`: 2，`(e, r)`: 2 | 按平局规则合并 `l + o → lo` |
| 第 1 轮后 | `lo w`（×5）；`lo w e r`（×2） | `(lo, w)`: 7，`(w, e)`: 2，`(e, r)`: 2 | 合并 `lo + w → low` |
| 第 2 轮后 | `low`（×5）；`low e r`（×2） | `(low, e)`: 2，`(e, r)`: 2 | 达到预算停止 |

推理编码时，Tokenizer **绝不重新统计当前输入文本的词频**，而是严格按训练阶段固化的合并优先级表依次重放：对输入 `lower`，先应用优先级 1 的 `l + o → lo`，再应用优先级 2 的 `lo + w → low`，最终输出 `low | e | r`。合并轮次只是训练预算，分配给词条的整数 ID 也不携带任何语义远近关系。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="tok-t-bpe tok-d-bpe">
			<title id="tok-t-bpe">BPE 自底向上迭代合并与推理优先级重放示意</title>
			<desc id="tok-d-bpe">左侧三行自上而下展示手工语料 low（5次）与 lower（2次）的 BPE 合并过程：初始按单字符切分，第 1 轮高亮最高频对 l 与 o 合并为 lo，第 2 轮将 lo 与 w 合并为 low；右侧展示训练固化的有序合并优先级表以及推理阶段编码 lower 时按规则序号依次重放得到 low、e、r 的路径。</desc>
			<defs>
				<marker id="tok-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tok-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tok-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">TRAINING · 语料加权相邻对迭代合并（手工算例）</text>
			<text class="t-kicker t-model" x="592" y="28">MERGE TABLE · 推理按优先级重放</text>
			<line class="ln-soft dash" x1="564" y1="20" x2="564" y2="338"/>
			<path class="ln-exec" d="M472 78 H588" marker-end="url(#tok-ah-ex)"/>
			<path class="ln-exec" d="M472 178 H588" marker-end="url(#tok-ah-ex)"/>
			<path class="ln" d="M268 106 V136" marker-end="url(#tok-ah)"/>
			<path class="ln" d="M268 206 V236" marker-end="url(#tok-ah)"/>
			<path class="ln-ok" d="M744 198 V238" marker-end="url(#tok-ah-ok)"/>
			<text class="t-xs t-b t-ink" x="24" y="54">Step 0 · 字符基表</text>
			<text class="t-xs t-m" x="150" y="54">freq(l,o)=7  freq(o,w)=7  freq(w,e)=2</text>
			<rect class="tok-exec" x="24" y="64" width="38" height="32" rx="4"/><text class="t-s t-mono t-b t-exec" x="43" y="85" text-anchor="middle">l</text>
			<rect class="tok-exec" x="66" y="64" width="38" height="32" rx="4"/><text class="t-s t-mono t-b t-exec" x="85" y="85" text-anchor="middle">o</text>
			<rect class="tok" x="108" y="64" width="38" height="32" rx="4"/><text class="t-s t-mono t-ink" x="127" y="85" text-anchor="middle">w</text>
			<text class="t-xs t-m" x="154" y="84">×5</text>
			<rect class="tok-exec" x="206" y="64" width="38" height="32" rx="4"/><text class="t-s t-mono t-b t-exec" x="225" y="85" text-anchor="middle">l</text>
			<rect class="tok-exec" x="248" y="64" width="38" height="32" rx="4"/><text class="t-s t-mono t-b t-exec" x="267" y="85" text-anchor="middle">o</text>
			<rect class="tok" x="290" y="64" width="38" height="32" rx="4"/><text class="t-s t-mono t-ink" x="309" y="85" text-anchor="middle">w</text>
			<rect class="tok" x="332" y="64" width="38" height="32" rx="4"/><text class="t-s t-mono t-ink" x="351" y="85" text-anchor="middle">e</text>
			<rect class="tok" x="374" y="64" width="38" height="32" rx="4"/><text class="t-s t-mono t-ink" x="393" y="85" text-anchor="middle">r</text>
			<text class="t-xs t-m" x="422" y="84">×2</text>
			<text class="t-xs t-exec" x="528" y="70" text-anchor="middle">写入 #1</text>
			<text class="t-xs t-b t-ink" x="24" y="154">Step 1 · 合并 l + o</text>
			<text class="t-xs t-m" x="150" y="154">freq(lo,w)=7  freq(w,e)=2  freq(e,r)=2</text>
			<rect class="tok-exec" x="24" y="164" width="62" height="32" rx="4"/><text class="t-s t-mono t-b t-exec" x="55" y="185" text-anchor="middle">lo</text>
			<rect class="tok-exec" x="90" y="164" width="38" height="32" rx="4"/><text class="t-s t-mono t-b t-exec" x="109" y="185" text-anchor="middle">w</text>
			<text class="t-xs t-m" x="138" y="184">×5</text>
			<rect class="tok-exec" x="206" y="164" width="62" height="32" rx="4"/><text class="t-s t-mono t-b t-exec" x="237" y="185" text-anchor="middle">lo</text>
			<rect class="tok-exec" x="272" y="164" width="38" height="32" rx="4"/><text class="t-s t-mono t-b t-exec" x="291" y="185" text-anchor="middle">w</text>
			<rect class="tok" x="314" y="164" width="38" height="32" rx="4"/><text class="t-s t-mono t-ink" x="333" y="185" text-anchor="middle">e</text>
			<rect class="tok" x="356" y="164" width="38" height="32" rx="4"/><text class="t-s t-mono t-ink" x="375" y="185" text-anchor="middle">r</text>
			<text class="t-xs t-m" x="404" y="184">×2</text>
			<text class="t-xs t-exec" x="528" y="170" text-anchor="middle">写入 #2</text>
			<text class="t-xs t-b t-ok" x="24" y="254">Step 2 · 合并 lo + w（达到词表预算）</text>
			<rect class="tok-ok" x="24" y="264" width="84" height="32" rx="4"/><text class="t-s t-mono t-b t-ok" x="66" y="285" text-anchor="middle">low</text>
			<text class="t-xs t-m" x="118" y="284">×5</text>
			<rect class="tok-ok" x="206" y="264" width="84" height="32" rx="4"/><text class="t-s t-mono t-b t-ok" x="248" y="285" text-anchor="middle">low</text>
			<rect class="tok" x="294" y="264" width="38" height="32" rx="4"/><text class="t-s t-mono t-ink" x="313" y="285" text-anchor="middle">e</text>
			<rect class="tok" x="336" y="264" width="38" height="32" rx="4"/><text class="t-s t-mono t-ink" x="355" y="285" text-anchor="middle">r</text>
			<text class="t-xs t-m" x="384" y="284">×2</text>
			<text class="t-xs t-m" x="24" y="324">序列总长由 25 压缩至 11 个子词，相邻对频次表随每次合并动态重算</text>
			<rect class="r-model" x="592" y="54" width="304" height="142" rx="9"/>
			<text class="t-s t-b t-model" x="612" y="78">固化合并规则表（按序生效）</text>
			<rect class="card" x="612" y="92" width="264" height="38" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="628" y="115">rank 1 :</text>
			<text class="t-xs t-mono t-exec t-b" x="706" y="115">l + o  →  lo</text>
			<rect class="card" x="612" y="140" width="264" height="38" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="628" y="163">rank 2 :</text>
			<text class="t-xs t-mono t-exec t-b" x="706" y="163">lo + w  →  low</text>
			<rect class="r-ok" x="592" y="242" width="304" height="86" rx="9"/>
			<text class="t-xs t-b t-ok" x="612" y="264">推理输入 "lower" → 按 rank 顺序重放</text>
			<rect class="tok-ok" x="612" y="276" width="84" height="34" rx="4"/><text class="t-s t-mono t-b t-ok" x="654" y="298" text-anchor="middle">low</text>
			<rect class="tok" x="704" y="276" width="44" height="34" rx="4"/><text class="t-s t-mono t-ink" x="726" y="298" text-anchor="middle">e</text>
			<rect class="tok" x="756" y="276" width="44" height="34" rx="4"/><text class="t-s t-mono t-ink" x="778" y="298" text-anchor="middle">r</text>
			<text class="t-xs t-m" x="812" y="298">3 tokens</text>
		</svg>
	</div>
	<figcaption>示意：BPE 训练按加权频次自底向上构建有序合并规则表；推理阶段不再统计输入词频，只按固定 rank 顺序重放合并规则。</figcaption>
</figure>

### Byte-level BPE

以 Unicode 字符作为基础字母表时，要覆盖全部多语言文字、符号与表情，基础表本身就会膨胀到十余万项，仍难以穷尽生僻字符。GPT-2 引入的 Byte-level BPE 直接以 256 个原始字节作为基础词表，先将任意字符串编码为 UTF-8 字节流，再在字节序列上学习合并规则 [2]。

这一设计带来两项直接后果：

- **消除普通文本的字符级 OOV**：任意合法 UTF-8 字符串都能在 256 个基础字节内无损表示，不需要为生僻字或新表情回退 `<UNK>`。
- **多字节字符的切分碎片化**：ASCII 字母只占 1 字节，常见汉字和表情分别占 3 到 4 字节；若某罕见汉字未能在高频合并中合成完整词条，就会被拆成 2 到 3 个不构成合法 Unicode 字符的半字节 Token。这类 Token 单独解码时无法渲染，必须在流式解码器中跨步拼接。

为防止无意义地跨标点或跨数字边界乱合并（如把 `dog.`、`dog!`、`dog?` 分别学成不同词条），Byte-level BPE 通常配合基于正则表达式的预切分器，先将字母、数字与空白切隔开再执行字节合并 [2]。

### WordPiece 与最长匹配

WordPiece 同样自底向上扩充词表，但其训练选择准则不是单纯的原始共现频次，而是考察合并相邻符号 $(a, b)$ 为 $ab$ 后，对训练语料一元语言模型对数似然的提升幅度 [3]：

$$
\operatorname{score}(a, b) = \frac{C(ab)}{C(a)\,C(b)}
$$

其中 $C(ab)$ 为相邻符号对的出现次数，$C(a)$ 与 $C(b)$ 分别为两个符号的独立频次。相比纯频次统计，分母项惩罚了「本身极高频、只是偶然挨在一起」的组合，优先把内部粘性强的词根和词缀合成一个词条。

**训练准则与推理编码必须分开理解。** BERT 采用的 WordPiece 编码器在推理阶段不保存合并优先级表，只保留最终词表，对每个预切分后的词从左到右执行贪心最长前缀匹配，词内续接片段以 `##` 标识 [4]。例如词表包含 `play`、`##ing`、`p`、`##lay` 时，`playing` 从词首优先匹配最长合法前缀 `play`，剩余部分匹配 `##ing`；一旦某个位置找不到匹配子串，经典 BERT 实现会把整词整体判为 `[UNK]`，不会自动回退到字节。

### Unigram 与切分采样

Unigram 分词模型反其道而行之：先构建一个远大于目标规模的初始候选词表，再反复估算删除每个候选词条对语料对数似然造成的损失，按比例丢弃损失最小的词条，同时保留所有基础单字符以保证覆盖 [5]。

给定待编码字符串 $s$，记 $\mathcal{S}(s)$ 为所有能无损拼接回 $s$ 的合法词元序列集合。Unigram 假设词元之间条件独立，候选切分 $(u_1, \ldots, u_m) \in \mathcal{S}(s)$ 的联合概率为各词元概率的乘积：

$$
P(u_1, \ldots, u_m) = \prod_{i=1}^{m} p(u_i),
\qquad
\sum_{u \in \mathcal{V}} p(u) = 1
$$

确定性推理选择联合概率最高、即负对数代价最小的切分路径：

$$
\hat{u} = \arg\min_{(u_1, \ldots, u_m) \in \mathcal{S}(s)} \sum_{i=1}^{m} -\log p(u_i)
$$

将字符边界视作有向无环图的顶点、合法词元视作跨字符的有向边、边权记为 $-\log p(u)$，该最优化问题等价于起点到终点的最短路径，可通过 Viterbi 动态规划在线性时间内求得全局最优解。以字符串 `ab` 为例，设 $p(\text{ab}) = 0.2$、$p(\text{a}) = p(\text{b}) = 0.3$，则单块切分的概率为 $0.2$（代价 $-\log 0.2 \approx 1.609$），两块切分的概率为 $0.3 \times 0.3 = 0.09$（代价 $-\log 0.09 \approx 2.408$），算法因此选中 `ab`——依据是概率代价更低，而不是机械的「最长优先」。

由于每条输入都维护完整的候选概率分布，训练期可以按分布随机采样次优切分（Subword Regularization），让同一语义片段以多种切分形态进入模型，从而提升对拼写噪音与切分边界的鲁棒性 [5]。

---

## 框架边界与词表权衡

### SentencePiece 定位

工程讨论中常把 Byte-level、SentencePiece 与 BPE、Unigram 混在同一层级并列，导致概念混淆。三者实际上属于彼此正交的三个设计轴 [6]：

- **基础符号层**：选择 Unicode 字符还是 UTF-8 原始字节（以及是否启用字节回退）。
- **词表学习算法层**：决定如何构造和切分子词，主要是 BPE 或 Unigram。
- **输入预处理与框架层**：决定是否依赖语言特定的空格预切分。SentencePiece 将整句视作包含空格在内的原始 Unicode 字符流，用专用转义符 `▁`（U+2581）显式编码空白，使中、日、泰等无空格分隔语言也能实现可逆编码 [6]。

SentencePiece 是端到端的语言无关分词框架，内部同时支持 BPE 与 Unigram 两种算法，并不构成第三种互斥切分算法。

### 词表规模权衡

词表规模 $|\mathcal{V}|$ 直接耦合模型参数量、输入序列长度与计算分布。设模型隐藏维度为 $d$，输入嵌入矩阵 $E \in \mathbb{R}^{|\mathcal{V}| \times d}$ 占用 $|\mathcal{V}| d$ 个参数；若输出分类头不与输入共享权重，词表相关参数总量翻倍为：

$$
N_{\text{vocab}} =
\begin{cases}
|\mathcal{V}| d, & \text{输入输出权重共享} \\
2 |\mathcal{V}| d, & \text{输入输出权重独立}
\end{cases}
$$

以 $d = 4\,096$、BF16（2 字节）存储且权重独立为例：当 $|\mathcal{V}|$ 从 $32\,000$ 扩充到 $128\,000$ 时，仅嵌入层与输出头参数就从约 2.62 亿增至 10.49 亿（显存增加约 1.57 GB），且每生成 1 个 Token 所需的输出头矩阵乘与全词表 Softmax 同步扩大 4 倍。反过来，扩大词表可把同一段文本（尤其是中文、代码与多语言语料）压缩为更短的序列长度 $T$，直接削减 $O(T^2)$ 的注意力计算与线性增长的 KV Cache 显存。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 278" role="img" aria-labelledby="tok-t-vocab tok-d-vocab">
			<title id="tok-t-vocab">小词表与大词表在参数矩阵规模与序列长度上的双向权衡</title>
			<desc id="tok-d-vocab">上下两条对齐轨道分别展示小词表（如 32k）与大词表（如 128k）的代价迁移：上方小词表嵌入与输出头矩阵较矮，但同一段中英混合文本被切成 9 个零碎子词，拉长序列长度并加重注意力与 KV 显存负担；下方大词表显著增高嵌入与输出投影矩阵并带来尾部长尾词训练不足风险，但同一文本被压缩至 4 个紧凑子词并释放大量上下文余量。</desc>
			<defs>
				<marker id="tok-v-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">SMALL VOCAB · 如 |V| = 32k（轻词表矩阵 · 长序列开销）</text>
			<rect class="r-ctx" x="24" y="42" width="136" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="92" y="61" text-anchor="middle">嵌入 &amp; 输出矩阵</text>
			<text class="t-xs t-mono t-m" x="92" y="77" text-anchor="middle">32k × d · 较轻</text>
			<path class="ln" d="M164 64 H206" marker-end="url(#tok-v-ah)"/>
			<rect class="tok-bd" x="212" y="46" width="52" height="36" rx="4"/><text class="t-xs t-mono t-bd" x="238" y="68" text-anchor="middle">b₀</text>
			<rect class="tok-bd" x="268" y="46" width="52" height="36" rx="4"/><text class="t-xs t-mono t-bd" x="294" y="68" text-anchor="middle">b₁</text>
			<rect class="tok-bd" x="324" y="46" width="52" height="36" rx="4"/><text class="t-xs t-mono t-bd" x="350" y="68" text-anchor="middle">b₂</text>
			<rect class="tok" x="380" y="46" width="52" height="36" rx="4"/><text class="t-xs t-mono t-ink" x="406" y="68" text-anchor="middle">to</text>
			<rect class="tok" x="436" y="46" width="52" height="36" rx="4"/><text class="t-xs t-mono t-ink" x="462" y="68" text-anchor="middle">ken</text>
			<rect class="tok" x="492" y="46" width="52" height="36" rx="4"/><text class="t-xs t-mono t-ink" x="518" y="68" text-anchor="middle">iz</text>
			<rect class="tok" x="548" y="46" width="52" height="36" rx="4"/><text class="t-xs t-mono t-ink" x="574" y="68" text-anchor="middle">er</text>
			<rect class="tok-bd" x="604" y="46" width="52" height="36" rx="4"/><text class="t-xs t-mono t-bd" x="630" y="68" text-anchor="middle">b₃</text>
			<rect class="tok-bd" x="660" y="46" width="52" height="36" rx="4"/><text class="t-xs t-mono t-bd" x="686" y="68" text-anchor="middle">b₄</text>
			<text class="t-xs t-b t-bd" x="728" y="60">T = 9 · 序列长</text>
			<text class="t-xs t-m" x="728" y="77">Attention / KV 膨胀</text>
			<line class="ln-soft dash" x1="24" y1="112" x2="876" y2="112"/>
			<text class="t-kicker t-model" x="24" y="138">LARGE VOCAB · 如 |V| = 128k（重词表矩阵 · 短序列压缩）</text>
			<rect class="r-model" x="24" y="152" width="136" height="98" rx="6"/>
			<text class="t-xs t-b t-model" x="92" y="182" text-anchor="middle">嵌入 &amp; 输出矩阵</text>
			<text class="t-xs t-mono t-m" x="92" y="200" text-anchor="middle">128k × d · ×4</text>
			<text class="t-xs t-wn" x="92" y="220" text-anchor="middle">长尾词训练稀疏</text>
			<text class="t-xs t-m" x="92" y="236" text-anchor="middle">Softmax 代价抬升</text>
			<path class="ln" d="M164 198 H206" marker-end="url(#tok-v-ah)"/>
			<rect class="tok-ok" x="212" y="180" width="96" height="36" rx="4"/><text class="t-xs t-b t-ok" x="260" y="202" text-anchor="middle">中文整词</text>
			<rect class="tok-ok" x="314" y="180" width="112" height="36" rx="4"/><text class="t-xs t-mono t-b t-ok" x="370" y="202" text-anchor="middle">tokenizer</text>
			<rect class="tok-ok" x="432" y="180" width="84" height="36" rx="4"/><text class="t-xs t-b t-ok" x="474" y="202" text-anchor="middle">压缩</text>
			<rect class="r-ok dash" x="524" y="180" width="188" height="36" rx="4"/><text class="t-xs t-ok" x="618" y="202" text-anchor="middle">省出的上下文与 KV 余量</text>
			<text class="t-xs t-b t-ok" x="728" y="194">T = 3 · 序列短</text>
			<text class="t-xs t-m" x="728" y="211">多语言吞吐更高</text>
		</svg>
	</div>
	<figcaption>示意：扩大词表把计算压力从序列长度端（注意力与 KV 显存）转移到词表端（嵌入参数、输出头投影与长尾词稀疏更新）。</figcaption>
</figure>

词表选择不能只追求最低压缩比。如果词表盲目做大而训练语料配比不足，大量长尾词条在整个预训练周期里只被更新极少次数，推理时极易出现退化输出。此外，不同 Tokenizer 的切分单位不同，**同一段文本在两个模型上的每 Token 平均负对数似然（NLL）或困惑度（PPL）不能直接横向比较**；跨模型对比必须折算到相同的字节或字符基线（如每字节比特数 BPB）。

---

## 特殊符号与开销

对话模型在编码阶段会先通过对话模板（Chat Template）将系统指令、用户输入与助手回复包装成带控制符号的序列，例如：

```text
<system>...</system><user>...</user><assistant>
```

这些角色边界符与终止符同样占据词表中的专属编号。一旦推理端模板与训练期约定不符（例如漏掉终止符或误把普通文本拼成控制符号），模型可能续写用户角色或无法按时停止生成。生产发布时必须把模型权重、词表文件与对话模板绑定为不可拆分的同一版本制品。

在系统层面，Tokenization 通常运行在 CPU 上，高并发短请求场景下容易成为请求前置瓶颈。工程优化与容量治理需同时关注四点：

- **批处理与填充策略**：离线训练常把多条样本拼接或补齐 `<PAD>` 并配合注意力掩码屏蔽无效位置；在线推理引擎则普遍维护变长序列（Ragged Batching），消除对填充位的无效算力消耗。
- **跨语言吞吐差异**：中文、代码、长数字串与 JSON 结构的压缩比差异显著，同样 1 KB 的文本在不同语种下的 Token 数可能相差数倍，直接改变单次请求的显存占用与响应时间。
- **前端 CPU 与并发隔离**：纯 Python 实现受全局解释器锁（GIL）制约，高并发服务通常采用 Rust 或 C++ 编写的原生分词内核，并在进入 GPU 调度队列前完成超长请求截断或拒绝。
- **多维限流口径**：网关限流不能仅按每秒 HTTP 请求数（QPS）计数，需同时约束输入 Token 数、最大输出预算与在途 KV 缓存容量。

---

## 参考文献

- [1] [Sennrich et al. (2016) · Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/)：首次将 BPE 引入神经机器翻译以解决罕见词与开放词表切分问题。
- [2] [Radford et al. (2019) · Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)：GPT-2 提出的 Byte-level BPE 设计，以 256 字节为基础词表并配合正则预切分消除字符级 OOV。
- [3] [Wu et al. (2016) · Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144)：系统阐述 WordPiece 基于语料语言模型似然增益的词表构造机制。
- [4] [Devlin et al. (2019) · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/)：采用 `##` 续接标记与贪心最长前缀匹配的 WordPiece 编码规范。
- [5] [Kudo (2018) · Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://aclanthology.org/P18-1007/)：提出 Unigram 语言模型分词、自顶向下词表裁剪及多候选切分正则化采样。
- [6] [Kudo & Richardson (2018) · SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing](https://aclanthology.org/D18-2012/)：阐述无空格依赖的原始流分词框架与 BPE、Unigram 算法的解耦关系。
