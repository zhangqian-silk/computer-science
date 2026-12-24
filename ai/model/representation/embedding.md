---
pageClass: cs-article
---

# Embedding

Embedding 是把离散对象、局部信号或完整序列映射为低维稠密向量的表示接口 [1]。离散词元与商品编号通常通过索引参数矩阵完成查表，连续图像块经线性投影进入向量空间，整段文本则经由深度编码器聚合成单个句向量。向量维度相同并不代表处于可比较的语义空间——只有由同一目标联合约束、且度量口径一致的向量，几何关系才有实际意义。

---

## 查表与稀疏梯度

设离散对象集合（词表或 ID 集合）为 $\mathcal{V}$，其大小为 $|\mathcal{V}|$。对象 $i \in \{0, \ldots, |\mathcal{V}| - 1\}$ 的独热向量（One-hot Vector）$e_i \in \mathbb{R}^{|\mathcal{V}|}$ 仅在第 $i$ 维取 1、其余维全为 0。可训练的嵌入矩阵记为 $E \in \mathbb{R}^{|\mathcal{V}| \times d}$，其中 $d$ 为向量维度且通常满足 $d \ll |\mathcal{V}|$。对象 $i$ 的列向量表示为：

$$
v_i = E[i]^\top = E^\top e_i
$$

工程实现不会显式构造庞大的独热向量做矩阵乘法，而是直接按离散索引读取矩阵的第 $i$ 行，把时间复杂度从 $O(|\mathcal{V}| d)$ 降为 $O(d)$ 的内存访存。

以小规模矩阵为例：设 $|\mathcal{V}| = 4$、$d = 2$，嵌入矩阵与输入索引序列 $(2, 0, 2)$ 对应的前向查表结果为：

$$
E =
\begin{bmatrix}
1.0 & 0.0 \\
0.2 & 0.8 \\
-0.5 & 0.4 \\
0.7 & -0.1
\end{bmatrix},
\qquad
X = E[[2, 0, 2]] =
\begin{bmatrix}
-0.5 & 0.4 \\
1.0 & 0.0 \\
-0.5 & 0.4
\end{bmatrix}
$$

反向传播时，上游损失 $\mathcal{L}$ 对输出行 $X[0], X[1], X[2]$ 的梯度分别为 $g_0, g_1, g_2$。由于索引 2 在序列中出现了两次，两处梯度会累加写回同一参数行 $E[2]$，索引 0 接收 $g_1$，而本批次未访问的行 $E[1]$ 与 $E[3]$ 收到零查表梯度：

$$
\frac{\partial \mathcal{L}}{\partial E[2]} = g_0 + g_2,
\qquad
\frac{\partial \mathcal{L}}{\partial E[0]} = g_1,
\qquad
\frac{\partial \mathcal{L}}{\partial E[1]} = \frac{\partial \mathcal{L}}{\partial E[3]} = 0
$$

这一稀疏行更新特性只描述查表前向路径本身的直接梯度。若模型采用输入嵌入与输出分类头权重共享，输出层的全词表 Softmax 仍会给未在输入出现的行回传梯度；此外，解耦权重衰减（Weight Decay）与自适应优化器的动量历史也会更新未查到的参数行。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 314" role="img" aria-labelledby="emb-t-lookup emb-d-lookup">
			<title id="emb-t-lookup">Embedding 离散索引查表前向读取与反向稀疏梯度累加示意</title>
			<desc id="emb-d-lookup">左侧输入离散序列 (2, 0, 2)，实线指向中间 4×2 嵌入矩阵 E 的第 2 行与第 0 行并读出右侧 3×2 序列张量 X，未访问的第 1 行与第 3 行保持置灰；下方虚线回传路径展示位置 0 与位置 2 的上游梯度 g0 与 g2 叠加写回 E[2]，直观呈现嵌入层的稀疏行更新机制。</desc>
			<defs>
				<marker id="emb-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="emb-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="emb-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="28">INPUT IDs · 离散序列</text>
			<text class="t-kicker t-ctx" x="272" y="28">EMBEDDING TABLE E ∈ R^(4×2)</text>
			<text class="t-kicker t-model" x="644" y="28">OUTPUT X ∈ R^(3×2)</text>
			<path class="ln-ctx" d="M168 78 C214 78 214 146 268 146" marker-end="url(#emb-ah-ctx)"/>
			<path class="ln" d="M168 128 C214 128 214 66 268 66" marker-end="url(#emb-ah)"/>
			<path class="ln-ctx" d="M168 178 C214 178 214 156 268 156" marker-end="url(#emb-ah-ctx)"/>
			<path class="ln-ctx" d="M518 146 C576 146 576 78 638 78" marker-end="url(#emb-ah-ctx)"/>
			<path class="ln" d="M518 66 C576 66 576 128 638 128" marker-end="url(#emb-ah)"/>
			<path class="ln-ctx" d="M518 156 C576 156 576 178 638 178" marker-end="url(#emb-ah-ctx)"/>
			<path class="ln-exec dash" d="M756 202 V276 H392 V174" marker-end="url(#emb-ah-ex)"/>
			<rect class="r-user" x="24" y="60" width="142" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-user" x="95" y="83" text-anchor="middle">pos 0 : id = 2</text>
			<rect class="r-user" x="24" y="110" width="142" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-user" x="95" y="133" text-anchor="middle">pos 1 : id = 0</text>
			<rect class="r-user" x="24" y="160" width="142" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-user" x="95" y="183" text-anchor="middle">pos 2 : id = 2</text>
			<rect class="r-ctx" x="272" y="48" width="244" height="36" rx="5"/>
			<text class="t-xs t-mono t-b t-ink" x="288" y="71">E[0]</text>
			<text class="t-xs t-mono t-ctx" x="498" y="71" text-anchor="end">[ 1.0,  0.0 ]</text>
			<rect class="tok-muted" x="272" y="90" width="244" height="36" rx="5"/>
			<text class="t-xs t-mono t-m" x="288" y="113">E[1]  未访问</text>
			<text class="t-xs t-mono t-m" x="498" y="113" text-anchor="end">[ 0.2,  0.8 ]</text>
			<rect class="r-ctx-hi" x="272" y="132" width="244" height="38" rx="5"/>
			<text class="t-xs t-mono t-b t-ctx" x="288" y="156">E[2]  命中 ×2</text>
			<text class="t-xs t-mono t-b t-ctx" x="498" y="156" text-anchor="end">[-0.5,  0.4 ]</text>
			<rect class="tok-muted" x="272" y="176" width="244" height="36" rx="5"/>
			<text class="t-xs t-mono t-m" x="288" y="199">E[3]  未访问</text>
			<text class="t-xs t-mono t-m" x="498" y="199" text-anchor="end">[ 0.7, -0.1 ]</text>
			<rect class="r-model" x="644" y="60" width="224" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-model" x="660" y="83">X[0]</text>
			<text class="t-xs t-mono t-ink" x="852" y="83" text-anchor="end">[-0.5,  0.4 ]  ← g₀</text>
			<rect class="r-ctx" x="644" y="110" width="224" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="660" y="133">X[1]</text>
			<text class="t-xs t-mono t-ink" x="852" y="133" text-anchor="end">[ 1.0,  0.0 ]  ← g₁</text>
			<rect class="r-model" x="644" y="160" width="224" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-model" x="660" y="183">X[2]</text>
			<text class="t-xs t-mono t-ink" x="852" y="183" text-anchor="end">[-0.5,  0.4 ]  ← g₂</text>
			<rect class="lbl-chip" x="476" y="262" width="220" height="28" rx="6"/>
			<text class="t-xs t-mono t-b t-exec" x="586" y="280" text-anchor="middle">∂L/∂E[2] = g₀ + g₂（累加更新）</text>
		</svg>
	</div>
	<figcaption>示意：前向按 ID 稀疏读取矩阵行，反向将同一 ID 在多处位置收到的上游梯度累加回对应参数行，未命中行无直接查表梯度。</figcaption>
</figure>

---

## 训练信号与几何

离散编号本身不带任何拓扑顺序：ID 为 5 与 6 的两个对象，并不比 ID 为 5 与 100 更接近。若同步置换词表编号、嵌入矩阵行与输出分类头行，网络表达的函数完全不变。

查表只提供了连续可微的参数接口，向量空间中的邻近关系完全由下游任务梯度塑形而成。设嵌入向量经后续网络 $f_\theta$ 产出预测 $\hat{y} = f_\theta(E[i])$，以学习率 $\eta$ 执行梯度下降：

$$
E[i] \leftarrow E[i] - \eta \frac{\partial \mathcal{L}}{\partial E[i]}
$$

当两个对象反复在相似语境中出现、承担相近预测职责或与同一组正样本配对时，它们的参数行会持续收到方向接近的梯度推动，久而久之在空间中聚拢。因此，**向量之间的「相似」并不等价于日常语境里的词义相近，而是服从训练目标所定义的任务等价性**：

| 训练目标 | 梯度拉近的对象 | 适配的下游读取场景 |
| --- | --- | --- |
| 局部上下文预测 [2] | 共享相似邻近搭配的词（含同义与反义搭配词） | 静态词向量近邻、领域词表聚类 |
| 下一 Token 预测 [1] | 导向相同后续分布的上下文前缀 | 生成式语言模型内部状态 |
| 对比学习 | 人工标注或构造的正样本对 | 语义检索、召回匹配与去重 |
| 监督分类损失 | 支持同一类别决策边界的输入 | 特定判别或路由分类任务 |

---

## 几何度量与边界

向量空间里的距离与相似度只是读出函数，常用的三种度量对「方向」与「模长」的敏感度截然不同：

$$
\operatorname{cos}(u, v) = \frac{u^\top v}{\|u\|_2 \|v\|_2},
\qquad
s_{\text{dot}}(u, v) = u^\top v = \|u\|_2 \|v\|_2 \cos\theta
$$

$$
\|u - v\|_2^2 = \|u\|_2^2 + \|v\|_2^2 - 2 u^\top v
$$

其中 $\theta$ 为非零向量 $u, v \in \mathbb{R}^d$ 之间的夹角。当且仅当所有向量完成 $L_2$ 归一化（即 $\|u\|_2 = \|v\|_2 = 1$）时，三者在排序意义上严格等价：

$$
\|u - v\|_2^2 = 2 - 2 u^\top v = 2\bigl(1 - \operatorname{cos}(u, v)\bigr)
$$

一旦未归一化，三种度量会给出完全不同的近邻排序。取查询向量 $u = (1, 0)$ 与两个候选 $v_1 = (2, 0)$、$v_2 = (0.8, 0.6)$：

| 候选向量 | 模长 $\|v\|_2$ | 余弦相似度 $\operatorname{cos}(u, v)$ | 内积 $u^\top v$ | 平方欧氏距离 $\|u - v\|_2^2$ |
| --- | --- | --- | --- | --- |
| $v_1 = (2, 0)$ | $2.0$ | **1.00**（方向完全一致） | **2.00**（模长放大得分） | $1.00$（距离较远） |
| $v_2 = (0.8, 0.6)$ | $1.0$ | $0.80$（存在夹角） | $0.80$ | **0.40**（空间更近） |

按余弦或内积排序，更近的是 $v_1$；按欧氏距离排序，更近的却是 $v_2$。如果模型训练时按未归一化内积优化（模长可能吸收了词频或文档热度信息），线上检索却强行改用余弦相似度，或者训练按余弦对齐而索引改用未归一化欧氏距离，检索排序都会系统性偏离训练目标。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 310" role="img" aria-labelledby="emb-t-geo emb-d-geo">
			<title id="emb-t-geo">未归一化空间中的度量分歧与 L2 归一化单位圆上的排序等价</title>
			<desc id="emb-d-geo">左侧平面坐标系画出查询向量 u=(1,0) 与两个候选 v1=(2,0)、v2=(0.8,0.6)：v1 与 u 共线但欧氏距离为 1.0，v2 有夹角但欧氏距离更短仅 0.63，直观展现三种度量的排序冲突；右侧展示 L2 归一化后的单位圆，所有向量落在半径为 1 的圆周上，v1 投影重合到 u，此时余弦、内积与弦长严格单调等价。</desc>
			<defs>
				<marker id="emb-g-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="emb-g-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="emb-g-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="emb-g-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="420" height="278" rx="10"/>
			<text class="t-kicker t-bd" x="34" y="40">RAW SPACE · 模长参与竞争，三种度量排序分歧</text>
			<line class="ln-soft" x1="72" y1="226" x2="404" y2="226" marker-end="url(#emb-g-ah)"/>
			<line class="ln-soft" x1="72" y1="226" x2="72" y2="62" marker-end="url(#emb-g-ah)"/>
			<path class="ln-exec" d="M72 226 L332 226" marker-end="url(#emb-g-ex)"/>
			<path class="ln-ok" d="M72 226 L202 226" marker-end="url(#emb-g-ok)"/>
			<path class="ln-model" d="M72 226 L176 148" marker-end="url(#emb-g-mod)"/>
			<line class="ln-bd dash" x1="202" y1="226" x2="176" y2="148"/>
			<circle class="f-ok" cx="202" cy="226" r="4"/>
			<circle class="f-exec" cx="332" cy="226" r="4"/>
			<circle class="f-model" cx="176" cy="148" r="4"/>
			<text class="t-xs t-mono t-b t-ok" x="202" y="246" text-anchor="middle">u (1,0)</text>
			<text class="t-xs t-mono t-b t-exec" x="340" y="246" text-anchor="middle">v₁ (2,0)</text>
			<text class="t-xs t-mono t-b t-model" x="174" y="136" text-anchor="middle">v₂ (0.8, 0.6)</text>
			<text class="t-xs t-bd" x="210" y="176">L₂=0.63 更近</text>
			<text class="t-xs t-m" x="34" y="274">余弦 / 内积偏 v₁（共线且模长大）；欧氏距离偏 v₂</text>
			<rect class="zone" x="464" y="16" width="420" height="278" rx="10"/>
			<text class="t-kicker t-ok" x="482" y="40">L2 NORMALIZED · 投影至单位圆，排序严格一致</text>
			<line class="ln-soft" x1="560" y1="226" x2="846" y2="226" marker-end="url(#emb-g-ah)"/>
			<line class="ln-soft" x1="560" y1="226" x2="560" y2="62" marker-end="url(#emb-g-ah)"/>
			<path class="ln-ctx dash" d="M560 96 A130 130 0 0 1 690 226"/>
			<path class="ln-ok" d="M560 226 L690 226" marker-end="url(#emb-g-ok)"/>
			<path class="ln-model" d="M560 226 L664 148" marker-end="url(#emb-g-mod)"/>
			<path class="ln-soft" d="M604 226 A44 44 0 0 0 595 200"/>
			<line class="ln-obs dash" x1="690" y1="226" x2="664" y2="148"/>
			<circle class="f-ok" cx="690" cy="226" r="5"/>
			<circle class="f-model" cx="664" cy="148" r="4"/>
			<text class="t-xs t-mono t-b t-ok" x="720" y="246" text-anchor="middle">û = v̂₁ (1,0)</text>
			<text class="t-xs t-mono t-b t-model" x="688" y="136" text-anchor="middle">v̂₂ (0.8, 0.6)</text>
			<text class="t-xs t-math t-m" x="612" y="212">θ</text>
			<text class="t-xs t-obs" x="702" y="182">弦长² = 2(1−cosθ)</text>
			<text class="t-xs t-m" x="482" y="274">单位球面上：cos(u,v) = uᵀv，且随欧氏距离单调递减</text>
		</svg>
	</div>
	<figcaption>示意：未归一化时模长会改变内积与欧氏距离的排序结论；经 L2 归一化落到单位球面后，余弦、内积与欧氏距离的排序严格等价。</figcaption>
</figure>

**零向量是余弦相似度的硬边界。** 当 $\|u\|_2 = 0$ 或 $\|v\|_2 = 0$ 时，分母为零，向量没有方向定义，余弦相似度在数学上未定义，绝不是「相似度等于 0」。在线检索链路中若出现空文本编码失败或异常全零输出，必须显式报错或走降级分支，避免用默认零分悄悄掩盖上游故障。

---

## 静态与语境表示

### 三个表示层级

早期词向量方法（如 word2vec）为词表中的每个词保存一条固定的静态向量 $v_i = E[i]^\top$，计算廉价且易于缓存，但无法区分一词多义——「苹果」在水果食谱与芯片发布会两句话里被迫共用同一个坐标 [2]。

上下文化表示（Contextualized Representation）将整段输入送入深度编码器（如 BERT 或 Decoder-only Transformer），让每个位置的输出动态融合整句上下文 [3]：

$$
H = f_\theta(x_1, \ldots, x_n) \in \mathbb{R}^{n \times d},
\qquad
h_i = H[i]^\top
$$

此时同一个词元在不同句子中对应截然不同的 $h_i$。工程实践中必须严格区分三个表示层级：

- **Token Embedding（词元初始嵌入）**：直接查表得到的静态输入参数 $E[i]^\top$，尚未与邻近词交互。
- **Token Representation（上下文化词元状态）**：经过多层自注意力与前馈网络编码后的逐位置隐藏状态 $h_i$。
- **Sequence Embedding（序列级向量）**：对隐藏状态执行池化或特殊聚合位读出，并经面向检索的目标微调后得到的整句或文档向量。

实证研究表明，未经专门检索对齐的预训练模型高层隐藏状态往往呈现严重的**各向异性（Anisotropy）**：随机抽取的两个无关词向量也挤在空间中一个狭窄的锥形区域内，导致余弦相似度普遍偏高 [4]。

### 读出接口对齐

模型训练阶段，嵌入矩阵通常只是庞大计算图里的第一层参数；推理阶段查表本身不再更新参数，但下游必须读取训练时真正约束过的那一层级：

| 下游使用场景 | 实际读取的表示层 | 常见误用 |
| --- | --- | --- |
| 语言模型生成 | 初始查表嵌入送入后续多层上下文化网络 | 将语言模型输入表直接当作通用句向量做检索 |
| 静态词近邻分析 | 经局部共现训练并归一化的词表行 | 忽略词频与语境漂移，直接替代多义词理解 |
| 句子与文档检索 | 经对比学习对齐并池化的序列级向量 | 直接平均未经检索微调的 BERT 顶层隐藏状态 |
| 推荐召回与排序 | 离散实体 ID 嵌入拼接上下文特征进入匹配网络 | 跨模型版本混用未联合对齐的同维度向量 |

---

## 粒度与冷启动

嵌入层的设计必须在**对象粒度**与**容量成本**之间取得平衡。整词粒度语义直观但受限于词表封闭性；子词粒度能组合任意未见词却会拉长序列；图像块（Patch）与音频帧则将连续信号切分为离散序列单元送入线性投影。

向量维度 $d$ 决定单行表达容量与整体存储代价（总参数量为 $|\mathcal{V}| d$）。维度过小会迫使彼此无关的语义维度发生挤压重叠；维度过大则会推高显存占用、通信带宽与最近邻检索计算量。同时，一个矩阵的**有效秩**受训练语料规模、目标函数和正则化强度制约，并不等于名义维度 $d$。

对训练阶段从未出现的新对象（冷启动与未登录词），系统在设计接口时就必须规定落点策略：

- **子词组合**：文本场景借助字符或子词词表拆解新词，无需为每个新词追加参数行。
- **兜底槽位**：封闭词表将未登录词映射至 `<UNK>`，代价是所有新对象被迫共享同一静态向量。
- **特征回退**：推荐与广告系统的新商品或新用户缺少历史交互梯度，通常结合内容文本/图像特征或默认先验向量过渡。
- **哈希嵌入**：用哈希函数将海量 ID 压入固定行数以封顶显存，但哈希碰撞会让无关实体共享梯度更新。

任何嵌入空间都会如实继承训练数据的频率分布、领域边界与历史偏见。向量只是模型与下游系统之间受目标函数约束的数值接口，而不是脱离任务独立存在的通用语义词典。

---

## 参考文献

- [1] [Bengio et al. (2003) · A Neural Probabilistic Language Model](https://jmlr.org/papers/v3/bengio03a.html)：提出用低维连续词特征向量与神经网络联合建模语言分布，奠定神经词嵌入范式。
- [2] [Mikolov et al. (2013) · Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)：以局部上下文预测高效学习静态词向量并展示向量空间的线性结构。
- [3] [Devlin et al. (2019) · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/)：以深层双向 Transformer 编码器生成依赖整句语境的上下文化词元表示。
- [4] [Ethayarajh (2019) · How Contextual are Contextualized Word Representations?](https://aclanthology.org/D19-1006/)：量化分析 BERT、ELMo 与 GPT-2 逐层隐藏状态的上下文化程度与空间各向异性现象。
