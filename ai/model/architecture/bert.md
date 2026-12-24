---
pageClass: cs-article
---

# BERT 与双向编码器

**BERT（Bidirectional Encoder Representations from Transformers）** 是基于 Encoder-only Transformer 的预训练文本表示模型 [1]。它通过破坏部分输入并依据完整左右上下文进行恢复，迫使每一层都习得深层双向上下文化表示，随后只需在顶部挂载轻量任务头即可微调至分类、序列标注与抽取式问答。

---

## 输入与双向预训练

原始 BERT 使用 WordPiece 子词分词，每个位置的初始表示 $z_i \in \mathbb{R}^{d_{\text{model}}}$ 由三项相加构成 [1]：

$$
z_i = e_{\text{token}, i} + e_{\text{segment}, i} + e_{\text{position}, i}
$$

其中 $e_{\text{token}, i}$ 为词片嵌入，$e_{\text{segment}, i}$ 区分句子 A 与句子 B，$e_{\text{position}, i}$ 为可学习的绝对位置嵌入。序列首部插入聚合标记 `[CLS]`，句间与句尾插入分隔标记 `[SEP]`，经多层全双向自注意力编码后输出上下文化向量序列 $H = [h_1, \ldots, h_n]$。

### 掩码语言建模

如果让双向编码器直接预测未破坏的当前词元，网络只需走恒等捷径即可零误差复制输入。BERT 引入**掩码语言建模（MLM，Masked Language Modeling）**：随机抽取约 $15\%$ 的位置集合 $\mathcal{M}$ 施加破坏，仅在 $\mathcal{M}$ 上计算词表恢复交叉熵 [1]：

$$
\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log P(x_i \mid \tilde{X})
$$

被选中的位置并非全部换成 `[MASK]`，而是按 **80 / 10 / 10** 规则处理：$80\%$ 替换为 `[MASK]`，$10\%$ 替换为词表随机词元，$10\%$ 保持原词不变。引入后两类分支是为了缓解预训练阶段与下游无 `[MASK]` 文本之间的外观落差，同时迫使网络对任意位置都维持辨别上下文一致性的能力。

以句子「`[CLS]` 他 坐 在 河岸 边 `[SEP]`」为例，若「河岸」落入 $80\%$ 分支，输入变为「`[CLS]` 他 坐 在 `[MASK]` 边 `[SEP]`」。编码器为全部 $7$ 个位置产生隐藏状态，但只有 `[MASK]` 位置连接词表投影计算恢复「河岸」的交叉熵，其余位置仅提供双向上下文支撑。在一个含 $1\,000$ 个有效词元的批次中，期望仅约 $150$ 个位置产生直接梯度信号。

### 下一句预测

原始 BERT 同步加入了**下一句预测（NSP，Next Sentence Prediction）** 二分类目标，用 `[CLS]` 状态判断句子 B 是否在原语料中紧随句子 A（$50\%$ 正例、$50\%$ 随机负例）[1]。后续受控消融证明，移除 NSP、改为连续整段采样并拉长训练步数后下游表现反而更佳，说明随机负例引入了过于简单的主题捷径，NSP 属于早期配方而非双向编码器的必要组成部分 [2]。

---

## 任务微调与推理

预训练完成后，BERT 通过在输出序列 $H$ 上挂载薄任务头并端到端更新全部参数（或按资源约束冻结底层），适配多类理解任务：

| 下游任务 | 读取的状态位置 | 预测输出形态 |
| --- | --- | --- |
| 文本与句对分类 | `[CLS]` 聚合向量或平均池化 | 类别概率分布 |
| 序列标注（如命名实体） | 每个词元对应的 $h_i$ | 逐位置标签序列 |
| 抽取式问答 | 每个词元对应的 $h_i$ | 答案起点与终点索引概率 |

以抽取式问答为例，网络为每个词元分别计算「作为答案起点」和「作为答案终点」两个打分，推理时在满足起点不晚于终点的合法区间中选取联合得分最高的片段。整个推理过程只需执行**一次双向编码前向**，不存在逐词自回归循环与 KV 缓存。

需要注意两处常见边界：第一，直接拿原始 BERT 的 `[CLS]` 或平均池化向量算余弦相似度，通常呈现明显的表示各向异性，大规模语义检索需要专门的对比学习双塔微调；第二，MLM 预测头默认基于同一份破坏输入独立并行填空，不直接提供标准自回归文本生成能力。

---

## 双向编码器演化轴

BERT 之后的代表性模型并非简单堆大参数，而是分别沿着**训练配方、参数组织、监督目标与位置解耦**四条正交轴线突破原版瓶颈：

| 演化轴 | 代表模型 | 核心改动 | 解决的局限 |
| --- | --- | --- | --- |
| 训练配方 | RoBERTa [2] | 去 NSP、动态掩码、大批量长训练 | 排除原始 BERT 严重欠训练带来的误判 |
| 参数组织 | ALBERT [3] | 嵌入矩阵因式分解、跨层权重共享、SOP | 压降词表嵌入与多层的独立参数体积 |
| 监督目标 | ELECTRA [4] | 生成器采样替换 + 判别器全位置真伪检测 | 突破 MLM 仅 15% 位置产生梯度的低样本效率 |
| 位置解耦 | DeBERTa [5] | 内容与相对位置分离打分 + 增强掩码解码 | 克服输入端加性绝对位置混淆内容与相对距离 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 332" role="img" aria-labelledby="bert-t-rtd bert-d-rtd">
			<title id="bert-t-rtd">BERT 掩码恢复（15% 位置监督）与 ELECTRA 替换判别（100% 位置监督）双轨对比</title>
			<desc id="bert-d-rtd">上下双轨对齐同一句中文输入。上轨 BERT 将「河岸」替换为 MASK，左右双向注意力弧汇聚到该处，仅在 15% 被遮位置计算词表交叉熵，其余位置置灰无损失；下轨 ELECTRA 先由小生成器将「河岸」替换为干扰词「街道」，再由主判别器在全部 100% 有效位置同时执行原词或替换的二分类监督，显著提升预训练样本效率。</desc>
			<defs>
				<marker id="bert-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="bert-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="bert-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="bert-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="848" height="142" rx="10"/>
			<text class="t-kicker t-model" x="32" y="38">01 · BERT（MLM · 仅约 15% 被选位置回传词表恢复梯度）</text>
			<rect class="tok-muted" x="36" y="64" width="84" height="36" rx="6"/><text class="t-xs t-m" x="78" y="86" text-anchor="middle">他（无损）</text>
			<rect class="tok-muted" x="132" y="64" width="84" height="36" rx="6"/><text class="t-xs t-m" x="174" y="86" text-anchor="middle">坐（无损）</text>
			<rect class="tok-muted" x="228" y="64" width="84" height="36" rx="6"/><text class="t-xs t-m" x="270" y="86" text-anchor="middle">在（无损）</text>
			<rect class="r-model" x="324" y="64" width="112" height="36" rx="6"/><text class="t-xs t-mono t-b t-model" x="380" y="86" text-anchor="middle">[MASK]</text>
			<rect class="tok-muted" x="448" y="64" width="84" height="36" rx="6"/><text class="t-xs t-m" x="490" y="86" text-anchor="middle">边（无损）</text>
			<path class="ln-model" d="M174 104 C216 130, 316 130, 360 104" marker-end="url(#bert-ah-mod)"/>
			<path class="ln-model" d="M490 104 C462 128, 424 128, 400 104" marker-end="url(#bert-ah-mod)"/>
			<path class="ln-model" d="M440 82 H584" marker-end="url(#bert-ah-mod)"/>
			<rect class="r-ctx" x="590" y="54" width="256" height="58" rx="8"/>
			<text class="t-xs t-b t-ctx" x="718" y="78" text-anchor="middle">单点词表多分类（|V| 路 Softmax）</text>
			<text class="t-xs t-m" x="718" y="98" text-anchor="middle">预测目标：「河岸」· 其余 85% 仅作语境</text>
			<text class="t-xs t-m" x="332" y="144" text-anchor="middle">左右双向上下文共同汇聚至被遮位置</text>
			<rect class="zone-subtle" x="16" y="174" width="848" height="142" rx="10"/>
			<text class="t-kicker t-ok" x="32" y="196">02 · ELECTRA（RTD · 全部 100% 位置回传真伪判别梯度）</text>
			<rect class="r-ok" x="36" y="218" width="84" height="36" rx="6"/><text class="t-xs t-b t-ok" x="78" y="240" text-anchor="middle">他 · 原词</text>
			<rect class="r-ok" x="132" y="218" width="84" height="36" rx="6"/><text class="t-xs t-b t-ok" x="174" y="240" text-anchor="middle">坐 · 原词</text>
			<rect class="r-ok" x="228" y="218" width="84" height="36" rx="6"/><text class="t-xs t-b t-ok" x="270" y="240" text-anchor="middle">在 · 原词</text>
			<rect class="r-bd" x="324" y="218" width="112" height="36" rx="6"/><text class="t-xs t-b t-bd" x="380" y="240" text-anchor="middle">街道 · 替换 ✕</text>
			<rect class="r-ok" x="448" y="218" width="84" height="36" rx="6"/><text class="t-xs t-b t-ok" x="490" y="240" text-anchor="middle">边 · 原词</text>
			<path class="ln-ok" d="M78 258V282" marker-end="url(#bert-ah-ok)"/>
			<path class="ln-ok" d="M174 258V282" marker-end="url(#bert-ah-ok)"/>
			<path class="ln-ok" d="M270 258V282" marker-end="url(#bert-ah-ok)"/>
			<path class="ln-bd" d="M380 258V282" marker-end="url(#bert-ah-bd)"/>
			<path class="ln-ok" d="M490 258V282" marker-end="url(#bert-ah-ok)"/>
			<text class="t-xs t-ok t-b" x="284" y="302" text-anchor="middle">每个位置同步产生二分类损失（训练后丢弃小生成器，仅保留判别器）</text>
			<rect class="r-exec" x="590" y="210" width="256" height="66" rx="8"/>
			<text class="t-xs t-b t-exec" x="718" y="234" text-anchor="middle">全序列替换检测（RTD）</text>
			<text class="t-xs t-m" x="718" y="252" text-anchor="middle">小生成器采出干扰词，输入零 [MASK]</text>
			<text class="t-xs t-m" x="718" y="268" text-anchor="middle">消除预训练与微调的外观落差</text>
		</svg>
	</div>
	<figcaption>示意：BERT 仅对约 15% 被遮位置计算词表恢复损失；ELECTRA 引入小生成器制造似真替换词，使主判别器在全部位置获得密集监督并消除预训练与微调间的掩码落差。</figcaption>
</figure>

### RoBERTa 训练配方

RoBERTa 保持原始双向编码器架构不变，通过受控实验揭示了原始 BERT 存在明显的训练不足 [2]。其核心改动包括将静态预处理掩码改为每次迭代重新采样的**动态掩码**、取消 NSP、扩大预训练语料与批大小并延长训练步数。这提醒架构评审者：评估新结构收益前，必须先把训练配方与数据规模对齐。

### ALBERT 参数共享

词表大小 $|\mathcal{V}|$ 通常远大于隐藏维度 $d_h$，原始嵌入矩阵 $|\mathcal{V}| d_h$ 占去大量参数。ALBERT 先将词元映射到低维空间 $d_e \ll d_h$，再线性投影至隐藏宽度，将输入嵌入参数量从 $|\mathcal{V}| d_h$ 压至 $|\mathcal{V}| d_e + d_e d_h$ [3]：

以 $|\mathcal{V}| = 30\,000$、$d_h = 768$、$d_e = 128$ 计算，嵌入参数从 $23\,040\,000$ 降至 $3\,938\,304$。同时，ALBERT 在所有 Transformer 层之间共享同一组权重 $\theta$，即 $H^{(\ell+1)} = F_\theta(H^{(\ell)})$，并将 NSP 替换为同文档片段顺序判别（SOP，Sentence Order Prediction）以消除主题捷径。必须明确：**跨层共享权重只缩减独立参数与优化器状态，每一层仍需按深度完整前向计算**，推理计算量并不会等比例下降。

### ELECTRA 替换判别

为克服 MLM 仅在 $15\%$ 位置产生梯度的低效，ELECTRA 联合训练一个小规模 MLM 生成器与一个主判别器 [4]。生成器先对被遮位置采样生成看似合理的替换词构成序列 $\hat{X}$，主判别器则在**全部有效位置**输出当前词元是否未被替换的概率 $D_i = P(\hat{x}_i = x_i \mid \hat{X})$：

$$
r_i = \mathbb{1}[\hat{x}_i = x_i], \qquad \mathcal{L}_{\text{RTD}} = -\sum_{i=1}^{n} \Bigl[r_i \log D_i + (1 - r_i) \log(1 - D_i)\Bigr]
$$

生成器仍用标准 MLM 最大似然训练而非对抗目标，训练结束后直接丢弃生成器、保留判别器微调下游任务。相同算力预算下，全位置密集监督使 ELECTRA 展现出显著更高的样本效率 [4]。

### DeBERTa 解耦注意力

原始 BERT 在输入层把内容向量与绝对位置向量直接相加，导致注意力打分时内容信息与位置信息相互混杂。DeBERTa 为每个词元分别维护内容向量 $H_i$ 与相对位置向量 $P_{i|j}$，将注意力分数拆解为**内容对内容、内容对位置、位置对内容**三项显式交互 [5]，并仅在 MLM 预测头之前引入绝对位置信息（增强掩码解码器）。后续的 **DeBERTaV3** 进一步把 DeBERTa 的解耦主干与 ELECTRA 的替换检测目标及梯度解耦嵌入共享结合，展示了结构轴与目标轴的正交可组合性 [6]。

---

## 架构边界与局限

双向编码器在判别式文本理解、实体抽取、重排打分与轻量端侧分类上依然具备极高的性价比，但结构本身也划定了清晰边界：

- **预训练与微调的外观落差**：标准 MLM 依赖 `[MASK]` 占位符，而真实下游文本不含该标记（ELECTRA 路线的替换检测对此有所缓解）。
- **绝对位置表的长度硬上限**：采用可学习绝对位置嵌入的原版模型无法直接外推到超出最大预设长度的文档。
- **全局注意力的二次开销**：长文档编码受制于 $O(n^2)$ 复杂度。
- **非原生自回归生成器**：缺乏因果掩码与增量键值缓存协议，难以直接胜任开放式长文本生成与多轮对话。

---

## 参考文献

- [1] [Devlin et al. (2019) · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/)：提出双向 Transformer 预训练框架、MLM 80/10/10 策略与下游统一微调范式。
- [2] [Liu et al. (2019) · RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692)：通过受控消融验证动态掩码、去 NSP 与充分训练配方对双向编码器的巨大影响。
- [3] [Lan et al. (2020) · ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://arxiv.org/abs/1909.11942)：提出词嵌入因式分解、跨层参数共享与句序预测目标（SOP）。
- [4] [Clark et al. (2020) · ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://arxiv.org/abs/2003.10555)：提出全位置替换词元检测（RTD），大幅提升双向编码器的预训练计算效率。
- [5] [He et al. (2021) · DeBERTa: Decoding-enhanced BERT with Disentangled Attention](https://arxiv.org/abs/2006.03654)：提出内容与相对位置解耦注意力及增强掩码解码器。
- [6] [He et al. (2021) · DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing](https://arxiv.org/abs/2111.09543)：将解耦注意力架构与 ELECTRA 替换检测目标结合，并提出梯度解耦嵌入共享。
