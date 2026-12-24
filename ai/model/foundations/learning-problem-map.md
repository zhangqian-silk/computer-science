---
pageClass: cs-article
---

# 学习问题与分类

「自监督」「生成式」「Decoder-only」「混合专家（MoE，Mixture of Experts）」「检索增强生成（RAG，Retrieval-Augmented Generation）」回答的是完全不同的工程问题，无法放进同一张互斥分类表。判断一种模型或系统方案，必须把**任务输出、表示方式、学习信号、内部结构、参数适配与系统评估**拆成彼此正交的维度，避免把不同层级的设计搅成一团。

---

## 六个正交分类维度

以「根据给定文档回答问题」为例，同一套系统可以在六个独立维度上各自做出选择：

| 维度 | 回答的核心问题 | 典型可选方案 |
| --- | --- | --- |
| 任务与输出 | 最终交付什么结果形态 | 自由文本答案、带引用片段、拒答或结构化工具调用 |
| 表示方式 | 原始输入如何编码进数值计算 | 子词 ID、上下文化词元向量、文档稠密向量 |
| 学习信号 | 什么反馈决定一次预测的好坏 | 下一词元预测、问答监督对、相关文档对、人工偏好排序 |
| 结构与机制 | 条件信息如何沿网络传播与交互 | 因果自注意力、交叉注意力、稀疏路由前馈网络 |
| 参数适配 | 哪些权重发生更新、新知识存在哪 | 全量微调、低秩增量适配（LoRA）或不更新参数 |
| 系统与评估 | 如何获取外部证据并校验最终结果 | 检索重排、上下文拼接、引用核验与工具执行 |

一个线上问答系统完全可以同时组合多项技术：文档侧用双编码器做稠密检索，生成侧用分组查询注意力（GQA，Grouped-Query Attention）的 Decoder-only 语言模型，垂直领域风格通过低秩适配（LoRA，Low-Rank Adaptation）[1] 注入，运行时再由确定性工作流串起检索与引用检查。**这些维度互相正交，改动某一层不会自动改变其他层。**

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 332" role="img" aria-labelledby="lpm-t-axes lpm-d-axes">
			<title id="lpm-t-axes">机器学习系统的计算主链路与六个正交设计维度</title>
			<desc id="lpm-d-axes">图分上下两层：上方展示训练与推理两条主干回路，训练路径从数据与监督信号经训练目标更新参数，推理路径从任务输入经表示编码与模型前向计算生成输出并进入评估；下方六个彼此独立的维度控制槽分别以细虚线挂接到对应的主链路节点，标明学习信号控制训练目标、参数适配控制权重更新范围、表示方式与结构机制控制前向计算、任务输出与系统评估控制输入取证与结果交付。</desc>
			<defs>
				<marker id="lpm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="lpm-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="lpm-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">UPPER TRACK · 训练优化与推理执行主链路</text>
			<path class="ln" d="M168 70 H232" marker-end="url(#lpm-ah-m)"/>
			<path class="ln-model" d="M364 70 H428" marker-end="url(#lpm-ah-mod)"/>
			<path class="ln-model" d="M494 96 V136" marker-end="url(#lpm-ah-mod)"/>
			<path class="ln" d="M168 164 H232" marker-end="url(#lpm-ah-m)"/>
			<path class="ln" d="M364 164 H428" marker-end="url(#lpm-ah-m)"/>
			<path class="ln-ok" d="M560 164 H624" marker-end="url(#lpm-ah-ok)"/>
			<path class="ln" d="M744 164 H788" marker-end="url(#lpm-ah-m)"/>
			<line class="ln-soft dash" x1="24" y1="214" x2="896" y2="214"/>
			<rect class="r-ctx" x="24" y="44" width="144" height="52" rx="8"/>
			<text class="t-s t-b t-ink" x="96" y="66" text-anchor="middle">数据与信号</text>
			<text class="t-xs t-m" x="96" y="84" text-anchor="middle">语料 / 标签 / 偏好</text>
			<rect class="r-exec" x="236" y="44" width="128" height="52" rx="8"/>
			<text class="t-s t-b t-exec" x="300" y="66" text-anchor="middle">训练目标</text>
			<text class="t-xs t-m" x="300" y="84" text-anchor="middle">损失函数 L(θ)</text>
			<rect class="r-model" x="432" y="44" width="124" height="52" rx="8"/>
			<text class="t-s t-b t-model" x="494" y="66" text-anchor="middle">模型参数 θ</text>
			<text class="t-xs t-m" x="494" y="84" text-anchor="middle">全量或局部增量</text>
			<rect class="r-user" x="24" y="138" width="144" height="52" rx="8"/>
			<text class="t-s t-b t-user" x="96" y="160" text-anchor="middle">任务输入</text>
			<text class="t-xs t-m" x="96" y="178" text-anchor="middle">提问 / 检索证据</text>
			<rect class="r-ctx-hi" x="236" y="138" width="128" height="52" rx="8"/>
			<text class="t-s t-b t-ctx" x="300" y="160" text-anchor="middle">输入表示</text>
			<text class="t-xs t-m" x="300" y="178" text-anchor="middle">词元 / 向量序列</text>
			<rect class="r-model" x="432" y="138" width="124" height="52" rx="8"/>
			<text class="t-s t-b t-model" x="494" y="160" text-anchor="middle">前向计算</text>
			<text class="t-xs t-m" x="494" y="178" text-anchor="middle">注意力 / 路由主干</text>
			<rect class="r-ok" x="628" y="138" width="116" height="52" rx="8"/>
			<text class="t-s t-b t-ok" x="686" y="160" text-anchor="middle">任务输出</text>
			<text class="t-xs t-m" x="686" y="178" text-anchor="middle">文本 / 动作 / 向量</text>
			<rect class="r-obs" x="792" y="138" width="104" height="52" rx="8"/>
			<text class="t-s t-b t-obs" x="844" y="160" text-anchor="middle">系统评估</text>
			<text class="t-xs t-m" x="844" y="178" text-anchor="middle">核验与指标</text>
			<text class="t-kicker" x="24" y="236">SIX ORTHOGONAL DIMENSIONS · 六个独立可调维度（互不互斥）</text>
			<rect class="card" x="24" y="246" width="136" height="66" rx="7"/>
			<text class="t-xs t-b t-exec" x="92" y="268" text-anchor="middle">① 学习信号</text>
			<text class="t-xs t-m" x="92" y="286" text-anchor="middle">自监督 / 监督 / RL</text>
			<text class="t-xs t-m" x="92" y="302" text-anchor="middle">决定梯度从哪来</text>
			<rect class="card" x="172" y="246" width="144" height="66" rx="7"/>
			<text class="t-xs t-b t-ctx" x="244" y="268" text-anchor="middle">② 表示方式</text>
			<text class="t-xs t-m" x="244" y="286" text-anchor="middle">子词 / 稠密向量</text>
			<text class="t-xs t-m" x="244" y="302" text-anchor="middle">决定输入几何形态</text>
			<rect class="card" x="328" y="246" width="144" height="66" rx="7"/>
			<text class="t-xs t-b t-model" x="400" y="268" text-anchor="middle">③ 参数适配</text>
			<text class="t-xs t-m" x="400" y="286" text-anchor="middle">全量 / LoRA / 冻结</text>
			<text class="t-xs t-m" x="400" y="302" text-anchor="middle">决定哪部分权重动</text>
			<rect class="card" x="484" y="246" width="144" height="66" rx="7"/>
			<text class="t-xs t-b t-model" x="556" y="268" text-anchor="middle">④ 结构与机制</text>
			<text class="t-xs t-m" x="556" y="286" text-anchor="middle">因果 / 双向 / MoE</text>
			<text class="t-xs t-m" x="556" y="302" text-anchor="middle">决定信息可见范围</text>
			<rect class="card" x="640" y="246" width="120" height="66" rx="7"/>
			<text class="t-xs t-b t-ok" x="700" y="268" text-anchor="middle">⑤ 任务与输出</text>
			<text class="t-xs t-m" x="700" y="286" text-anchor="middle">分类 / 生成 / 向量</text>
			<text class="t-xs t-m" x="700" y="302" text-anchor="middle">决定最终接口形式</text>
			<rect class="card" x="772" y="246" width="124" height="66" rx="7"/>
			<text class="t-xs t-b t-obs" x="834" y="268" text-anchor="middle">⑥ 系统与评估</text>
			<text class="t-xs t-m" x="834" y="286" text-anchor="middle">检索 / 工具 / 核验</text>
			<text class="t-xs t-m" x="834" y="302" text-anchor="middle">决定外围证据边界</text>
		</svg>
	</div>
	<figcaption>示意：训练目标更新参数，参数驱动前向计算，评估标准检验输出；六个设计维度各自作用于不同节点，更换网络结构不会自动等价于更换训练目标。</figcaption>
</figure>

---

## 四种学习信号

监督学习、自监督学习、无监督学习与强化学习（RL，Reinforcement Learning）划分的是**误差信号从哪里来**，而不是网络长什么样：

| 范式 | 信号产生方式 | 典型实例 | 常见误解 |
| --- | --- | --- | --- |
| 监督学习 | 样本附带显式目标值或类别标签 | 情感分类、指令问答微调 | 标签来源既可以是人工标注，也可以是程序校验或强模型合成 |
| 自监督学习 | 从原始数据内部拆分出输入与预测目标 | 下一词元预测、掩码词元恢复 | 省去人工标注，但依然存在损失函数、隐含目标与语料偏差 |
| 无监督学习 | 无显式任务目标，直接刻画数据内部结构 | 聚类、降维、密度估计 | 部分文献将自监督归入广义无监督，需按上下文确认口径 |
| 强化学习 | 根据动作序列获得的回报优化策略 | 基于代码测试通过率或奖励模型打分的策略优化 | 核心在于策略分布与回报信号，不要求必须有物理环境或人工实时打分 |

以原句「猫在睡觉」为例：截断构造输入「猫在」、目标「睡觉」，数据来源属于**自监督**，但单步损失计算依然是标准的交叉熵分类损失。两者处于不同描述层面，完全兼容。

同样需要区分**数据形态**与**优化算法**。同一批包含优选回答 $y_w$ 与劣选回答 $y_l$ 的偏好比较数据，既可以用来先训练奖励模型再跑在线强化学习，也可以通过直接偏好优化（DPO，Direct Preference Optimization）[2] 在离线静态数据上直接最大化优选相对劣选的对数概率差。出现偏好标签只说明数据带有相对排序，不能反推训练过程执行了在线采样与强化学习。

---

## 判别、生成与表示

设输入为 $x$、离散标签为 $y$、长度为 $T$ 的输出词元序列为 $w_{1:T}$，参数为 $\theta$ 的模型定义以下三类核心接口（所有概率均指模型参数化的分布，不直接等同于现实世界的客观事实概率）。

**判别建模**直接估计固定标签集合上的条件分布：

$$
P_\theta(y \mid x), \qquad y \in \{\text{正面}, \text{负面}\}
$$

若输入一段商品评论，模型输出 $P_\theta(\text{正面} \mid x) = 0.85$、$P_\theta(\text{负面} \mid x) = 0.15$，推理时只需一次前向即可选出最高分标签。

**自回归生成建模**将可变长序列的联合条件概率分解为逐位置条件分布的连乘：

$$
P_\theta(w_{1:T} \mid x) = \prod_{t=1}^{T} P_\theta(w_t \mid w_{<t}, x)
$$

例如生成两个词元的序列「猫」「跑」，若 $P_\theta(\text{猫} \mid x) = 0.5$ 且 $P_\theta(\text{跑} \mid \text{猫}, x) = 0.4$，则整句概率为 $0.5 \times 0.4 = 0.2$。判别式与条件生成式公式里都出现了条件概率 $P_\theta(\cdot \mid x)$，真正的分水岭在于接口：判别模型在预定义类别中单步抉择，生成模型按步产出词元直至遇到终止符。此外，BERT [3] 采用的掩码语言建模（MLM，Masked Language Modeling）恢复被遮蔽位置的局部条件分布，与严格从左到右分解的完整序列联合概率在数学形式上不同。

**表示学习**关注将对象映射为稠密向量 $h = f_\theta(x) \in \mathbb{R}^d$。编码器本身可能经由分类、生成或对比学习训练而来，但推理时丢弃预测头，仅保留隐藏表示用于聚类或相似度计算。隐藏向量默认既未经过 $L_2$ 归一化，也未针对余弦距离对齐；能否直接用于语义检索，取决于池化方式与对比目标约束。

一个最小反例可以说明表示结构与任务目标的耦合：「猫追狗」与「狗追猫」包含完全相同的词集合，词袋计数向量完全重合，但施事者与受事者角色彻底反转。模型能否保留词序并区分动作主客体，由架构的位置感知能力与训练监督共同决定，单纯「压缩成向量」无法自动回答这一问题。

---

## 架构接口与稀疏性

Transformer [4] 家族常见的三种架构接口，本质上区分的是**注意力可见范围**与**读出头组织方式**：

| 接口形态 | 信息可见范围 | 典型读出方式 | 结构本身无法保证的事 |
| --- | --- | --- | --- |
| Encoder-only | 输入序列内部全双向互见 [3] | 序列分类头、逐词元标注、池化向量 | 任意隐藏状态池化都天然适合向量检索 |
| Decoder-only | 因果掩码下仅见当前及更早词元 | 逐位置预测下一词元概率分布 | 因果语言建模自动保证输出符合客观事实 |
| Encoder-decoder | 源端双向编码；目标端因果自注意并交叉读取源端 [4][5] | 面向条件变换的序列生成 | 只能处理机器翻译或必须依赖循环网络 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 286" role="img" aria-labelledby="lpm-t-vis lpm-d-vis">
			<title id="lpm-t-vis">三种 Transformer 接口的信息可见矩阵对照</title>
			<desc id="lpm-d-vis">横向并列展示三种架构的 4x4 注意力可见掩码：左栏 Encoder-only 全格绿色，每个位置均可读取全句双向信息；中栏 Decoder-only 仅下三角绿色可见，上三角全部标为红色负无穷屏蔽未来词元；右栏 Encoder-decoder 拆分为源端全双向绿色编码与目标端下三角因果生成，中间以紫色交叉注意力连线表示目标端每个解码步均可读取完整源端编码。</desc>
			<defs>
				<marker id="lpm-ah-v-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="28" y="28">01 · ENCODER-ONLY（双向）</text>
			<text class="t-kicker t-model" x="304" y="28">02 · DECODER-ONLY（因果）</text>
			<text class="t-kicker t-ctx" x="580" y="28">03 · ENCODER-DECODER（条件）</text>
			<line class="ln-soft dash" x1="276" y1="36" x2="276" y2="268"/>
			<line class="ln-soft dash" x1="552" y1="36" x2="552" y2="268"/>
			<text class="t-xs t-mono t-m" x="132" y="54" text-anchor="middle">Key: x₁  x₂  x₃  x₄</text>
			<rect class="tok-ok" x="64" y="64" width="32" height="28" rx="4"/><rect class="tok-ok" x="100" y="64" width="32" height="28" rx="4"/><rect class="tok-ok" x="136" y="64" width="32" height="28" rx="4"/><rect class="tok-ok" x="172" y="64" width="32" height="28" rx="4"/>
			<rect class="tok-ok" x="64" y="96" width="32" height="28" rx="4"/><rect class="tok-ok" x="100" y="96" width="32" height="28" rx="4"/><rect class="tok-ok" x="136" y="96" width="32" height="28" rx="4"/><rect class="tok-ok" x="172" y="96" width="32" height="28" rx="4"/>
			<rect class="tok-ok" x="64" y="128" width="32" height="28" rx="4"/><rect class="tok-ok" x="100" y="128" width="32" height="28" rx="4"/><rect class="tok-ok" x="136" y="128" width="32" height="28" rx="4"/><rect class="tok-ok" x="172" y="128" width="32" height="28" rx="4"/>
			<rect class="tok-ok" x="64" y="160" width="32" height="28" rx="4"/><rect class="tok-ok" x="100" y="160" width="32" height="28" rx="4"/><rect class="tok-ok" x="136" y="160" width="32" height="28" rx="4"/><rect class="tok-ok" x="172" y="160" width="32" height="28" rx="4"/>
			<text class="t-xs t-mono t-m" x="48" y="82" text-anchor="end">q₁</text>
			<text class="t-xs t-mono t-m" x="48" y="114" text-anchor="end">q₂</text>
			<text class="t-xs t-mono t-m" x="48" y="146" text-anchor="end">q₃</text>
			<text class="t-xs t-mono t-m" x="48" y="178" text-anchor="end">q₄</text>
			<text class="t-xs t-b t-ink" x="134" y="216" text-anchor="middle">全双向可见（无未来遮蔽）</text>
			<text class="t-xs t-m" x="134" y="236" text-anchor="middle">代表：BERT · 分类 / 抽取 / 编码</text>
			<text class="t-xs t-mono t-m" x="412" y="54" text-anchor="middle">Key: w₁  w₂  w₃  w₄</text>
			<rect class="tok-ok" x="344" y="64" width="32" height="28" rx="4"/><rect class="tok-bd" x="380" y="64" width="32" height="28" rx="4"/><rect class="tok-bd" x="416" y="64" width="32" height="28" rx="4"/><rect class="tok-bd" x="452" y="64" width="32" height="28" rx="4"/>
			<rect class="tok-ok" x="344" y="96" width="32" height="28" rx="4"/><rect class="tok-ok" x="380" y="96" width="32" height="28" rx="4"/><rect class="tok-bd" x="416" y="96" width="32" height="28" rx="4"/><rect class="tok-bd" x="452" y="96" width="32" height="28" rx="4"/>
			<rect class="tok-ok" x="344" y="128" width="32" height="28" rx="4"/><rect class="tok-ok" x="380" y="128" width="32" height="28" rx="4"/><rect class="tok-ok" x="416" y="128" width="32" height="28" rx="4"/><rect class="tok-bd" x="452" y="128" width="32" height="28" rx="4"/>
			<rect class="tok-ok" x="344" y="160" width="32" height="28" rx="4"/><rect class="tok-ok" x="380" y="160" width="32" height="28" rx="4"/><rect class="tok-ok" x="416" y="160" width="32" height="28" rx="4"/><rect class="tok-ok" x="452" y="160" width="32" height="28" rx="4"/>
			<text class="t-xs t-bd" x="396" y="82" text-anchor="middle">-∞</text>
			<text class="t-xs t-bd" x="432" y="82" text-anchor="middle">-∞</text>
			<text class="t-xs t-bd" x="468" y="82" text-anchor="middle">-∞</text>
			<text class="t-xs t-bd" x="432" y="114" text-anchor="middle">-∞</text>
			<text class="t-xs t-bd" x="468" y="114" text-anchor="middle">-∞</text>
			<text class="t-xs t-bd" x="468" y="146" text-anchor="middle">-∞</text>
			<text class="t-xs t-mono t-m" x="328" y="82" text-anchor="end">q₁</text>
			<text class="t-xs t-mono t-m" x="328" y="114" text-anchor="end">q₂</text>
			<text class="t-xs t-mono t-m" x="328" y="146" text-anchor="end">q₃</text>
			<text class="t-xs t-mono t-m" x="328" y="178" text-anchor="end">q₄</text>
			<text class="t-xs t-b t-ink" x="414" y="216" text-anchor="middle">下三角因果掩码（屏蔽未来）</text>
			<text class="t-xs t-m" x="414" y="236" text-anchor="middle">代表：GPT · 自回归生成主干</text>
			<text class="t-xs t-b t-ctx" x="634" y="64" text-anchor="middle">源端（双向）</text>
			<rect class="tok-hi" x="586" y="76" width="28" height="24" rx="3"/><rect class="tok-hi" x="618" y="76" width="28" height="24" rx="3"/><rect class="tok-hi" x="650" y="76" width="28" height="24" rx="3"/>
			<rect class="tok-hi" x="586" y="104" width="28" height="24" rx="3"/><rect class="tok-hi" x="618" y="104" width="28" height="24" rx="3"/><rect class="tok-hi" x="650" y="104" width="28" height="24" rx="3"/>
			<rect class="tok-hi" x="586" y="132" width="28" height="24" rx="3"/><rect class="tok-hi" x="618" y="132" width="28" height="24" rx="3"/><rect class="tok-hi" x="650" y="132" width="28" height="24" rx="3"/>
			<path class="ln-model" d="M686 116 H756" marker-end="url(#lpm-ah-v-mod)"/>
			<text class="t-xs t-model t-sb" x="721" y="106" text-anchor="middle">交叉读取</text>
			<text class="t-xs t-m" x="721" y="132" text-anchor="middle">Cross-Attn</text>
			<text class="t-xs t-b t-model" x="814" y="64" text-anchor="middle">目标端（因果）</text>
			<rect class="tok-ok" x="766" y="76" width="28" height="24" rx="3"/><rect class="tok-bd" x="798" y="76" width="28" height="24" rx="3"/><rect class="tok-bd" x="830" y="76" width="28" height="24" rx="3"/>
			<rect class="tok-ok" x="766" y="104" width="28" height="24" rx="3"/><rect class="tok-ok" x="798" y="104" width="28" height="24" rx="3"/><rect class="tok-bd" x="830" y="104" width="28" height="24" rx="3"/>
			<rect class="tok-ok" x="766" y="132" width="28" height="24" rx="3"/><rect class="tok-ok" x="798" y="132" width="28" height="24" rx="3"/><rect class="tok-ok" x="830" y="132" width="28" height="24" rx="3"/>
			<text class="t-xs t-b t-ink" x="724" y="216" text-anchor="middle">源端全双向 + 目标端因果对齐</text>
			<text class="t-xs t-m" x="724" y="236" text-anchor="middle">代表：原版 Transformer / T5</text>
		</svg>
	</div>
	<figcaption>示意：三种架构接口的核心差别体现在注意力可见掩码上——绿色与蓝色格代表允许交互，红色 -∞ 格在 Softmax 前阻断来自未来的信息泄漏。</figcaption>
</figure>

工程讨论中经常被混为一谈的「稀疏化」同样包含彼此正交的对象，必须指明究竟在压缩哪一种资源：

- **稀疏注意力**：减少序列内词元之间的两两注意力连接（如滑动窗口或局部加全局稀疏）；
- **混合专家**（MoE）：保留完整参数库，但每个词元在前向时仅路由激活少数专家子网络，降低单步计算量而不改变注意力可见范围；
- **键值头共享**（GQA / MQA）：多个 Query 头共享同一组 Key 与 Value 投影，直接压缩推理期 KV 缓存显存，不减少可见词元数量；
- **权重量化**：压缩每个参数或激活的数值位宽（如 BF16 降至 INT8 或 FP8），属于数值编码优化，与连接稀疏和参数路由独立。

因此，单个模型可以同时叠加滑动窗口注意力、GQA、MoE 与低精度量化。核算成本时，应分别列出注意力连接复杂度、单词元激活参数量、KV 缓存字节数与静态权重显存四本账。

---

## 参数更新与上下文

往系统里注入新知识或调整行为风格，最关键的分界在于**模型参数 $\theta$ 是否发生了永久变更**：

| 适配方式 | 参数是否更新 | 新信息存储位置 | 单次请求结束后的持久化状态 |
| --- | --- | --- | --- |
| 预训练 | 更新全部权重 | 模型主干参数 | 统计规律融入权重，但不等同于可精确检索的键值数据库 |
| 全量微调 | 更新全部权重 | 新的权重检查点 | 适配效果随新模型版本长期保存 |
| 低秩适配（LoRA）[1] | 仅更新低秩旁路增量 | 独立适配器权重 | 推理时按需加载或合并回主干权重 |
| 上下文学习（ICL） | 不更新参数 | 当前请求的输入窗口 | 请求结束即消失，示例不会写入模型权重 |
| 检索增强（RAG）[6] | 推理期通常不更新参数 | 外部向量/全文索引与本次拼接上下文 | 更新外部索引与重新训练模型相互独立 |

模型在对话中「读完文档就能正确作答」，本质上是条件输入 $x$ 改变了当前前向计算的条件分布 $P_\theta(w_{1:T} \mid x)$，而非发生了参数学习；复用相同前缀的 KV 缓存属于计算加速，同样不构成新一轮训练。原始 RAG 论文 [6] 探索了检索器与生成器的端到端联合训练与边缘化推理；工程实践中广泛采用的「先检索文档再拼入提示词」则是无参数更新的系统组装形态，不能将二者混为一谈。

---

## 按层定位系统失效

当一个基于文档的问答系统答错「猫追狗时谁在追」时，归咎于「模型参数太小」往往无助于修复。沿六个正交维度自外向内逐层排查，能迅速锁定根因：

1. **输入与切分**：原始文本是否在预处理中被误清洗、截断，或因分词器切分异常丢失关键语序标记；
2. **召回层**：包含正确段落的源文档是否进入了外部检索候选集（检查召回率 Recall）；
3. **重排与裁剪层**：精排模型或上下文截断策略是否误将关键段落挤出最终输入窗口；
4. **模型条件推理层**：正确证据已完整进入上下文后，模型是否在长距离位置偏移或主客体指代上出现误判；
5. **工具与执行层**：模型给出了正确的推理意图，但外部参数校验、权限拦截或工具回执解析出了偏差。

把问题拆到具体维度后，「扩充训练数据」「调整检索索引」「更换架构机制」与「修复外围校验」才能成为可独立验证的工程选项。

---

## 参考文献

- [1] [Hu et al. (2022) LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)：提出冻结预训练主干、仅训练低秩旁路增量的参数高效适配方法。
- [2] [Rafailov et al. (2023) Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)：展示如何直接在静态偏好比较数据上优化策略，厘清偏好数据与在线强化学习算法的边界。
- [3] [Devlin et al. (2019) BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/)：阐明双向 Encoder-only 架构的掩码语言建模信号与预训练—微调范式。
- [4] [Vaswani et al. (2017) Attention Is All You Need](https://arxiv.org/abs/1706.03762)：定义 Encoder-decoder 架构与多头自注意力、交叉注意力接口。
- [5] [Raffel et al. (2020) Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://jmlr.org/papers/v21/20-074.html)：系统比较编码器—解码器结构、自监督目标与跨任务迁移配方。
- [6] [Lewis et al. (2020) Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)：区分参数记忆与非参数外部检索记忆的协同机制。
