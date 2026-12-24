---
pageClass: cs-article
---

# LoRA 与参数高效微调

全量微调在适配下游任务时要为模型每一个权重维护梯度与优化器状态，动辄消耗数倍于模型本身的显存，且每个业务场景都必须单独保存一份完整的千亿或百亿级权重副本。**低秩适配**（LoRA，Low-Rank Adaptation）冻结预训练基座权重 $W_0$，只把任务带来的**权重增量** $\Delta W$ 约束在极低维度的矩阵分解空间中 [1]。它并未把模型本身压成低秩，而是以极小的可训练旁路精确撬动基座表示，在显存占用、存储制品与多任务部署之间取得极高性价比。

---

## 低秩假设与内在维度

为什么只改写极少数自由度就能让大模型适应复杂下游任务？根源在于预训练表征的**低内在维度**（Low Intrinsic Dimensionality）特性：Aghajanyan 等人的研究表明，模型预训练越充分、参数规模越大，适配到特定下游任务所需的有效参数子空间维度反而越低 [2]。这意味着全量微调学出的稠密更新矩阵 $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 存在高度冗余，其核心变化集中落在极少数主方向上。

基于这一观察，对网络中的任意线性层 $y = W_0 x$（其中 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 为冻结基座权重，$x \in \mathbb{R}^{d_{\text{in}}}$ 为输入向量，$y \in \mathbb{R}^{d_{\text{out}}}$ 为输出向量），LoRA 将权重增量分解为两个窄矩阵的乘积 [1]：

$$
\Delta W = \frac{\alpha}{r} B A, \qquad A \in \mathbb{R}^{r \times d_{\text{in}}}, \qquad B \in \mathbb{R}^{d_{\text{out}} \times r}, \qquad r \ll \min(d_{\text{in}}, d_{\text{out}})
$$

其中整数 $r$ 为设定的秩（Rank），$\alpha > 0$ 为控制更新幅度的缩放超参数。前向传播时，输入同时流过冻结主干与低秩旁路并逐元素相加：

$$
y = W_0 x + \frac{\alpha}{r} B (A x)
$$

矩阵乘法必须按 $B(Ax)$ 的括号顺序执行：先由 $A$ 将 $d_{\text{in}}$ 维输入压入 $r$ 维瓶颈，再由 $B$ 投射回 $d_{\text{out}}$ 维，避免在训练中显式拼出巨大的 $d_{\text{out}} \times d_{\text{in}}$ 临时矩阵。单层可训练参数量随之从 $d_{\text{out}} d_{\text{in}}$ 骤降至 $r(d_{\text{in}} + d_{\text{out}})$。

以常见的隐藏维度 $d_{\text{in}} = d_{\text{out}} = 4\,096$ 为例，全量微调单层需更新 $4\,096^2 = 16\,777\,216$ 个参数；取秩 $r = 8$ 时，LoRA 仅训练：

$$
r(d_{\text{in}} + d_{\text{out}}) = 8 \times (4\,096 + 4\,096) = 65\,536
$$

个参数，仅为全量矩阵的 $0.39\%$。推广到一个 $32$ 层的 $7\text{B}$ 级别模型，即便将 $r = 16$ 的适配器注入全部注意力与前馈网络线性层（每层 7 块投影矩阵），总可训练参数也仅约 $40\text{M}$（占基座约 $0.57\%$），单个 BF16 适配器检查点仅占约 $80\text{ MB}$ 磁盘空间。

---

## 初始化、梯度与缩放

记缩放因子 $s = \alpha / r$，令反向传播抵达当前层输出的梯度为 $g = \frac{\partial \mathcal{L}}{\partial y} \in \mathbb{R}^{d_{\text{out}}}$。根据矩阵链式法则，两条低秩矩阵的梯度精确为：

$$
\frac{\partial \mathcal{L}}{\partial B} = s \, g (A x)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = s \, B^\top g x^\top
$$

这组梯度公式直接决定了 LoRA 的初始化规则，而非凭经验拼凑：

- **必须采用「随机 $A$、零 $B$」的非对称初始化**：通常令 $A \sim \mathcal{N}(0, \sigma^2)$、$B = 0$ [1]。训练第 0 步时 $\Delta W = s B A = 0$，确保模型从与预训练基座完全等价的状态平稳起步。第 1 步反向传播时，由于 $A x \neq 0$，$B$ 立刻获得非零梯度并发生更新；从第 2 步起，$B$ 不再为零，$A$ 随即通过 $B^\top g$ 解锁有效梯度。若把 $A$ 与 $B$ 同时置零，两式梯度恒为零，整条低秩分支将永久锁死在鞍点无法学习。
- **高秩下的缩放退化与 rsLoRA 修正**：经典设定 $s = \alpha / r$ 在小秩（$r = 4 \sim 16$）下工作良好，但当任务复杂、需要将 $r$ 增大至 $64$ 或 $256$ 时，矩阵乘积 $BA$ 的输出标准差仅按 $\sqrt{r}$ 增长，除以 $r$ 会把有效更新幅度压低 $O(1 / \sqrt{r})$，导致大秩下反而训练停滞。秩稳定缩放（rsLoRA，Rank-Stabilized LoRA）将缩放系数修正为 $s = \alpha / \sqrt{r}$ [3]，使前向增量与反向梯度的方差在任意秩下保持常数级，释放高秩适配器的真实容量。

值得澄清的是，冻结 $W_0$ 省掉的是基座的梯度张量与优化器状态显存，**并非跳过基座计算**。前向传播仍需完整计算 $W_0 x$，反向传播仍须经过 $W_0^\top$ 把上游梯度传递到更早层级的适配器上，因此单步浮点计算量仅比全量微调略低约 $20\% \sim 30\%$。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 332" role="img" aria-labelledby="lora-t-bypass lora-d-bypass">
			<title id="lora-t-bypass">LoRA 低秩沙漏旁路训练态与权重合并/多适配器部署双态对比</title>
			<desc id="lora-d-bypass">左侧展示训练态：输入向量 x 分两路并行，上路穿过带锁标记的冻结基座矩阵 W_0，下路穿过由窄矩阵 A 压缩至秩 r 再经 B 还原的低秩沙漏旁路并乘以缩放系数 α/r，两路相加输出 y；反向梯度虚线只流向 A 与 B，绕过冻结的 W_0。右侧展示部署双态：单任务场景离线合并为单一矩阵实现零额外推理延迟，多租户场景保留冻结基座并按请求动态挂载不同适配器。</desc>
			<defs>
				<marker id="lora-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="lora-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="lora-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="516" height="300" rx="10"/>
			<text class="t-kicker t-model" x="34" y="38">01 · TRAINING · 低秩旁路并行注入（基座冻结）</text>
			<rect class="r-user" x="34" y="128" width="60" height="56" rx="7"/>
			<text class="t-s t-b t-user" x="64" y="153" text-anchor="middle">输入 x</text>
			<text class="t-xs t-mono t-m" x="64" y="171" text-anchor="middle">d_in</text>
			<path class="ln" d="M94 146 C118 146 120 96 154 96" marker-end="url(#lora-ah)"/>
			<path class="ln-exec" d="M94 166 C118 166 120 218 150 218" marker-end="url(#lora-ah-ex)"/>
			<rect class="r-ctx" x="158" y="60" width="212" height="72" rx="8"/>
			<rect class="card" x="174" y="82" width="16" height="14" rx="2"/>
			<path class="ico" d="M177 82 V77 C177 73 187 73 187 77 V82"/>
			<text class="t-s t-b t-ink" x="278" y="92" text-anchor="middle">冻结基座 W₀</text>
			<text class="t-xs t-mono t-m" x="278" y="112" text-anchor="middle">d_out × d_in · 不存梯度</text>
			<polygon class="r-exec" points="154,186 226,204 226,232 154,250"/>
			<text class="t-xs t-b t-exec" x="188" y="216" text-anchor="middle">A</text>
			<text class="t-xs t-mono t-m" x="188" y="232" text-anchor="middle">N(0,σ²)</text>
			<rect class="r-wn" x="234" y="204" width="32" height="28" rx="4"/>
			<text class="t-xs t-mono t-b t-wn" x="250" y="222" text-anchor="middle">r</text>
			<polygon class="r-exec" points="274,204 346,186 346,250 274,232"/>
			<text class="t-xs t-b t-exec" x="312" y="216" text-anchor="middle">B</text>
			<text class="t-xs t-mono t-m" x="312" y="232" text-anchor="middle">初值 0</text>
			<text class="t-xs t-mono t-b t-exec" x="378" y="222" text-anchor="middle">× α/r</text>
			<path class="ln" d="M370 96 C402 96 406 146 426 146" marker-end="url(#lora-ah)"/>
			<path class="ln-exec" d="M398 218 C414 218 418 168 426 168" marker-end="url(#lora-ah-ex)"/>
			<circle class="r-model" cx="442" cy="156" r="14"/>
			<text class="t-s t-b t-model" x="442" y="161" text-anchor="middle">+</text>
			<path class="ln" d="M456 156 H472" marker-end="url(#lora-ah)"/>
			<rect class="r-ok" x="474" y="128" width="44" height="56" rx="7"/>
			<text class="t-s t-b t-ok" x="496" y="153" text-anchor="middle">y</text>
			<text class="t-xs t-mono t-m" x="496" y="171" text-anchor="middle">d_out</text>
			<path class="ln-exec dash" d="M442 174 V284 H250 V244" marker-end="url(#lora-ah-ex)"/>
			<text class="t-xs t-exec t-sb" x="346" y="299" text-anchor="middle">反向梯度仅更新 A 与 B</text>
			<rect class="zone-subtle" x="548" y="16" width="356" height="300" rx="10"/>
			<text class="t-kicker t-ok" x="566" y="38">02 · DEPLOYMENT · 两种推理部署形态</text>
			<rect class="r-ok" x="568" y="58" width="316" height="106" rx="8"/>
			<text class="t-xs t-b t-ok" x="584" y="80">形态 A · 离线权重合并（单一主力任务）</text>
			<rect class="card" x="584" y="94" width="284" height="32" rx="5"/>
			<text class="t-xs t-mono t-b t-ink" x="726" y="114" text-anchor="middle">W_merged = W₀ + (α/r) · B · A</text>
			<text class="t-xs t-m" x="584" y="148">推理与原基座架构完全一致，零额外延迟与显存</text>
			<rect class="r-ctx" x="568" y="180" width="316" height="120" rx="8"/>
			<text class="t-xs t-b t-ctx" x="584" y="202">形态 B · 保留旁路热切换（多租户共享基座）</text>
			<rect class="card" x="584" y="218" width="96" height="44" rx="5"/>
			<text class="t-xs t-b t-ink" x="632" y="237" text-anchor="middle">共享基座 W₀</text>
			<text class="t-xs t-m" x="632" y="253" text-anchor="middle">显存仅存 1 份</text>
			<path class="ln" d="M680 240 H710" marker-end="url(#lora-ah)"/>
			<rect class="r-exec" x="714" y="212" width="154" height="24" rx="4"/>
			<text class="t-xs t-mono t-exec" x="791" y="228" text-anchor="middle">Req 1 → Adapter_A</text>
			<rect class="r-obs" x="714" y="242" width="154" height="24" rx="4"/>
			<text class="t-xs t-mono t-obs" x="791" y="258" text-anchor="middle">Req 2 → Adapter_B</text>
			<text class="t-xs t-m" x="584" y="286">按请求动态挂载适配器，省去多份完整基座副本</text>
		</svg>
	</div>
	<figcaption>示意：左侧呈现低秩沙漏旁路在训练期与冻结基座的并联结构及梯度回传路径；右侧对照单任务零延迟合并与多租户共享基座动态路由。</figcaption>
</figure>

---

## 秩选择与目标层位

低秩分解本质上是对更新空间施加了硬约束 $\operatorname{rank}(\Delta W) \le r$。调优 LoRA 时，决定最终效果的并非孤立的秩 $r$，而是**目标层位覆盖范围**与**秩容量**的组合：

- **全线性层注入优于仅适配注意力**：早期受显存所限，经典配置常只把 LoRA 插在注意力的 $W_Q$ 和 $W_V$ 上 [1]。后续多项系统消融证明，在相同可训练参数预算下，**将 LoRA 同时注入注意力（$W_Q, W_K, W_V, W_O$）与前馈网络（Gate / Up / Down 投影）的全部线性层**，效果远胜于只在 $W_Q, W_V$ 上堆高秩 [4][5]。原因是前馈网络占据了 Transformer 约三分之二的参数，承载大量知识与特征变换，单改注意力难以充分塑形输出分布。
- **秩大小匹配任务复杂度**：单纯调整回复语气、JSON 格式或轻量指令对齐，所需内在维度很低，$r = 8 \sim 16$ 即可饱和；涉及复杂数学推理、代码生成或跨语种适配时，需要更高的更新自由度（$r = 64 \sim 128$），此时建议配合 rsLoRA 缩放避免高秩梯度衰减 [3]。若任务要求大规模改写词表分布或学习全新符号系统，词嵌入层与输出头也可能需要显式解冻。

---

## 衍生变体对比

标准 LoRA 解决了梯度与优化器状态显存，但冻结基座本身在 BF16 精度下仍占用大量显存；同时，低秩矩阵耦合更新在部分复杂任务上与全量微调仍存在细微差距。QLoRA 与 DoRA 分别从**内存底层**与**更新几何形态**切入给出了改进方案。

### QLoRA 量化基座

**QLoRA**（Quantized LoRA） 并没有改写低秩分解公式，而是把训练显存按来源拆成两笔账分别压缩 [4]：LoRA 负责压低可训练参数的梯度与优化器状态，QLoRA 则把庞大的冻结基座 $W_0$ 压缩至 4-bit 存储。其核心包含三项协同技术：

1. **NF4（4-bit NormalFloat）数据类型**：利用预训练权重近似服从零均值正态分布的统计特征，按分位数等概率划分 16 个量化桶，在信息论意义上比均匀 4-bit 量化显著降低舍入误差。
2. **双重量化**（Double Quantization）：连同分块量化产生的 FP32 缩放常数本身也做二次 8-bit 量化，将每参数平均元数据开销再削减约 $0.37$ 比特。
3. **分页优化器**（Paged Optimizers）：借助统一内存分页机制，在遇到超长序列引发瞬时激活尖峰时，自动将优化器状态短暂换出至主机内存并在更新前换回，防止显存溢出中断。

前向与反向计算时，冻结权重按分块从 NF4 实时反量化回 BF16 参与矩阵乘法，梯度穿透线性算子但只更新高精度 LoRA 分支 [4]。以 $7\text{B}$ 模型做静态显存粗算：全量混合精度 AdamW 需约 $112\text{ GB}$；BF16 LoRA 将基座锁在 $14\text{ GB}$ 加上不足 $1\text{ GB}$ 的适配器状态；QLoRA 进一步将基座压到约 $3.5\text{ GB}$，使单张消费级 24 GB 显卡即可微调数十亿甚至更大规模的模型。代价是每次矩阵乘前多了实时反量化开销，吞吐通常低于同配置 BF16 LoRA。

### DoRA 幅值方向解耦

**DoRA**（Weight-Decomposed Low-Rank Adaptation） 通过对比全量微调与标准 LoRA 的权重演化轨迹，发现两者在几何行为上存在系统差异 [6]：将任意权重矩阵按列拆解为幅值向量 $m \in \mathbb{R}^{1 \times d_{\text{out}}}$（每列欧氏范数）与单位方向矩阵后，全量微调在改变方向时常常伴随反向微调幅值，而标准 LoRA 往往迫使幅值与方向呈强正相关联动，限制了表达精细度。

DoRA 将权重显式分解为可独立学习的幅值向量 $m$ 与施加低秩增量的方向矩阵：

$$
W' = m \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}
$$

其中 $\|\cdot\|_c$ 表示逐列计算 $L_2$ 范数。由于幅值向量 $m$ 的参数量仅为 $d_{\text{out}}$（在 $4\,096 \times 4\,096$ 层中只增 $0.02\%$ 参数），DoRA 几乎不增加显存成本，却能显著拉近低秩适配与全量微调在复杂推理和视觉多模态任务上的学习曲线；推理部署时同样可直接合并回单一矩阵 $W'$，不增加任何线上延迟 [6]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 278" role="img" aria-labelledby="lora-t-variants lora-d-variants">
			<title id="lora-t-variants">LoRA、QLoRA 与 DoRA 权重结构与计算路径三列对比</title>
			<desc id="lora-d-variants">三列并排对比三种参数高效微调机理：左列标准 LoRA 为 BF16 冻结基座直接叠加低秩矩阵；中列 QLoRA 将冻结基座压缩为 NF4 并配双重量化元数据，在计算核内实时反量化为 BF16 再叠加低秩分支；右列 DoRA 把冻结基座与低秩增量之和按列归一化为方向矩阵，再逐列乘上独立可训练的幅值向量 m。</desc>
			<defs>
				<marker id="lv-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="284" height="246" rx="10"/>
			<text class="t-kicker t-ctx" x="34" y="38">01 · LORA（标准低秩）</text>
			<rect class="r-ctx" x="34" y="54" width="248" height="46" rx="6"/>
			<text class="t-xs t-b t-ink" x="158" y="74" text-anchor="middle">冻结基座 W₀（BF16 / FP16）</text>
			<text class="t-xs t-m" x="158" y="90" text-anchor="middle">直接参与前向 GEMM</text>
			<text class="t-s t-b t-m" x="158" y="118" text-anchor="middle">+</text>
			<rect class="r-exec" x="34" y="128" width="248" height="46" rx="6"/>
			<text class="t-xs t-b t-exec" x="158" y="148" text-anchor="middle">低秩分支 (α/r) · B A</text>
			<text class="t-xs t-m" x="158" y="164" text-anchor="middle">仅训练 A, B（耦合更新幅值与方向）</text>
			<rect class="card-soft" x="34" y="192" width="248" height="54" rx="6"/>
			<text class="t-xs t-b t-ink" x="158" y="213" text-anchor="middle">特点：零量化损耗 · 吞吐高</text>
			<text class="t-xs t-m" x="158" y="232" text-anchor="middle">适合显存足以容纳 BF16 基座的场景</text>
			<rect class="zone" x="318" y="16" width="284" height="246" rx="10"/>
			<text class="t-kicker t-wn" x="336" y="38">02 · QLORA（4-bit 量化基座）</text>
			<rect class="r-wn" x="336" y="54" width="112" height="46" rx="6"/>
			<text class="t-xs t-b t-wn" x="392" y="74" text-anchor="middle">NF4 量化 W₀</text>
			<text class="t-xs t-m" x="392" y="90" text-anchor="middle">双重量化压缩</text>
			<path class="ln" d="M448 77 H476" marker-end="url(#lv-ah)"/>
			<rect class="r-ctx" x="480" y="54" width="104" height="46" rx="6"/>
			<text class="t-xs t-b t-ink" x="532" y="74" text-anchor="middle">实时反量化</text>
			<text class="t-xs t-mono t-m" x="532" y="90" text-anchor="middle">→ BF16</text>
			<text class="t-s t-b t-m" x="460" y="118" text-anchor="middle">+</text>
			<rect class="r-exec" x="336" y="128" width="248" height="46" rx="6"/>
			<text class="t-xs t-b t-exec" x="460" y="148" text-anchor="middle">高精度低秩分支 (α/r) · B A</text>
			<text class="t-xs t-m" x="460" y="164" text-anchor="middle">梯度穿透反量化，仅更新 A, B</text>
			<rect class="card-soft" x="336" y="192" width="248" height="54" rx="6"/>
			<text class="t-xs t-b t-ink" x="460" y="213" text-anchor="middle">特点：基座显存直降 ~75%</text>
			<text class="t-xs t-m" x="460" y="232" text-anchor="middle">代价是实时反量化拉低训练吞吐</text>
			<rect class="zone" x="620" y="16" width="284" height="246" rx="10"/>
			<text class="t-kicker t-model" x="638" y="38">03 · DORA（幅值方向解耦）</text>
			<rect class="r-model" x="638" y="54" width="248" height="46" rx="6"/>
			<text class="t-xs t-b t-model" x="762" y="74" text-anchor="middle">独立幅值向量 m（1 × d_out）</text>
			<text class="t-xs t-m" x="762" y="90" text-anchor="middle">逐列自由缩放，参数开销极低</text>
			<text class="t-s t-b t-m" x="762" y="118" text-anchor="middle">×</text>
			<rect class="r-obs" x="638" y="128" width="248" height="46" rx="6"/>
			<text class="t-xs t-b t-obs" x="762" y="148" text-anchor="middle">归一化方向 (W₀ + ΔW) / ‖·‖_c</text>
			<text class="t-xs t-m" x="762" y="164" text-anchor="middle">低秩分支专注旋转权重方向</text>
			<rect class="card-soft" x="638" y="192" width="248" height="54" rx="6"/>
			<text class="t-xs t-b t-ink" x="762" y="213" text-anchor="middle">特点：更新几何逼近全量微调</text>
			<text class="t-xs t-m" x="762" y="232" text-anchor="middle">推理仍可合并为单矩阵，零额外延迟</text>
		</svg>
	</div>
	<figcaption>示意：LoRA、QLoRA 与 DoRA 沿不同维度改进微调——QLoRA 压缩静态基座显存，DoRA 通过解耦幅值与方向提升低秩分支的表达精度。</figcaption>
</figure>

四种微调路线的核心取舍对照如下：

| 方法 | 基座权重形态 | 显存主要节省项 | 线上合并延迟 | 典型适用场景 |
| --- | --- | --- | --- | --- |
| **全量微调** | BF16 + FP32 主权重 | 无 | 无额外开销 | 大规模数据注入、彻底改写模型核心能力 |
| **LoRA** [1] | BF16 / FP16 冻结 | 梯度、优化器状态与制品 | 合并后为零 | 显存充裕下的快速迭代与多任务适配 |
| **QLoRA** [4] | NF4 量化冻结 | 梯度、优化器状态 + 基座显存 | 合并至高精度为零 | 显存严格受限设备微调中大模型 |
| **DoRA** [6] | 冻结 + 独立幅值向量 | 同 LoRA（可与 QLoRA 组合） | 合并后为零 | 追求低秩下更逼近全量微调的复杂任务 |

---

## 部署架构与遗忘权衡

### 合并与多适配器路由

训练完成后，LoRA 在推理服务中提供两种截然不同的落地方案：

- **离线权重合并**：单一稳定业务场景直接离线计算 $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$，部署后完全复用原生推理引擎，**零额外算子与延迟**。需注意两条工程边界：一是在低精度（FP16/BF16）下反复做「合并再相减切换」会累积舍入误差，应当始终保留不可变基座副本，每次从原基座单向合并；二是 QLoRA 训练出的适配器若直接合回 4-bit 权重要经历二次重整量化，容易掉点，通常先反量化至 BF16 合并后再按需重新校准量化。
- **共享基座多适配器并发**（Multi-LoRA Serving）：面对数百上千个定制租户时，为每个客户部署一份独立基座成本过高。系统（如 S-LoRA [7]）在显存中仅常驻一份冻结基座，将各租户的小型 $(A_k, B_k)$ 适配器像分页缓存一样统一管理；推理批处理时，不同请求的基座投影 $W_0 X$ 仍合并为一次高效大矩阵乘，旁路则通过定制分批算子并发完成各请求的 $B_k(A_k x)$ 并叠加输出，以极小的延迟增量换取成百上千倍的显存复用率。

无论采用哪一种部署形态，检查点元数据都必须完整记录基座版本哈希、目标层列表、秩 $r$、缩放系数 $\alpha$（及是否启用 rsLoRA）与分词器版本，缺失任意一项都可能导致线上输出静默偏移。

### 少学与少忘的边界

除了显存与部署优势，低秩约束还带来了一项深刻的行为学差异。Biderman 等人的系统对照研究表明，LoRA 与全量微调呈现出清晰的「**少学也少忘**（Learns Less and Forgets Less）」权衡 [5]：

- **强隐式正则保护基座**：将更新限制在低秩子空间内，天然阻止了权重在正交方向上剧烈漂移。在连续适配垂直领域或风格微调时，LoRA 对基座原有通用推理、常识与安全边界的破坏显著小于全量微调。
- **高容量任务存在天花板**：在数学推导、复杂代码工程等需要大规模重组内部表征的密集任务上，即便调大秩并覆盖全部线性层，LoRA 的最终任务上限仍可能略低于全量微调 [5]。

因此，工程选型不必陷入「低秩一定能替代全量」的误区：当核心诉求是低成本迭代、多租户热插拔与严控通用能力回退时，全线性层 LoRA（或 DoRA/QLoRA）是首选；当手握海量高质量数据且目标是把模型的底层领域能力推向极限时，全量微调依然不可替代。

---

## 参考文献

- [1] [Hu et al. (2021)：LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)：提出低秩增量参数化、非对称零初始化与零推理延迟权重合并方案。
- [2] [Aghajanyan et al. (2020)：Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255)：从内在维度角度揭示预训练模型规模越大、下游微调有效子空间维度越低的机理。
- [3] [Kalajdzievski (2023)：A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732)：提出 rsLoRA，证明将缩放因子修正为 $\alpha / \sqrt{r}$ 可消除高秩下的梯度坍缩。
- [4] [Dettmers et al. (2023)：QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)：提出 NF4 量化、双重量化与分页优化器，实证全线性层注入的关键性。
- [5] [Biderman et al. (2024)：LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)：系统对比 LoRA 与全量微调在代码、数学与遗忘率上的表现边界。
- [6] [Liu et al. (2024)：DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353)：通过分解权重幅值与方向，使低秩更新的几何特征更贴近全量微调。
- [7] [Sheng et al. (2023)：S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285)：设计统一分页适配器内存与异构批处理算子，实现单基座高并发多适配器推理服务。
