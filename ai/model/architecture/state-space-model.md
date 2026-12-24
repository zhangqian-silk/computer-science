---
pageClass: cs-article
---

# 状态空间模型

**状态空间模型（SSM，State Space Model）** 源自控制论中的连续线性动力系统，它通过固定维度的隐状态承接序列历史，并将状态映射为当前输出 [1][2]。它试图兼得两种传统主干的长处：推理期像循环神经网络一样仅维护恒定大小的隐状态（无需随上下文线性增长的 KV 缓存），训练期又像卷积或注意力网络一样支持整段并行计算。

---

## 连续方程与离散化

连续时间线性时不变（LTI，Linear Time-Invariant）状态空间系统由状态微分方程与观测输出方程定义 [1]：

$$
\frac{d h(t)}{dt} = A h(t) + B x(t), \qquad y(t) = C h(t) + D x(t)
$$

其中 $x(t)$ 为输入信号，$h(t) \in \mathbb{R}^{N}$ 为 $N$ 维隐状态，$y(t)$ 为输出；状态转移矩阵 $A$ 控制历史记忆的自主演化，$B$ 控制输入写入，$C$ 控制状态读出，$D$ 提供输入到输出的残差直通。

随机初始化的矩阵 $A$ 在长序列上依然会遭遇梯度消失。**HiPPO（High-Order Polynomial Projection Operators）** 理论给出了数学上最优的初始化结构：将历史输入函数在线投影到一组正交多项式基（如勒让德多项式）上，推导出特定结构的 $A$ 矩阵，使有限维状态 $h(t)$ 在任意时刻都以最小平方误差压缩整段历史轨迹 [3]。

为了处理离散词元序列 $x_1, \ldots, x_T$，引入离散步长 $\Delta > 0$，采用零阶保持（ZOH，Zero-Order Hold，假设每步区间内输入恒定）将连续参数转换为离散递推矩阵 $\bar{A}, \bar{B}$ [1][2]：

$$
\bar{A} = \exp(\Delta A), \qquad \bar{B} = (\Delta A)^{-1}\bigl(\exp(\Delta A) - I\bigr) \cdot \Delta B
$$

$$
h_t = \bar{A} h_{t-1} + \bar{B} x_t, \qquad y_t = C h_t + D x_t
$$

步长 $\Delta$ 不仅是时间采样间隔，还直接控制旧记忆衰减与新输入写入的权重比例：$\Delta$ 越大，新输入权重越强、旧状态遗忘越快；$\Delta \to 0$ 时 $\bar{A} \to I$，系统几乎忽略当前输入而原样保留旧状态。

---

## 递推与卷积双视图

当参数 $A, B, C, \Delta$ 跨时间步固定（LTI）时，将离散递推从 $h_0 = 0$ 逐项展开，第 $t$ 步输出可以写成历史输入的加权和：

$$
y_t = \sum_{j=0}^{t-1} C \bar{A}^{j} \bar{B}\, x_{t-j} + D x_t
$$

定义长度为 $T$ 的全局因果卷积核 $\overline{K} = \bigl(C\bar{B},\; C\bar{A}\bar{B},\; \ldots,\; C\bar{A}^{T-1}\bar{B}\bigr)$，整段序列输出即等价为一次一维卷积（训练时可借助快速傅里叶变换 FFT 在 $O(T \log T)$ 内并行算出）[1]：

$$
Y = \overline{K} * X + X D^\top
$$

用一个标量算例即可验证两种视图的精确等价。设 $A = -1, B = C = 1, D = 0, \Delta = 1$，则 $\bar{A} = e^{-1} \approx 0.368$，$\bar{B} = 1 - e^{-1} \approx 0.632$。给定输入 $(x_1, x_2, x_3) = (1, 0, 1)$ 与 $h_0 = 0$：

- **递推视图**：$h_1 = 0.632$，$h_2 = 0.368 \times 0.632 \approx 0.233$，$h_3 = 0.368 \times 0.233 + 0.632 \times 1 \approx 0.718$。
- **卷积视图**：预先算出核系数 $K_0 = 0.632$、$K_1 = 0.368 \times 0.632 \approx 0.233$、$K_2 = 0.368^2 \times 0.632 \approx 0.086$，一步点积即得 $y_3 = K_0 x_3 + K_1 x_2 + K_2 x_1 = 0.632 + 0 + 0.086 = 0.718$。

一般稠密矩阵计算 $\bar{A}^j$ 依然昂贵。**S4（Structured State Space Sequence Model）** 将 HiPPO 矩阵分解为「对角阵加低秩项（DPLR）」结构，借助柯西核把全局卷积核构造降至近线性复杂度，首次让状态空间模型在超长序列基准上展现出实用竞争力 [1]。

---

## 选择性与并行扫描

### Mamba 选择性机制

固定 LTI 参数对序列中每个词元一视同仁，导致 S4 在**内容感知型任务**（如从噪音段落中精准记住并复述某个关键标识）上明显落后于注意力机制。**Mamba** 打破了时不变约束，让步长与读写投影直接由当前输入动态生成 [2]：

$$
\Delta_t = \operatorname{softplus}\!\left(W_\Delta x_t + b_\Delta\right), \qquad B_t = W_B x_t, \qquad C_t = W_C x_t
$$

$$
h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t + D x_t
$$

输入依赖的 $\Delta_t, B_t, C_t$ 构成了高效的内容选择闸门：遇到关键信息时拉大 $\Delta_t$ 与 $B_t$ 将其写入隐状态，遇到无关填充噪音时压小 $\Delta_t$ 让旧记忆几乎原封不动穿过当前步 [2]。

### 并行扫描与融合内核

参数随时间变化后，全局卷积核 $\overline{K}$ 不复存在，无法再用 FFT 卷积训练。Mamba 依托**线性递推的结合律**改用并行关联扫描（Parallel Associative Scan）恢复整段并行 [2]。

将每一步仿射状态更新 $h_t = a_t h_{t-1} + b_t$ 记作算子二元组 $(a_t, b_t)$，相邻两步的复合运算定义为：

$$
(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\; a_2 b_1 + b_2)
$$

该二元运算严格满足结合律 $\bigl((a_3, b_3) \circ (a_2, b_2)\bigr) \circ (a_1, b_1) = (a_3, b_3) \circ \bigl((a_2, b_2) \circ (a_1, b_1)\bigr)$，因此可以通过深度仅 $O(\log T)$ 的二叉树形前缀和在 GPU 上并行算出所有位置的状态。配合将离散化、扫描与读出融合在高速片上共享内存（SRAM）中完成的硬件感知内核，避免把膨胀后的中间状态张量反复写回慢速高带宽显存（HBM），Mamba 才真正把理论线性复杂度转化为实际高吞吐 [2]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 344" role="img" aria-labelledby="ssm-t-dual ssm-d-dual">
			<title id="ssm-t-dual">选择性状态空间模型的推理循环递推与训练并行关联扫描双视图</title>
			<desc id="ssm-d-dual">左栏展示推理期 O(1) 恒定状态循环递推：当前词元经输入映射动态生成步长 Δ_t 与 B_t、C_t，原地更新唯一固定维状态槽 h_t 并直接读出 y_t，不随上下文增长额外缓存；右栏展示训练期并行关联扫描树：各步仿射算子 (a_t, b_t) 依据结合律在片上高速内存中按 log T 层两两归约合成全部前缀状态，兼顾线性计算与并行吞吐。</desc>
			<defs>
				<marker id="ssm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ssm-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ssm-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="388" height="312" rx="10"/>
			<text class="t-kicker t-ok" x="32" y="38">01 · 推理视图 · 恒定状态循环递推（O(1) 步内存）</text>
			<rect class="r-user" x="36" y="72" width="76" height="44" rx="7"/>
			<text class="t-xs t-b t-ink" x="74" y="92" text-anchor="middle">输入 xₜ</text>
			<text class="t-xs t-m" x="74" y="108" text-anchor="middle">当前单步</text>
			<path class="ln" d="M116 94H154" marker-end="url(#ssm-ah-m)"/>
			<rect class="r-exec" x="160" y="64" width="120" height="60" rx="8"/>
			<text class="t-xs t-b t-exec" x="220" y="88" text-anchor="middle">选择性参数生成</text>
			<text class="t-xs t-mono t-m" x="220" y="108" text-anchor="middle">Δₜ , Bₜ , Cₜ = f(xₜ)</text>
			<path class="ln" d="M220 128V166" marker-end="url(#ssm-ah-m)"/>
			<rect class="r-ok" x="128" y="172" width="184" height="66" rx="10"/>
			<text class="t-s t-b t-ok" x="220" y="198" text-anchor="middle">固定维状态槽 hₜ</text>
			<text class="t-xs t-mono t-ink" x="220" y="220" text-anchor="middle">hₜ = Āₜ hₜ₋₁ + B̄ₜ xₜ</text>
			<path class="ln-ok" d="M128 205 C88 205, 88 264, 152 264 H220 V242" marker-end="url(#ssm-ah-ok)"/>
			<text class="t-xs t-ok" x="78" y="250">原地覆写</text>
			<path class="ln-model" d="M316 205H342" marker-end="url(#ssm-ah-mod)"/>
			<rect class="r-model" x="346" y="182" width="44" height="46" rx="7"/>
			<text class="t-xs t-b t-model" x="368" y="209" text-anchor="middle">yₜ</text>
			<text class="t-xs t-m" x="210" y="308" text-anchor="middle">无需 KV 缓存，每层状态体积与历史长度彻底解耦</text>
			<rect class="zone-subtle" x="420" y="16" width="444" height="312" rx="10"/>
			<text class="t-kicker t-model" x="436" y="38">02 · 训练视图 · 并行关联扫描（O(log T) 深度归约）</text>
			<rect class="tok-hi" x="444" y="68" width="84" height="36" rx="6"/><text class="t-xs t-mono t-ctx" x="486" y="90" text-anchor="middle">s₁=(a₁,b₁)</text>
			<rect class="tok-hi" x="546" y="68" width="84" height="36" rx="6"/><text class="t-xs t-mono t-ctx" x="588" y="90" text-anchor="middle">s₂=(a₂,b₂)</text>
			<rect class="tok-hi" x="648" y="68" width="84" height="36" rx="6"/><text class="t-xs t-mono t-ctx" x="690" y="90" text-anchor="middle">s₃=(a₃,b₃)</text>
			<rect class="tok-hi" x="750" y="68" width="84" height="36" rx="6"/><text class="t-xs t-mono t-ctx" x="792" y="90" text-anchor="middle">s₄=(a₄,b₄)</text>
			<path class="ln-model" d="M486 108 L534 150" marker-end="url(#ssm-ah-mod)"/>
			<path class="ln-model" d="M588 108 L544 150" marker-end="url(#ssm-ah-mod)"/>
			<path class="ln-model" d="M690 108 L738 150" marker-end="url(#ssm-ah-mod)"/>
			<path class="ln-model" d="M792 108 L748 150" marker-end="url(#ssm-ah-mod)"/>
			<rect class="r-model" x="484" y="156" width="112" height="38" rx="7"/><text class="t-xs t-mono t-b t-model" x="540" y="179" text-anchor="middle">s₂ ∘ s₁</text>
			<rect class="r-model" x="688" y="156" width="112" height="38" rx="7"/><text class="t-xs t-mono t-b t-model" x="744" y="179" text-anchor="middle">s₄ ∘ s₃</text>
			<path class="ln-model" d="M540 198 L636 238" marker-end="url(#ssm-ah-mod)"/>
			<path class="ln-model" d="M744 198 L648 238" marker-end="url(#ssm-ah-mod)"/>
			<rect class="r-obs" x="544" y="244" width="196" height="40" rx="8"/>
			<text class="t-xs t-b t-obs" x="642" y="268" text-anchor="middle">全前缀状态在片上 SRAM 并行输出</text>
			<text class="t-xs t-m" x="642" y="308" text-anchor="middle">相邻算子结合：(a₂,b₂) ∘ (a₁,b₁) = (a₂a₁ , a₂b₁+b₂)</text>
		</svg>
	</div>
	<figcaption>示意：选择性 SSM 在推理期以恒定大小隐状态逐步递推，在训练期借仿射结合律与片上融合扫描实现整段序列并行。</figcaption>
</figure>

后续的 **Mamba-2** 进一步揭示了**结构化状态空间对偶性（SSD，Structured State Space Duality）**：当状态转移退化为标量乘以单位阵时，选择性 SSM 与一类带半可分掩码的线性注意力严格等价，从而可直接借用 GPU 张量核心的高效分块矩阵乘法加速训练 [4]。

---

## 对比与混合架构

把选择性 SSM 与全局自注意力并置，可以清晰看到二者是一对**内存容量与精确召回之间的结构权衡**：

| 维度 | 全局自注意力（Transformer） | 选择性状态空间（Mamba） |
| --- | --- | --- |
| 历史载体 | 逐词元保留全部历史键值 | 压缩进固定维度隐状态（及短卷积缓冲） |
| 训练序列交互 | $O(T^2)$ 两两精确匹配 | $O(T)$ 并行扫描或分块对偶矩阵乘 |
| 推理每层状态 | 随上下文长度线性膨胀的 KV 缓存 | 恒定 $O(d \cdot N)$ 状态，与长度无关 |
| 精确长距检索 | 直接按内容随机访问任意历史词元 | 依赖压缩容量，极端大海捞针易被覆写 |

**固定维度状态不是免费午餐。** 尽管 SSM 在长序列吞吐与显存上优势明显，但在「精准复制数万词前出现过的随机编号」或强上下文学习任务上，有损压缩的隐状态天然逊于显式保存全部历史键值对的注意力层 [5]。

工业界由此演化出**混合 Transformer-SSM 架构**（典型代表如 **Jamba** [5]）：以较高比例的 Mamba 层承担主体序列建模与长程语境汇总，每隔若干层穿插一层标准注意力层提供精确的跨位置随机检索能力，并辅以混合专家（MoE）扩展参数容量。这样既把全模型的 KV 缓存压缩到纯 Transformer 的几分之一，又守住了长上下文精确召回与复杂推理的质量底线 [5]。

---

## 参考文献

- [1] [Gu, Goel & Ré (2022) · Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396)：提出 S4 模型，通过对角加低秩分解打通连续状态方程与全局并行卷积计算。
- [2] [Gu & Dao (2024) · Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)：引入输入依赖的选择性状态参数与硬件感知并行关联扫描内核。
- [3] [Gu et al. (2020) · HiPPO: Recurrent Memory with Optimal Polynomial Projections](https://arxiv.org/abs/2008.07669)：提出基于正交多项式投影的最优历史压缩算子，为深层状态空间模型提供长程记忆初始化理论。
- [4] [Dao & Gu (2024) · Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060)：提出结构化状态空间对偶性（SSD）与 Mamba-2，统一选择性 SSM 与线性注意力的分块矩阵乘法实现。
- [5] [Lieber et al. (2024) · Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887)：系统验证交替堆叠 Mamba 层与注意力层的混合大模型架构，在显存效率与长上下文召回间取得平衡。
