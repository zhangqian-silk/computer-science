---
pageClass: cs-article
---

# 循环神经网络

**循环神经网络（RNN，Recurrent Neural Network）** 取消了固定上下文窗口，转而用一个跨时间步复用的状态转移函数将变长输入压缩进固定维度的隐藏向量 [1]。虽然参数量不再随序列长度膨胀，但有限维度的持续覆写与长链梯度连乘决定了「能递推任意步」并不等于「能无损记住任意远的历史」[2]。

---

## 状态递推与计算展开

在经典 Elman 循环单元中，第 $t$ 步的输入向量 $x_t \in \mathbb{R}^{d_x}$ 与上一步隐藏状态 $h_{t-1} \in \mathbb{R}^{d_h}$ 经线性映射和非线性激活生成新状态 $h_t \in \mathbb{R}^{d_h}$ [3]：

$$
a_t = W_{xh} x_t + W_{hh} h_{t-1} + b_h, \qquad h_t = \tanh(a_t)
$$

当需要在每一步产生词表或类别预测时，输出层将 $h_t$ 投影为打分 $o_t$ 并经 Softmax 归一化：

$$
o_t = W_{hy} h_t + b_y, \qquad \hat{y}_t = \operatorname{softmax}(o_t)
$$

其中 $W_{xh} \in \mathbb{R}^{d_h \times d_x}$、$W_{hh} \in \mathbb{R}^{d_h \times d_h}$、$W_{hy} \in \mathbb{R}^{|\mathcal{V}| \times d_h}$ 在全部时间步之间严格共享。

用一维标量递推可以直观看到历史如何融入状态。令 $h_t = \tanh(0.5 x_t + 0.8 h_{t-1})$、初始状态 $h_0 = 0$，输入序列为 $(x_1, x_2, x_3) = (1, 0, 1)$：

$$
h_1 = \tanh(0.5) \approx 0.462, \qquad h_2 = \tanh(0.8 \times 0.462) \approx 0.354, \qquad h_3 = \tanh(0.5 + 0.8 \times 0.354) \approx 0.654
$$

第 $2$ 步输入为零，$h_2$ 依然非零，因为它继承了 $h_1$ 的残留记忆；第 $3$ 步则将新输入 $x_3$ 与衰减后的旧状态混合写入同一个标量。随着步数推进，早期细节在反复非线性变换中不断被新输入覆盖。

---

## 时间反向传播与梯度

RNN 按时间步展开后构成一个深度等于序列长度 $T$ 的共享权重计算图，参数更新采用**时间反向传播（BPTT，Backpropagation Through Time）** [2]。记总损失为各步损失之和 $\mathcal{L} = \sum_{t=1}^{T} \ell_t$，由于 $W_{hh}$ 在每一步都被复用，其总梯度等于各时间步局部贡献的累加。

跨步传递的关键在于远期状态 $h_t$ 对早期状态 $h_k$（$k < t$）的雅可比矩阵连乘：

$$
\frac{\partial h_t}{\partial h_k} = \prod_{j=k+1}^{t} \frac{\partial h_j}{\partial h_{j-1}}, \qquad \frac{\partial h_j}{\partial h_{j-1}} = \operatorname{diag}\!\left(1 - h_j^2\right) W_{hh}
$$

其中矩阵乘法按从晚到早的顺序左乘，不可交换次序。因为 $\tanh$ 导数 $1 - h_j^2 \in (0, 1]$，梯度行为主要由 $W_{hh}$ 的最大奇异值（或谱半径）主导 [2]：

- **梯度消失**：若每步局部雅可比的特征尺度长期小于 $1$，连乘随跨度 $t - k$ 指数衰减，远期损失几乎无法传回早期时间步，网络只能学到近距相关性。
- **梯度爆炸**：若特征尺度大于 $1$，连乘随步距指数放大，单次更新便会令参数剧烈震荡甚至数值溢出。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 356" role="img" aria-labelledby="rnn-t-bptt rnn-d-bptt">
			<title id="rnn-t-bptt">RNN 时间展开计算图与 BPTT 跨步梯度衰减/爆炸曲线</title>
			<desc id="rnn-d-bptt">上半区展示 RNN 沿时间步展开的状态链 h0 到 h4，实线表示前向共享 W_hh 传递，虚线弧表示从末步损失向早期状态回传的反向梯度；下半区共享横轴跨度，绘制两条指数梯度包络线：每步尺度 0.8 时连乘迅速逼近零形成梯度消失，每步尺度 1.2 时急剧抬升并在水平虚线 g_max 处被梯度裁剪截断。</desc>
			<defs>
				<marker id="rnn-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rnn-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rnn-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="848" height="148" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">01 · 时间展开与反向梯度路径（全步共享 W_hh）</text>
			<rect class="tok" x="36" y="76" width="56" height="36" rx="6"/>
			<text class="t-xs t-mono t-m" x="64" y="98" text-anchor="middle">h₀ = 0</text>
			<path class="ln" d="M96 94H142" marker-end="url(#rnn-ah-m)"/>
			<rect class="r-model" x="148" y="72" width="76" height="44" rx="8"/>
			<text class="t-s t-b t-model" x="186" y="92" text-anchor="middle">h₁</text>
			<text class="t-xs t-m" x="186" y="109" text-anchor="middle">x₁ → ŷ₁</text>
			<path class="ln" d="M228 94H296" marker-end="url(#rnn-ah-m)"/>
			<text class="t-xs t-mono t-m" x="262" y="86" text-anchor="middle">W_hh</text>
			<rect class="r-model" x="302" y="72" width="76" height="44" rx="8"/>
			<text class="t-s t-b t-model" x="340" y="92" text-anchor="middle">h₂</text>
			<text class="t-xs t-m" x="340" y="109" text-anchor="middle">x₂ → ŷ₂</text>
			<path class="ln" d="M382 94H450" marker-end="url(#rnn-ah-m)"/>
			<text class="t-xs t-mono t-m" x="416" y="86" text-anchor="middle">W_hh</text>
			<rect class="r-model" x="456" y="72" width="76" height="44" rx="8"/>
			<text class="t-s t-b t-model" x="494" y="92" text-anchor="middle">h₃</text>
			<text class="t-xs t-m" x="494" y="109" text-anchor="middle">x₃ → ŷ₃</text>
			<path class="ln" d="M536 94H624" marker-end="url(#rnn-ah-m)"/>
			<text class="t-xs t-m" x="580" y="86" text-anchor="middle">··· 跨 k 步</text>
			<rect class="r-exec" x="630" y="72" width="84" height="44" rx="8"/>
			<text class="t-s t-b t-exec" x="672" y="92" text-anchor="middle">hₜ</text>
			<text class="t-xs t-m" x="672" y="109" text-anchor="middle">xₜ → ℓₜ</text>
			<path class="ln-bd dash" d="M672 120C672 150 186 150 186 120" marker-end="url(#rnn-ah-bd)"/>
			<rect class="lbl-chip" x="336" y="132" width="212" height="22" rx="4"/>
			<text class="t-xs t-b t-bd" x="442" y="147" text-anchor="middle">BPTT 连乘：∏ diag(1 − hⱼ²) W_hh</text>
			<rect class="r-ctx" x="742" y="64" width="106" height="60" rx="8"/>
			<text class="t-xs t-b t-ctx" x="795" y="88" text-anchor="middle">共享梯度求和</text>
			<text class="t-xs t-mono t-m" x="795" y="108" text-anchor="middle">∑ ∂ℓₜ / ∂W_hh</text>
			<rect class="zone-subtle" x="16" y="180" width="848" height="160" rx="10"/>
			<text class="t-kicker t-bd" x="32" y="202">02 · 跨步雅可比连乘范数 ‖∂hₜ/∂hₖ‖ 随步距 (t − k) 的指数分化（标量示意）</text>
			<line class="ln-soft" x1="80" y1="308" x2="824" y2="308"/>
			<line class="ln-soft" x1="80" y1="216" x2="80" y2="308"/>
			<text class="t-xs t-m" x="70" y="226" text-anchor="end">高</text>
			<text class="t-xs t-m" x="70" y="276" text-anchor="end">1.0</text>
			<text class="t-xs t-m" x="70" y="310" text-anchor="end">0</text>
			<line class="ln-wn dash" x1="80" y1="234" x2="824" y2="234"/>
			<text class="t-xs t-b t-wn" x="820" y="226" text-anchor="end">梯度裁剪上限 g_max（仅拦爆炸，无法救回消失）</text>
			<path class="ln-bd" d="M84 272 C196 266, 290 250, 368 218"/>
			<path class="ln-wn" d="M368 234 L816 234"/>
			<circle class="r-bd" cx="368" cy="234" r="5"/>
			<text class="t-xs t-b t-bd" x="280" y="222">尺度 1.2 → 20 步膨胀至 38.3×</text>
			<path class="ln-ctx" d="M84 272 C210 294, 380 304, 816 306" marker-end="url(#rnn-ah-ctx)"/>
			<text class="t-xs t-b t-ctx" x="596" y="294">尺度 0.8 → 20 步衰减至 0.0115（远端梯度消失）</text>
			<text class="t-xs t-m" x="452" y="328" text-anchor="middle">时间步距 t − k（0 步 → 20 步）</text>
		</svg>
	</div>
	<figcaption>示意：时间展开中反复左乘同一权重矩阵使跨步梯度按步距呈指数分化；梯度裁剪可在阈值处拦住爆炸，却无法恢复已经衰减归零的远距信号。</figcaption>
</figure>

沿用前面的三步标量算例可以直接验证这一衰减：第 $2$ 步对第 $1$ 步的局部导数为 $0.8(1 - 0.354^2) \approx 0.700$，第 $3$ 步对第 $2$ 步为 $0.8(1 - 0.654^2) \approx 0.458$，跨越两步的直接梯度立刻跌至 $0.700 \times 0.458 \approx 0.321$。若每步平均尺度为 $0.8$，跨 $20$ 步后只剩 $0.8^{20} \approx 0.0115$；若尺度为 $1.2$，则飙升至 $1.2^{20} \approx 38.3$。

面对爆炸，工程上普遍采用**全局梯度范数裁剪（Gradient Clipping）** [2]：当总梯度向量 $g$ 的 $L_2$ 范数超过阈值 $g_{\max}$ 时，沿原方向整体缩回阈值以内（$g = 0$ 时保持为零）：

$$
g \leftarrow g \cdot \min\!\left(1,\; \frac{g_{\max}}{\|g\|_2}\right)
$$

梯度裁剪有效控制了发散，却对已经消失的远距梯度无能为力；改善远距传播需要改变状态更新结构本身（例如门控加性路径）。

---

## 截断反传与任务接口

### 截断时间反向传播

完整 BPTT 必须保存整条序列每一步的中间激活并在句尾一次性反向回传，面对超长文本或连续数据流时显存和延迟均难以承受。**截断时间反向传播（Truncated BPTT）** 将序列按固定跨度 $K$ 分段反向传播：隐藏状态 $h_t$ 跨段继续向前传递，但每隔 $K$ 步主动切断计算图，不再向更早时间步回传梯度。

- **前向记忆与反向信用分离**：前向状态仍可携带超出 $K$ 步的历史压缩信息，但模型无法通过梯度直接学习跨度大于 $K$ 的依赖关系。
- **重置语义必须显式区分**：切断梯度图不等于清空状态；只有在开启独立新序列时才应将 $h_t$ 重置为零向量。

### 序列接口与双向变体

依据哪些时间步挂载监督损失，同一循环主干可派生出不同的输入输出协议：

| 序列接口 | 监督位置 | 典型任务 |
| --- | --- | --- |
| 多对一（Many-to-One） | 仅读取末态或池化状态 | 情感分类、意图识别 |
| 对齐多对多（Aligned） | 每个输入步同步输出 | 词性标注、时序预测、自回归语言建模 |
| 非对齐多对多 | 由独立解码器动态生成 | 机器翻译、文本摘要 |

当整条输入在推理前全部已知时，**双向 RNN** 用前向与后向两条独立循环链分别扫描序列并在每个位置拼接状态 $[h_t^{\rightarrow}; h_t^{\leftarrow}]$，使每个位置同时看到左右上下文；但严格因果的在线生成只能使用单向递推。

---

## 语言建模与流式推理

将 RNN 用作自回归语言模型时，每一步读取真实词元的嵌入 $x_t$ 并预测下一词 $w_{t+1}$，总概率分解为：

$$
P(w_1, \ldots, w_T) = \prod_{t=1}^{T} P\!\left(w_t \mid h(w_{<t})\right)
$$

以句子「`<BOS>` 我 爱 学习 `<EOS>`」为例，第 $1$ 至第 $4$ 步依次输入 `<BOS>`、`我`、`爱`、`学习`，对应监督目标为 `我`、`爱`、`学习`、`<EOS>` [1]。训练期即便整句已知，前向仍须按 $h_1 \to h_2 \to h_3 \to h_4$ 顺序串行计算；同一批内的不同长度样本通过填充（Padding）对齐，并在状态更新与交叉熵损失中用掩码严格屏蔽填充位。

在线流式推理是 RNN 的固有优势所在 [4]：每一步只需保存当前固定大小的隐藏状态 $h_t$，显存占用恒为 $O(d_h)$，与已经处理过的历史长度无关。自回归生成时从 `<BOS>` 与 $h_0$ 出发，将每步采样得到的词元 $\hat{w}_t$ 送入下一步输入，直至生成 `<EOS>` 或触达长度上限。需要注意，一旦某一步生成出错，错误词元会被立刻写入后续状态并沿生成链持续累积。

---

## 架构权衡与边界

RNN 用极简的递归结构实现了变长序列建模与恒定内存流式推理，但其固有瓶颈也非常明确：

- **时间串行难以并行**：第 $t$ 步必须等待 $h_{t-1}$ 算完，训练吞吐难以吃满现代 GPU 的大规模矩阵算力。
- **信息路径随距离线性拉长**：任意两位置间需经过 $O(|i - j|)$ 次非线性覆写，远距细节极易被固定维度状态稀释。
- **长程优化不稳定**：雅可比连乘引发梯度消失与爆炸，限制了有效依赖跨度。

因此，在需要大规模并行预训练或精准长距检索的场景中，门控循环网络、全局注意力主干与结构化状态空间模型逐步接替了基础 RNN；但在算力受限的端侧流式传感、极低延迟在线状态估计等任务上，紧凑的循环状态仍有工程价值。

---

## 参考文献

- [1] [Mikolov et al. (2010) · Recurrent Neural Network Based Language Model](https://www.isca-archive.org/interspeech_2010/mikolov10_interspeech.html)：将简单循环神经网络成功应用于大规模语言建模，显著降低相对 N-gram 的困惑度。
- [2] [Pascanu, Mikolov & Bengio (2013) · On the Difficulty of Training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063)：从雅可比连乘的几何角度严格分析梯度消失与爆炸机理，并提出全局范数梯度裁剪。
- [3] [PyTorch Documentation · torch.nn.RNN](https://pytorch.org/docs/stable/generated/torch.nn.RNN.html)：标准多层 Elman RNN 状态转移方程、张量形状与双向接口的官方参考实现规范。
- [4] [Graves (2013) · Generating Sequences With Recurrent Neural Networks](https://arxiv.org/abs/1308.0850)：系统展示循环神经网络在离散文本与连续笔迹上的自回归序列生成能力。
