---
pageClass: cs-article
---

# 长短期记忆网络

**长短期记忆网络（LSTM，Long Short-Term Memory）** 将「内部长期记忆」与「对外输出状态」拆成两条通道：细胞状态 $c_t$ 通过门控加性路径近恒等地跨越时间步，隐藏状态 $h_t$ 则是对细胞状态的受控读出 [1][2]。这一结构大幅改善了长程误差信号的传播条件，但它依然是固定容量、按时间串行递推的循环模型。

---

## 细胞状态与三门控

标准现代 LSTM（含遗忘门，无窥孔连接）在时间步 $t$ 将当前输入 $x_t \in \mathbb{R}^{d_x}$ 与上一步隐藏状态 $h_{t-1} \in \mathbb{R}^{d_h}$ 拼接，统一计算出遗忘门 $f_t$、输入门 $i_t$、输出门 $o_t$ 以及候选记忆 $\tilde{c}_t$ [2][3]：

$$
\begin{aligned}
f_t &= \sigma\!\left(W_f [x_t; h_{t-1}] + b_f\right) \\
i_t &= \sigma\!\left(W_i [x_t; h_{t-1}] + b_i\right) \\
o_t &= \sigma\!\left(W_o [x_t; h_{t-1}] + b_o\right) \\
\tilde{c}_t &= \tanh\!\left(W_c [x_t; h_{t-1}] + b_c\right)
\end{aligned}
$$

随后以逐元素乘加更新细胞状态 $c_t \in \mathbb{R}^{d_h}$，并受控读出对外隐藏状态 $h_t \in \mathbb{R}^{d_h}$：

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)
$$

其中 $\sigma(\cdot)$ 为输出落在 $(0, 1)$ 区间的 Sigmoid 函数，$\odot$ 为逐元素乘积。三个门控均按**特征维度独立取值**，允许网络在同一时刻保留部分维度的旧记忆，同时覆写另一些维度。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 336" role="img" aria-labelledby="lstm-t-cell lstm-d-cell">
			<title id="lstm-t-cell">LSTM 细胞状态高速公路、三门控读写机理与 GRU 精简对照</title>
			<desc id="lstm-d-cell">左侧主区展示 LSTM 单元内部：顶部一条粗实鼠尾草绿高速公路贯穿旧细胞状态 c_{t-1} 到新细胞状态 c_t，仅经过遗忘门逐元素相乘与输入门候选相加，绕开非线性激活；下方输入拼接向量分别驱动遗忘、输入与输出三扇控制闸门并读出隐藏状态 h_t。右侧独立栏以精简槽位对照 GRU：合并 c_t 与 h_t 为单一状态，用更新门 z_t 同步控制保留与写入。</desc>
			<defs>
				<marker id="lstm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="lstm-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="lstm-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="584" height="304" rx="10"/>
			<text class="t-kicker t-ok" x="32" y="38">LSTM CELL · 细胞状态高速公路（仅做逐元素线性乘加）</text>
			<rect class="r-ok" x="28" y="64" width="60" height="34" rx="6"/>
			<text class="t-s t-b t-ok" x="58" y="86" text-anchor="middle">cₜ₋₁</text>
			<path class="ln-ok" d="M92 81H168" marker-end="url(#lstm-ah-ok)"/>
			<circle class="r-ok" cx="186" cy="81" r="14"/>
			<text class="t-s t-b t-ok" x="186" y="86" text-anchor="middle">×</text>
			<path class="ln-ok" d="M204 81H332" marker-end="url(#lstm-ah-ok)"/>
			<circle class="r-ok" cx="350" cy="81" r="14"/>
			<text class="t-s t-b t-ok" x="350" y="86" text-anchor="middle">+</text>
			<path class="ln-ok" d="M368 81H516" marker-end="url(#lstm-ah-ok)"/>
			<rect class="r-ok" x="522" y="64" width="60" height="34" rx="6"/>
			<text class="t-s t-b t-ok" x="552" y="86" text-anchor="middle">cₜ</text>
			<text class="t-xs t-ok t-sb" x="268" y="69" text-anchor="middle">近恒等直通（fₜ → 1）</text>
			<path class="ln" d="M186 196V99" marker-end="url(#lstm-ah-m)"/>
			<path class="ln" d="M292 196V162H334" marker-end="url(#lstm-ah-m)"/>
			<path class="ln" d="M350 144V99" marker-end="url(#lstm-ah-m)"/>
			<path class="ln" d="M408 196V162H366" marker-end="url(#lstm-ah-m)"/>
			<path class="ln" d="M460 81V136" marker-end="url(#lstm-ah-m)"/>
			<path class="ln" d="M498 196V176H476" marker-end="url(#lstm-ah-m)"/>
			<path class="ln-model" d="M478 156H518" marker-end="url(#lstm-ah-mod)"/>
			<circle class="r-exec" cx="350" cy="162" r="14"/>
			<text class="t-s t-b t-exec" x="350" y="167" text-anchor="middle">×</text>
			<rect class="card" x="434" y="140" width="52" height="32" rx="6"/>
			<text class="t-xs t-b t-ink" x="460" y="160" text-anchor="middle">tanh·×</text>
			<rect class="r-model" x="522" y="139" width="60" height="34" rx="6"/>
			<text class="t-s t-b t-model" x="552" y="161" text-anchor="middle">hₜ</text>
			<rect class="r-wn" x="148" y="198" width="76" height="44" rx="7"/>
			<text class="t-xs t-b t-wn" x="186" y="218" text-anchor="middle">遗忘门 fₜ</text>
			<text class="t-xs t-mono t-m" x="186" y="234" text-anchor="middle">σ(·) 留多少</text>
			<rect class="r-exec" x="254" y="198" width="76" height="44" rx="7"/>
			<text class="t-xs t-b t-exec" x="292" y="218" text-anchor="middle">输入门 iₜ</text>
			<text class="t-xs t-mono t-m" x="292" y="234" text-anchor="middle">σ(·) 写多少</text>
			<rect class="r-ctx" x="370" y="198" width="76" height="44" rx="7"/>
			<text class="t-xs t-b t-ctx" x="408" y="218" text-anchor="middle">候选 c̃ₜ</text>
			<text class="t-xs t-mono t-m" x="408" y="234" text-anchor="middle">tanh(·) 内容</text>
			<rect class="r-obs" x="460" y="198" width="76" height="44" rx="7"/>
			<text class="t-xs t-b t-obs" x="498" y="218" text-anchor="middle">输出门 oₜ</text>
			<text class="t-xs t-mono t-m" x="498" y="234" text-anchor="middle">σ(·) 露多少</text>
			<rect class="r-user" x="148" y="268" width="388" height="34" rx="7"/>
			<text class="t-xs t-b t-ink" x="342" y="289" text-anchor="middle">拼接输入 [xₜ ; hₜ₋₁] 同时送入四组线性映射</text>
			<rect class="zone-subtle" x="616" y="16" width="248" height="304" rx="10"/>
			<text class="t-kicker t-model" x="632" y="38">GRU · 精简两门控对照</text>
			<rect class="r-ctx" x="632" y="64" width="216" height="58" rx="8"/>
			<text class="t-xs t-b t-ctx" x="740" y="86" text-anchor="middle">合并细胞与隐藏状态</text>
			<text class="t-xs t-m" x="740" y="106" text-anchor="middle">仅维护单一状态 hₜ，省去输出门</text>
			<rect class="r-obs" x="632" y="138" width="216" height="68" rx="8"/>
			<text class="t-xs t-b t-obs" x="740" y="160" text-anchor="middle">更新门 zₜ 耦合遗忘与写入</text>
			<text class="t-xs t-mono t-ink" x="740" y="182" text-anchor="middle">hₜ = (1−zₜ)⊙hₜ₋₁ + zₜ⊙h̃ₜ</text>
			<rect class="r-wn" x="632" y="222" width="216" height="80" rx="8"/>
			<text class="t-xs t-b t-wn" x="740" y="244" text-anchor="middle">重置门 rₜ 控候选依赖</text>
			<text class="t-xs t-m" x="740" y="264" text-anchor="middle">3 组投影（LSTM 约 75% 参数）</text>
			<text class="t-xs t-m" x="740" y="284" text-anchor="middle">h̃ₜ = tanh(W[xₜ ; rₜ⊙hₜ₋₁])</text>
		</svg>
	</div>
	<figcaption>示意：LSTM 用独立细胞状态与三扇门控将长期保存、写入与外部读出解耦；GRU 将双状态合一并以单门耦合保留与写入，换取更低参数成本。</figcaption>
</figure>

以单个标量维度演示三步门控读写。设初始状态 $c_0 = 0$，各步门控取值如下：

| 时间步 $t$ | 遗忘门 $f_t$ | 输入门 $i_t$ | 候选值 $\tilde{c}_t$ | 输出门 $o_t$ | 细胞状态 $c_t$ | 隐藏状态 $h_t$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | $0.90$ | $0.80$ | $0.50$ | $0.70$ | $0.40$ | $0.266$ |
| 2 | $0.95$ | $0.10$ | $0.20$ | $0.60$ | $0.40$ | $0.228$ |
| 3 | $0.80$ | $0.70$ | $-0.30$ | $0.90$ | $0.11$ | $0.099$ |

第 $1$ 步大幅写入（$c_1 = 0.90 \times 0 + 0.80 \times 0.50 = 0.40$）；第 $2$ 步调高遗忘门、压低输入门，使记忆几乎原封不动保留（$c_2 = 0.95 \times 0.40 + 0.10 \times 0.20 = 0.40$）；第 $3$ 步引入负向新证据覆写旧状态（$c_3 = 0.80 \times 0.40 - 0.70 \times 0.30 = 0.11$），同时打开输出门将更新后的结果暴露给下游。

---

## 加性路径与反向传播

普通 RNN 每一步都将状态乘以稠密矩阵 $W_{hh}$ 再压入 $\tanh$，导致跨步梯度不可避免地连乘衰减或爆炸。LSTM 的细胞状态只经历逐元素乘法与加法，固定门控值时，第 $r$ 个分量跨步的直接偏导简化为：

$$
\left.\frac{\partial c_{t, r}}{\partial c_{k, r}}\right|_{\text{direct}} = \prod_{j=k+1}^{t} f_{j, r}
$$

**只要相关维度上的遗忘门 $f_{j, r}$ 接近 $1$，误差信号就能沿细胞通道近乎无损地向早期时间步回传。** 工程上常将遗忘门偏置 $b_f$ 初始化为正数（如 $+1$），引导训练初期默认保持记忆通路畅通，随后再按任务需要学会主动清零无用状态 [2][3]。

实际训练中的 BPTT 同样需要完整回传全部四条分支。记 $\bar{h}_t = \partial \mathcal{L} / \partial h_t$ 为当前任务头及未来门网络回传至 $h_t$ 的总梯度，$\bar{c}_t^{\mathrm{future}}$ 为未来沿直接细胞通道传回的梯度，则当前细胞总梯度与各分支梯度为：

$$
\bar{c}_t = \bar{c}_t^{\mathrm{future}} + \bar{h}_t \odot o_t \odot \left(1 - \tanh^2(c_t)\right)
$$

$$
\bar{f}_t = \bar{c}_t \odot c_{t-1}, \qquad \bar{i}_t = \bar{c}_t \odot \tilde{c}_t, \qquad \bar{\tilde{c}}_t = \bar{c}_t \odot i_t, \qquad \bar{c}_{t-1}^{\mathrm{direct}} = \bar{c}_t \odot f_t
$$

随后 $\bar{f}_t, \bar{i}_t, \bar{o}_t, \bar{\tilde{c}}_t$ 分别乘以各自激活函数导数并经权重转置流回 $[x_t; h_{t-1}]$，其中 $h_{t-1}$ 分量累加至 $\bar{h}_{t-1}$。

需要注意的是，加性路径是**改善**而非彻底消除衰减：若各步遗忘门持续为 $0.9$，跨 $20$ 步后直接保留比例仍会降到 $0.9^{20} \approx 0.122$；当门值过度饱和贴近 $0$ 或 $1$ 时，Sigmoid 自身导数也会趋近于零。大规模消融实验表明，遗忘门与输出激活是 LSTM 性能最敏感的核心部件 [3]。

---

## 参数与 GRU 对照

单层 LSTM 的四组仿射变换在实现中常合并为一次矩阵乘法，共享参数矩阵 $W \in \mathbb{R}^{4 d_h \times (d_x + d_h)}$ 与偏置 $b \in \mathbb{R}^{4 d_h}$，总参数量为：

$$
N_{\mathrm{LSTM}} = 4 d_h (d_x + d_h + 1)
$$

以 $d_x = 64, d_h = 128$ 为例，单层 LSTM 需要 $4 \times 128 \times 193 = 98\,816$ 个参数，恰好是同维度简单 Elman RNN（$24\,704$）的 $4$ 倍（部分框架分别保存输入偏置与循环偏置，会多出 $4 d_h$ 个标量）。

**门控循环单元（GRU，Gated Recurrent Unit）** 在保持门控思想的前提下简化了内部结构 [4]：它取消独立的细胞状态，只维护单一隐藏状态 $h_t$，用更新门 $z_t$ 同时承担遗忘旧状态与写入新候选的职责，另设重置门 $r_t$ 控制候选计算对旧状态的依赖程度：

$$
z_t = \sigma\!\left(W_z [x_t; h_{t-1}] + b_z\right), \qquad r_t = \sigma\!\left(W_r [x_t; h_{t-1}] + b_r\right)
$$

$$
\tilde{h}_t = \tanh\!\left(W_h [x_t; r_t \odot h_{t-1}] + b_h\right), \qquad h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
$$

| 维度 | LSTM | GRU |
| --- | --- | --- |
| 内部状态 | 双状态 $(c_t, h_t)$，记忆与输出分离 | 单状态 $h_t$，记忆直接对外暴露 |
| 门控数量 | 3 个（遗忘、输入、输出） | 2 个（更新、重置） |
| 单层参数量 | $4 d_h(d_x + d_h + 1)$ | $3 d_h(d_x + d_h + 1)$ |
| 读写控制 | 遗忘与写入独立调节 | 通过 $(1 - z_t)$ 与 $z_t$ 严格互补 |

在多数序列建模基准上，LSTM 与 GRU 的最终精度接近，GRU 凭少约 $25\%$ 的参数量在小数据和低延迟场景更有优势，而 LSTM 在需要精确计数或长期隔离内部记忆与外部输出的任务上略占上风 [3][5]。

---

## 在线状态与边界

流式推理时，LSTM 必须成对缓存每层的 $(c_t, h_t)$：新样本到来仅做一次门控更新，内存恒定为 $O(L \cdot d_h)$，不随历史长度增长。工程管理必须显式处理三条边界：新序列开始时清零 $(c_0, h_0)$；批处理中提前结束的样本须用掩码冻结状态防污染；双向 LSTM 需要完整输入，不能直接套用于严格因果在线场景。

尽管门控机制让有效记忆跨度远超普通 RNN，LSTM 依然无法摆脱循环架构的两条根本约束：**时间维必须串行计算**，难以发挥大规模并行训练硬件的吞吐；**有限维度状态必然存在信息容量瓶颈**，在需要精确检索远距细粒度信息的长上下文任务中，让位于支持直接跨位置读取或高效并行扫描的现代序列主干。

---

## 参考文献

- [1] [Hochreiter & Schmidhuber (1996) · LSTM can Solve Hard Long Time Lag Problems](https://proceedings.neurips.cc/paper/1996/hash/a4d2f0d23dcc84ce983ff9157f8b7f88-Abstract.html)：LSTM 早期会议原始论文，确立恒定误差旋转木马（CEC）以解决长跨度梯度消失。
- [2] [Gers, Schraudolph & Schmidhuber (2002) · Learning Precise Timing with LSTM Recurrent Networks](https://www.jmlr.org/papers/v3/gers02a.html)：系统阐述带遗忘门与门控改进的现代 LSTM 结构及精确时序建模能力。
- [3] [Greff et al. (2015) · LSTM: A Search Space Odyssey](https://arxiv.org/abs/1503.04069)：对八种 LSTM 变体开展大规模受控消融，证实遗忘门和输出激活最为关键。
- [4] [Cho et al. (2014) · Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://aclanthology.org/D14-1179/)：正式提出门控循环单元（GRU）并将其用于统计机器翻译编码与解码。
- [5] [Chung et al. (2014) · Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling](https://arxiv.org/abs/1412.3555)：在语音与序列任务上系统对比普通 RNN、LSTM 与 GRU 的表现与收敛速度。
