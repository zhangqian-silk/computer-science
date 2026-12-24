---
pageClass: cs-article
---

# 长上下文位置扩展

把预训练窗口为 $4\,096$ 的模型直接推理到 $32\,768$，即便显存足以容纳键值缓存，困惑度仍会在越过训练长度后断崖式飙升。原因在于旋转位置编码（RoPE）在训练期从未见过超长距离对应的低频旋转扇区与跨频相位组合。

**长上下文位置扩展**的核心任务是在不大规模重训的前提下，通过调整位置坐标或旋转频率，将目标长度 $L_{\text{target}}$ 下的相位分布重新拉回模型熟悉的几何区间。按对不同频段的处理精细度，主流方法依次演进为**位置插值（PI）**、**神经正切核感知缩放（NTK-Aware）**与**分频段外推（YaRN）** [1][2][3]。

---

## 位置插值与分辨率损耗

设原预训练长度为 $L_{\text{train}}$，目标扩展长度为 $L_{\text{target}}$，扩展倍率为 $s = L_{\text{target}} / L_{\text{train}} > 1$。**位置插值（PI，Position Interpolation）**对所有维度施加统一的线性压缩，把原位置索引 $t$ 替换为缩放坐标 $t' = t / s$ [1]：

$$
R_r^{\text{PI}}(t) = R_r\!\left(\frac{t}{s}\right), \qquad \theta_r^{\text{PI}} = \frac{\theta_r}{s}
$$

对于所有合法输入位置 $0 \le t < L_{\text{target}}$，映射后的有效坐标满足 $0 \le t' < L_{\text{train}}$，从而避免了低频维度旋转到训练未见的角度区间。

以 $L_{\text{train}} = 4\,096$、$L_{\text{target}} = 16\,384$（扩展倍率 $s = 4$）为例，索引映射如下：

| 原始位置 $t$ | 插值坐标 $t' = t / 4$ | 相邻词元相位步长比例 |
| ---: | ---: | ---: |
| $0$ | $0$ | $1/4$ |
| $4\,096$ | $1\,024$ | $1/4$ |
| $8\,192$ | $2\,048$ | $1/4$ |
| $16\,383$ | $4\,095.75$ | $1/4$ |

线性插值的代价十分直接：**高频维度与低频维度被一刀切地同等压缩。** 高频维度原本在训练窗口内早已旋转过数百圈，根本不存在外推越界问题；强行除以 $s$ 后，相邻词元间的相位步长缩为原来的 $1/s$，局部相对次序被挤成一团，导致近邻分辨能力下降，必须依赖较大规模的长序列继续训练来重新适应密集相位 [1][2]。

---

## 分频缩放与 YaRN

RoPE 的第 $r$ 个二维子空间对应角频率 $\theta_r = b^{-2r / d_{\text{head}}}$ 与波长 $\lambda_r = 2\pi / \theta_r$，其中 $d_{\text{head}}$ 为单头维度，$b$ 为基频超参数。在训练长度 $L_{\text{train}}$ 内，不同频段处于截然不同的旋转状态：

- **高频维度（$\lambda_r \ll L_{\text{train}}$）**：训练期间已完整转过多圈，所有相位角均充分见过，**无需插值压缩**。
- **低频维度（$\lambda_r > L_{\text{train}}$）**：训练期间尚未转满一圈，超出 $L_{\text{train}}$ 就会踏入全新角度区域，**必须插值压回**。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 340" role="img" aria-labelledby="lc-t-freq lc-d-freq">
			<title id="lc-t-freq">PI、NTK-Aware 与 YaRN 对高低频维度的波长缩放对比</title>
			<desc id="lc-d-freq">三条水平对齐的频段带自左向右从高频短波长过渡到低频长波长，竖直虚线标出波长等于训练长度的临界点：第一条 PI 对全频段统一除以 s，导致左侧高频分辨率受损；第二条 NTK-Aware 通过调大基频连续拉伸频率，左侧高频受扰较小但右侧极低频仍存在外推越界；第三条 YaRN 显式切分为高频保留原样、中频线性斜坡过渡、低频按倍率插值三段，并辅以注意力温度校正。</desc>
			<text class="t-kicker" x="24" y="26">高频维度（λ ≪ L_train，已转多圈）</text>
			<text class="t-kicker t-model" x="520" y="26" text-anchor="middle">临界点 λ ≈ L_train</text>
			<text class="t-kicker" x="896" y="26" text-anchor="end">低频维度（λ &gt; L_train，未满一圈）</text>
			<line class="ln-model dash" x1="520" y1="36" x2="520" y2="296"/>
			<text class="t-xs t-b t-ink" x="24" y="64">01 · PI 线性插值</text>
			<text class="t-xs t-m" x="24" y="82">θ' = θ / s</text>
			<rect class="r-bd-soft" x="170" y="48" width="346" height="44" rx="6"/>
			<text class="t-xs t-b t-bd" x="343" y="68" text-anchor="middle">高频同比例压扁（× 1/s）</text>
			<text class="t-xs t-m" x="343" y="84" text-anchor="middle">相邻词元挤在一起，局部精度受损</text>
			<rect class="r-ok" x="524" y="48" width="372" height="44" rx="6"/>
			<text class="t-xs t-b t-ok" x="710" y="68" text-anchor="middle">低频同比例压回训练范围（× 1/s）</text>
			<text class="t-xs t-m" x="710" y="84" text-anchor="middle">避免越界，需较多续训恢复局部能力</text>
			<text class="t-xs t-b t-ink" x="24" y="152">02 · NTK-Aware</text>
			<text class="t-xs t-m" x="24" y="170">b' = b · s^(d/(d−2))</text>
			<rect class="r-ctx" x="170" y="136" width="248" height="44" rx="6"/>
			<text class="t-xs t-b t-ctx" x="294" y="156" text-anchor="middle">高频近似保留（微幅降频）</text>
			<text class="t-xs t-m" x="294" y="172" text-anchor="middle">保护近邻分辨力</text>
			<rect class="r-wn" x="424" y="136" width="292" height="44" rx="6"/>
			<text class="t-xs t-b t-wn" x="570" y="156" text-anchor="middle">中低频按指数连续拉伸</text>
			<text class="t-xs t-m" x="570" y="172" text-anchor="middle">频段越低缩放幅度越大</text>
			<rect class="r-bd-soft dash" x="722" y="136" width="174" height="44" rx="6"/>
			<text class="t-xs t-b t-bd" x="809" y="156" text-anchor="middle">极低频仍有残余外推</text>
			<text class="t-xs t-m" x="809" y="172" text-anchor="middle">有效倍率略低于名义 s</text>
			<text class="t-xs t-b t-model" x="24" y="240">03 · YaRN 分频段</text>
			<text class="t-xs t-m" x="24" y="258">三段掩码 + 温度缩放</text>
			<rect class="r-ok" x="170" y="224" width="208" height="44" rx="6"/>
			<text class="t-xs t-b t-ok" x="274" y="244" text-anchor="middle">高圈数区（n_r &gt; β）：原样外推</text>
			<text class="t-xs t-m" x="274" y="260" text-anchor="middle">保持原始 θ，零分辨率损失</text>
			<rect class="r-model" x="384" y="224" width="178" height="44" rx="6"/>
			<text class="t-xs t-b t-model" x="473" y="244" text-anchor="middle">过渡区（α ≤ n_r ≤ β）</text>
			<text class="t-xs t-m" x="473" y="260" text-anchor="middle">斜坡函数 γ 平滑插值</text>
			<rect class="r-ctx-hi" x="568" y="224" width="328" height="44" rx="6"/>
			<text class="t-xs t-b t-ctx" x="732" y="244" text-anchor="middle">低圈数区（n_r &lt; α）：严格按 s 插值</text>
			<text class="t-xs t-m" x="732" y="260" text-anchor="middle">完全压回已见相位，配合 √(1/τ) 校正熵增</text>
			<text class="t-xs t-m" x="533" y="320" text-anchor="middle">维度索引 r：高频（短波长、负责局部相对顺序） ──────▶ 低频（长波长、负责全局长程定位）</text>
		</svg>
	</div>
	<figcaption>示意：三类 RoPE 扩展方法的核心差异在于如何分配高低频的缩放比例；YaRN 显式隔离高频外推区与低频插值区，兼顾局部精度与长程稳定。</figcaption>
</figure>

### NTK-Aware 缩放与调高基频

受神经正切核（NTK，Neural Tangent Kernel）频谱偏差启发，**NTK-Aware 缩放**不再缩小位置坐标，而是直接增大 RoPE 基频 $b$，使高频基本不变、低频成倍拉长 [2]：

$$
b' = b \cdot s^{\frac{d_{\text{head}}}{d_{\text{head}} - 2}}, \qquad \theta_r^{\text{NTK}} = (b')^{-2r / d_{\text{head}}}
$$

当 $r = 0$ 时 $\theta_0^{\text{NTK}} = 1$ 保持原样；当 $r = d_{\text{head}}/2 - 1$（最低频）时，频率精确缩小为原来的 $1/s$。与之同源的工程路线是直接调高基频并做长序列继续训练（ABF，Adjusted Base Frequency）[3]，例如将基频从 $10\,000$ 升至 $500\,000$ 以上，从根源上拉宽低频波长。

NTK-Aware 的短板在于：虽然最低频刚好压回 $1/s$，但次低频段的缩放幅度仍小于 $s$，导致部分低频维度在极端长度下依然会外推越界，且非均匀缩放会轻微改变注意力点积的方差分布。

### YaRN 分频段外推

**YaRN（Yet another RoPE extensioN）**用每个维度在原训练长度内旋转的圈数 $n_r = L_{\text{train}} / \lambda_r$ 作为判据，将全部维度显式划分为三段，对新频率执行分段线性融合 [2]：

$$
\theta_r^{\text{YaRN}} = (1 - \gamma(n_r)) \frac{\theta_r}{s} + \gamma(n_r)\,\theta_r
$$

其中分段斜坡函数 $\gamma(n_r)$ 由低频阈值 $\alpha$ 与高频阈值 $\beta$（论文对 LLaMA 系模型常用 $\alpha = 1, \beta = 32$）界定：

$$
\gamma(n_r) = \begin{cases} 0, & n_r < \alpha \quad \text{（纯低频：按 } s \text{ 完全插值）} \\ 1, & n_r > \beta \quad \text{（纯高频：保持原频率直接外推）} \\ \dfrac{n_r - \alpha}{\beta - \alpha}, & \alpha \le n_r \le \beta \quad \text{（中频：线性平滑过渡）} \end{cases}
$$

与此同时，序列拉长会使参与 $\operatorname{softmax}$ 的键数量成倍增加，注意力分布天然变得更平坦（熵增）。YaRN 在缩放点积前引入温度因子 $1/\tau$ 对分数整体提锐，其经验缩放公式为 [2]：

$$
\sqrt{\frac{1}{\tau}} = 0.1 \ln(s) + 1
$$

以扩展倍率 $s = 16$ 为例，$\sqrt{1/\tau} = 0.1 \ln(16) + 1 \approx 1.277$，只需在计算前将 $Q$ 与 $K$ 同时乘以 $1.277$ 即可零开销完成温度校正。后续的 LongRoPE 则进一步通过进化搜索为不同层、不同维度寻找非均匀缩放系数，并保留开头少量词元不插值，把有效扩展倍率推向更高区间 [4]。

| 方法 | 核心机制 | 优点 | 主要局限 |
| --- | --- | --- | --- |
| **PI**[1] | 全频段统一 $t' = t / s$ | 实现极简，低频完全不越界 | 压缩高频局部精度，高倍率需较多续训 |
| **NTK-Aware / ABF**[2][3] | 调大基频 $b'$ 非均匀拉长波长 | 保护高频，免微调下外推优于 PI | 部分低频仍有残余越界，高倍率下需续训对齐 |
| **YaRN**[2] | 按旋转圈数三段分频 + 温度校正 | 兼顾局部精度与低频稳定，极少续训即可收敛 | 引入 $\alpha, \beta$ 等超参，仍受限于模型信息整合能力 |
| **ALiBi**[5] | 分数加线性近距惩罚 $-m_h(i - j)$ | 无频率越界问题，长度接口天然可扩展 | 强近距衰减先验抑制极远距离精确检索 |

---

## 外推失效边界

修改位置映射函数只解决了「坐标合法」与「相位不崩塌」两件事，并不自动赋予模型长程推理能力。实践中，位置扩展存在三道明确的失效边界：

- **名义窗口不等于有效利用长度**：即便困惑度在目标长度上保持平稳，检索与多跳推理测试仍频繁出现 **Lost in the Middle（中间迷失）**现象——关键证据放在开头或结尾时召回率高，埋在长文正中时准确率显著下滑 [6]。
- **注意力熵稀释**：即便通过 YaRN 温度缩放调整全局锐度，当数十万个无关词元共享同一条 $\operatorname{softmax}$ 分母时，单个关键历史词元分得的注意力权重仍会被指数级稀释。
- **续训数据分布失配**：如果长上下文继续训练阶段只是把互不相干的短文档机械拼接到目标长度，模型并未学到真正的跨段检索与长程聚合模式，只在局部窗口内预测下一个词元，部署到真实长文档任务时依然失效。

因此，可靠的长上下文能力需要三项条件同时成立：位置频率几何稳定、包含真实长程依赖的继续训练数据，以及覆盖短窗口回归与「首—中—尾」全位置检索的系统验证。

---

## 参考文献

- [1] [Chen et al. (2023) Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)：提出 RoPE 位置插值（PI）并给出压缩倍率与微调分析。
- [2] [Peng et al. (2023) YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)：提出按波长圈数分频缩放的 YaRN 方法与注意力温度校正公式，并系统对比 NTK-Aware 缩放。
- [3] [Xiong et al. (2024) Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039)：研究调高 RoPE 基频（ABF）配合长序列继续训练的扩展规律。
- [4] [Ding et al. (2024) LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753)：利用非均匀维度搜索与渐进式扩展将上下文窗口推至超长尺度。
- [5] [Press et al. (2022) Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)：提出通过线性距离偏置实现长度外推的 ALiBi 机制。
- [6] [Liu et al. (2024) Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)：实证揭示长上下文中关键证据位于中部时的准确率退化现象。
