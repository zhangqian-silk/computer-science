---
pageClass: cs-article
---

# 神经网络训练基础

神经网络是由可训练参数 $\theta$ 控制的复合可微函数。训练的过程并不把单个正确答案死记在某一行权重里，而是先沿前向计算图评估当前预测的误差，再借助反向传播把损失对每个参数的敏感度回传，最后由优化器沿下降方向迭代更新共享权重。

---

## 前向计算与激活

最基础的神经网络层由一次仿射变换与一次逐元素非线性映射串联构成：

$$
z = W x + b, \qquad h = \phi(z)
$$

其中输入向量 $x \in \mathbb{R}^{d_{\text{in}}}$，权重矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，偏置 $b$、线性输出 $z$ 与激活输出 $h$ 均属于 $\mathbb{R}^{d_{\text{out}}}$。矩阵 $W$ 负责线性重组特征；若缺少非线性激活函数 $\phi$，无论堆叠多少层，$W_2(W_1 x)$ 仍退化为单层线性变换。多个算子首尾相连构成有向无环计算图（DAG，Directed Acyclic Graph），前向传播按拓扑顺序求值并缓存必要中间量，为反向求导提供局部输入。

| 激活函数 | 数学形式 | 梯度特性与常见定位 |
| --- | --- | --- |
| Sigmoid | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | 输出落在 $(0, 1)$，两端饱和时导数趋近 $0$；多用于二分类概率或门控开关 |
| Tanh | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | 输出以 $0$ 为中心落在 $(-1, 1)$，两端同样存在梯度饱和；常见于循环单元状态 |
| ReLU | $\max(0, z)$ | 正半轴导数恒为 $1$、计算极简；负半轴导数为 $0$，可能引发神经元失活 |
| GELU [1] | $z \cdot \Phi(z)$ | 按标准正态累积分布 $\Phi(z)$ 平滑门控，在负区间保留微弱非零梯度；广泛用于现代 Transformer 前馈层 |

激活函数的选型必须与参数初始化尺度、归一化层及残差拓扑协同匹配，脱离整体深度谈激活优劣没有意义。

---

## 概率与损失函数

多分类模型末层通常直接输出未经归一化的实数分数（Logits）$z \in \mathbb{R}^C$，再经 $\operatorname{softmax}$ 映射为 $C$ 个类别上的概率分布：

$$
p_i = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}
$$

设真实类别为 $y \in \{1, \ldots, C\}$，单样本交叉熵损失（Cross-Entropy Loss）定义为真实类别预测概率的负对数：

$$
\mathcal{L} = -\log p_y
$$

将 $\operatorname{softmax}$ 与交叉熵合并求导，损失对任意未归一化分数 $z_i$ 的梯度具有极其简洁的解析形式：

$$
\frac{\partial \mathcal{L}}{\partial z_i} = p_i - \mathbb{1}[i = y]
$$

其中指示函数 $\mathbb{1}[i = y]$ 在 $i = y$ 时取 $1$，其余取 $0$。取三分类数值例子验证：设真实类别 $y = 1$，当前预测概率 $p = (0.20, 0.50, 0.30)$，则损失 $\mathcal{L} = -\log 0.20 \approx 1.609$，对 logits 的梯度为 $(-0.80, +0.50, +0.30)$。沿负梯度更新时，真实类得分被大幅推高（$+0.80$ 方向），两个错误类则按各自当前概率比例被压低。语言模型的下一词元预测，本质是在序列每个位置对整个词表执行一次高维交叉熵分类。

连续数值回归任务无需 $\operatorname{softmax}$，通常直接最小化均方误差（MSE，Mean Squared Error）：

$$
\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2
$$

损失函数刻画的是可微分的优化代理目标，与最终业务指标之间仍存在差距：语言模型交叉熵下降说明对语料分布拟合更好，但不能自动保证推理逻辑严密或事实准确。

---

## 反向传播与梯度流

设标量损失 $\mathcal{L}$ 经由中间量 $z$ 依赖参数 $w$，链式法则把整体偏导拆解为上游梯度与当前算子局部导数的乘积 [2]：

$$
\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial z} \cdot \frac{\partial z}{\partial w}
$$

反向传播（Backpropagation）从标量损失出发，沿计算图逆序遍历每个算子。每个算子只需接收上游传来的梯度，并结合前向缓存的局部输入，同时算出两类结果：**本层参数的梯度**（用于更新权重）和**传给前一层的输入梯度**（用于继续回传）。若同一中间变量分叉流入多条下游路径，其总梯度等于各路径回传梯度之和。

对线性层 $z = W x + b$，记上游梯度 $g_z = \partial \mathcal{L} / \partial z \in \mathbb{R}^{d_{\text{out}}}$，三条局部反向规则为：

$$
\frac{\partial \mathcal{L}}{\partial W} = g_z x^\top, \qquad \frac{\partial \mathcal{L}}{\partial b} = g_z, \qquad \frac{\partial \mathcal{L}}{\partial x} = W^\top g_z
$$

观察形状即可验证正确性：$g_z$ 为 $[d_{\text{out}}, 1]$、$x^\top$ 为 $[1, d_{\text{in}}]$，外积正好与 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 同形状；$W^\top g_z$ 形状为 $[d_{\text{in}}, 1]$，正好与输入 $x$ 对齐。

用最小标量算例完整走一遍双轨数据流：取线性预测 $\hat{y} = w x$ 与平方损失 $\mathcal{L} = \frac{1}{2}(\hat{y} - y)^2$，代入 $x = 2$、$y = 6$、初始权重 $w = 1$ 与学习率 $\eta = 0.1$：

1. **前向求值**：$\hat{y} = 1 \times 2 = 2$，误差 $e = \hat{y} - y = -4$，损失 $\mathcal{L} = \frac{1}{2}(-4)^2 = 8$；
2. **反向求导**：上游 $\frac{\partial \mathcal{L}}{\partial e} = e = -4$，经乘法节点分别得到 $\frac{\partial \mathcal{L}}{\partial w} = (-4) \times x = -8$ 与 $\frac{\partial \mathcal{L}}{\partial x} = (-4) \times w = -4$；
3. **参数更新**：$w_{\text{new}} = 1 - 0.1 \times (-8) = 1.8$。新权重将预测值从 $2$ 推向 $3.6$，损失从 $8$ 骤降至 $2.88$。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 284" role="img" aria-labelledby="nnb-t-bprop nnb-d-bprop">
			<title id="nnb-t-bprop">单步计算图上的前向激活值与反向梯度双轨流动</title>
			<desc id="nnb-d-bprop">以 y_hat = w * x 与 L = 0.5 * (y_hat - y)^2 为例，双轨并置展示同一张计算图上的两种流动：上方实线向右传递前向数值（x=2 与 w=1 相乘得 y_hat=2，与目标 y=6 作差得 e=-4，平方折半得损失 L=8）；下方虚线向左回传局部偏导乘积（从 dL/dL=1 起步，经平方节点得 dL/de=-4，经乘法节点分流回传 dL/dw=-8 与 dL/dx=-4），并触发左侧权重节点按学习率 0.1 将 w 从 1.0 更新为 1.8。</desc>
			<defs>
				<marker id="nnb-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nnb-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nnb-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">FORWARD PASS · 上轨实线向右计算激活与损失（缓存局部输入）</text>
			<text class="t-kicker t-exec" x="876" y="264" text-anchor="end">BACKWARD PASS · 下轨虚线向左乘以局部导数回传梯度</text>
			<path class="ln" d="M148 84 H232" marker-end="url(#nnb-ah-m)"/>
			<path class="ln" d="M148 164 C192 164 196 112 232 112" marker-end="url(#nnb-ah-m)"/>
			<path class="ln" d="M352 98 H448" marker-end="url(#nnb-ah-m)"/>
			<path class="ln" d="M568 98 H664" marker-end="url(#nnb-ah-m)"/>
			<path class="ln" d="M784 98 H824" marker-end="url(#nnb-ah-m)"/>
			<path class="ln-exec dash" d="M824 148 H784" marker-end="url(#nnb-ah-ex)"/>
			<path class="ln-exec dash" d="M664 148 H568" marker-end="url(#nnb-ah-ex)"/>
			<path class="ln-exec dash" d="M448 148 H352" marker-end="url(#nnb-ah-ex)"/>
			<path class="ln-exec dash" d="M232 148 C196 148 192 184 152 184" marker-end="url(#nnb-ah-ex)"/>
			<path class="ln-ok" d="M86 208 V238 H228" marker-end="url(#nnb-ah-ok)"/>
			<rect class="r-user" x="24" y="58" width="124" height="52" rx="8"/>
			<text class="t-s t-b t-user" x="86" y="80" text-anchor="middle">输入 x = 2</text>
			<text class="t-xs t-m" x="86" y="98" text-anchor="middle">目标 y = 6</text>
			<rect class="r-model" x="24" y="140" width="124" height="64" rx="8"/>
			<text class="t-s t-b t-model" x="86" y="164" text-anchor="middle">参数 w = 1.0</text>
			<text class="t-xs t-exec t-sb" x="86" y="186" text-anchor="middle">收到 ∂L/∂w = -8</text>
			<rect class="r-ctx" x="236" y="64" width="116" height="104" rx="10"/>
			<text class="t-s t-b t-ink" x="294" y="92" text-anchor="middle">乘法算子</text>
			<text class="t-xs t-mono t-ctx" x="294" y="112" text-anchor="middle">ŷ = w · x = 2</text>
			<line class="ln-soft" x1="252" y1="126" x2="336" y2="126"/>
			<text class="t-xs t-mono t-exec" x="294" y="146" text-anchor="middle">∂ŷ/∂w = x = 2</text>
			<rect class="r-ctx" x="452" y="64" width="116" height="104" rx="10"/>
			<text class="t-s t-b t-ink" x="510" y="92" text-anchor="middle">残差算子</text>
			<text class="t-xs t-mono t-ctx" x="510" y="112" text-anchor="middle">e = ŷ - y = -4</text>
			<line class="ln-soft" x1="468" y1="126" x2="552" y2="126"/>
			<text class="t-xs t-mono t-exec" x="510" y="146" text-anchor="middle">∂e/∂ŷ = 1</text>
			<rect class="r-ctx" x="668" y="64" width="116" height="104" rx="10"/>
			<text class="t-s t-b t-ink" x="726" y="92" text-anchor="middle">平方损失</text>
			<text class="t-xs t-mono t-ctx" x="726" y="112" text-anchor="middle">L = ½ e² = 8</text>
			<line class="ln-soft" x1="684" y1="126" x2="768" y2="126"/>
			<text class="t-xs t-mono t-exec" x="726" y="146" text-anchor="middle">∂L/∂e = e = -4</text>
			<rect class="r-obs" x="828" y="76" width="52" height="92" rx="8"/>
			<text class="t-s t-b t-obs" x="854" y="106" text-anchor="middle">标量</text>
			<text class="t-xs t-mono t-ink" x="854" y="126" text-anchor="middle">L=8</text>
			<text class="t-xs t-mono t-exec" x="854" y="148" text-anchor="middle">g=1</text>
			<text class="t-xs t-mono t-m" x="400" y="88" text-anchor="middle">ŷ=2</text>
			<text class="t-xs t-mono t-m" x="616" y="88" text-anchor="middle">e=-4</text>
			<text class="t-xs t-mono t-exec" x="616" y="168" text-anchor="middle">g_e=-4</text>
			<text class="t-xs t-mono t-exec" x="400" y="168" text-anchor="middle">g_ŷ=-4</text>
			<rect class="r-ok" x="232" y="218" width="296" height="40" rx="8"/>
			<text class="t-xs t-mono t-b t-ok" x="380" y="242" text-anchor="middle">更新：w_new = 1.0 - 0.1 × (-8) = 1.8 ✓</text>
		</svg>
	</div>
	<figcaption>示意：前向传播向右算出数值并缓存局部输入，反向传播沿原图逆序将上游梯度乘以局部导数，最终汇总到参数节点完成一步更新。</figcaption>
</figure>

---

## 初始化与训练稳定

在 $L$ 层深层网络中，前向激活与反向梯度都要连续穿过 $L$ 次矩阵乘法。若每层线性变换的雅可比奇异值平均为 $c$，穿过 $L$ 层后信号幅度会按 $c^L$ 指数缩放：$c < 1$ 引发**梯度消失**，前层参数几乎停滞；$c > 1$ 引发**梯度爆炸**，数值迅速溢出为 `NaN`。

控制初始尺度的核心准则是**保持前向激活方差与反向梯度方差跨层守恒**。设线性层 $z = W x$ 的输入各分量独立、均值为 $0$、方差为 $\operatorname{Var}(x)$，权重 $W_{ij}$ 独立同分布且均值为 $0$，则单个输出分量的方差满足 $\operatorname{Var}(z_i) = d_{\text{in}} \operatorname{Var}(W) \operatorname{Var}(x)$。要使输出方差不随宽度 $d_{\text{in}}$ 膨胀，权重方差须反比于连接宽度：

- **Xavier（Glorot）初始化 [3]**：面向线性或关于原点对称的激活（如 Tanh），折中前向宽度 $d_{\text{in}}$ 与反向宽度 $d_{\text{out}}$，取：

$$
\operatorname{Var}(W) = \frac{2}{d_{\text{in}} + d_{\text{out}}}
$$

- **Kaiming（He）初始化 [4]**：面向 ReLU 这类将负半轴截断为零的激活，激活输出方差会减半，因此权重方差加倍以补齐衰减：

$$
\operatorname{Var}(W) = \frac{2}{d_{\text{in}}}
$$

例如一个 $d_{\text{in}} = 1024$ 的 ReLU 隐藏层，按 Kaiming 初始化应设置权重标准差 $\sigma = \sqrt{2 / 1024} \approx 0.0442$。若误用固定标准差 $\sigma = 1.0$，单层方差就会放大 $512$ 倍，短短几层便彻底失控。

随着网络加深至数十甚至上百层，单靠初始化已不足以维持训练期全程稳定，现代架构通过四类机制分别治理不同病根：

| 稳定机制 | 针对的失效根因 | 核心作用方式 |
| --- | --- | --- |
| 残差连接 [5] | 深层连乘导致梯度指数衰减 | 用 $h_{\ell+1} = h_\ell + F_\ell(h_\ell)$ 建立恒等直通支路，使反向梯度包含直接传回的常数项 $1$ |
| 层归一化（LayerNorm）[6] | 激活分布随参数更新剧烈漂移 | 在每个样本的特征维内实时归零均值、归一标准差，稳住后层输入尺度 |
| 梯度裁剪 [7] | 局部陡峭曲率或长序列引发单步尖峰 | 当全局梯度范数 $\|g\|_2$ 超出阈值 $C$ 时等比缩回 $g \leftarrow \frac{C}{\|g\|_2} g$，保方向、限步幅 |
| 学习率预热与衰减 | 训练初期随机权重与优化器二阶矩未收敛 | 前期从极小学习率线性升至峰值防止炸毁，中后期余弦或线性衰减以便精细收敛 |

---

## 批处理与优化器

### Mini-batch 与梯度累积

实际训练很少逐条样本更新参数，而是对包含 $|\mathcal{B}| = B$ 条样本的小批量（Mini-batch）计算平均损失：

$$
\mathcal{L}_{\mathcal{B}}(\theta) = \frac{1}{|\mathcal{B}|} \sum_{(x, y) \in \mathcal{B}} \ell(f_\theta(x), y)
$$

完整训练任务按粒度从细到粗分为四个层级：**Sample**（单条样本与目标）、**Batch**（一次前向反向共同处理的样本组）、**Step**（优化器执行一次参数更新）与 **Epoch**（完整遍历一次训练集）。批大小 $B$ 越大，梯度估计方差越小且越能打满矩阵计算硬件的并行度，但激活显存随 $B$ 线性增长，过大的批大小还可能改变收敛落点。

当单卡显存装不下目标批大小时，工程上采用**梯度累积（Gradient Accumulation）**：连续对 $K$ 个微批（Micro-batch）执行前向和反向，把损失除以 $K$ 后累加到同一梯度缓冲区，凑满 $K$ 步再统一调用一次优化器更新并清零梯度。梯度累积等价扩大了有效批大小、节省了峰值激活显存，但总浮点计算量不变。

```python
def train_step(micro_batches, model, optimizer, loss_fn):
    optimizer.zero_grad()
    total_loss = 0.0
    k = len(micro_batches)
    for x, y in micro_batches:
        logits = model(x)
        loss = loss_fn(logits, y) / k
        loss.backward()
        total_loss += loss.item()
    optimizer.step()
    return total_loss
```

自动微分框架默认将每次 `backward()` 算出的梯度**累加**到参数的 `.grad` 缓冲区，因此每次参数更新前（或紧随更新后）必须显式清零，避免上一步的旧梯度污染当前方向。

### 从 SGD 到 AdamW

基础随机梯度下降（SGD，Stochastic Gradient Descent）直接沿当前批次梯度 $g_t = \nabla_\theta \mathcal{L}_{\mathcal{B}_t}(\theta_t)$ 迈步：$\theta_{t+1} = \theta_t - \eta g_t$。在狭长峡谷状损失曲面上，SGD 容易在陡峭方向反复震荡、在平坦方向推进缓慢。加入动量（Momentum）后，优化器维护历史梯度的指数移动平均以平滑震荡，但所有参数仍共用同一全局学习率。

**Adam** [8] 为每个标量参数同时维护梯度的一阶矩 $m_t$（动量方向）与二阶矩 $v_t$（历史梯度平方尺度），初始置 $m_0 = v_0 = 0$，衰减系数常取 $\beta_1 = 0.9$、$\beta_2 = 0.999$、稳定项 $\epsilon = 10^{-8}$：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

由于零初始化会让训练前几步的统计量偏向 $0$，需除以衰减系数补足偏差：

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

将标准 Adam 与**解耦权重衰减（AdamW）** [9] 结合，单步更新公式写为：

$$
\theta_{t+1} = \theta_t - \eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_t \right)
$$

其中 $\lambda$ 为权重衰减系数。代入一步数值观察其自适应缩放：设某参数当前 $\theta_0 = 2.0$，第 $1$ 步梯度 $g_1 = 0.5$，取 $\beta_1 = 0.9$、$\beta_2 = 0.999$、$\eta = 0.01$、$\lambda = 0.1$。计算得 $m_1 = 0.05$、$v_1 = 0.00025$，经偏差修正后 $\hat{m}_1 = 0.5$、$\hat{v}_1 = 0.25$，自适应步长项 $\hat{m}_1 / \sqrt{\hat{v}_1} = 0.5 / 0.5 = 1.0$，与梯度绝对大小近似解耦；加上解耦衰减项 $\lambda \theta_0 = 0.2$，本步总更新 $\theta_1 = 2.0 - 0.01 \times (1.0 + 0.2) = 1.988$。

**为什么 AdamW 必须把权重衰减从梯度中解耦？** 如果在损失里加传统 $L_2$ 惩罚项 $\frac{\lambda}{2}\|\theta\|_2^2$，等价于把 $\lambda \theta_t$ 并入梯度 $g_t$，随后会一并除以自适应分母 $\sqrt{\hat{v}_t}$：历史梯度大的参数衰减反而被削弱，导致衰减强度随参数梯度尺度扭曲。AdamW 把 $\lambda \theta_t$ 挪到分母之外，使所有参数都按一致比例 $\eta \lambda$ 收缩，显著改善了大模型微调与预训练的泛化表现 [9]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 338" role="img" aria-labelledby="nnb-t-opt nnb-d-opt">
			<title id="nnb-t-opt">AdamW 单步参数更新与解耦权重衰减回路</title>
			<desc id="nnb-d-opt">展示 AdamW 优化器在一个训练步内的状态流转：左侧当前批梯度 g_t 分叉进入两个持久化优化器状态圆柱（一阶动量 m_t 与二阶方差估计 v_t），经偏差修正后合成自适应梯度步长；下方独立支路直接从旧参数 theta_t 计算解耦权重衰减 lambda * theta_t，绕过二阶矩分母缩放，两路在右侧汇合并乘以学习率 eta 更新为新参数 theta_{t+1}，再经顶部虚线回流至下一轮前向计算。</desc>
			<defs>
				<marker id="nnb-ah-o-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nnb-ah-o-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nnb-ah-o-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nnb-ah-o-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="26">ADAMW OPTIMIZER STEP · 自适应矩估计支路与解耦权重衰减支路并行汇合</text>
			<path class="ln" d="M148 134 C184 134 188 100 224 100" marker-end="url(#nnb-ah-o-m)"/>
			<path class="ln" d="M148 150 C184 150 188 192 224 192" marker-end="url(#nnb-ah-o-m)"/>
			<path class="ln-model" d="M408 100 C448 100 452 134 492 134" marker-end="url(#nnb-ah-o-mod)"/>
			<path class="ln-model" d="M408 192 C448 192 452 158 492 158" marker-end="url(#nnb-ah-o-mod)"/>
			<path class="ln-model" d="M644 146 H700" marker-end="url(#nnb-ah-o-mod)"/>
			<path class="ln-exec" d="M148 280 H492" marker-end="url(#nnb-ah-o-ex)"/>
			<path class="ln-exec" d="M644 280 C682 280 684 172 700 172" marker-end="url(#nnb-ah-o-ex)"/>
			<path class="ln-ok" d="M744 158 H772" marker-end="url(#nnb-ah-o-ok)"/>
			<path class="ln dash" d="M826 124 V50 H560"/>
			<path class="ln dash" d="M352 50 H86 V106" marker-end="url(#nnb-ah-o-m)"/>
			<text class="t-xs t-m" x="456" y="54" text-anchor="middle">进入下一轮前向与反向计算</text>
			<rect class="r-ctx" x="24" y="110" width="124" height="64" rx="8"/>
			<text class="t-s t-b t-ctx" x="86" y="136" text-anchor="middle">批梯度 g_t</text>
			<text class="t-xs t-mono t-m" x="86" y="156" text-anchor="middle">∇L(θ_t)</text>
			<rect class="r-model" x="228" y="70" width="180" height="60" rx="8"/>
			<text class="t-xs t-b t-model" x="318" y="94" text-anchor="middle">一阶矩状态 m_t（方向）</text>
			<text class="t-xs t-mono t-m" x="318" y="114" text-anchor="middle">β₁m + (1-β₁)g_t</text>
			<rect class="r-model" x="228" y="162" width="180" height="60" rx="8"/>
			<text class="t-xs t-b t-model" x="318" y="186" text-anchor="middle">二阶矩状态 v_t（尺度）</text>
			<text class="t-xs t-mono t-m" x="318" y="206" text-anchor="middle">β₂v + (1-β₂)g_t²</text>
			<rect class="r-obs" x="496" y="110" width="148" height="72" rx="8"/>
			<text class="t-xs t-b t-obs" x="570" y="134" text-anchor="middle">自适应步长（含修正）</text>
			<text class="t-xs t-mono t-ink" x="570" y="160" text-anchor="middle">m̂_t / (√v̂_t + ε)</text>
			<rect class="r-user" x="24" y="252" width="124" height="56" rx="8"/>
			<text class="t-s t-b t-user" x="86" y="276" text-anchor="middle">当前参数 θ_t</text>
			<text class="t-xs t-m" x="86" y="294" text-anchor="middle">FP32 主权重</text>
			<rect class="r-exec" x="496" y="252" width="148" height="56" rx="8"/>
			<text class="t-xs t-b t-exec" x="570" y="276" text-anchor="middle">解耦权重衰减</text>
			<text class="t-xs t-mono t-exec" x="570" y="294" text-anchor="middle">λ · θ_t（绕过 √v̂_t）</text>
			<text class="t-xs t-exec" x="320" y="272" text-anchor="middle">不混入梯度统计，直接按统一比例收缩</text>
			<circle class="r-ok" cx="722" cy="158" r="20"/>
			<text class="t-xs t-mono t-b t-ok" x="722" y="162" text-anchor="middle">-η</text>
			<rect class="r-ok" x="776" y="128" width="100" height="60" rx="8"/>
			<text class="t-s t-b t-ok" x="826" y="154" text-anchor="middle">新参数</text>
			<text class="t-xs t-mono t-m" x="826" y="172" text-anchor="middle">θ_{t+1}</text>
		</svg>
	</div>
	<figcaption>示意：AdamW 除保存权重外还需常驻 m_t 与 v_t 两份状态；权重衰减独立于二阶矩分母直接作用于 θ_t，避免不同梯度尺度的参数承受扭曲的正则力度。</figcaption>
</figure>

一阶矩与二阶矩的存在也解释了为什么训练期显存与检查点体积远大于模型权重本身：每个可训练参数除权重与梯度外，还绑定了两份与自身等长的优化器状态张量。

---

## 泛化与数据切分

训练损失持续下降只证明参数越来越贴合已知样本，工程上的真正目标是对未见数据保持稳定的泛化能力。通过同时监测训练集与验证集曲线，可以区分四种典型状态：

| 诊断状态 | 训练集表现 | 验证集表现 | 根因与对策方向 |
| --- | --- | --- | --- |
| 欠拟合 | 差 | 差 | 容量不足、特征缺失或优化尚未收敛；先检查学习率与数据管道 |
| 正常拟合 | 持续下降 | 同步改善后趋稳 | 参数学到了可迁移的规律；按验证集拐点定稿 |
| 过拟合 | 继续下降 | 停滞或回升 | 模型开始死记训练集噪声；增加有效数据、强化正则或早停 |
| 分布偏移 | 好 | 在新域大幅下滑 | 训练语料与线上真实分布脱节；补充目标域样本并修正评测集 |

正则化手段各自针对不同失效机制：权重衰减限制参数范数，Dropout 在训练期随机置零部分隐藏单元以削弱特征共适应，数据增强通过语义不变变换扩充样本覆盖，早停（Early Stopping）则直接依据验证曲线截断过长训练。扩充数据量本身无法修复标签噪声、样本重复或切分泄漏，需同步核查数据去重与来源分布。

严谨的实验评估依赖严格隔离的三段数据划分：

- **训练集**唯一用于计算梯度并更新参数 $\theta$；
- **验证集**用于筛选超参数、对比架构改动与确定停止检查点；
- **测试集**在全部决策锁死后仅评估一次，提供无偏泛化估计；任何借测试集结果回头调参的行为都会造成评估失真。

进入验证与推理阶段时，必须关闭自动微分梯度追踪以释放中间激活缓存，并将 Dropout、批归一化（BatchNorm）切换至推理模式，确保预处理流程与训练期完全一致。

---

## 参考文献

- [1] [Hendrycks & Gimpel (2016) Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)：提出高斯误差线性单元及其平滑随机正则化解释。
- [2] [Rumelhart, Hinton & Williams (1986) Learning representations by back-propagating errors](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf)：系统提出多层神经网络误差反向传播算法与链式法则梯度更新。
- [3] [Glorot & Bengio (2010) Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html)：推导跨层激活与梯度方差守恒条件并提出 Xavier 初始化。
- [4] [He et al. (2015) Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852)：针对 ReLU 非线性截断特性推导 Kaiming 初始化尺度。
- [5] [He et al. (2016) Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)：引入恒等残差连接以缓解极深网络退化与梯度消失。
- [6] [Ba, Kiros & Hinton (2016) Layer Normalization](https://arxiv.org/abs/1607.06450)：提出按单样本特征维统计的层归一化以稳定序列网络训练。
- [7] [Pascanu, Mikolov & Bengio (2013) On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063)：分析深层连乘导致的梯度消失与爆炸机理，并给出范数梯度裁剪方法。
- [8] [Kingma & Ba (2015) Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)：提出结合一阶动量、二阶矩估计与偏差修正的自适应优化算法。
- [9] [Loshchilov & Hutter (2019) Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)：证明自适应优化器中 $L_2$ 正则与权重衰减不等价，提出解耦衰减的 AdamW。
