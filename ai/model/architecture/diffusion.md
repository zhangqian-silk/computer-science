---
pageClass: cs-article
---

# 扩散模型与流匹配

**扩散模型（Diffusion Model）** 与 **流匹配（Flow Matching）** 是现代连续信号生成（图像、视频、音频与三维结构）的基石架构 [1][2][3]。与一步硬拟合分布映射的对抗生成网络（GAN）或逐像素自回归不同，它们将「从纯随机噪声合成复杂样本」拆解为一条连续可微的迭代精修路径：训练期学习局部去噪方向或瞬时速度场，推理期沿学习到的矢量场多步积分还原清晰数据。

---

## 加噪与去噪过程

### 前向加噪与闭式采样

给定来自真实数据分布的样本 $x_0 \sim q(x_0)$，前向扩散过程按预设方差调度 $\{\beta_t\}_{t=1}^{T}$（$0 < \beta_t < 1$）逐步向数据注入独立高斯噪声，构造长度为 $T$ 的固定马尔可夫链 [1][2]：

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\; \sqrt{1 - \beta_t}\, x_{t-1},\; \beta_t I\right)
$$

利用独立高斯分布的可加性，记 $\alpha_t = 1 - \beta_t$ 以及累积乘积 $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$，任意时刻 $t$ 的加噪状态可以直接由 $x_0$ 一步重参数化得到，训练时无需从 $1$ 到 $t$ 逐步模拟 [2]：

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
$$

当 $t$ 逼近终点 $T$ 时，$\bar{\alpha}_T \to 0$，样本被彻底淹没为各向同性标准高斯噪声 $x_T \approx \mathcal{N}(0, I)$。以中段某时刻 $\bar{\alpha}_t = 0.25$ 为例，信号幅度衰减为 $\sqrt{0.25} = 0.500$，噪声标准差升至 $\sqrt{0.75} \approx 0.866$，信噪比 $\text{SNR}(t) = \bar{\alpha}_t / (1 - \bar{\alpha}_t)$ 降至 $1/3$。

### DDPM 与 DDIM 加速

生成过程需要逆转上述加噪链，学习条件高斯转移 $p_\theta(x_{t-1} \mid x_t)$。**去噪扩散概率模型（DDPM，Denoising Diffusion Probabilistic Models）** 证明，最大化数据的变分证据下界（ELBO）经重参数化与加权化简后，等价于训练神经网络 $\epsilon_\theta(x_t, t)$ 直接预测刚才混入的高斯噪声 $\epsilon$ [2]：

$$
\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t, x_0, \epsilon}\Bigl[\bigl\|\epsilon - \epsilon_\theta\!\left(\sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon,\; t\right)\bigr\|_2^2\Bigr]
$$

反向采样从纯噪声 $x_T \sim \mathcal{N}(0, I)$ 出发，每一步先剥离网络预测的噪声分量，再加回受控随机扰动 $\sigma_t z$（$z \sim \mathcal{N}(0, I)$）：

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\, \epsilon_\theta(x_t, t)\right) + \sigma_t z
$$

DDPM 的随机马尔可夫采样通常需要 $T = 1\,000$ 步才能保证高质量，推理极其缓慢。**去噪扩散隐式模型（DDIM，Denoising Diffusion Implicit Models）** 发现，DDPM 的训练目标只依赖边缘分布 $q(x_t \mid x_0)$，并不强迫前向过程满足马尔可夫性 [4]。由此可以构造一族共享同一训练权重、方差可控的非马尔可夫反向过程；将随机方差项设为 $\sigma_t = 0$ 时，采样退化为完全确定性的常微分方程（ODE）轨迹，直接支持跳步采样（如只取 $20$ 至 $50$ 个时间节点），在不重新训练的前提下实现数十倍推理加速，且同一初始噪声 $x_T$ 严格对应唯一确定的生成结果 [4]。

---

## 隐空间与 DiT 主干

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 296" role="img" aria-labelledby="diff-t-ldm diff-d-ldm">
			<title id="diff-t-ldm">隐空间扩散模型（LDM）与 DiT 去噪主干数据流</title>
			<desc id="diff-d-ldm">左侧高清图像先经 VAE 编码器按 8 倍空间下采样压缩为紧凑隐变量 z0；中间主区展示前向一步加噪至纯噪声 zT 与反向多步去噪链路，其中 DiT 主干将隐变量切分为 Patch 序列，经由自适应层归一化 adaLN-Zero 注入时间步 t 与文本条件 c；右侧去噪完成的隐变量 z0 再经 VAE 解码器还原为高清像素图像。</desc>
			<defs>
				<marker id="diff-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="diff-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="diff-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="diff-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="176" height="264" rx="10"/>
			<text class="t-kicker t-ctx" x="30" y="38">01 · 像素压缩</text>
			<rect class="r-user" x="32" y="60" width="144" height="52" rx="7"/>
			<text class="t-xs t-b t-ink" x="104" y="82" text-anchor="middle">像素图像 x₀</text>
			<text class="t-xs t-mono t-m" x="104" y="100" text-anchor="middle">512 × 512 × 3</text>
			<path class="ln" d="M104 116V146" marker-end="url(#diff-ah-m)"/>
			<rect class="r-ctx" x="32" y="152" width="144" height="44" rx="7"/>
			<text class="t-xs t-b t-ctx" x="104" y="171" text-anchor="middle">VAE 编码器 E</text>
			<text class="t-xs t-m" x="104" y="187" text-anchor="middle">空间 8× 感知压缩</text>
			<text class="t-xs t-ctx t-sb" x="104" y="226" text-anchor="middle">维度骤降 48 倍</text>
			<text class="t-xs t-mono t-m" x="104" y="246" text-anchor="middle">→ 64 × 64 × 4</text>
			<path class="ln" d="M180 174H218" marker-end="url(#diff-ah-m)"/>
			<rect class="zone-subtle" x="224" y="16" width="444" height="264" rx="10"/>
			<text class="t-kicker t-model" x="240" y="38">02 · 隐空间前向加噪与反向迭代去噪（LDM + DiT）</text>
			<rect class="r-ok" x="242" y="64" width="76" height="46" rx="7"/>
			<text class="t-xs t-b t-ok" x="280" y="84" text-anchor="middle">隐表示 z₀</text>
			<text class="t-xs t-m" x="280" y="100" text-anchor="middle">清晰结构</text>
			<path class="ln-bd dash" d="M322 80H564" marker-end="url(#diff-ah-bd)"/>
			<rect class="lbl-chip" x="366" y="66" width="154" height="24" rx="4"/>
			<text class="t-xs t-bd" x="443" y="82" text-anchor="middle">前向固定加噪 q(zₜ | z₀)</text>
			<rect class="r-bd-soft" x="570" y="64" width="80" height="46" rx="7"/>
			<text class="t-xs t-b t-bd" x="610" y="84" text-anchor="middle">纯噪声 z_T</text>
			<text class="t-xs t-mono t-m" x="610" y="100" text-anchor="middle">N(0, I)</text>
			<path class="ln-model" d="M610 114V166H544" marker-end="url(#diff-ah-mod)"/>
			<path class="ln-ok" d="M342 166H280V116" marker-end="url(#diff-ah-ok)"/>
			<rect class="r-model" x="348" y="124" width="190" height="84" rx="9"/>
			<text class="t-xs t-b t-model" x="443" y="146" text-anchor="middle">去噪主干（DiT / U-Net）</text>
			<text class="t-xs t-m" x="443" y="164" text-anchor="middle">Patch 化 → Transformer Block</text>
			<text class="t-xs t-mono t-model" x="443" y="182" text-anchor="middle">adaLN-Zero 调制 (γ, β, α)</text>
			<text class="t-xs t-m" x="443" y="198" text-anchor="middle">预测噪声 ε_θ 或速度 v_θ</text>
			<rect class="r-exec" x="326" y="226" width="234" height="36" rx="7"/>
			<text class="t-xs t-b t-exec" x="443" y="248" text-anchor="middle">条件注入：时间步 t + 文本编码 c（CFG）</text>
			<path class="ln" d="M443 224V212" marker-end="url(#diff-ah-m)"/>
			<path class="ln-ok" d="M672 87H704" marker-end="url(#diff-ah-ok)"/>
			<rect class="zone" x="708" y="16" width="156" height="264" rx="10"/>
			<text class="t-kicker t-ok" x="722" y="38">03 · 像素还原</text>
			<rect class="r-ctx" x="722" y="64" width="128" height="48" rx="7"/>
			<text class="t-xs t-b t-ctx" x="786" y="84" text-anchor="middle">VAE 解码器 D</text>
			<text class="t-xs t-m" x="786" y="100" text-anchor="middle">上采样还原细节</text>
			<path class="ln-ok" d="M786 116V152" marker-end="url(#diff-ah-ok)"/>
			<rect class="r-ok" x="722" y="158" width="128" height="58" rx="7"/>
			<text class="t-xs t-b t-ok" x="786" y="182" text-anchor="middle">生成图像 x̂₀</text>
			<text class="t-xs t-mono t-m" x="786" y="200" text-anchor="middle">512 × 512 × 3</text>
			<text class="t-xs t-m" x="786" y="246" text-anchor="middle">推理仅解码一次</text>
		</svg>
	</div>
	<figcaption>示意：隐空间扩散模型把高昂的多步迭代全部限定在低维感知隐空间内，结合 DiT 主干的自适应条件调制，最终仅需一次 VAE 解码还原高清图像。</figcaption>
</figure>

### 隐空间扩散

直接在像素空间执行扩散计算代价高昂，因为图像的大部分字节消耗在人眼极不敏感的高频微小纹理上。**隐空间扩散模型（LDM，Latent Diffusion Models，即 Stable Diffusion 底座）** 将「感知压缩」与「语义生成」彻底分离 [5]：

1. 先训练一个带感知损失与对抗微调的自编码器（VAE），将 $512 \times 512 \times 3$（$786\,432$ 维）的像素图下采样 $8$ 倍，压成 $64 \times 64 \times 4$（$16\,384$ 维，体量缩小 $48$ 倍）的紧凑隐张量 $z_0 = \mathcal{E}(x_0)$；
2. 全部前向加噪、多步去噪与文本条件引导均在低维隐空间内完成；
3. 采样结束后，仅调用一次解码器 $\hat{x}_0 = \mathcal{D}(\hat{z}_0)$ 还原回高清像素空间。

### 扩散 Transformer

早期扩散模型普遍以带跳跃连接的卷积 **U-Net** 作为去噪主干，受制于局部卷积核视野与复杂的下/上采样手工编排，参数放大后的收益较快饱和。**DiT（Diffusion Transformer）** 将 U-Net 彻底替换为各向同性的纯视觉 Transformer [6]：

- **隐特征 Patch 化**：把隐变量 $z_t \in \mathbb{R}^{H' \times W' \times C}$ 切分为 $p \times p$ 小块，展平为词元序列并叠加二维正弦或旋转位置编码，让任意两个空间区域直接全局交互。
- **自适应层归一化零初始化（adaLN-Zero）**：时间步嵌入 $t$ 与类别/文本条件嵌入 $c$ 经多层感知机回归出每层的缩放 $\gamma$、偏移 $\beta$ 与残差门控 $\alpha$，并把门控 $\alpha$ 初始化为 $0$，确保训练初期每个 Block 退化为恒等映射，使千亿级计算预算下的扩散模型展现出平滑的扩展律（Scaling Law）[6]。

---

## 流匹配与直线轨迹

传统扩散过程依据方差调度把数据推向高斯分布，其诱导出的概率流常微分方程（PF-ODE）轨迹在相空间中**高度弯曲**——每一步的局部切线方向随 $t$ 剧烈变化，一旦大步长跳步，数值积分就会迅速偏离真实数据流形。

**流匹配（Flow Matching）** 与 **矫正流（Rectified Flow）** 彻底跳出随机微分方程框架，转而直接构造从真实数据 $x_0$ 到标准噪声 $x_1 \sim \mathcal{N}(0, I)$ 的**最简线性插值路径** [3][7]：

$$
x_t = (1 - t)\, x_0 + t\, x_1, \qquad t \in [0, 1]
$$

对时间 $t$ 求导即可得到沿整条线段处处恒定的目标速度场 $u_t = \frac{d x_t}{dt} = x_1 - x_0$。网络 $v_\theta(x_t, t)$ 的训练目标简洁到仅剩速度回归均方误差 [3][7]：

$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim \pi(t),\; x_0,\; x_1}\Bigl[\bigl\|v_\theta(x_t, t) - (x_1 - x_0)\bigr\|_2^2\Bigr]
$$

以一维点对为例：设目标数据 $x_0 = 2.0$、随机噪声 $x_1 = -1.0$，在 $t = 0.4$ 处线性插值为 $x_{0.4} = 0.6 \times 2.0 + 0.4 \times (-1.0) = 0.8$，无论 $t$ 取何值，该样本对的真实瞬时速度恒为 $u_t = x_1 - x_0 = -3.0$。推理时从 $x_1$ 出发反向沿 $-v_\theta$ 积分回 $t = 0$，由于学习到的边际速度场近似直线，只需极少欧拉步即可高精度落回数据流形（若再施加一次重流蒸馏 Reflow，甚至可压至 $1$–$4$ 步生成 [7]）。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 312" role="img" aria-labelledby="diff-t-fm diff-d-fm">
			<title id="diff-t-fm">扩散模型弯曲采样轨迹与流匹配（Flow Matching）直线传输对比</title>
			<desc id="diff-d-fm">左右两幅二维相空间示意图对比从右侧高斯噪声云到左侧目标数据流形的传输路径。左图 DDPM 与扩散 ODE 轨迹剧烈弯曲，需要多段微小步长贴合曲率，大步跳步易发生截断误差偏移；右图流匹配学习线性插值速度场 v_θ ≈ x1 - x0，沿近直线路径直达目标流形，用极少步数即可稳定积分。</desc>
			<defs>
				<marker id="diff-ah-fwn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="diff-ah-fok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="414" height="280" rx="10"/>
			<text class="t-kicker t-wn" x="32" y="38">01 · 扩散模型（DDPM / SDE · 弯曲采样轨迹）</text>
			<ellipse class="r-ok" cx="84" cy="160" rx="34" ry="72"/>
			<text class="t-xs t-b t-ok" x="84" y="156" text-anchor="middle">数据流形</text>
			<text class="t-xs t-mono t-m" x="84" y="174" text-anchor="middle">p_data(x₀)</text>
			<circle class="r-bd-soft" cx="364" cy="160" r="44"/>
			<text class="t-xs t-b t-bd" x="364" y="156" text-anchor="middle">高斯先验</text>
			<text class="t-xs t-mono t-m" x="364" y="174" text-anchor="middle">N(0, I)</text>
			<path class="ln-wn" d="M324 134 C284 74, 214 96, 190 140 C166 184, 146 112, 118 128" marker-end="url(#diff-ah-fwn)"/>
			<path class="ln-wn" d="M324 188 C274 238, 224 218, 196 178 C170 142, 148 220, 118 194" marker-end="url(#diff-ah-fwn)"/>
			<circle class="f-wn" cx="274" cy="100" r="3.5"/><circle class="f-wn" cx="222" cy="108" r="3.5"/><circle class="f-wn" cx="182" cy="150" r="3.5"/><circle class="f-wn" cx="148" cy="134" r="3.5"/>
			<text class="t-xs t-wn t-sb" x="224" y="82" text-anchor="middle">曲率剧烈，须数十至数百小步贴合</text>
			<rect class="card-soft" x="32" y="236" width="382" height="44" rx="7"/>
			<text class="t-xs t-m" x="223" y="262" text-anchor="middle">速度随时间剧烈折转，大步长欧拉积分极易偏离流形</text>
			<rect class="zone-subtle" x="450" y="16" width="414" height="280" rx="10"/>
			<text class="t-kicker t-ok" x="466" y="38">02 · 流匹配（Flow Matching · 近直线传输）</text>
			<ellipse class="r-ok" cx="518" cy="160" rx="34" ry="72"/>
			<text class="t-xs t-b t-ok" x="518" y="156" text-anchor="middle">数据流形</text>
			<text class="t-xs t-mono t-m" x="518" y="174" text-anchor="middle">x₀ (t=0)</text>
			<circle class="r-ctx" cx="798" cy="160" r="44"/>
			<text class="t-xs t-b t-ctx" x="798" y="156" text-anchor="middle">高斯先验</text>
			<text class="t-xs t-mono t-m" x="798" y="174" text-anchor="middle">x₁ (t=1)</text>
			<path class="ln-ok" d="M758 134 L556 124" marker-end="url(#diff-ah-fok)"/>
			<path class="ln-ok" d="M754 160 L558 160" marker-end="url(#diff-ah-fok)"/>
			<path class="ln-ok" d="M758 188 L556 198" marker-end="url(#diff-ah-fok)"/>
			<circle class="f-ok" cx="690" cy="160" r="4"/><circle class="f-ok" cx="624" cy="160" r="4"/>
			<text class="t-xs t-b t-ok" x="658" y="106" text-anchor="middle">近似恒定速度场 v_θ(xₜ, t) ≈ x₁ − x₀</text>
			<rect class="card-soft" x="466" y="236" width="382" height="44" rx="7"/>
			<text class="t-xs t-ok t-sb" x="657" y="262" text-anchor="middle">传输路径平直，少量大步长积分即可高质量收敛 ✓</text>
		</svg>
	</div>
	<figcaption>示意：传统扩散轨迹在相空间弯曲，需高步数细密积分；流匹配沿线性插值拟合恒定速度场，使生成轨迹平直并显著压缩推理步数。</figcaption>
</figure>

以最简欧拉积分与**无分类器引导（CFG，Classifier-Free Guidance）** 结合的流匹配采样循环为例：

```python
def sample_flow_matching(model, cond, uncond, shape, steps: int = 28, guidance_scale: float = 5.0):
    x = sample_standard_normal(shape)  # t = 1.0，起点为标准高斯噪声
    dt = 1.0 / steps
    for step in range(steps):
        t = 1.0 - step * dt
        v_uncond = model(x, t, uncond)
        v_cond = model(x, t, cond)
        v_guided = v_uncond + guidance_scale * (v_cond - v_uncond)
        x = x - dt * v_guided          # 沿负速度场从 t=1 积分至 t=0
    return x
```

引导系数 `guidance_scale`（通常记作 $s > 1$）将预测结果沿「条件方向相对无条件方向的差值」外推放大：增大 $s$ 会显著提高生成画面对提示词的遵循程度，但过高会导致色彩过饱和与构图多样性坍缩。

现代前沿生成底座（如 Stable Diffusion 3 与新一代视频生成大模型）已将上述技术合流为统一范式：**感知压缩隐空间 + 多模态扩散 Transformer（MMDiT，令图像与文本词元在同一注意力中双向交互） + Rectified Flow 直线流匹配 + 对数正态时间步重点采样** [8]。

---

## 演进对照与权衡

| 架构里程碑 | 计算空间与主干 | 采样轨迹与目标 | 核心突破 |
| --- | --- | --- | --- |
| DDPM [2] | 像素空间 · U-Net | 随机马尔可夫链 · 预测噪声 $\epsilon$ | 稳定超越 GAN 质量，摆脱模式坍塌 |
| DDIM [4] | 复用 DDPM 权重 | 确定性非马尔可夫 ODE 跳步 | 无需重训将采样从千步压至数十步 |
| Latent Diffusion [5] | VAE 隐空间 · U-Net | 隐变量去噪 + 交叉注意力文本引导 | 算力与显存骤降，普及高清文生图 |
| DiT [6] | VAE 隐空间 · Transformer | Patch 序列化 + adaLN-Zero 条件调制 | 打通扩散模型随参数与算力的扩展律 |
| Flow Matching / SD3 [3][7][8] | 隐空间 · MMDiT | 线性插值速度场 $v_\theta \approx x_1 - x_0$ | 直线轨迹低步数收敛，图文双向深度融合 |

工程部署扩散与流匹配模型时，主要代价集中在三处：第一，即使压缩到 $20$–$30$ 步，推理仍需重复前向主干数十次（叠加 CFG 时每步需计算条件与无条件两路），实时交互往往需进一步配合蒸馏或一致性模型；第二，VAE 的感知压缩构成最终画质上限，细小文字、手部微结构与高频网格的保真度高度依赖高通道 VAE 设计；第三，全序列二维/三维（视频时空）自注意力在长视频与超高分辨率下依然面临 $O(N^2)$ 算力瓶颈，需与分块稀疏注意力、时空因子化及分布式序列并行协同求解。

---

## 参考文献

- [1] [Sohl-Dickstein et al. (2015) · Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585)：受非平衡热力学启发，首次奠定前向扩散与反向去噪概率生成的数学框架。
- [2] [Ho, Jain & Abbeel (2020) · Denoising Diffusion Probabilistic Models (DDPM)](https://arxiv.org/abs/2006.11239)：建立噪声预测简化目标与反向采样方程，推动扩散模型走向高保真图像合成。
- [3] [Lipman et al. (2023) · Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)：正式建立无模拟条件的连续归一化流速度场回归框架。
- [4] [Song, Meng & Ermon (2021) · Denoising Diffusion Implicit Models (DDIM)](https://arxiv.org/abs/2010.02502)：构造非马尔可夫确定性采样族，实现无需重训练的跳步加速推理。
- [5] [Rombach et al. (2022) · High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)：提出感知隐空间压缩扩散架构（LDM），大幅降低高清条件生成成本。
- [6] [Peebles & Xie (2023) · Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748)：以纯 Transformer 和 adaLN-Zero 取代卷积 U-Net，验证扩散架构的扩展律。
- [7] [Liu, Gong & Liu (2023) · Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003)：提出基于线性插值与重流矫正的直线传输生成模型（Rectified Flow）。
- [8] [Esser et al. (2024) · Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206)：提出 Stable Diffusion 3 的 MMDiT 架构与改进型 Rectified Flow 训练配方。
