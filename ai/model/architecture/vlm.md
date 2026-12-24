---
pageClass: cs-article
---

# 视觉语言模型

**生成式视觉语言模型（VLM，Vision-Language Model）** 将二维图像与自然语言统一纳入条件自回归生成框架，使模型能够围绕输入图像完成开放式问答、文档解析、代码还原与多轮推理 [1][2]。

它与表示层的**双塔对比对齐模型（如 CLIP）** 有本质分工：双塔编码器把整张图像与整段文本各自压缩成单一全局向量，追求跨模态相似度检索的极速计算，代价是丢失密集的局部空间细节；生成式 VLM 则必须保留高粒度的局部视觉词元（Visual Token）序列，通过跨模态融合接口将其接入大语言模型（LLM），由下一词预测目标驱动开放式文本生成 [1][3]。

---

## 视觉编码与分辨率

现代 VLM 普遍采用视觉 Transformer（ViT，Vision Transformer）作为图像前端 [4]。给定高 $H$、宽 $W$ 的输入图像和步长等于边长 $P$ 的不重叠图块（Patch），图像被切分并线性投影为 $N$ 个视觉词元：

$$
N = \frac{H}{P} \times \frac{W}{P}, \qquad Z_v \in \mathbb{R}^{N \times d_v}
$$

例如，一张 $336 \times 336$ 像素的图像按 $P = 14$ 切块，产生 $N = 24 \times 24 = 576$ 个视觉词元。

**固定正方形缩放是高分辨率视觉理解的头号瓶颈。** 早期预训练视觉编码器大多锁定 $224 \times 224$ 或 $336 \times 336$ 的正方形输入。面对长截图、多栏学术论文或宽幅图表时，强行等比压扁会导致小字彻底糊成色块、文字行错位。围绕如何突破固定尺寸，现代 VLM 演化出两条主流路线：

### AnyRes 动态切片

**AnyRes（Any Resolution）** 保留既有固定分辨率 ViT 主干不变，在推理与训练前将任意长宽比的大图动态拆分为「$1$ 张全局缩略图 + 多张局部高清子图」[5]：

1. 根据原图长宽比，从预设候选网格集合（如 $1\times 2, 2\times 1, 2\times 2, 1\times 3$）中挑选畸变最小的切分方案；
2. 将每个高清子图分别送入共享 ViT 编码器提取局部细节，同时将整图缩放到基准尺寸单独编码以提供全局构图语境；
3. 将全局特征与按行列顺序拼接的局部特征一并输入语言模型（部分实现在每行末尾插入换行分隔词元以标示二维空间边界）。

以一张 $672 \times 1\,008$ 图像匹配 $2 \times 3$ 网格（基准块 $336 \times 336$、$P=14$）为例，共编码 $1$ 张全局图加 $6$ 张高清块，视觉词元数增至 $7 \times 576 = 4\,032$ 个，清晰度大幅提升，但前缀计算成本也成倍上涨。

### NaViT 原生打包

动态切片仍会在子图接缝处割裂跨块物体，并在长宽比不吻合网格时引入填充浪费。**原生分辨率路线（以 NaViT 与 Qwen2-VL 为代表）** 直接移除固定尺寸限制，按图像真实长宽比切出变长 Patch 序列 [6][7]：

- **序列打包（Patch n' Pack）**：把批内多张不同尺寸图像的变长 Patch 拼接进同一固定长度序列，辅以块对角注意力掩码阻断不同图像间的串扰 [6]。
- **二维旋转位置编码（2D-RoPE / M-RoPE）**：不再依赖难以插值的固定绝对位置表，而是把每个 Patch 的行坐标、列坐标（视频再加时间坐标）分别编码进注意力旋转角，使同一编码器天然泛化到任意分辨率与长宽比 [7]。
- **相邻图块空间合并**：在送入语言模型前，常将相邻 $2 \times 2$ 个视觉 Patch 拼接并经轻量多层感知机压成 $1$ 个词元，直接把送入 LLM 的视觉序列长度压缩 $4$ 倍 [7]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 308" role="img" aria-labelledby="vlm-t-res vlm-d-res">
			<title id="vlm-t-res">动态分辨率切片（AnyRes）与原生分辨率打包（NaViT）机理对照</title>
			<desc id="vlm-d-res">左栏展示 AnyRes 处理宽幅高分辨率图像：保留一张全局缩略图提供整体布局，同时按 2x2 网格切出局部高清切片分别过固定 ViT 后串联；右栏展示 NaViT 与原生分辨率路线：不缩放变形，直接按原始长宽比切分变长 Patch 序列，施加二维位置编码并将多图以块对角掩码打包进统一计算窗。</desc>
			<defs>
				<marker id="vlm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="vlm-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="vlm-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="414" height="276" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">01 · ANYRES 动态网格切片（复用固定 ViT）</text>
			<rect class="r-user" x="32" y="64" width="116" height="72" rx="6"/>
			<line class="ln-soft dash" x1="90" y1="64" x2="90" y2="136"/>
			<line class="ln-soft dash" x1="32" y1="100" x2="148" y2="100"/>
			<text class="t-xs t-b t-ink" x="90" y="90" text-anchor="middle">高清宽幅原图</text>
			<text class="t-xs t-m" x="90" y="122" text-anchor="middle">切 2×2 子块</text>
			<path class="ln-ctx" d="M152 84 C178 84, 182 78, 206 78" marker-end="url(#vlm-ah-ctx)"/>
			<path class="ln-ctx" d="M152 114 C178 114, 182 146, 206 146" marker-end="url(#vlm-ah-ctx)"/>
			<rect class="r-ctx" x="212" y="58" width="96" height="40" rx="6"/>
			<text class="t-xs t-b t-ctx" x="260" y="76" text-anchor="middle">全局缩略图</text>
			<text class="t-xs t-m" x="260" y="92" text-anchor="middle">保留整图语境</text>
			<rect class="r-ctx-hi" x="212" y="114" width="44" height="32" rx="4"/><text class="t-xs t-ctx" x="234" y="134" text-anchor="middle">块 1</text>
			<rect class="r-ctx-hi" x="264" y="114" width="44" height="32" rx="4"/><text class="t-xs t-ctx" x="286" y="134" text-anchor="middle">块 2</text>
			<rect class="r-ctx-hi" x="212" y="152" width="44" height="32" rx="4"/><text class="t-xs t-ctx" x="234" y="172" text-anchor="middle">块 3</text>
			<rect class="r-ctx-hi" x="264" y="152" width="44" height="32" rx="4"/><text class="t-xs t-ctx" x="286" y="172" text-anchor="middle">块 4</text>
			<path class="ln" d="M314 124H344" marker-end="url(#vlm-ah-m)"/>
			<rect class="r-model" x="350" y="64" width="64" height="120" rx="7"/>
			<text class="t-xs t-b t-model" x="382" y="114" text-anchor="middle">固定</text>
			<text class="t-xs t-b t-model" x="382" y="132" text-anchor="middle">ViT</text>
			<text class="t-xs t-m" x="382" y="152" text-anchor="middle">5×N</text>
			<rect class="card-soft" x="32" y="210" width="382" height="64" rx="8"/>
			<text class="t-xs t-b t-ctx" x="48" y="232">优势：直接复用预训练 ViT，小字清晰度跃升</text>
			<text class="t-xs t-m" x="48" y="254">代价：切缝割裂跨块物体，视觉词元数随块数倍增</text>
			<rect class="zone-subtle" x="450" y="16" width="414" height="276" rx="10"/>
			<text class="t-kicker t-ok" x="466" y="38">02 · NAVIT 原生分辨率打包（无裁剪变形）</text>
			<rect class="r-user" x="466" y="64" width="96" height="44" rx="5"/>
			<text class="t-xs t-b t-ink" x="514" y="90" text-anchor="middle">图 A（宽图）</text>
			<rect class="r-obs" x="466" y="122" width="52" height="68" rx="5"/>
			<text class="t-xs t-b t-obs" x="492" y="160" text-anchor="middle">图 B</text>
			<path class="ln-ok" d="M566 86H612" marker-end="url(#vlm-ah-ok)"/>
			<path class="ln-ok" d="M522 156H612" marker-end="url(#vlm-ah-ok)"/>
			<rect class="r-ok" x="618" y="64" width="228" height="46" rx="6"/>
			<text class="t-xs t-b t-ok" x="732" y="84" text-anchor="middle">变长 Patch 打包序列 + 2D-RoPE</text>
			<text class="t-xs t-mono t-m" x="732" y="100" text-anchor="middle">[A₁ A₂ ··· Aₘ | B₁ B₂ ··· Bₖ]</text>
			<rect class="r-ctx" x="618" y="124" width="228" height="66" rx="6"/>
			<text class="t-xs t-b t-ctx" x="732" y="146" text-anchor="middle">块对角注意力掩码 + 2×2 邻块合并</text>
			<text class="t-xs t-m" x="732" y="166" text-anchor="middle">图 A 与图 B 互不可见，合并后送入 LLM</text>
			<text class="t-xs t-m" x="732" y="182" text-anchor="middle">无切缝割裂 · 支持任意长宽比与视频帧</text>
			<rect class="card-soft" x="466" y="210" width="382" height="64" rx="8"/>
			<text class="t-xs t-b t-ok" x="482" y="232">优势：保持原生几何比例，消除切片接缝与无效填充</text>
			<text class="t-xs t-m" x="482" y="254">要求：视觉主干需改造为 2D 相对/旋转位置编码</text>
		</svg>
	</div>
	<figcaption>示意：AnyRes 以全局缩略加局部网格复用既有 ViT；NaViT 路线直接按原长宽比切分打包并借助二维位置编码，原生兼容任意分辨率。</figcaption>
</figure>

---

## 四类跨模态融合

拿到视觉特征后，**视觉信息如何与文本词元相遇、在何处交互、是否压缩长度**，构成了 VLM 架构设计的正交核心轴。按融合位置与连接器形态，主流方案清晰分为三类外挂式多模态架构与一类早期原生融合架构：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="vlm-t-fuse vlm-d-fuse">
			<title id="vlm-t-fuse">生成式视觉语言模型的三类融合范式与早期原生融合对照</title>
			<desc id="vlm-d-fuse">四列并排对比四种 VLM 架构：第一列 LLaVA 前缀投影经两层 MLP 直接把全部 N_v 个视觉词元映射到 LLM 词嵌入空间并与文本拼接进入自注意力；第二列 BLIP-2 Q-Former 用固定数量 M 个可学习查询压缩视觉特征后再拼接；第三列 Flamingo 经重采样器压缩后在冻结 LLM 内部隔层插入门控交叉注意力读取；第四列 Chameleon 取消独立 ViT，用离散图像词元化器将图文统一映射到共享词表，从第一层起由单一主干原生联合建模。</desc>
			<defs>
				<marker id="vlm-ah-f" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="vlm-ah-fok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="vlm-ah-fmod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="212" height="324" rx="10"/>
			<text class="t-kicker t-ctx" x="30" y="38">01 · 前缀投影（LLaVA）</text>
			<rect class="r-user" x="34" y="54" width="176" height="34" rx="6"/><text class="t-xs t-b t-ink" x="122" y="75" text-anchor="middle">ViT 输出 Nᵥ 个视觉词元</text>
			<path class="ln" d="M122 92V112" marker-end="url(#vlm-ah-f)"/>
			<rect class="r-ctx" x="34" y="116" width="176" height="38" rx="6"/><text class="t-xs t-b t-ctx" x="122" y="139" text-anchor="middle">线性 / 两层 MLP 投影器</text>
			<path class="ln" d="M122 158V178" marker-end="url(#vlm-ah-f)"/>
			<rect class="tok-hi" x="34" y="182" width="102" height="28" rx="4"/><text class="t-xs t-ctx" x="85" y="200" text-anchor="middle">视觉前缀（Nᵥ）</text>
			<rect class="tok-ok" x="140" y="182" width="70" height="28" rx="4"/><text class="t-xs t-ok" x="175" y="200" text-anchor="middle">文本词元</text>
			<path class="ln-model" d="M122 214V234" marker-end="url(#vlm-ah-fmod)"/>
			<rect class="r-model" x="34" y="238" width="176" height="44" rx="7"/><text class="t-xs t-b t-model" x="122" y="257" text-anchor="middle">标准 LLM 主干（零改动）</text><text class="t-xs t-m" x="122" y="273" text-anchor="middle">统一自注意力读取前缀</text>
			<text class="t-xs t-m" x="122" y="308" text-anchor="middle">保真高 · 高清词元占窗长</text>
			<text class="t-xs t-ctx t-sb" x="122" y="326" text-anchor="middle">当前开源主流基线</text>
			<rect class="zone" x="242" y="16" width="212" height="324" rx="10"/>
			<text class="t-kicker t-obs" x="256" y="38">02 · 查询压缩（Q-Former）</text>
			<rect class="r-user" x="260" y="54" width="176" height="34" rx="6"/><text class="t-xs t-b t-ink" x="348" y="75" text-anchor="middle">冻结 ViT（数百 Patch）</text>
			<path class="ln" d="M348 92V112" marker-end="url(#vlm-ah-f)"/>
			<rect class="r-obs" x="260" y="116" width="176" height="42" rx="6"/><text class="t-xs t-b t-obs" x="348" y="135" text-anchor="middle">Q-Former（M 个查询）</text><text class="t-xs t-m" x="348" y="151" text-anchor="middle">交叉注意力压缩：Nᵥ → M</text>
			<path class="ln" d="M348 162V178" marker-end="url(#vlm-ah-f)"/>
			<rect class="tok-hi" x="260" y="182" width="70" height="28" rx="4"/><text class="t-xs t-obs" x="295" y="200" text-anchor="middle">M=32</text>
			<rect class="tok-ok" x="334" y="182" width="102" height="28" rx="4"/><text class="t-xs t-ok" x="385" y="200" text-anchor="middle">文本词元</text>
			<path class="ln-model" d="M348 214V234" marker-end="url(#vlm-ah-fmod)"/>
			<rect class="r-model" x="260" y="238" width="176" height="44" rx="7"/><text class="t-xs t-b t-model" x="348" y="257" text-anchor="middle">冻结 LLM 主干</text><text class="t-xs t-m" x="348" y="273" text-anchor="middle">仅接收定长紧凑摘要</text>
			<text class="t-xs t-m" x="348" y="308" text-anchor="middle">省窗长 · 密集文字易失真</text>
			<text class="t-xs t-obs t-sb" x="348" y="326" text-anchor="middle">强瓶颈压缩桥接</text>
			<rect class="zone" x="468" y="16" width="212" height="324" rx="10"/>
			<text class="t-kicker t-exec" x="482" y="38">03 · 交叉注意力（Flamingo）</text>
			<rect class="r-user" x="486" y="54" width="176" height="34" rx="6"/><text class="t-xs t-b t-ink" x="574" y="75" text-anchor="middle">ViT + Perceiver 压缩</text>
			<path class="ln" d="M574 92V132" marker-end="url(#vlm-ah-f)"/>
			<rect class="r-exec" x="486" y="136" width="176" height="46" rx="6"/><text class="t-xs t-b t-exec" x="574" y="156" text-anchor="middle">隔层插入门控 Cross-Attn</text><text class="t-xs t-mono t-m" x="574" y="173" text-anchor="middle">y = x + tanh(α)·Attn(x, Zᵥ)</text>
			<path class="ln-model" d="M574 186V234" marker-end="url(#vlm-ah-fmod)"/>
			<rect class="r-model" x="486" y="238" width="176" height="44" rx="7"/><text class="t-xs t-b t-model" x="574" y="257" text-anchor="middle">冻结 LLM（仅走文本流）</text><text class="t-xs t-m" x="574" y="273" text-anchor="middle">视觉不占文本自注意力窗</text>
			<text class="t-xs t-m" x="574" y="308" text-anchor="middle">善处理多图交错上下文</text>
			<text class="t-xs t-exec t-sb" x="574" y="326" text-anchor="middle">需修改 LLM 层内结构</text>
			<rect class="zone-subtle" x="694" y="16" width="210" height="324" rx="10"/>
			<text class="t-kicker t-ok" x="708" y="38">04 · 早期原生融合（Chameleon）</text>
			<rect class="r-ok" x="712" y="54" width="174" height="44" rx="6"/><text class="t-xs t-b t-ok" x="799" y="73" text-anchor="middle">离散图像词元化器</text><text class="t-xs t-m" x="799" y="89" text-anchor="middle">图像量化为离散 ID（无 ViT）</text>
			<path class="ln-ok" d="M799 102V132" marker-end="url(#vlm-ah-fok)"/>
			<rect class="tok-ok" x="712" y="136" width="54" height="28" rx="4"/><text class="t-xs t-ok" x="739" y="154" text-anchor="middle">文本</text>
			<rect class="tok-hi" x="772" y="136" width="54" height="28" rx="4"/><text class="t-xs t-ctx" x="799" y="154" text-anchor="middle">图 ID</text>
			<rect class="tok-ok" x="832" y="136" width="54" height="28" rx="4"/><text class="t-xs t-ok" x="859" y="154" text-anchor="middle">文本</text>
			<path class="ln-ok" d="M799 168V212" marker-end="url(#vlm-ah-fok)"/>
			<rect class="r-model" x="712" y="216" width="174" height="66" rx="7"/><text class="t-xs t-b t-model" x="799" y="238" text-anchor="middle">单一共享词表 Transformer</text><text class="t-xs t-m" x="799" y="256" text-anchor="middle">从第 1 层起全联合建模</text><text class="t-xs t-ok" x="799" y="272" text-anchor="middle">原生支持图生文与文生图</text>
			<text class="t-xs t-m" x="799" y="308" text-anchor="middle">端到端统一 · 量化易损细节</text>
			<text class="t-xs t-ok t-sb" x="799" y="326" text-anchor="middle">原生多模态演进方向</text>
		</svg>
	</div>
	<figcaption>示意：四类 VLM 架构围绕「是否保留独立 ViT、是否压缩视觉序列以及视觉特征在语言主干入口还是层内汇入」作出不同取舍。</figcaption>
</figure>

### 前缀投影

将 ViT 输出的视觉特征矩阵 $Z_v \in \mathbb{R}^{N_v \times d_v}$ 直接经过单层线性映射或两层 GELU 多层感知机投影至语言模型嵌入维度 $d_{\text{lm}}$ [1][5]：

$$
\tilde{Z}_v = W_2\,\operatorname{GELU}(W_1 Z_v + b_1) + b_2 \in \mathbb{R}^{N_v \times d_{\text{lm}}}
$$

随后把 $\tilde{Z}_v$ 与文本嵌入拼接成单一序列送入未经修改的标准 LLM。该范式最大优势是**结构极简且零压缩失真**——每个图像 Patch 的局部坐标和细小文字都能直达语言主干自注意力，因此成为现代开源 VLM（如 LLaVA-1.5、Qwen2-VL）的主流基线；代价是视觉词元直接挤占上下文窗口并线性推高 KV 缓存。

### 查询压缩

**BLIP-2** 在冻结的图像编码器与冻结的语言模型之间插入轻量级 Transformer 桥接模块 **Q-Former** [3]。Q-Former 维护一组固定数量的可学习查询向量 $Q_{\text{learn}} \in \mathbb{R}^{M \times d_q}$（典型取 $M = 32$），在交叉注意力中从数百个视觉 Patch 中抽取与文本最相关的信息，再线性映射到 LLM 维度。

BLIP-2 采用两阶段训练：第一阶段在冻结 ViT 上通过图文对比、图文匹配与图像条件生成三项联合目标训练 Q-Former 学会提炼语义；第二阶段将 Q-Former 输出接入冻结 LLM，用语言生成损失完成接口对齐（冻结 LLM 权重但梯度仍需穿透主干回传至 Q-Former）。该设计将每张图消耗的上下文恒定锁死在 $32$ 个词元，却在密集文字识别（OCR）与细粒度空间定位上形成明显的信息压缩瓶颈。

### 交叉注意力注入

**Flamingo** 同样先用 Perceiver Resampler 将变长图像或视频特征压缩为固定长度视觉记忆，但并不把视觉词元拼进文本前缀，而是在冻结的 LLM 各层之间插入**门控交叉注意力层** [2]：

$$
y = x + \tanh(\alpha) \cdot \operatorname{CrossAttn}(x, Z_v)
$$

其中可学习标量门控 $\alpha$ 初始化为 $0$，保证训练伊始 $\tanh(\alpha) = 0$，冻结语言模型完整保留原有的纯文本能力；随训练推进，文本隐藏状态逐渐学会按需跨层查询视觉记忆。交叉注意力接口天然擅长处理多张图片与文本穿插交错的长对话，且视觉特征不挤占文本自注意力长度，代价是引入大量额外跨注意力参数并改动了 LLM 主干实现。

### 早期原生融合

前三类架构均属于「预训练单模态组件后期拼接」的晚期融合；**早期原生融合（Early-Fusion，如 Chameleon）** 则彻底取消独立连续视觉编码器，借助矢量量化图像词元化器（VQ-VAE 等）将每张图直接离散化为 $1\,024$ 个图像词元，与文本共用同一词表和同一套自回归 Transformer 主干 [8]。

从第一层注意力起，图文词元即可在完全对称的表示空间中自由交互，模型也顺理成章地同时具备「看图说话」与「文生图」双工能力。但统一离散建模对训练稳定性极具挑战——不同模态的激活范数差异极易在深层引发梯度发散，通常需要引入 **QK-Norm**（在注意力点积前对查询与键施加归一化）与 Z-Loss 等专项稳态设计，且离散量化本身在微细文字保真上仍落后于连续视觉特征 [8]。

| 融合范式 | 视觉词元长度 | 是否改动 LLM 主干 | 核心优势 | 主要代价 |
| --- | --- | --- | --- | --- |
| 前缀投影（LLaVA） | $N_v$（随分辨率增长） | 否 | 空间与 OCR 细节无损，实现极简 | 高清多图显著推高 Prefill 与 KV 缓存 |
| 查询压缩（Q-Former） | 固定 $M$（如 $32$） | 否 | 上下文占用极低，适合冻结大模型 | 强瓶颈压缩易丢失密集局部细节 |
| 交叉注意力（Flamingo） | 独立记忆，不占文本窗 | 是（隔层插层） | 极适合多图交错长上下文 | 额外跨注意力参数多，工程适配重 |
| 早期原生融合（Chameleon） | 固定离散词元数 | 是（从零联合训练） | 统一理解与图像生成，跨模态交互最深 | 训练极易发散，离散量化损失细粒度 |

---

## 训练与推理边界

外挂式 VLM 的训练普遍遵循**渐进解冻的两到三阶段范式** [1][5][7]：第一阶段冻结视觉编码器与 LLM，仅在海量图文描述对上训练连接器，防止随机初始化的投影梯度破坏预训练主干；第二阶段在高质量视觉指令微调数据（涵盖问答、文档 OCR、图表推理与多轮对话）上放开连接器与 LLM（现代大规模配方常进一步联合微调 ViT）实现深度跨模态对齐。

推理阶段需要直面两项工程现实：

- **Prefill 延迟与 KV 缓存主导成本**：每张高分辨率切片往往对应上千个视觉词元，视觉编码器前向本身通常很快，但把数千视觉词元塞进 LLM 做 Prefill 并写入各层 KV 缓存，会迅速吃掉显存并拉长首字延迟（TTFT）。多轮对话中必须缓存首轮视觉前缀的 KV 状态，避免每追问一句就重复重算整张图。
- **语言先验压倒视觉证据（视觉幻觉）**：当图像局部模糊或与强文本先验冲突时，自回归解码器容易顺着高频语言习惯凭空编造画面中不存在的物体或数字。缓解幻觉需要高分辨率原生编码、细粒度定位监督与多模态偏好对齐共同配合，而不能仅靠扩大语言主干参数量解决。

---

## 参考文献

- [1] [Liu et al. (2023) · Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485)：提出视觉特征线性投影接入 LLM 与两阶段视觉指令微调范式。
- [2] [Alayrac et al. (2022) · Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)：提出 Perceiver Resampler 与零初始化门控交叉注意力层，实现冻结 LLM 的多图交错少样本推理。
- [3] [Li et al. (2023) · BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)：提出 Q-Former 查询压缩桥接模块与两阶段冻结对齐训练。
- [4] [Dosovitskiy et al. (2021) · An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)：提出 Vision Transformer（ViT），奠定图像 Patch 序列化编码的标准前端架构。
- [5] [Liu et al. (2024) · Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)](https://arxiv.org/abs/2310.03744) 与 [LLaVA-NeXT AnyRes 技术博客](https://llava-vl.github.io/blog/2024-01-30-llava-next/)：提出两层 MLP 连接器及高分辨率动态网格切片（AnyRes）方案。
- [6] [Dehghani et al. (2023) · Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution](https://arxiv.org/abs/2307.06304)：提出保留原始长宽比的变长 Patch 序列打包与块对角掩码训练范式。
- [7] [Wang et al. (2024) · Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)：提出动态原生分辨率编码与多模态旋转位置编码（M-RoPE），统一处理任意尺寸图像与视频。
- [8] [Chameleon Team (2024) · Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818)：系统实践基于统一离散词表的早期原生多模态融合架构及 QK-Norm 稳定训练技术。
