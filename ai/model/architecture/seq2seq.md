---
pageClass: cs-article
---

# 序列到序列架构

**序列到序列**（Seq2Seq，Sequence-to-Sequence） 是一类通用的条件生成接口：给定源序列 $X = (x_1, \ldots, x_n)$，编码器负责提取源端表示，解码器则在源端表示与已生成前缀的共同条件下，自回归地生成长度可变的目标序列 $Y = (y_1, \ldots, y_m)$ [1][2]。其条件概率分解为：

$$
P(Y \mid X) = \prod_{t=1}^{m} P(y_t \mid y_{<t}, X)
$$

因为输出序列的长度由结束符 `<EOS>` 动态决定，源序列与目标序列无需一一对齐，同一框架即可统一承接机器翻译、文本摘要、语音识别与结构化改写。

---

## 编码解码与瓶颈

经典循环 Seq2Seq 由独立的编码器与解码器组成，两者可拥有各自的参数与词表 [1][2]。编码器逐词读取源序列得到各位置状态 $h_i^{\text{enc}} = f_{\text{enc}}(x_i, h_{i-1}^{\text{enc}})$；最简设计直接取编码器末态 $c = h_n^{\text{enc}}$ 作为整句语义摘要，交给解码器逐步更新状态并输出词表分布：

$$
s_t = f_{\text{dec}}\!\left(E_y[y_{t-1}],\; s_{t-1},\; c\right), \qquad P(y_t \mid y_{<t}, X) = \left[\operatorname{softmax}(W_o s_t + b_o)\right]_{y_t}
$$

**单一固定向量 $c$ 构成严重的信息瓶颈。** 无论源句是 $5$ 个词还是 $100$ 个词，编码器都必须把全部局部细节硬塞进同一个定长向量里；源句变长后，早期词元到末态的递推路径不断拉长，翻译质量随之急剧下滑 [3]。

注意力机制（Attention）彻底解开了这一瓶颈 [3]：编码器保留全部位置的状态序列 $\{h_1^{\text{enc}}, \ldots, h_n^{\text{enc}}\}$，解码器在每个输出步 $t$ 依据上一步状态 $s_{t-1}$ 对所有源位置动态打分并加权聚合，把静态摘要 $c$ 升级为随解码步演变的动态上下文向量 $c_t$：

$$
e_{t, i} = a\!\left(s_{t-1}, h_i^{\text{enc}}\right), \qquad \alpha_{t, i} = \frac{\exp(e_{t, i})}{\sum_{j=1}^{n} \exp(e_{t, j})}, \qquad c_t = \sum_{i=1}^{n} \alpha_{t, i} h_i^{\text{enc}}
$$

其中 $a(\cdot, \cdot)$ 为对齐打分函数（如加性多层感知机或双线性点积），$\alpha_{t, i}$ 构成源位置的归一化软对齐权重。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 304" role="img" aria-labelledby="s2s-t-arch s2s-d-arch">
			<title id="s2s-t-arch">Seq2Seq 编码-解码结构：固定向量瓶颈与动态注意力软对齐对比</title>
			<desc id="s2s-d-arch">左侧源序列经双向编码器生成各位置隐藏状态 h1 到 h3；中间对比两条通路，上方虚线表示仅压缩为单一末态 c 的漏斗瓶颈，下方实线展示解码器按当前步状态动态计算权重 α_{t,i} 加权聚合全部源端状态形成 c_t；右侧解码器结合 c_t 与上一步词元自回归输出目标序列。</desc>
			<defs>
				<marker id="s2s-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="s2s-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="s2s-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="236" height="272" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">01 · ENCODER（源端编码）</text>
			<rect class="r-user" x="32" y="64" width="60" height="36" rx="6"/>
			<text class="t-s t-sb t-ink" x="62" y="87" text-anchor="middle">I</text>
			<rect class="r-user" x="32" y="136" width="60" height="36" rx="6"/>
			<text class="t-s t-sb t-ink" x="62" y="159" text-anchor="middle">love</text>
			<rect class="r-user" x="32" y="208" width="60" height="36" rx="6"/>
			<text class="t-s t-sb t-ink" x="62" y="231" text-anchor="middle">you</text>
			<line class="ln-soft" x1="94" y1="82" x2="138" y2="82"/>
			<line class="ln-soft" x1="94" y1="154" x2="138" y2="154"/>
			<line class="ln-soft" x1="94" y1="226" x2="138" y2="226"/>
			<rect class="r-ctx" x="140" y="64" width="92" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-ctx" x="186" y="86" text-anchor="middle">h₁ᵉⁿᶜ</text>
			<rect class="r-ctx-hi" x="140" y="136" width="92" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-ctx" x="186" y="158" text-anchor="middle">h₂ᵉⁿᶜ</text>
			<rect class="r-ctx" x="140" y="208" width="92" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-ctx" x="186" y="230" text-anchor="middle">h₃ᵉⁿᶜ</text>
			<rect class="r-bd-soft dash" x="304" y="34" width="248" height="58" rx="8"/>
			<text class="t-xs t-b t-bd" x="428" y="56" text-anchor="middle">旧路径 · 固定向量瓶颈 c = hₙᵉⁿᶜ</text>
			<text class="t-xs t-m" x="428" y="76" text-anchor="middle">整句硬压进单向量，长句早期细节丢失</text>
			<path class="ln-bd dash" d="M236 226 C272 226, 268 63, 298 63" marker-end="url(#s2s-ah-bd)"/>
			<path class="ln-bd dash" d="M556 63 H604" marker-end="url(#s2s-ah-bd)"/>
			<rect class="r-ok" x="304" y="114" width="248" height="162" rx="10"/>
			<text class="t-kicker t-ok" x="320" y="136">02 · 动态注意力软对齐（每步重读）</text>
			<text class="t-xs t-m" x="320" y="156">当前解码「爱」时的源端权重分布 α₂,ᵢ</text>
			<text class="t-xs t-mono t-m" x="324" y="182">h₁</text>
			<rect class="tok-muted" x="348" y="170" width="28" height="16" rx="3"/>
			<text class="t-xs t-m" x="384" y="182">0.12</text>
			<text class="t-xs t-mono t-ok t-b" x="324" y="208">h₂</text>
			<rect class="r-ok" x="348" y="196" width="144" height="16" rx="3"/>
			<text class="t-xs t-b t-ok" x="500" y="208">0.78</text>
			<text class="t-xs t-mono t-m" x="324" y="234">h₃</text>
			<rect class="tok-muted" x="348" y="222" width="24" height="16" rx="3"/>
			<text class="t-xs t-m" x="380" y="234">0.10</text>
			<text class="t-xs t-b t-ok" x="428" y="262" text-anchor="middle">加权聚合 cₜ = ∑ αₜ,ᵢ hᵢᵉⁿᶜ</text>
			<path class="ln-ok" d="M236 82 C268 82, 272 178, 300 178" marker-end="url(#s2s-ah-ok)"/>
			<path class="ln-ok" d="M236 154 C268 154, 272 204, 300 204" marker-end="url(#s2s-ah-ok)"/>
			<path class="ln-ok" d="M236 226 C268 226, 272 230, 300 230" marker-end="url(#s2s-ah-ok)"/>
			<path class="ln-ok" d="M556 196 H604" marker-end="url(#s2s-ah-ok)"/>
			<rect class="zone" x="610" y="16" width="254" height="272" rx="10"/>
			<text class="t-kicker t-model" x="626" y="38">03 · DECODER（自回归解码）</text>
			<rect class="r-model" x="630" y="68" width="112" height="44" rx="7"/>
			<text class="t-xs t-b t-model" x="686" y="87" text-anchor="middle">步 1 · s₁</text>
			<text class="t-xs t-m" x="686" y="103" text-anchor="middle">入 &lt;BOS&gt;</text>
			<line class="ln-soft" x1="744" y1="90" x2="778" y2="90"/>
			<rect class="r-exec" x="780" y="72" width="66" height="36" rx="6"/>
			<text class="t-s t-b t-exec" x="813" y="95" text-anchor="middle">我</text>
			<rect class="r-model" x="630" y="142" width="112" height="44" rx="7"/>
			<text class="t-xs t-b t-model" x="686" y="161" text-anchor="middle">步 2 · s₂</text>
			<text class="t-xs t-m" x="686" y="177" text-anchor="middle">入「我」+ c₂</text>
			<line class="ln-soft" x1="744" y1="164" x2="778" y2="164"/>
			<rect class="r-exec" x="780" y="146" width="66" height="36" rx="6"/>
			<text class="t-s t-b t-exec" x="813" y="169" text-anchor="middle">爱</text>
			<rect class="r-model" x="630" y="216" width="112" height="44" rx="7"/>
			<text class="t-xs t-b t-model" x="686" y="235" text-anchor="middle">步 3 · s₃</text>
			<text class="t-xs t-m" x="686" y="251" text-anchor="middle">入「爱」+ c₃</text>
			<line class="ln-soft" x1="744" y1="238" x2="778" y2="238"/>
			<rect class="tok-ok" x="780" y="220" width="66" height="36" rx="6"/>
			<text class="t-xs t-b t-ok" x="813" y="242" text-anchor="middle">你 / EOS</text>
			<path class="ln" d="M686 116V136" marker-end="url(#s2s-ah-m)"/>
			<path class="ln" d="M686 190V210" marker-end="url(#s2s-ah-m)"/>
		</svg>
	</div>
	<figcaption>示意：注意力机制用每步动态重读全部源状态的软对齐取代固定向量压缩，使解码器在生成每个目标词时精准聚焦对应源端片段。</figcaption>
</figure>

---

## 教师强制与掩码约束

### 教师强制与曝光偏差

训练样本的真实目标序列 $Y^* = (y_1^*, \ldots, y_m^*)$ 已知。**教师强制**（Teacher Forcing） 在第 $t$ 步直接将真实的前一个词元 $y_{t-1}^*$ 送入解码器，并最小化全序列交叉熵：

$$
\mathcal{L} = -\sum_{t=1}^{m} \log P\!\left(y_t^* \mid y_{<t}^*, X\right)
$$

以源句「I love you」翻译为「我 爱 你 `<EOS>`」为例：解码器 $4$ 步依次读取 `<BOS>`、`我`、`爱`、`你`，即便第 $1$ 步误预测为其他词，第 $2$ 步依然接收真实的「我」。若四个真实目标的条件概率依次为 $0.7, 0.6, 0.8, 0.9$，则整句联合概率为 $0.3024$，序列负对数似然为 $-\log 0.3024 \approx 1.196$。

教师强制保证了训练梯度稳定，但也制造了训练与推理的分布落差——**曝光偏差**（Exposure Bias） [4]：推理时解码器只能读取自己刚生成的词元，早期一个小错便可能把后续输入推入训练从未见过的分布区域。计划采样（Scheduled Sampling）尝试在训练中按衰减概率混入模型自生成词元，但会破坏目标函数的无偏性，工程上通常更依赖高质量数据、序列级评估与稳健解码策略 [4]。

### 填充与掩码

批处理将不等长序列补齐（Padding）到统一长度，但填充位本身不是有效语义。正确的掩码契约必须同时覆盖四处：源端填充位不更新编码器有效状态；源端填充位在注意力打分中被置为 $-\infty$（归一化权重为零）；目标端填充位不计入交叉熵损失；使用 Transformer 解码器时，目标自注意力还必须叠加因果掩码阻止偷看未来目标词。

---

## 束搜索与解码策略

推理期寻找联合概率最高的目标序列等价于在指数级词表树上求解：

$$
\hat{Y} = \arg\max_{Y} \sum_{t=1}^{|Y|} \log P(y_t \mid y_{<t}, X)
$$

每步只挑当前最大概率词元的**贪心搜索**（Greedy Decoding） 计算极快，却无法保证整句最优。**束搜索**（Beam Search） 在每一步保留累计对数概率最高的 $B$ 条部分路径（束宽 Beam Width），在计算代价与全局质量之间取得折中 [1][5]。

考虑两步概率树算例：第 $1$ 步候选概率为 $P(A \mid X)=0.6$、$P(B \mid X)=0.4$；第 $2$ 步在前缀 $A$ 下 $P(\text{<EOS>} \mid A, X)=0.4$（其余两个未结束候选各 $0.3$），在前缀 $B$ 下 $P(\text{<EOS>} \mid B, X)=0.9$。贪心在第一步锁定 $A$，最终只能得到总概率 $0.6 \times 0.4 = 0.24$ 的路径；而束宽 $B=2$ 同时保留 $A$ 与 $B$，在第二步顺利找出总概率 $0.4 \times 0.9 = 0.36$ 的全局最优路径 $(B, \text{<EOS>})$。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 300" role="img" aria-labelledby="s2s-t-beam s2s-d-beam">
			<title id="s2s-t-beam">贪心解码与束搜索（Beam Width = 2）路径展开对照</title>
			<desc id="s2s-d-beam">左侧展示贪心搜索在第一步选定概率 0.6 的分支 A 并直接剪掉分支 B，第二步被迫接受总概率 0.24 的次优结果；右侧展示束宽为 2 的束搜索同步保留 A 与 B 两条前缀，在第二步展开全部子节点后按累计概率排序，选出总概率 0.36 的全局最优路径 B 后接 EOS。</desc>
			<defs>
				<marker id="s2s-ah-bm" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="s2s-ah-bok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="s2s-ah-bwn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="404" height="268" rx="10"/>
			<text class="t-kicker t-wn" x="32" y="38">01 · 贪心搜索（Beam Width = 1）</text>
			<text class="t-xs t-m" x="32" y="56">每步只留局部最大，过早剪掉最优解</text>
			<rect class="tok" x="36" y="132" width="66" height="34" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="69" y="153" text-anchor="middle">&lt;BOS&gt;</text>
			<path class="ln-wn" d="M106 144 C132 144, 140 108, 166 108" marker-end="url(#s2s-ah-bwn)"/>
			<text class="t-xs t-b t-wn" x="134" y="114">0.6</text>
			<path class="ln-soft dash" d="M106 154 C132 154, 140 206, 166 206" marker-end="url(#s2s-ah-bm)"/>
			<text class="t-xs t-m" x="134" y="196">0.4</text>
			<rect class="r-wn" x="172" y="90" width="60" height="36" rx="6"/>
			<text class="t-s t-b t-wn" x="202" y="113" text-anchor="middle">A</text>
			<rect class="tok-muted dash" x="172" y="188" width="60" height="36" rx="6"/>
			<text class="t-xs t-m" x="202" y="210" text-anchor="middle">B（已剪）</text>
			<path class="ln-wn" d="M236 108 H292" marker-end="url(#s2s-ah-bwn)"/>
			<text class="t-xs t-wn" x="264" y="98" text-anchor="middle">× 0.4</text>
			<rect class="r-bd-soft" x="298" y="88" width="104" height="40" rx="6"/>
			<text class="t-xs t-b t-bd" x="350" y="105" text-anchor="middle">A → &lt;EOS&gt;</text>
			<text class="t-xs t-mono t-bd" x="350" y="121" text-anchor="middle">P = 0.24（次优）</text>
			<text class="t-xs t-m" x="218" y="264" text-anchor="middle">局限于第一步的 0.6，错失高后继路径</text>
			<rect class="zone" x="444" y="16" width="420" height="268" rx="10"/>
			<text class="t-kicker t-ok" x="460" y="38">02 · 束搜索（Beam Width = 2）</text>
			<text class="t-xs t-m" x="460" y="56">同步保留 Top-2 前缀，按累计概率择优</text>
			<rect class="tok" x="464" y="132" width="66" height="34" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="497" y="153" text-anchor="middle">&lt;BOS&gt;</text>
			<path class="ln" d="M534 144 C560 144, 568 108, 594 108" marker-end="url(#s2s-ah-bm)"/>
			<text class="t-xs t-m" x="562" y="114">0.6</text>
			<path class="ln-ok" d="M534 154 C560 154, 568 206, 594 206" marker-end="url(#s2s-ah-bok)"/>
			<text class="t-xs t-b t-ok" x="562" y="196">0.4</text>
			<rect class="r-ctx" x="600" y="90" width="58" height="36" rx="6"/>
			<text class="t-s t-b t-ctx" x="629" y="113" text-anchor="middle">A</text>
			<rect class="r-ok" x="600" y="188" width="58" height="36" rx="6"/>
			<text class="t-s t-b t-ok" x="629" y="211" text-anchor="middle">B</text>
			<path class="ln-soft dash" d="M662 108 H720" marker-end="url(#s2s-ah-bm)"/>
			<text class="t-xs t-m" x="691" y="98" text-anchor="middle">× 0.4</text>
			<path class="ln-ok" d="M662 206 H720" marker-end="url(#s2s-ah-bok)"/>
			<text class="t-xs t-b t-ok" x="691" y="196" text-anchor="middle">× 0.9</text>
			<rect class="tok-muted" x="726" y="88" width="120" height="40" rx="6"/>
			<text class="t-xs t-m" x="786" y="105" text-anchor="middle">A → &lt;EOS&gt;</text>
			<text class="t-xs t-mono t-m" x="786" y="121" text-anchor="middle">P = 0.24（落选）</text>
			<rect class="r-ok" x="726" y="186" width="120" height="40" rx="6"/>
			<text class="t-xs t-b t-ok" x="786" y="203" text-anchor="middle">B → &lt;EOS&gt; ✓</text>
			<text class="t-xs t-mono t-b t-ok" x="786" y="219" text-anchor="middle">P = 0.36（胜出）</text>
			<text class="t-xs t-ok t-sb" x="654" y="264" text-anchor="middle">保留备选分支，第 2 步反转找到全局最优路径</text>
		</svg>
	</div>
	<figcaption>示意：束搜索通过保留多条部分路径克服贪心短视，但在词表与长度增大后仍是受束宽约束的近似搜索。</figcaption>
</figure>

直接累加负对数概率会天然偏向更短的句子（每多生成一词就多加一个负数）。工程实现通常引入长度惩罚系数 $\alpha \in [0.6, 1.0]$ 对累计对数得分做归一化 [5]：

$$
\operatorname{score}(Y \mid X) = \frac{\log P(Y \mid X)}{\left(\frac{5 + |Y|}{6}\right)^\alpha}
$$

标准束搜索的状态同步核心以 Python 伪代码呈现——每次扩展并重排候选束时，每条路径对应的解码器隐藏状态（或 KV 缓存）必须随路径同步索引，否则词元历史与模型状态会错位：

```python
def beam_search(enc_states, init_state, beam_width: int, max_len: int, alpha: float = 0.7):
    beams = [(0.0, ["<BOS>"], init_state)]
    finished = []
    for _ in range(max_len):
        candidates = []
        for log_prob, tokens, state in beams:
            if tokens[-1] == "<EOS>":
                finished.append((log_prob, tokens))
                continue
            step_log_probs, next_state = decode_step(tokens[-1], state, enc_states)
            for token_id, lp in top_k(step_log_probs, beam_width):
                candidates.append((log_prob + lp, tokens + [token_id], next_state))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beams = candidates[:beam_width]
    pool = finished or [(lp, toks) for lp, toks, _ in beams]
    return max(pool, key=lambda item: item[0] / (((5 + len(item[1])) / 6) ** alpha))[1]
```

---

## Transformer 接口继承

Seq2Seq 定义的是「源端编码 + 条件自回归解码」的任务接口，而非绑定循环网络。当底层主干从 LSTM 演进为 Transformer 后，整套接口被完整继承，仅将信息传播机制彻底并行化：

- **编码器侧**：用双向自注意力一次性并行编码全部源词元，消除源端串行等待，且推理期整个生成过程只需运行一次。
- **解码器侧**：用因果自注意力替代循环解码状态（训练期借助教师强制与因果掩码实现整句并行），再经交叉注意力（Cross-Attention）在每一层按需读取编码器表示。

因此，理解 Seq2Seq 的关键在于把**概率接口**（条件分解、教师强制、掩码契约、解码搜索）与**具体主干实现**（RNN、LSTM 或 Transformer）清晰解耦：前者规定了任务如何定义与评估，后者决定了训练吞吐、内存开销与长距对齐上限。

---

## 参考文献

- [1] [Sutskever, Vinyals & Le (2014) · Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)：提出深层 LSTM 编码-解码框架并结合束搜索在机器翻译上验证条件序列生成。
- [2] [Cho et al. (2014) · Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://aclanthology.org/D14-1179/)：同期提出基于门控循环单元的 Encoder-Decoder 架构。
- [3] [Bahdanau, Cho & Bengio (2015) · Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)：提出动态软对齐注意力机制，突破单一固定上下文向量的信息瓶颈。
- [4] [Bengio et al. (2015) · Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099)：形式化指出教师强制引发的曝光偏差问题，并分析训练期混合预测输入的折中。
- [5] [Wu et al. (2016) · Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144)：提出生产级束搜索长度归一化公式与覆写惩罚策略，奠定现代序列解码工程基准。
