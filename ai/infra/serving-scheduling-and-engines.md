---
pageClass: cs-article
---

# 在线推理调度与引擎架构：批处理、PD 分离与投机采样

单请求加速解决的是如何让一条序列尽快吐字，而在线大语言模型（LLM，Large Language Model）推理服务面对的是长度高度不均、到达速率剧烈波动、且同时受限于显存块池上限 $N_{\text{blocks}}$ 与单轮计算词元预算 $B_{\text{tok}}$ 的并发流量。衡量这类系统的服务质量不能仅看原始总吞吐，而须以首字延迟（TTFT，Time to First Token）、每输出词元耗时（TPOT，Time per Output Token）与有效吞吐（Goodput）共同界定：

$$
\text{E2E} = \text{TTFT} + (T_{\text{out}} - 1) \cdot \text{TPOT}, \qquad \text{Goodput} = \frac{\sum_{r \in \mathcal{R}_{\text{SLO}}} T_{\text{out}}(r)}{\Delta t}
$$

其中 $\mathcal{R}_{\text{SLO}}$ 表示**同时满足 TTFT 与 TPOT 服务等级目标（SLO，Service Level Objective）上限**的达标请求集合。围绕在固定硬件预算下最大化 Goodput 这一目标，现代推理引擎的演进沿四个正交维度展开：**迭代级批调度与分块预填充**、**Prefill 与 Decode 集群分离**、**突破单路带宽墙的投机采样**，以及**以 vLLM 与 SGLang 为代表的三层控制骨架**。

---

## 从静态批处理到连续批处理与 Chunked Prefill

推理调度的演进本质是在不断缩小引擎调度的最小时间粒度，消除空跑填充与队头阻塞：

1. **静态批处理（Request-level Static Batching）**：凑齐一批请求后同步启动前向，直到批次内**输出最长的那条请求**吐出 `<EOS>` 才整体释放。早结束的短请求只能占着槽位空跑填充位（Padding），既浪费算力又锁死 KV 显存。
2. **连续批处理（Iteration-level Continuous Batching）**[1]：Orca 将调度粒度从“整条请求”细化为“单次前向迭代”。每完成一轮采样，已结束请求立即退出并归还物理 KV 块，等待队列中的新请求立刻插槽补位，彻底消除长短句混排造成的尾等空转。
3. **分块预填充（Chunked Prefill）**[2]：连续批处理仍有一项典型尾延迟隐患——当一条 $16\text{K}$ 的长提示词请求插队进入 Prefill 时，单轮前向耗时可达数百毫秒，使同批内所有正在流式吐字的 Decode 请求集体停顿（Generation Stall），引发严重的词元间延迟（ITL，Inter-Token Latency）尖刺。Sarathi-Serve 将长 Prefill 切分为受限于单轮词元预算 $B_{\text{tok}}$（如每轮 $512 \sim 2\,048$ 词元）的若干分块，与当前所有活跃 Decode 请求的单步词元**拼入同一批次混合前向**：既借 Prefill 分块的高算术强度让 Decode 权重读取“搭便车”打满算力，又将每轮迭代耗时的上界严格锁死在 SLO 红线内。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 264" role="img" aria-labelledby="sched-t sched-d">
			<title id="sched-t">静态批处理、连续批处理与 Chunked Prefill 时间线对比</title>
			<desc id="sched-d">对比三种批调度策略在时间轴上的执行：静态批处理因长请求拖尾产生大面积空转；连续批处理让新请求即时插队，但长 Prefill 会造成同批 Decode 停顿；Chunked Prefill 将长 Prefill 切片与活跃 Decode 混批执行，平滑单步延迟。</desc>
			<text class="t-kicker" x="20" y="26">1. STATIC BATCHING · 静态批处理（短请求被迫等长请求）</text>
			<rect class="r-ctx" x="20" y="36" width="120" height="22" rx="4"/><text class="t-xs t-ink" x="80" y="51" text-anchor="middle">Req A (短)</text>
			<rect class="tok-bd" x="144" y="36" width="220" height="22" rx="4"/><text class="t-xs t-bd" x="254" y="51" text-anchor="middle">空转等待最慢请求</text>
			<rect class="r-ctx" x="20" y="62" width="344" height="22" rx="4"/><text class="t-xs t-ink" x="192" y="77" text-anchor="middle">Req B (长输出)</text>
			<rect class="card-soft" x="380" y="36" width="420" height="48" rx="6"/>
			<text class="t-xs t-m" x="396" y="57">Req C 必须等整批完全结束才能入场</text>
			<text class="t-xs t-bd" x="396" y="75">→ 吞吐低、短请求释放不了 KV 显存</text>
			<text class="t-kicker t-wn" x="20" y="112">2. CONTINUOUS BATCHING · 连续批处理（即时插队，但长 Prefill 阻塞同批 Decode）</text>
			<rect class="r-ctx" x="20" y="122" width="120" height="22" rx="4"/><text class="t-xs t-ink" x="80" y="137" text-anchor="middle">Req A 结束释放</text>
			<rect class="r-model" x="144" y="122" width="144" height="22" rx="4"/><text class="t-xs t-b t-model" x="216" y="137" text-anchor="middle">Req C 长 Prefill</text>
			<rect class="r-ctx" x="292" y="122" width="120" height="22" rx="4"/><text class="t-xs t-ink" x="352" y="137" text-anchor="middle">Req C Decode</text>
			<rect class="r-ctx" x="20" y="148" width="120" height="22" rx="4"/><text class="t-xs t-ink" x="80" y="163" text-anchor="middle">Req B Decode</text>
			<rect class="tok-bd" x="144" y="148" width="144" height="22" rx="4"/><text class="t-xs t-b t-bd" x="216" y="163" text-anchor="middle">被 C 阻塞（ITL 尖刺）</text>
			<rect class="r-ctx" x="292" y="148" width="120" height="22" rx="4"/><text class="t-xs t-ink" x="352" y="163" text-anchor="middle">Req B 继续 Decode</text>
			<rect class="r-wn" x="428" y="122" width="372" height="48" rx="6"/>
			<text class="t-xs t-ink" x="444" y="143">消除空跑，吞吐大幅跃升</text>
			<text class="t-xs t-b t-wn" x="444" y="161">→ 仍存在长提示词引发的队头阻塞</text>
			<text class="t-kicker t-ok" x="20" y="198">3. CHUNKED PREFILL · 分块混批（长 Prefill 切片搭便车，锁死每轮耗时上界）</text>
			<rect class="r-model" x="20" y="208" width="76" height="40" rx="4"/><text class="t-xs t-b t-model" x="58" y="226" text-anchor="middle">C 块1</text><text class="t-xs t-m" x="58" y="241" text-anchor="middle">+ B₁</text>
			<rect class="r-model" x="102" y="208" width="76" height="40" rx="4"/><text class="t-xs t-b t-model" x="140" y="226" text-anchor="middle">C 块2</text><text class="t-xs t-m" x="140" y="241" text-anchor="middle">+ B₂</text>
			<rect class="r-model" x="184" y="208" width="76" height="40" rx="4"/><text class="t-xs t-b t-model" x="222" y="226" text-anchor="middle">C 块3</text><text class="t-xs t-m" x="222" y="241" text-anchor="middle">+ B₃</text>
			<rect class="r-ok" x="266" y="208" width="146" height="40" rx="4"/><text class="t-xs t-b t-ok" x="339" y="232" text-anchor="middle">B 与 C 同步平滑 Decode</text>
			<rect class="r-ok" x="428" y="208" width="372" height="40" rx="6"/>
			<text class="t-xs t-b t-ok" x="444" y="225">每轮词元预算受控 → B 零卡顿，计算单元同时打满</text>
			<text class="t-xs t-m" x="444" y="241">代价：后续 Prefill 块需重读前序块 KV，分块过细会抬高 TTFT</text>
		</svg>
	</div>
	<figcaption>示意：三种批处理调度的演进。Chunked Prefill 通过在单轮迭代内将切片 Prefill 与活跃 Decode 混批，同时缓解空转浪费与长尾 ITL 抖动。</figcaption>
</figure>

Chunked Prefill 的代价同样遵循明确的单调关系：若将长为 $S_{\text{in}}$ 的提示词切成 $k$ 个块，第 $j$ 块做自注意力时须重读前 $j - 1$ 块已写入的 KV Cache，导致额外 KV 访存量随 $k$ 增加而线性上升。因此单轮预算 $B_{\text{tok}}$ 需在「过小导致 Prefill 重复读 KV 抬高 TTFT」与「过大导致 Decode 迭代时间超标」之间取折中。

---

## Prefill-Decode 分离（PD 分离）

即使采用 Chunked Prefill，将 Prefill 与 Decode 共置在同一组 GPU 上仍存在两类根深蒂固的资源错配：

- **Prefill 节点偏好低通信与高算力密度**：小规模张量并行即可打满算力，且完成首字后无须长期驻留大量 KV 显存。
- **Decode 节点偏好大带宽、大显存池与高并发并行拓扑**：在大规模混合专家（MoE，Mixture of Experts）模型上，Decode 往往需要比 Prefill 大得多的专家并行（EP，Expert Parallelism）与数据并行度来凑足大批量并容纳海量 KV Cache。

**PD 分离（Prefill-Decode Disaggregation）**[3] 将推理集群拆为独立的 **Prefill 实例池** 与 **Decode 实例池**：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 226" role="img" aria-labelledby="pd-t pd-d">
			<title id="pd-t">Prefill-Decode 分离集群架构与 KV 异步传输路径</title>
			<desc id="pd-d">前端路由将请求送往 Prefill 算力池完成提示词并行计算并生成首字，同时通过 NVLink 或 RDMA 将计算好的 KV Cache 异步传输到选定的 Decode 带宽池，由 Decode 池接管后续所有自回归流式生成。</desc>
			<defs>
				<marker id="pdd-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pdd-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-obs" x="16" y="76" width="114" height="72" rx="8"/>
			<text class="t-kicker t-obs" x="73" y="96" text-anchor="middle">GATEWAY</text>
			<text class="t-xs t-b t-ink" x="73" y="116" text-anchor="middle">前缀感知路由</text>
			<text class="t-xs t-m" x="73" y="135" text-anchor="middle">负载与命中调度</text>
			<path class="ln" d="M130 112L174 112" marker-end="url(#pdd-ah)"/>
			<rect class="zone" x="178" y="22" width="226" height="182" rx="10"/>
			<text class="t-kicker t-model" x="194" y="44">PREFILL POOL · 算力密集池</text>
			<rect class="r-model" x="194" y="58" width="194" height="62" rx="6"/>
			<text class="t-xs t-b t-model" x="208" y="79">小 TP · 高算力密度</text>
			<text class="t-xs t-ink" x="208" y="99">专攻长输入并行计算与首字</text>
			<text class="t-xs t-m" x="208" y="113">消除对在线流式用户的干扰</text>
			<rect class="r-ok" x="194" y="132" width="194" height="56" rx="6"/>
			<text class="t-xs t-b t-ok" x="208" y="152">首字 y₀ 直接返回客户端</text>
			<text class="t-xs t-m" x="208" y="172">释放本地 KV 块服务下一请求</text>
			<path class="ln-ctx" d="M404 94L532 94" marker-end="url(#pdd-ah-ctx)"/>
			<rect class="r-ctx-hi" x="412" y="70" width="112" height="44" rx="4"/>
			<text class="t-xs t-b t-ctx" x="468" y="88" text-anchor="middle">KV Cache 传输</text>
			<text class="t-xs t-mono t-m" x="468" y="106" text-anchor="middle">NVLink / RDMA</text>
			<rect class="zone-subtle" x="536" y="22" width="268" height="182" rx="10"/>
			<text class="t-kicker t-exec" x="552" y="44">DECODE POOL · 带宽与显存池</text>
			<rect class="r-exec" x="552" y="58" width="236" height="62" rx="6"/>
			<text class="t-xs t-b t-exec" x="566" y="79">高并发大批量 + 大 KV 显存池</text>
			<text class="t-xs t-ink" x="566" y="99">独立并行拓扑（如大 EP / DP）</text>
			<text class="t-xs t-m" x="566" y="113">无长 Prefill 抢占，TPOT 极稳</text>
			<rect class="r-ctx" x="552" y="132" width="236" height="56" rx="6"/>
			<text class="t-xs t-b t-ink" x="566" y="152">逐层流水线接收 KV</text>
			<text class="t-xs t-m" x="566" y="172">算完第 ℓ 层即异步送往 Decode 卡</text>
		</svg>
	</div>
	<figcaption>示意：PD 分离架构按计算特性切分集群，通过高速互联逐层流水线传递 KV Cache，使 TTFT 与 TPOT 的扩展配比相互独立。</figcaption>
</figure>

PD 分离并非无条件优于共置部署，其适用门槛取决于传输时间是否可被隐藏：设跨节点传输单条序列 KV 的时间为 $t_{\text{xfer}} = M_{\text{KV}}(S_{\text{in}}) / B_{\text{net}}$，只有当网络带宽 $B_{\text{net}}$（如机内 NVLink 或多路 InfiniBand/RoCE 远程直接内存访问 RDMA）足以把 $t_{\text{xfer}}$ 压到远小于单次 Prefill 耗时（或逐层计算完即异步流水线发出），且集群规模足以按实际输入/输出长度比动态调整 $P:D$ 实例配比时，分离收益才会明显超过路由与运维复杂度[3]。

---

## 投机采样（Speculative Decoding）与多词元预测

连续批处理与 PD 分离提升的是系统并发吞吐，但**单条请求的生成速度仍被显存带宽物理锁死**——每把全套大模型权重从显存搬进计算单元读一遍，只能产出 $1$ 个词元。

**投机采样（Speculative Decoding）**[4] 利用了大模型「并行验证 $K+1$ 个词元的耗时与生成 $1$ 个词元几乎相同」的带宽受限特性：

1. **草稿猜测（Drafting）**：使用一个极小、极快的草稿模型 $q$（或目标模型自带的多词元预测头 MTP，Multi-Token Prediction[5]），串行猜出未来 $K$ 个候选词元 $\tilde{x}_1, \dots, \tilde{x}_K$。
2. **一次前向并行验证（Verification）**：将这 $K$ 个候选拼成长为 $K+1$ 的小批次一次性送进目标大模型 $p$ 执行单次前向，仅付出约 $1$ 步 Decode 的权重读取成本，即可并行获得全部 $K+1$ 个位置的精确概率分布。
3. **无偏拒绝采样（Rejection Sampling）**：从第 $1$ 位起依次检查，以概率 $\min\!\left(1,\; \frac{p(\tilde{x}_i)}{q(\tilde{x}_i)}\right)$ 接受草稿词元；一旦在第 $r$ 位被拒绝，则丢弃后续草稿，并从修正后的残差分布中重采样一个正确词元：

$$
p'(x) = \operatorname{normalize}\!\left(\max\!\left(0,\; p(x) - q(x)\right)\right)
$$

若全部 $K$ 位均被接受，还可直接采纳大模型额外算出的第 $K+1$ 位。这一拒绝采样法则在数学上**严格保证最终输出分布与纯目标大模型逐字采样完全一致**[4]，不损失任何生成质量。

设每个草稿词元的平均接受率为 $\gamma \in [0, 1)$，则单轮验证期望产出的有效词元数为几何级数和：

$$
\mathbb{E}[\tau] = \frac{1 - \gamma^{K+1}}{1 - \gamma}
$$

例如当 $K = 5, \gamma = 0.8$ 时，$\mathbb{E}[\tau] \approx 3.69$ 词元/轮；扣除草稿模型自身开销后，低并发下常见 $1.5\times \sim 2.5\times$ 端到端单路加速。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 226" role="img" aria-labelledby="sp-t sp-d">
			<title id="sp-t">投机采样的草稿生成、并行验证与无偏拒绝回退示意</title>
			<desc id="sp-d">左侧极小草稿模型快速串行猜测 4 个候选词元；中间目标大模型仅做 1 次前向同时算出全部位置的精确概率；右侧逐位验收前两个词元，在第 3 位拒绝后按残差分布重采样出修正词元并丢弃第 4 个草稿，单轮净产出 3 个精确词元。</desc>
			<defs>
				<marker id="sp-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sp-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-user" x="16" y="34" width="194" height="158" rx="8"/>
			<text class="t-kicker t-user" x="32" y="56">1. DRAFT · 草稿猜测</text>
			<text class="t-xs t-m" x="32" y="76">小模型或 MTP 串行猜 K=4 步</text>
			<rect class="tok" x="32" y="92" width="36" height="28" rx="4"/><text class="t-xs t-ink" x="50" y="110" text-anchor="middle">x̃₁</text>
			<rect class="tok" x="74" y="92" width="36" height="28" rx="4"/><text class="t-xs t-ink" x="92" y="110" text-anchor="middle">x̃₂</text>
			<rect class="tok" x="116" y="92" width="36" height="28" rx="4"/><text class="t-xs t-ink" x="134" y="110" text-anchor="middle">x̃₃</text>
			<rect class="tok" x="158" y="92" width="36" height="28" rx="4"/><text class="t-xs t-ink" x="176" y="110" text-anchor="middle">x̃₄</text>
			<text class="t-xs t-m" x="32" y="148">权重极小，串行耗时低</text>
			<text class="t-xs t-m" x="32" y="168">记录每步草稿分布 q(x̃ᵢ)</text>
			<path class="ln" d="M210 112L252 112" marker-end="url(#sp-ah)"/>
			<rect class="r-model" x="256" y="34" width="222" height="158" rx="8"/>
			<text class="t-kicker t-model" x="272" y="56">2. VERIFY · 大模型并行验证</text>
			<text class="t-xs t-b t-ink" x="272" y="80">单次前向处理 K+1=5 个位置</text>
			<text class="t-xs t-ink" x="272" y="104">• 仅搬运 1 遍大模型权重</text>
			<text class="t-xs t-ink" x="272" y="124">• 利用空闲 Tensor Core 算力</text>
			<text class="t-xs t-m" x="272" y="144">• 并行算出精确分布 p(x₁..₅)</text>
			<text class="t-xs t-b t-model" x="272" y="172">耗时 ≈ 普通 1 步 Decode</text>
			<path class="ln-model" d="M478 112L520 112" marker-end="url(#sp-ah-mod)"/>
			<rect class="card" x="524" y="34" width="280" height="158" rx="8"/>
			<text class="t-kicker t-obs" x="540" y="56">3. REJECT &amp; COMMIT · 无偏回退</text>
			<rect class="tok-ok" x="540" y="76" width="54" height="30" rx="4"/><text class="t-xs t-b t-ok" x="567" y="95" text-anchor="middle">x̃₁ ✓</text>
			<rect class="tok-ok" x="602" y="76" width="54" height="30" rx="4"/><text class="t-xs t-b t-ok" x="629" y="95" text-anchor="middle">x̃₂ ✓</text>
			<rect class="r-wn" x="664" y="76" width="60" height="30" rx="4"/><text class="t-xs t-b t-wn" x="694" y="95" text-anchor="middle">x₃* 重采</text>
			<rect class="tok-bd" x="732" y="76" width="54" height="30" rx="4"/><text class="t-xs t-bd" x="759" y="95" text-anchor="middle">x̃₄ 丢弃</text>
			<text class="t-xs t-ink" x="540" y="130">• 第 3 位拒绝：按 norm(max(0, p-q)) 重采样</text>
			<text class="t-xs t-m" x="540" y="150">• 截断无效尾部的 KV Cache 槽位</text>
			<text class="t-xs t-b t-ok" x="540" y="172">本轮净产出 3 个严格无偏词元</text>
		</svg>
	</div>
	<figcaption>示意：投机采样在低并发带宽受限区将闲置算力转化为单路生成加速；拒绝采样机制在数学上保证与原目标模型逐字采样分布完全等价。</figcaption>
</figure>

投机采样的收益存在明确的高并发边界：当系统并发批大小 $B$ 增大到使 $B \cdot (K + 1)$ 跨过硬件临界批大小 $B^*$ 进入算力受限区时，大模型验证 $K+1$ 个词元不再是“免费搭便车”，反而成倍消耗算力并拖慢总吞吐。因此生产引擎常随并发负载动态开关或缩短草稿步数 $K$。

---

## 解码采样与结构化约束输出

模型前向传播输出的只是形状为 $[B, V]$ 的原始打分（Logits）$z$。生产引擎在每步 Decode 尾部还维护一层**采样与约束解码控制面**，将原始打分转换为合法且可控的下一个词元，而不仅仅是贪心取最大值（`argmax`）：

1. **温度缩放与截断采样（Temperature / Top-k / Top-p）**：先按温度 $\tau > 0$ 缩放打分 $z' = z / \tau$（$\tau \to 0$ 退化为贪心，$\tau > 1$ 分布更平坦）；随后仅保留得分最高的前 $k$ 个候选（Top-$k$）或累积概率刚达到阈值 $p$ 的最小词元集合（Top-$p$，Nucleus Sampling），其余词元置为 $-\infty$ 后重新归一化采样：

$$
P_{\text{sample}}(v) = \operatorname{softmax}\!\left(\frac{z_v}{\tau} + m_{\text{filter}}(v)\right)
$$

2. **结构化约束解码（Constrained Decoding）**：当下游要求严格输出合法 JSON、正则格式或工具调用参数（Tool Calling）时，推理引擎根据当前已生成前缀所处的有限状态机（FSM，Finite-State Machine）状态，动态计算词表允许掩码 $m_{\text{fsm}} \in \{0, -\infty\}^{V}$，在采样前直接将所有违反语法的词元概率清零。

在十万级词表下，若每步在 CPU 上逐词元遍历状态转移表构造掩码，掩码开销本身就会反超 GPU 单步 Decode 延迟。SGLang 的**压缩有限状态机（Compressed FSM）**[7] 将无需分支的确定性字面量链（如 JSON 键名 `"status": "`）压缩为单次多词元跃迁，并结合预计算词表位图将单步掩码计算压缩至微秒级；同时，生产引擎将请求入队的分词（Tokenization）与出队的反分词剥离至独立异步 CPU 进程，避免文本编解码阻塞 GPU 调度主循环。

---

## 现代推理引擎的三层控制骨架：vLLM 与 SGLang 对照

剖析 vLLM[6] 或 SGLang[7] 这类生产级推理引擎源码时，核心控制面与执行面高度收敛为三层模块化骨架：

| 控制/执行层次 | 核心职责边界 | vLLM 与 SGLang 的典型设计差异 |
| --- | --- | --- |
| **Scheduler（调度器）** | 维护 Waiting / Running / Preempted 队列，按单轮词元预算 $B_{\text{tok}}$ 与剩余物理块数决定本轮混批清单、分块进度与显存不足时的抢占策略（Recomputation 重算 vs Swapping 换出 CPU 内存） | 两者均采用迭代级连续批处理与 Chunked Prefill；SGLang 强调缓存命中感知调度（LPM，Longest Prefix Match），优先将共享前缀的排队请求聚拢调度以提升缓存命中率 |
| **KV Cache Manager（缓存管理器）** | 管理全局物理块池、逻辑块表、引用计数、写时复制与跨请求前缀缓存淘汰 | vLLM 采用按满块内容哈希索引的 **Automatic Prefix Caching**；SGLang 采用压缩前缀树 **RadixCache**，天然适配多轮 Agent、分支搜索与结构化约束生成 |
| **Model Runner & Worker（执行器）** | 将调度计划打包为扁平一维词元流（Ragged / Varlen，无 Padding）、块表与位置偏移，调用 PagedAttention / FlashInfer 核函数与 **CUDA Graph** 完成前向并采样 | 两者均重度依赖 CUDA Graph 捕获固定批大小档位的 Decode 计算图，消除 Python 调度与 CPU 核函数发射开销；SGLang 额外以零开销状态机（Compressed FSM）深度融合结构化 JSON/正则受限解码 |

在实际部署这两类引擎时，前缀组织方式对 TTFT 与吞吐的影响往往远超细微参数调优：

<div class="cs-pair">
	<div class="is-bad">
		<span class="cs-pair__tag">反模式：破坏前缀稳定性</span>
		<p>在每轮请求的系统提示词最开头拼接当前秒级时间戳或随机 Trace ID，或按非确定性顺序序列化工具列表。</p>
		<p class="cs-pair__why">前缀缓存依赖从第 0 个词元起的严格逐位匹配；首部变化 1 个字节就会使后面数千词元的系统指令与工具定义全部缓存失效，每次重复全量 Prefill。</p>
	</div>
	<div class="is-good">
		<span class="cs-pair__tag">正确做法：静前动后 + 顺序确定</span>
		<p>按「固定系统指令 → 字典序固定的工具声明 → 历史对话轮次 → 动态时间戳与最新用户输入」排布前缀，并配合前缀感知路由将同一会话粘性打到同一实例。</p>
		<p class="cs-pair__why">最大限度复用 vLLM APC 或 SGLang RadixCache 中的热 KV 块，长上下文多轮 Agent 场景下 TTFT 常可下降数倍。</p>
	</div>
</div>

---

## 工程边界与常见失效对照

评估调度策略必须固定同一模型权重、随机种子与开放到达泊松流量轨迹，在多档并发梯度下同时采集 TTFT（P50/P99）、TPOT（P50/P99）与 Goodput，避免仅看单点总吞吐掩盖尾延迟劣化。

| 常见现象 | 核心根因 | 排查与工程对策 |
| --- | --- | --- |
| 并发提升时总吞吐在涨，但流式界面频繁卡顿 | 长提示词请求完整执行 Prefill 阻塞了同批活跃 Decode（队头阻塞） | 开启 Chunked Prefill 并按 TPOT SLO 收紧单轮词元预算 `max_num_batched_tokens` |
| 显存池偶发打满导致大量请求延迟骤增数倍 | 活跃序列持续增长触发 KV 块池耗尽，引发频繁抢占与重算（Preemption） | 留足 `gpu_memory_utilization` 余量，调低最大并发序列数 `max_num_seqs` 或启用 FP8 KV 量化 |
| 开启投机采样后高并发压测吞吐反而下降 | 并发批大小乘以草稿步数越过临界批大小 $B^*$，验证计算挤占算力 | 仅在低并发延迟敏感场景开启投机采样，或随并发数动态下调草稿步数 $K$ |
| 小模型或高并发 Decode 下 GPU 间歇出现大量空洞 | 逐层 Python 逻辑与 CPU 发射大量细碎 Kernel 慢于 GPU 实际执行 | 开启 CUDA Graph 捕获常用批大小档位，并检查是否存在同步阻塞采样代码 |
| 多实例集群下前缀缓存命中率远低于单卡测试 | 负载均衡器采用纯轮询（Round-Robin），把同一会话的多轮请求打散到不同节点 | 启用前缀哈希或会话亲和路由（Prefix-aware Routing），将相同前缀请求收敛到同组节点 |

---

## 参考文献

- [1] [Yu 等：Orca: A Distributed Serving System for Transformer-Based Generative Models（OSDI 2022）](https://www.usenix.org/conference/osdi22/presentation/yu)：首次提出迭代级调度（Continuous Batching）思想。
- [2] [Agrawal 等：Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve（OSDI 2024）](https://arxiv.org/abs/2403.02310)：提出 Chunked Prefill 与 Stall-free Batching，系统解决连续批处理下的长 Prefill 阻塞问题。
- [3] [Zhong 等：DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving（OSDI 2024）](https://arxiv.org/abs/2401.09670)：系统论证 Prefill 与 Decode 分离架构及面向 Goodput 的资源配比方法。
- [4] [Leviathan 等：Fast Inference from Transformers via Speculative Decoding（ICML 2023）](https://arxiv.org/abs/2211.17192)：提出分布严格无偏的投机采样算法与拒绝采样证明。
- [5] [DeepSeek-AI：DeepSeek-V3 Technical Report（2024）](https://arxiv.org/abs/2412.19437)：详述多词元预测（MTP）在训练增益与推理投机解码中的工程落地。
- [6] [vLLM 官方文档](https://docs.vllm.ai/en/latest/)：vLLM 调度器、PagedAttention、Automatic Prefix Caching 与 Chunked Prefill 官方实现说明。
- [7] [SGLang 官方文档](https://docs.sglang.ai/)：SGLang RadixAttention、结构化受限生成与推理引擎架构官方文档。
