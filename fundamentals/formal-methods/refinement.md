---
pageClass: cs-article
---

# 精化

抽象规约经过模型检测全绿，只能证明“设计草图本身自洽”，并不自动保证底层实现遵守这份设计。连接高层规约与底层具体实现的数学桥梁称为**精化（Refinement）**。[1][2]

设高层规约系统的可观测轨迹集合为 $\mathcal{T}(M_{\text{spec}})$，底层实现系统的可观测轨迹集合为 $\mathcal{T}(M_{\text{impl}})$。底层实现是高层规约的合法精化，当且仅当实现所能产生的一切外部行为，全部落在高层规约允许的集合之内：

$$
\mathcal{T}(M_{\text{impl}}) \subseteq \mathcal{T}(M_{\text{spec}})
$$

**精化的本质是行为收敛：底层实现可以更确定、走更多内部细步、只选用高层允许的多种策略之一，但绝不能产生高层规约未曾允许的新行为。**

---

## 停顿不变性与精化映射

真实代码通常需要多步底层操作，才能完成高层规约里的一步逻辑跃迁——例如高层规约只写了一条原子动作“提交新代际”，底层实现却要先写临时日志、再刷盘、再原子重命名、最后更新内存指标。

直接逐一比对轨迹长度显然行不通。解决这一落差的关键，是让高层规约具备**停顿不变性（Stuttering Invariance）**——在轨迹中插入任意多个外部状态未变的停顿步，不改变规约的真假判定。[1][3]

在此基础上，Martín Abadi 与 Leslie Lamport 形式化了最核心的证明工具——**精化映射（Refinement Mapping）**。[1] 若存在状态投影函数 $f: S_{\text{impl}} \to S_{\text{spec}}$，将每个具体实现状态映射到对应的高层抽象状态，并满足两条局部证明义务，即可推出全局轨迹包含关系 $\mathcal{T}(M_{\text{impl}}) \subseteq \mathcal{T}(M_{\text{spec}})$：

$$
\begin{aligned}
&\text{(1) 初始态保持：} && s \in S_{0,\text{impl}} \implies f(s) \in S_{0,\text{spec}} \\
&\text{(2) 步进模拟：} && (s, t) \in T_{\text{impl}} \implies (f(s), f(t)) \in T_{\text{spec}} \lor f(s) = f(t)
\end{aligned}
$$

第二条条件把底层每一步跃迁一分为二：要么它在高层规约眼里是一步真正的合法跃迁 $(f(s), f(t)) \in T_{\text{spec}}$（称为**线性化点**或提交点），要么它在高层看来什么也没发生（$f(s) = f(t)$，即停顿步）。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 278" role="img" aria-labelledby="fm-rf-t-map fm-rf-d-map">
			<title id="fm-rf-t-map">Abadi-Lamport 精化映射交换图</title>
			<desc id="fm-rf-d-map">上方为高层抽象规约轨迹，仅含 Prepared 与 Committed 两个状态及一步跃迁；下方为底层实现轨迹，依次经过写临时文件、刷盘、原子重命名、更新内存指标四步。垂直虚线投影 f 将前两个实现态映射到 Prepared（停顿步），只有原子重命名这一提交点触发高层状态跃迁，后续内存更新再次映射为 Committed 的停顿步。</desc>
			<defs>
				<marker id="fm-rf-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-rf-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-rf-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-model" x="28" y="28">ABSTRACT SPEC · 高层规约轨迹</text>
			<rect class="r-model" x="128" y="42" width="180" height="48" rx="8"/>
			<text class="t-s t-b t-ink" x="218" y="65" text-anchor="middle">a₀ : Prepared</text>
			<text class="t-xs t-m" x="218" y="81" text-anchor="middle">尚未越过提交边界</text>
			<path class="ln-ok" d="M308 66L544 66" marker-end="url(#fm-rf-ah-ok)"/>
			<text class="t-xs t-ok t-sb" x="426" y="56" text-anchor="middle">高层原子跃迁 Commit</text>
			<rect class="r-ok" x="552" y="42" width="180" height="48" rx="8"/>
			<text class="t-s t-b t-ink" x="642" y="65" text-anchor="middle">a₁ : Committed</text>
			<text class="t-xs t-m" x="642" y="81" text-anchor="middle">新代际正式生效</text>
			<path class="ln-model dash" d="M116 184L188 94" marker-end="url(#fm-rf-ah-mod)"/>
			<path class="ln-model dash" d="M312 184L248 94" marker-end="url(#fm-rf-ah-mod)"/>
			<path class="ln-model dash" d="M548 184L612 94" marker-end="url(#fm-rf-ah-mod)"/>
			<path class="ln-model dash" d="M744 184L672 94" marker-end="url(#fm-rf-ah-mod)"/>
			<text class="t-xs t-math t-b t-model" x="132" y="138">f</text>
			<text class="t-xs t-math t-b t-model" x="294" y="138">f</text>
			<text class="t-xs t-m" x="218" y="156" text-anchor="middle">停顿步 f(c₀)=f(c₁)</text>
			<text class="t-xs t-math t-b t-model" x="562" y="138">f</text>
			<text class="t-xs t-math t-b t-model" x="722" y="138">f</text>
			<text class="t-xs t-m" x="642" y="156" text-anchor="middle">停顿步 f(c₂)=f(c₃)</text>
			<rect class="r-ctx" x="36" y="188" width="160" height="52" rx="8"/>
			<text class="t-s t-b t-ink" x="116" y="211" text-anchor="middle">c₀ 写临时文件</text>
			<text class="t-xs t-m" x="116" y="229" text-anchor="middle">外部不可见</text>
			<path class="ln" d="M196 214L226 214" marker-end="url(#fm-rf-ah)"/>
			<rect class="r-ctx" x="232" y="188" width="160" height="52" rx="8"/>
			<text class="t-s t-b t-ink" x="312" y="211" text-anchor="middle">c₁ fsync 落盘</text>
			<text class="t-xs t-m" x="312" y="229" text-anchor="middle">尚未切换指针</text>
			<path class="ln-ok" d="M392 214L462 214" marker-end="url(#fm-rf-ah-ok)"/>
			<text class="t-xs t-ok t-sb" x="427" y="204" text-anchor="middle">提交点</text>
			<rect class="r-ok" x="468" y="188" width="160" height="52" rx="8"/>
			<text class="t-s t-b t-ink" x="548" y="211" text-anchor="middle">c₂ 原子重命名</text>
			<text class="t-xs t-m" x="548" y="229" text-anchor="middle">状态正式切换</text>
			<path class="ln" d="M628 214L658 214" marker-end="url(#fm-rf-ah)"/>
			<rect class="r-ctx" x="664" y="188" width="160" height="52" rx="8"/>
			<text class="t-s t-b t-ink" x="744" y="211" text-anchor="middle">c₃ 更新监控指标</text>
			<text class="t-xs t-m" x="744" y="229" text-anchor="middle">不改协议语义</text>
			<text class="t-kicker t-exec" x="36" y="264">CONCRETE IMPL · 底层实现轨迹</text>
		</svg>
	</div>
	<figcaption>精化映射交换图：底层的内部准备与收尾动作投影为高层的停顿步，唯有关键的原子重命名提交点驱动高层状态发生跃迁。</figcaption>
</figure>

---

## 历史变量与预言变量

并不是所有合法精化都能直接写出单步状态函数 $f(s)$。当底层实现确实只产生高层允许的行为、却无法仅靠“当前状态”反推出高层对应状态时，问题通常来自两类信息时间差，对应两种经典辅助变量：[1][2]

- **历史变量（History Variable）**：底层实现把过去做过的某个决策丢弃了（例如释放锁后清空了旧代际号），而高层规约需要依赖这段历史。此时可在底层模型上附加一个只读不干涉控制的辅助变量，专门记录过去发生过的事件，从而恢复函数 $f$ 的可构造性。
- **预言变量（Prophecy Variable）**：底层实现把某个非确定性选择推迟到了高层规约之后（例如先缓存请求、等后续批处理提交时才决定顺序），导致单看当前状态还不知道高层应当处于哪个分支。预言变量通过在理论上提前“猜出”未来的那次选择，使精化映射得以成立，而不改变原系统的任何真实轨迹。[1]

这两类变量揭示了精化证明的一条核心直觉：**精化映射不需要底层与高层在每一微秒长得一模一样，只需证明两者的外部可观测历史始终一致。**

---

## 工程落地与轨迹对账

在高速迭代的真实软件仓库里，为每一版 Go 或 TypeScript 代码手工维护完备的精化证明往往成本过高。为了防止“代码改了、规约没跟着动”的模型漂移问题，现代形式化工程广泛采用轻量的反向核对手段——**轨迹验证（Trace Validation）**。[4]

其核心思路非常直接：在现有的集成测试或故障演练中，让真实程序在关键状态跃迁点输出极简的结构化日志（如 JSONL 事件流），再把这条真实轨迹喂给模型检测器，检查高层规约是否存在一条对应的合法动作序列与映射能够逐步吞下整条日志。[4]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 256" role="img" aria-labelledby="fm-rf-t-trace fm-rf-d-trace">
			<title id="fm-rf-t-trace">真实代码轨迹对账流程与偏离截停</title>
			<desc id="fm-rf-d-trace">上方为真实服务运行集成测试并输出有序状态事件日志 e1、e2、e3；下方为冻结的 TLA+ 高层规约。中间的轨迹验证器逐事件匹配高层合法动作：前两步命中合法迁移亮绿色放行，第三步出现规约未允许的非法跃迁，立刻亮红色截停并定位精确步号。</desc>
			<defs>
				<marker id="fm-rf-tr-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-rf-tr-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-rf-tr-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-exec" x="28" y="28" width="184" height="68" rx="8"/>
			<text class="t-kicker t-exec" x="44" y="48">PRODUCTION CODE</text>
			<text class="t-s t-b t-ink" x="44" y="68">集成测试 / 故障演练</text>
			<text class="t-xs t-m" x="44" y="86">在落盘点吐出 JSONL 日志</text>
			<path class="ln" d="M212 62L272 62" marker-end="url(#fm-rf-tr-ah)"/>
			<rect class="tok-ok" x="280" y="42" width="112" height="40" rx="6"/>
			<text class="t-xs t-mono t-sb t-ink" x="336" y="60" text-anchor="middle">e₁: Prepare</text>
			<text class="t-xs t-ok" x="336" y="75" text-anchor="middle">匹配合法</text>
			<path class="ln" d="M392 62L420 62" marker-end="url(#fm-rf-tr-ah)"/>
			<rect class="tok-ok" x="428" y="42" width="112" height="40" rx="6"/>
			<text class="t-xs t-mono t-sb t-ink" x="484" y="60" text-anchor="middle">e₂: Commit</text>
			<text class="t-xs t-ok" x="484" y="75" text-anchor="middle">匹配合法</text>
			<path class="ln" d="M540 62L568 62" marker-end="url(#fm-rf-tr-ah)"/>
			<rect class="tok-bd" x="576" y="42" width="128" height="40" rx="6"/>
			<text class="t-xs t-mono t-sb t-bd" x="640" y="60" text-anchor="middle">e₃: OldWrite</text>
			<text class="t-xs t-bd" x="640" y="75" text-anchor="middle">越过提交态</text>
			<path class="ln-ok" d="M336 82L336 146" marker-end="url(#fm-rf-tr-ok)"/>
			<path class="ln-ok" d="M484 82L484 146" marker-end="url(#fm-rf-tr-ok)"/>
			<path class="ln-bd" d="M640 82L640 146" marker-end="url(#fm-rf-tr-bd)"/>
			<rect class="r-model" x="28" y="152" width="676" height="72" rx="8"/>
			<text class="t-kicker t-model" x="44" y="174">TRACE VALIDATOR · 以冻结 TLA+ 规约逐事件回放核对</text>
			<text class="t-xs t-m" x="44" y="196">e₁, e₂ 均存在合法动作与精化映射；回放至 e₃ 时无任何启用动作可匹配，立即判定实现偏离规约</text>
			<text class="t-xs t-mono t-model" x="44" y="214">∃ s₀,…,sₙ : Init(s₀) ∧ ∀i, Next(sᵢ, sᵢ₊₁) ∧ Match(sᵢ, eᵢ)</text>
			<path class="ln-bd" d="M704 188L736 188" marker-end="url(#fm-rf-tr-bd)"/>
			<rect class="r-bd" x="742" y="152" width="94" height="72" rx="8"/>
			<text class="t-s t-b t-bd" x="789" y="182" text-anchor="middle">对账失败</text>
			<text class="t-xs t-m" x="789" y="204" text-anchor="middle">定位第 3 步</text>
		</svg>
	</div>
	<figcaption>轨迹验证机制：把真实代码运行产出的关键事件流回放进高层规约，一旦实现走出规约之外的非法迁移，立即在精确步号报错。</figcaption>
</figure>

轨迹验证一旦报错，结论只有两种可能，都极具工程价值：要么是代码改动引入了越界的真实缺陷，要么是协议演进后尚未同步更新规约。它以极低的改造成本，把形式化模型从一次性设计文档变成了持续跟跑的合规护栏。[4]

---

## 精化与轨迹对账的局限

尽管轨迹验证大幅降低了落地门槛，它与完整精化证明之间仍存在清晰的边界差异：

- **覆盖面差异**：精化证明对实现系统的**全部可能轨迹**成立；而轨迹验证只核对集成测试或线上采样实际跑到的那批有限轨迹，未触发的分支仍需依靠模型检测和属性测试覆盖。
- **插桩诚实度依赖**：如果真实代码漏打了一条状态修改日志，或者打日志的时机与真实落盘原子点不一致，轨迹验证就可能放过隐藏在两个日志点之间的真实竞态。

---

## 参考文献

- [1] [Martín Abadi, Leslie Lamport：The Existence of Refinement Mappings](https://lamport.azurewebsites.net/pubs/abadi-existence.pdf)：精化映射、停顿不变性以及历史变量与预言变量存在性定理的奠基论文（Theoretical Computer Science, 1991）。
- [2] [Nancy Lynch, Frits Vaandrager：Forward and Backward Simulations](https://groups.csail.mit.edu/tds/papers/Lynch/IC95.pdf)：系统整理自动机前向与后向模拟关系的经典理论综述（Information and Computation, 1995）。
- [3] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：在 TLA+ 中书写精化映射与检查高层规约蕴含关系的方法。
- [4] [Markus A. Kuppe 等：Validating Traces of Distributed Programs Against TLA+ Specifications](https://arxiv.org/abs/2404.16075)：通过日志轨迹回放校验分布式实现与 TLA+ 规约一致性的现代工程方法（2024）。
