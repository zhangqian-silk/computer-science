---
pageClass: cs-article
---

# 精化

同一系统在不同抽象层次上往往对应多份形式化模型：高层规约用极简数学对象刻画外部可见行为，底层模型则引入具体数据结构、协议消息与多步操作细节。**精化（Refinement）**用严格的数学关系回答核心问题——底层实现 $M_I$ 是否忠实遵守高层规约 $M_S$。[1][2]

在线性时间语义下，精化的本质定义是**可观测迹包含（Trace Inclusion）**：实现系统能够产生的一切外部可观测迹，必须全部属于高层规约允许的迹集合：

$$
M_I \sqsubseteq M_S \iff \mathrm{Traces}(M_I) \subseteq \mathrm{Traces}(M_S)
$$

这一包含关系具有清晰的方向性：底层实现可以缩小非确定性（在高层允许的多个合法分支中固定选择其一），也可以把高层的一步原子动作拆分为多步内部细步，但绝不能产生高层规约未曾许可的外部行为。

---

## 迹包含、模拟与双模拟

直接比较两个系统的无限迹集合 $\mathrm{Traces}(M_I) \subseteq \mathrm{Traces}(M_S)$ 往往需要全局归纳，难以机械操作。并发与自动机理论通过构造状态之间的局部二元关系，将全局迹包含归约为单步归纳条件，形成谱系清晰的比较层级：[2]

- **前向模拟（Forward Simulation）**：存在状态关系 $R \subseteq S_I \times S_S$，满足每个实现初始态 $s_0 \in I_I$ 都关联至少一个规约初始态 $t_0 \in I_S$，且对任意 $(s, t) \in R$ 与实现迁移 $s \xrightarrow{\alpha}_I s'$，必存在规约迁移（或有限内部步序列）$t \xrightarrow{\alpha}_S t'$ 使得 $(s', t') \in R$。前向模拟是迹包含的充分条件，也是最常用的精化证明手法。
- **后向模拟（Backward Simulation）**：方向相反，要求对实现的每步迁移从后继态向前回溯匹配规约前驱态，用于处理“底层将非确定性选择推迟到高层之后”的情形。[2]
- **双模拟（Bisimulation，$M_I \sim M_S$）**：对称的双向模拟关系——不仅 $M_I$ 的每一步都能被 $M_S$ 模仿，$M_S$ 的每一步也必须能被 $M_I$ 模仿。双模拟严格强于迹等价，它完整保留计算树的分叉结构，因此两个双模拟等价的系统满足完全相同的分支时序逻辑（CTL 与 CTL\*）公式。

| 关系类别 | 定义对象 | 保持的逻辑性质 | 特点与关系强度 |
| --- | --- | --- | --- |
| 迹包含（$\subseteq$） | 无限迹集合 | 全部线性时间性质（LTL） | 最弱的线性时间精化；难以直接单步归纳证明 |
| 前向模拟（$\preceq_F$） | 状态二元关系 | 全部 LTL 与全称分支子集（$\forall\text{CTL}^*$） | 单步局部证明义务；对延迟选择情形不完备 |
| 后向模拟（$\preceq_B$） | 状态二元关系 | 全部 LTL（配合有限分支条件） | 与前向模拟组合构成迹包含的完备证明体系 [2] |
| 双模拟（$\sim$） | 对称状态关系 | 全部线性与分支时序逻辑（CTL\* / $\mu$-演算） | 严格强于迹等价，区分每一步的分支选择时机 |

---

## 精化映射与辅助变量

当模拟关系 $R \subseteq S_I \times S_S$ 退化为单值函数 $f: S_I \to S_S$ 时，即得到 Martín Abadi 与 Leslie Lamport 提出的**精化映射（Refinement Mapping）**。[1]

为了弥合“底层走多步内部操作才完成高层一步跃迁”的步长差异，高层规约须具备**停顿不变性（Stuttering Invariance）**——允许插入任意多步外部状态不变的停顿步。在此前提下，函数 $f: S_I \to S_S$ 构成合法精化映射，当且仅当满足两条单步条件：[1][3]

$$
\begin{aligned}
&\text{(1) 初始态保持：} && s \in I_I \implies f(s) \in I_S \\
&\text{(2) 步进模拟：} && (s, s') \in \to_I \implies (f(s), f(s')) \in \to_S \lor f(s) = f(s')
\end{aligned}
$$

底层实现的每一步跃迁在投影函数 $f$ 之下只有两种合法形态：要么投影为高层的一步停顿步（$f(s) = f(s')$），要么恰好越过**线性化点（Linearization Point）**并触发高层规约的一步真实跃迁 $(f(s), f(s')) \in \to_S$。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 278" role="img" aria-labelledby="fm-rf-t-comm fm-rf-d-comm">
			<title id="fm-rf-t-comm">精化映射的交换图与停顿步投影</title>
			<desc id="fm-rf-d-comm">上方为高层抽象队列规约，仅有一条原子入队跃迁 q 到 Append(q, d)；下方为底层环形数组实现，依次执行读取槽位、写入元素、推进尾指针、清理临时变量四步。紫色垂直虚线投影 f 将前两步与末步映射为高层的停顿步，唯有推进尾指针这一线性化点触发高层原子跃迁。</desc>
			<defs>
				<marker id="fm-rf-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-rf-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-rf-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-model" x="28" y="28">ABSTRACT SPECIFICATION · 高层抽象状态（停顿不变）</text>
			<rect class="r-model" x="128" y="42" width="184" height="48" rx="8"/>
			<text class="t-s t-b t-ink" x="220" y="65" text-anchor="middle">a₀ : q</text>
			<text class="t-xs t-m" x="220" y="81" text-anchor="middle">抽象队列原状态</text>
			<path class="ln-ok" d="M312 66L540 66" marker-end="url(#fm-rf-ah-ok)"/>
			<text class="t-xs t-ok t-sb" x="426" y="56" text-anchor="middle">高层原子动作 Enqueue(d)</text>
			<rect class="r-ok" x="548" y="42" width="184" height="48" rx="8"/>
			<text class="t-s t-b t-ink" x="640" y="65" text-anchor="middle">a₁ : Append(q, d)</text>
			<text class="t-xs t-m" x="640" y="81" text-anchor="middle">新元素对外可见</text>
			<path class="ln-model dash" d="M116 184L188 94" marker-end="url(#fm-rf-ah-mod)"/>
			<path class="ln-model dash" d="M312 184L248 94" marker-end="url(#fm-rf-ah-mod)"/>
			<path class="ln-model dash" d="M548 184L612 94" marker-end="url(#fm-rf-ah-mod)"/>
			<path class="ln-model dash" d="M744 184L672 94" marker-end="url(#fm-rf-ah-mod)"/>
			<text class="t-xs t-math t-b t-model" x="132" y="138">f</text>
			<text class="t-xs t-math t-b t-model" x="294" y="138">f</text>
			<text class="t-xs t-m" x="220" y="156" text-anchor="middle">停顿步 f(c₀) = f(c₁)</text>
			<text class="t-xs t-math t-b t-model" x="562" y="138">f</text>
			<text class="t-xs t-math t-b t-model" x="722" y="138">f</text>
			<text class="t-xs t-m" x="640" y="156" text-anchor="middle">停顿步 f(c₂) = f(c₃)</text>
			<rect class="r-ctx" x="36" y="188" width="160" height="52" rx="8"/>
			<text class="t-s t-b t-ink" x="116" y="211" text-anchor="middle">c₀ 读取尾下标</text>
			<text class="t-xs t-m" x="116" y="229" text-anchor="middle">仅局部读取</text>
			<path class="ln" d="M196 214L226 214" marker-end="url(#fm-rf-ah)"/>
			<rect class="r-ctx" x="232" y="188" width="160" height="52" rx="8"/>
			<text class="t-s t-b t-ink" x="312" y="211" text-anchor="middle">c₁ 写入数组槽</text>
			<text class="t-xs t-m" x="312" y="229" text-anchor="middle">尚未对出队可见</text>
			<path class="ln-ok" d="M392 214L462 214" marker-end="url(#fm-rf-ah-ok)"/>
			<text class="t-xs t-ok t-sb" x="427" y="204" text-anchor="middle">线性化点</text>
			<rect class="r-ok" x="468" y="188" width="160" height="52" rx="8"/>
			<text class="t-s t-b t-ink" x="548" y="211" text-anchor="middle">c₂ 推进尾指针</text>
			<text class="t-xs t-m" x="548" y="229" text-anchor="middle">元素正式可见</text>
			<path class="ln" d="M628 214L658 214" marker-end="url(#fm-rf-ah)"/>
			<rect class="r-ctx" x="664" y="188" width="160" height="52" rx="8"/>
			<text class="t-s t-b t-ink" x="744" y="211" text-anchor="middle">c₃ 归还局部状态</text>
			<text class="t-xs t-m" x="744" y="229" text-anchor="middle">不改队列语义</text>
			<text class="t-kicker t-exec" x="36" y="264">CONCRETE IMPLEMENTATION · 底层环形数组多步实现</text>
		</svg>
	</div>
	<figcaption>精化映射交换图：底层的局部准备与收尾步映射为高层停顿步，唯有线性化点（推进尾指针）触发高层抽象状态的原子跃迁。</figcaption>
</figure>

单靠原始状态上的函数 $f$ 未必总能构造出来，即便 $\mathrm{Traces}(M_I) \subseteq \mathrm{Traces}(M_S)$ 确实成立。Abadi 与 Lamport 证明了精化映射的**完备性定理**：只要满足有限不可见非确定性与机器封闭性，通过向底层模型添加两类不改变任何真实外部行为的辅助变量，就一定存在精化映射：[1]

- **历史变量（History Variable）**：以只增不干涉控制流的方式记录底层已经丢弃的过往状态信息，对应补足前向模拟所需的历史上下文。
- **预言变量（Prophecy Variable）**：在底层把某项非确定性选择推迟到高层之后做出时，提前非确定性地记录该未来分支的选择结果，对应补足后向模拟所需的时间对齐。

---

## 逐步精化构造

除了事后验证已有实现是否精化高层规约，形式化方法还发展出“正确构造（Correct-by-Construction）”的**逐步精化（Stepwise Refinement）**路线（典型代表为 B-Method、Event-B 与精化演算）。

由于精化关系天然满足**传递性**——若 $M_k \sqsubseteq M_{k-1}$ 且 $M_{k-1} \sqsubseteq \cdots \sqsubseteq M_0$，则必有 $M_k \sqsubseteq M_0$——设计者可以从极简的高层数学模型 $M_0$ 出发，分多轮完成两类等价细化：

- **数据精化（Data Refinement）**：将抽象数学集合或映射逐步替换为数组、哈希表或指针结构，并通过胶合不变量（Gluing Invariant）建立新旧状态表示之间的精确映射。
- **操作精化（Operation Refinement）**：将高层非确定性操作逐步细化为确定性控制流、循环与底层子事件，在每一层仅证明相邻两层的局部精化义务，最终直接获得保证满足 $M_0$ 全部安全性质的具体实现。

---

## 参考文献

- [1] [Martín Abadi, Leslie Lamport：The Existence of Refinement Mappings](https://lamport.azurewebsites.net/pubs/abadi-existence.pdf)：精化映射、停顿不变性以及历史变量与预言变量完备性定理的奠基论文（Theoretical Computer Science, 1991）。
- [2] [Nancy Lynch, Frits Vaandrager：Forward and Backward Simulations](https://groups.csail.mit.edu/tds/papers/Lynch/IC95.pdf)：系统刻画迹包含、前向模拟与后向模拟完备性的经典理论综述（Information and Computation, 1995）。
- [3] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：在 TLA+ 中以逻辑蕴含形式表达和检验精化映射的系统方法。
