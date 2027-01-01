---
pageClass: cs-article
---

# 差分测试

自动化生成十万条随机输入或复杂状态机操作序列并不困难，真正的瓶颈在于**预言机难题（Oracle Problem）**——对于一条几十步交错后的复杂输入，测试代码往往无法用简单公式直接算出“唯一正确答案”。

**差分测试（Differential Testing）**绕开了构造绝对标准答案的难题：它将完全相同的输入 $x$ 同时送给两个或多个理应语义等价的独立实现 $I_1, I_2$，比较两者归一化后的输出是否一致：[1]

$$
\forall x \in \mathcal{D},\quad \mathrm{Norm}\big(I_1(x)\big) \equiv \mathrm{Norm}\big(I_2(x)\big)
$$

只要出现 $\mathrm{Norm}(I_1(x)) \neq \mathrm{Norm}(I_2(x))$，即使测试引擎事先并不知道标准答案，也能立刻断定至少有一方存在实现缺陷，或者输入本身触碰了规约尚未界定的模糊地带。[1][2]

---

## 差分架构与四类预言机形态

一套可落地的差分测试框架包含四个关键部件：统一输入或操作序列生成器、双轨同步执行器、输出归一化滤网，以及在分叉时反向驱动收缩的等价比较器。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 280" role="img" aria-labelledby="fm-dt-t-arch fm-dt-d-arch">
			<title id="fm-dt-t-arch">差分测试双轨同步执行与输出归一化架构</title>
			<desc id="fm-dt-d-arch">左侧统一随机生成器产出合法输入或状态机操作序列 x，同步分流给上轨参考实现 I1 与下轨待测实现 I2；两路输出分别经过归一化滤网剔除时间戳、随机 ID 与无序集合顺序后汇入右侧等价比较器。一致时放行，分叉时报错并把失败信号回传生成器触发自动收缩。</desc>
			<defs>
				<marker id="fm-dt-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-dt-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-dt-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-user" x="24" y="88" width="152" height="92" rx="8"/>
			<text class="t-kicker t-user" x="40" y="108">GENERATOR</text>
			<text class="t-s t-b t-ink" x="40" y="130">合法输入序列</text>
			<text class="t-xs t-m" x="40" y="150">剔除未定义行为</text>
			<text class="t-xs t-math t-user t-sb" x="40" y="168">x ∈ D</text>
			<path class="ln" d="M176 122C212 122 212 72 250 72" marker-end="url(#fm-dt-ah)"/>
			<path class="ln" d="M176 146C212 146 212 196 250 196" marker-end="url(#fm-dt-ah)"/>
			<rect class="r-ctx" x="256" y="42" width="172" height="60" rx="8"/>
			<text class="t-kicker t-ctx" x="272" y="61">ORACLE / OLD</text>
			<text class="t-s t-b t-ink" x="272" y="81">参考实现 I₁</text>
			<text class="t-xs t-m" x="272" y="96">旧路径 / 服务端 / 基准</text>
			<rect class="r-exec" x="256" y="166" width="172" height="60" rx="8"/>
			<text class="t-kicker t-exec" x="272" y="185">CANDIDATE / NEW</text>
			<text class="t-s t-b t-ink" x="272" y="205">待测实现 I₂</text>
			<text class="t-xs t-m" x="272" y="220">新路径 / 客户端 / 变体</text>
			<path class="ln" d="M428 72L468 72" marker-end="url(#fm-dt-ah)"/>
			<path class="ln" d="M428 196L468 196" marker-end="url(#fm-dt-ah)"/>
			<rect class="r-obs" x="474" y="42" width="136" height="60" rx="8"/>
			<text class="t-s t-b t-ink" x="542" y="68" text-anchor="middle">归一化 Norm</text>
			<text class="t-xs t-m" x="542" y="86" text-anchor="middle">排序、去噪、投影</text>
			<rect class="r-obs" x="474" y="166" width="136" height="60" rx="8"/>
			<text class="t-s t-b t-ink" x="542" y="192" text-anchor="middle">归一化 Norm</text>
			<text class="t-xs t-m" x="542" y="210" text-anchor="middle">排序、去噪、投影</text>
			<path class="ln" d="M610 72C644 72 644 118 678 118" marker-end="url(#fm-dt-ah)"/>
			<path class="ln" d="M610 196C644 196 644 150 678 150" marker-end="url(#fm-dt-ah)"/>
			<rect class="r-model" x="684" y="92" width="152" height="84" rx="8"/>
			<text class="t-kicker t-model" x="760" y="114" text-anchor="middle">COMPARATOR</text>
			<text class="t-s t-b t-ink" x="760" y="136" text-anchor="middle">等价判定</text>
			<text class="t-xs t-ok t-sb" x="724" y="162" text-anchor="middle">一致 ✓</text>
			<text class="t-xs t-bd t-sb" x="796" y="162" text-anchor="middle">分叉 ✕</text>
			<path class="ln-bd dash" d="M760 176L760 252L100 252L100 186" marker-end="url(#fm-dt-ah-bd)"/>
			<text class="t-xs t-bd t-sb" x="430" y="246" text-anchor="middle">分叉时触发自动收缩，输出最小分叉操作序列</text>
		</svg>
	</div>
	<figcaption>差分测试闭环：相同输入经双轨执行与归一化投影后比对等价性；一旦分叉，立刻把结果回传生成器收缩出最小复现序列。</figcaption>
</figure>

按“对照预言机从哪里来”这一正交维度，工程中的差分测试分为四类典型形态：

| 差分形态 | 对照双方 $I_1$ 与 $I_2$ | 经典案例与适用场景 |
| --- | --- | --- |
| 跨实现差分 | 遵守同一标准的多个独立实现 | Csmith 生成无未定义行为的随机 C 程序，同时交叉比对 GCC、Clang 等编译器的运行结果 [1] |
| 新旧切流差分 | 线上稳定的旧实现 vs 重构后的新实现 | 核心存储拆表、调度引擎重写、状态机大重构期，用旧实现做现成预言机验证行为零漂移 [4] |
| 跨端投影差分 | 服务端状态机 vs 客户端视图投影引擎 | 将同一份事件流分别输入 Go 服务端与 Web/移动端状态投影代码，验证列表排序、红点计数与过滤结果完全一致 |
| 自等价蜕变差分 | 同一实现处理数学等价的改写输入 | 数据库查询划分测试（TLP）将查询拆成 `P`、`NOT P`、`P IS NULL` 三路并集，与同一数据库原查询对照 [2] |

在新旧架构切流重构中，差分测试往往是投入产出比最高的验证手段：开发者无需从零手写参考模型，直接把即将退场的旧路径作为现成预言机，配合属性测试框架随机生成状态机命令序列双跑；待新路径稳定上线、旧壳彻底删除时，再顺势将测试收敛为新实现的纯不变量测试。[3][4]

---

## 输出归一化与未定义行为治理

差分测试能否长期稳定接入持续集成，成败几乎全部系于**消除假分叉**。两类噪声最容易让差分测试淹没在误报里：

- **合法的非确定性差异**：时间戳、随机生成的 UUID、哈希表迭代顺序、并发错误返回先后顺序、浮点运算结合律差异，都属于规约允许的合法波动。归一化函数 $\mathrm{Norm}(\cdot)$ 必须把这些无关细节抹平（例如用逻辑时钟代替挂钟时间、对无序集合做确定性排序、把错误码映射为规范类别），只保留对外承诺的核心语义。
- **未定义行为（Undefined Behavior）污染**：如果输入生成器产出了标准本身未规定行为的非法样本（例如 C 语言里的有符号整数溢出或越界指针运算），不同实现给出截然不同的结果完全合法，却会制造大量假分叉。Csmith 之所以能横扫主流编译器数百个深层缺陷，最关键的技术突破正是**在生成阶段就通过静态约束彻底避免产生任何未定义行为**。[1]

此外，跨语言或跨端差分测试（例如服务端 Go 与前端 TypeScript 对拍）还需守住环境隔离纪律：使用固定测试样例文件与显式相对路径登记构建输入，彻底剥离宿主机器的外部数据库连接、本地时区和随机熵源，保证同一份分叉种子在任何机器上都能确定性复现。

---

## 同源缺陷盲区与互补边界

差分测试虽然免去了手写完整数学模型的开销，却带有一个与生俱来的本质盲区——**共同错误（Correlated Bugs）**。

如果 $I_1$ 与 $I_2$ 共享了同一段底层解析库、依据了同一份含糊的需求文档，或者重构团队在编写新实现时下意识把旧代码里隐藏多年的缺陷原封不动地搬了过去，那么两套实现就会“错得一模一样”，差分测试照样全绿放行。[1][2]

因此，工程上必须清晰区分差分测试与形式化不变量的职责边界：

- **差分测试证明的是相对等价性**：确认“新版本没有偏离旧版本”或“客户端投影没有偏离服务端状态”。
- **独立不变量与模型检测守护的是绝对正确性**：必须搭配少量独立于旧代码提炼的核心安全不变量，防止历史缺陷在重构和跨端同步过程中被合法化继承。

---

## 参考文献

- [1] [Xuejun Yang 等：Finding and Understanding Bugs in C Compilers](https://users.cs.utah.edu/~regehr/papers/pldi11-preprint.pdf)：Csmith 借助无未定义行为随机程序生成与多编译器差分测试发现数百个编译器缺陷的里程碑论文（PLDI, 2011）。
- [2] [Manuel Rigger, Zhendong Su：Finding Bugs in Database Systems via Query Partitioning](https://www.manuelrigger.at/preprints/TLP.pdf)：利用三值逻辑等价划分构造单系统自差分预言机（SQLancer TLP）的经典论文（OOPSLA, 2020）。
- [3] [Koen Claessen, John Hughes：QuickCheck: A Lightweight Tool for Random Testing of Haskell Programs](https://www.cs.tufts.edu/~nr/cs257/archive/john-hughes/quick.pdf)：将随机生成与自动收缩结合用于等价性测试的基础框架（ICFP, 2000）。
- [4] [Go `pgregory.net/rapid` 官方文档](https://pkg.go.dev/pgregory.net/rapid)：在 Go 中结合状态机命令生成与双实现对照进行差分测试的实践工具。
