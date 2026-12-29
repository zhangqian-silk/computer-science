---
pageClass: cs-article
---

# 形式化方法全景

常规软件测试通过构造有限输入样例检查程序输出，只能证明“这些样本下未出错”，却无法排除藏在罕见并发交错或崩溃窗口里的缺陷。形式化方法（Formal Methods）用精确的数学语言描述系统行为与正确性目标，再借助算法或逻辑推理检验两者是否相容。[1]

一切形式化验证都可以归结为同一个满足关系判定：

$$
M \models \varphi
$$

其中 $M$ 表示待检系统的数学模型（或程序本身），$\varphi$ 表示用逻辑语言写成的性质规约，$\models$ 表示“$M$ 的全部合法行为都满足 $\varphi$”。

**如果判定成立，就排除了对应模型域内一整类故障；如果判定不成立，验证工具通常会返回一条具体的反例轨迹，直接指出破坏规约的步骤序列。**

---

## 完整学科链路

围绕如何构造 $M$、如何书写 $\varphi$ 以及如何机械判定 $M \models \varphi$，整个形式化方法学科按抽象层级从数学基础向工程实现逐层递进，形成四层软件主干与若干领域外延。[1]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 340" role="img" aria-labelledby="fm-ov-t-layers fm-ov-d-layers">
			<title id="fm-ov-t-layers">形式化方法四层软件主干与学科外延坐标</title>
			<desc id="fm-ov-d-layers">左侧纵轴展示从高层数学抽象到真实代码的递进方向；中间四层阶梯式横向结构依次为数学与语义底座、形式化规约与精化、自动求解与检验引擎、代码级验证与证伪；右侧以虚线标出硬件等价性检查、实时与混成系统、密码协议证明与程序综合四个领域外延。</desc>
			<defs>
				<marker id="fm-ov-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-ov-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="28" y="28">ABSTRACTION</text>
			<path class="ln-model" d="M56 52L56 296" marker-end="url(#fm-ov-ah-mod)"/>
			<text class="t-xs t-m" x="56" y="44" text-anchor="middle">数学抽象</text>
			<text class="t-xs t-model t-sb" x="56" y="316" text-anchor="middle">逼近代码</text>
			<text class="t-kicker t-model" x="108" y="28">SOFTWARE CORE · 软件与协议主干</text>
			<rect class="r-model" x="108" y="44" width="468" height="58" rx="8"/>
			<text class="t-b t-ink" x="128" y="68">1. 数学与语义底座</text>
			<text class="t-xs t-m" x="128" y="88">状态迁移系统 · 时序逻辑（LTL / CTL / TLA）· 程序语义</text>
			<text class="t-math t-s t-model t-sb" x="556" y="78" text-anchor="end">M, φ</text>
			<rect class="r-ctx" x="108" y="114" width="468" height="58" rx="8"/>
			<text class="t-b t-ink" x="128" y="138">2. 形式化规约与精化</text>
			<text class="t-xs t-m" x="128" y="158">抽象降维 · 规约建模（TLA+ / Alloy）· 精化映射与轨迹对账</text>
			<text class="t-math t-s t-ctx t-sb" x="556" y="148" text-anchor="end">T(I) ⊆ T(S)</text>
			<rect class="r-obs" x="108" y="184" width="468" height="58" rx="8"/>
			<text class="t-b t-ink" x="128" y="208">3. 自动求解与检验引擎</text>
			<text class="t-xs t-m" x="128" y="228">模型检测（显式 / 符号 / BMC / CEGAR）· SAT 与 SMT 求解</text>
			<text class="t-math t-s t-obs t-sb" x="556" y="218" text-anchor="end">M ⊨ φ ?</text>
			<rect class="r-exec" x="108" y="254" width="468" height="58" rx="8"/>
			<text class="t-b t-ink" x="128" y="278">4. 面向代码的验证与证伪</text>
			<text class="t-xs t-m" x="128" y="298">霍尔逻辑与定理证明 · 抽象解释与类型系统 · 属性 / 差分 / 运行时验证</text>
			<text class="t-xs t-exec t-sb" x="556" y="288" text-anchor="end">Source</text>
			<line class="ln-soft dash" x1="604" y1="36" x2="604" y2="316"/>
			<text class="t-kicker" x="632" y="28">DOMAIN EXTENSIONS · 非代码外延</text>
			<path class="ln-soft dash" d="M576 73L628 73" marker-end="url(#fm-ov-ah)"/>
			<rect class="card-soft" x="632" y="48" width="224" height="50" rx="8"/>
			<text class="t-s t-b t-ink" x="648" y="70">实时与混成系统</text>
			<text class="t-xs t-m" x="648" y="88">时间自动机 · 航空与物理控制</text>
			<path class="ln-soft dash" d="M576 143L628 143" marker-end="url(#fm-ov-ah)"/>
			<rect class="card-soft" x="632" y="118" width="224" height="50" rx="8"/>
			<text class="t-s t-b t-ink" x="648" y="140">密码协议安全证明</text>
			<text class="t-xs t-m" x="648" y="158">Dolev-Yao 攻击者模型 · ProVerif</text>
			<path class="ln-soft dash" d="M576 213L628 213" marker-end="url(#fm-ov-ah)"/>
			<rect class="card-soft" x="632" y="188" width="224" height="50" rx="8"/>
			<text class="t-s t-b t-ink" x="648" y="210">芯片与硬件等价性检查</text>
			<text class="t-xs t-m" x="648" y="228">RTL 与门级网表等价 · 硬件模型检测</text>
			<path class="ln-soft dash" d="M576 283L628 283" marker-end="url(#fm-ov-ah)"/>
			<rect class="card-soft" x="632" y="258" width="224" height="50" rx="8"/>
			<text class="t-s t-b t-ink" x="648" y="280">程序综合</text>
			<text class="t-xs t-m" x="648" y="298">由规约自动合成正确实现</text>
		</svg>
	</div>
	<figcaption>形式化方法学科链路：左侧四层构成面向软件与并发协议的完整主干，右侧四个方向共享同一套逻辑与求解引擎，但作用于硬件或物理控制等专门领域。</figcaption>
</figure>

沿这四层主干向下，每一层都解决上一层无法独自回答的问题：

- **数学与语义底座**：把模糊的自然语言需求改写为精确对象，决定“一个状态机有哪些合法执行轨迹”以及“什么是必须守住的安全与活性性质”。
- **形式化规约与精化**：解决复杂系统的建模粒度问题——只抽取决定正确性的核心状态，并通过精化关系与轨迹对账，防止高层设计与底层代码各走各路。
- **自动求解与检验引擎**：提供真正的自动化算力，通过状态空间搜索（模型检测）或逻辑可满足性求解（SAT / SMT），替人类系统地寻找隐藏反例。
- **面向代码的验证与证伪**：把形式化思维直接落到真实源码，涵盖编译期类型检查、静态抽象解释、严格演绎证明，以及高性价比的属性测试、差分测试与运行时监控。

---

## 技术光谱与核心权衡

软件工程中不存在一种通吃全部场景的验证技术。不同方法本质上在两个正交维度上做取舍：**证明强度（从有限随机样本到无限状态完备证明）**与**自动化接入成本（从随提交秒级运行到人工引导证明）**。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 364" role="img" aria-labelledby="fm-ov-t-spec fm-ov-d-spec">
			<title id="fm-ov-t-spec">形式化验证技术的证明强度与自动化成本光谱</title>
			<desc id="fm-ov-d-spec">二维平面以横轴表示状态覆盖与证明强度（由左侧抽样证伪到中间有界穷举再到右侧无限状态完备证明），纵轴表示自动化程度与研发接入速度（上方为秒级自动运行，下方需要大量人工编写规约与证明）。六类验证技术分布在三个梯度色域中。</desc>
			<defs>
				<marker id="fm-ov-sp-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-ok" x="88" y="34" width="236" height="260" rx="8" opacity="0.45"/>
			<rect class="r-ctx" x="336" y="34" width="246" height="260" rx="8" opacity="0.45"/>
			<rect class="r-model" x="594" y="34" width="252" height="260" rx="8" opacity="0.45"/>
			<text class="t-kicker t-ok" x="206" y="54" text-anchor="middle">代码级轻量证伪与编译检查</text>
			<text class="t-kicker t-ctx" x="459" y="54" text-anchor="middle">设计期有界穷举与约束求解</text>
			<text class="t-kicker t-model" x="720" y="54" text-anchor="middle">源码级无限状态完备证明</text>
			<path class="ln" d="M84 300L856 300" marker-end="url(#fm-ov-sp-ah)"/>
			<path class="ln" d="M84 300L84 26" marker-end="url(#fm-ov-sp-ah)"/>
			<text class="t-xs t-m" x="206" y="322" text-anchor="middle">随机样本证伪</text>
			<text class="t-xs t-m" x="459" y="322" text-anchor="middle">有界状态穷举</text>
			<text class="t-xs t-m" x="720" y="322" text-anchor="middle">任意规模数学证明</text>
			<text class="t-xs t-sb t-m" x="846" y="348" text-anchor="end">证明强度与状态覆盖 →</text>
			<text class="t-xs t-m" x="42" y="72" text-anchor="middle">高度自动</text>
			<text class="t-xs t-m" x="42" y="88" text-anchor="middle">秒级运行</text>
			<text class="t-xs t-m" x="42" y="264" text-anchor="middle">人工引导</text>
			<text class="t-xs t-m" x="42" y="280" text-anchor="middle">建模成本高</text>
			<rect class="card" x="112" y="78" width="188" height="48" rx="8"/>
			<circle class="f-ok" cx="128" cy="102" r="4.5"/>
			<text class="t-s t-b t-ink" x="142" y="99">类型系统与静态分析</text>
			<text class="t-xs t-m" x="142" y="116">编译期自动守住内存与类型</text>
			<rect class="card" x="112" y="148" width="188" height="52" rx="8"/>
			<circle class="f-ok" cx="128" cy="174" r="4.5"/>
			<text class="t-s t-b t-ink" x="142" y="170">属性测试与差分测试</text>
			<text class="t-xs t-m" x="142" y="188">不变量驱动随机序列与对照</text>
			<rect class="card" x="360" y="110" width="198" height="52" rx="8"/>
			<circle class="f-in" cx="376" cy="136" r="4.5"/>
			<text class="t-s t-b t-ink" x="390" y="132">SMT 求解与符号执行</text>
			<text class="t-xs t-m" x="390" y="150">逻辑公式自动求反例</text>
			<rect class="card" x="360" y="184" width="198" height="52" rx="8"/>
			<circle class="f-in" cx="376" cy="210" r="4.5"/>
			<text class="t-s t-b t-ink" x="390" y="206">显式 / 符号模型检测</text>
			<text class="t-xs t-m" x="390" y="224">穷尽并发交错与崩溃重启</text>
			<rect class="card" x="616" y="166" width="208" height="48" rx="8"/>
			<circle class="f-model" cx="632" cy="190" r="4.5"/>
			<text class="t-s t-b t-ink" x="646" y="187">自动演绎验证</text>
			<text class="t-xs t-m" x="646" y="204">Dafny / Verus · 注释不变量</text>
			<rect class="card" x="616" y="230" width="208" height="48" rx="8"/>
			<circle class="f-model" cx="632" cy="254" r="4.5"/>
			<text class="t-s t-b t-ink" x="646" y="251">交互式定理证明</text>
			<text class="t-xs t-m" x="646" y="268">Lean / Rocq · 机器校验证明</text>
		</svg>
	</div>
	<figcaption>六类主流方法在证明强度与自动化成本上的分布：向右覆盖越完备，向下建模与证明投入越高，工程上往往需要分层组合。</figcaption>
</figure>

下表从验证对象、输出结论与核心瓶颈三个正交维度，对照软件领域最常用的六类路线：

| 技术路线 | 直接作用对象 | 通过后的保证口径 | 核心瓶颈 |
| --- | --- | --- | --- |
| 类型系统与抽象解释 | 源代码 | 排除特定类别错误（如空指针、数据竞争） | 表达通用业务不变量能力受限，存在保守误报 |
| 属性测试与差分测试 | 可执行代码 | 已采样序列下未违反性质，撞错即自动缩出最小反例 | 属于概率证伪，无法证明未采到的极深路径无错 |
| SAT / SMT 求解 | 逻辑约束公式 | 在所建模理论内给出严格可满足性判定与反例赋值 | 非线性算术与带量词公式易退化为不可判定或超时 |
| 模型检测 | 有限状态机规约 | 有界模型域内全状态空间零违规、零死锁 | 状态空间随变量与并发度呈指数爆炸；需防模型漂移 |
| 自动演绎验证 | 带规约注释源码 | 对任意规模输入证明程序满足前后置条件 | 复杂循环与指针别名仍需人工编写辅助不变量 |
| 交互式定理证明 | 数学定义与源码 | 经极小信任内核校验的严格数学定理 | 证明代码常为实现代码的数倍至十倍，维护成本极高 |

从表中可以看出一条清晰的分界线：**属性测试与差分测试直接压在真实代码上，没有“模型与代码脱节”的漂移风险，但靠随机搜索难以撞开需要特定多步崩溃交错的并发缺陷；模型检测正好反过来，能在有界模型内穷尽全部并发与崩溃组合，代价是必须主动维护模型与真实实现的一致性。**

---

## 软件工程的分层选型边界

工业界将形式化方法成功纳入日常研发的核心经验，不是追求全仓数学证明，而是把重工具精准集中在“错一次代价极高、但核心逻辑能抽成清晰状态机”的模块上。亚马逊网络服务（AWS）在 S3、DynamoDB 与内部锁服务中的长期实践表明，仅用数百行 TLA+ 规约就能在设计期发现需要 35 步精确交错才会触发的严重并发缺陷，这类问题几乎不可能靠常规集成测试或代码评审撞出来。[2]

在具体研发决策中，可以按风险特征划出三条明确边界：

- **适合直接上代码级属性测试与差分测试的场景**：纯状态流转规则、排序与调度逻辑、序列化编解码、权限与准入矩阵，以及新旧架构切流重构或跨端状态投影比对。这类问题没有独立建模负担，随每次代码提交秒级运行即可持续防护。
- **适合引入轻量模型检测（如 TLA+）的场景**：涉及多阶段持久化落盘、任意点进程崩溃重启、分布式共识或租约交接、回滚与升代不可逆门禁的核心协议。这类系统的核心难点不是单步计算，而是多方并发交错与部分失败后的恢复一致性。[2][3]
- **应当直接跳过形式化建模的场景**：无法提炼出 3 至 5 条无歧义硬不变量的模糊需求、视觉排版与主观交互体验、频繁改动的胶水代码，以及单纯增删改查的薄包装层。

形式化方法的真正价值，不在于替代单元测试和集成测试，而在于把原本散落在脑海和注释里的隐含假设逼成精确公式，让机器在系统上线之前就把最隐蔽的状态机裂缝暴露出来。[1][2]

---

## 参考文献

- [1] [Jeannette M. Wing：A Specifier's Introduction to Formal Methods](https://www.cs.cmu.edu/~wing/publications/Wing90a.pdf)：形式化方法的基本定义、规约与验证分类框架及工程边界（IEEE Computer, 1990）。
- [2] [Chris Newcombe 等：How Amazon Web Services Uses Formal Methods](https://lamport.azurewebsites.net/tla/formal-methods-amazon.pdf)：AWS 在分布式存储、锁与复制协议中规模化使用 TLA+ 发现深层并发缺陷的工程复盘（CACM, 2015）。
- [3] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：TLA+ 规约语言、状态机建模原则与 TLC 模型检测器官方教材。
