---
pageClass: cs-article
---

# 形式化方法概论

**形式化方法（Formal Methods）**是以数理逻辑、离散数学与代数结构为基础，对计算系统的结构、行为和目标性质建立严格数学模型，并借助机械化算法或演绎推理完成规约、精化、验证与综合的计算机科学分支。[1] 它的研究对象横跨数字硬件电路、并发与分布式协议、实时与混成控制系统、密码协议以及通用软件程序。

按照待回答的数学问题不同，形式化方法围绕四类核心关系展开：

$$
\begin{aligned}
&\text{规约一致性（Consistency）：} && \exists M,\; M \models \varphi \\
&\text{形式化验证（Verification）：} && M \models \varphi \\
&\text{行为精化（Refinement）：} && M_I \sqsubseteq M_S \\
&\text{自动综合（Synthesis）：} && \forall E,\; \exists M,\; (M \parallel E) \models \varphi
\end{aligned}
$$

其中 $M$ 表示系统模型，$\varphi$ 表示形式化性质规约，$M_I$ 与 $M_S$ 分别表示底层实现与高层抽象规约，$E$ 表示外部环境。规约一致性排除自相矛盾的需求，形式化验证判定给定系统是否满足目标性质，精化确认逐层细化的实现不偏离高层抽象，自动综合则直接从规约构造出满足条件的系统。[1][2][3]

---

## 完整学科体系

形式化方法按从底层数学工具到专门系统模型的依赖顺序，构成四个正交层次。每一层都是完整的学科分支，彼此通过精确的数学接口衔接。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 356" role="img" aria-labelledby="fm-ov-t-arch fm-ov-d-arch">
			<title id="fm-ov-t-arch">形式化方法完整四层学科体系结构</title>
			<desc id="fm-ov-d-arch">由下而上呈现四层正交学科结构：最底层是数学模型与逻辑基础；中层并列为左侧的规约、精化与综合，以及右侧的模型论、证明论与静态分析通用验证引擎；最顶层是硬件电路、分布式协议、实时与混成、概率系统、密码协议五个并列平等的专门领域数学模型。</desc>
			<defs>
				<marker id="fm-ov-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-exec" x="28" y="26">DOMAIN MODELS · 专门系统领域模型（引入特化公理与物理量）</text>
			<rect class="r-exec" x="28" y="38" width="156" height="62" rx="8"/>
			<text class="t-s t-b t-ink" x="106" y="62" text-anchor="middle">硬件与电路</text>
			<text class="t-xs t-m" x="106" y="82" text-anchor="middle">门级网表 · 时钟周期</text>
			<rect class="r-exec" x="196" y="38" width="156" height="62" rx="8"/>
			<text class="t-s t-b t-ink" x="274" y="62" text-anchor="middle">分布式协议</text>
			<text class="t-xs t-m" x="274" y="82" text-anchor="middle">异步网络 · 故障模型</text>
			<rect class="r-exec" x="364" y="38" width="156" height="62" rx="8"/>
			<text class="t-s t-b t-ink" x="442" y="62" text-anchor="middle">实时与混成</text>
			<text class="t-xs t-m" x="442" y="82" text-anchor="middle">连续时钟 · 微分方程</text>
			<rect class="r-exec" x="532" y="38" width="156" height="62" rx="8"/>
			<text class="t-s t-b t-ink" x="610" y="62" text-anchor="middle">概率与随机</text>
			<text class="t-xs t-m" x="610" y="82" text-anchor="middle">马尔可夫链 · PCTL</text>
			<rect class="r-exec" x="700" y="38" width="152" height="62" rx="8"/>
			<text class="t-s t-b t-ink" x="776" y="62" text-anchor="middle">密码与安全</text>
			<text class="t-xs t-m" x="776" y="82" text-anchor="middle">Dolev-Yao 攻击者</text>
			<path class="ln-soft" d="M236 142L236 106" marker-end="url(#fm-ov-ah)"/>
			<path class="ln-soft" d="M644 142L644 106" marker-end="url(#fm-ov-ah)"/>
			<rect class="r-ctx" x="28" y="144" width="396" height="92" rx="8"/>
			<text class="t-kicker t-ctx" x="46" y="166">SPECIFICATION &amp; CONSTRUCTION · 规约与构造</text>
			<text class="t-b t-ink" x="46" y="190">形式化规约 · 精化 · 程序综合</text>
			<text class="t-xs t-m" x="46" y="212">Z / B / Alloy / TLA+ · 模拟与双模拟 · 逐步精化构造</text>
			<rect class="r-obs" x="448" y="144" width="404" height="92" rx="8"/>
			<text class="t-kicker t-obs" x="466" y="166">VERIFICATION ENGINES · 通用验证与分析引擎</text>
			<text class="t-b t-ink" x="466" y="190">模型检测 · SMT 求解 · 演绎验证 · 静态分析</text>
			<text class="t-xs t-m" x="466" y="212">Büchi / OBDD / BMC · 霍尔与分离逻辑 · 抽象解释 · 符号执行</text>
			<path class="ln-soft" d="M236 270L236 242" marker-end="url(#fm-ov-ah)"/>
			<path class="ln-soft" d="M644 270L644 242" marker-end="url(#fm-ov-ah)"/>
			<rect class="r-model" x="28" y="272" width="824" height="68" rx="8"/>
			<text class="t-kicker t-model" x="46" y="294">MATHEMATICAL FOUNDATIONS · 数学模型、逻辑与语义底座</text>
			<text class="t-b t-ink" x="46" y="318">数理逻辑 · 状态迁移系统（LTS / Kripke）· 时序逻辑（LTL / CTL / TLA）· 进程代数 · 程序语义</text>
		</svg>
	</div>
	<figcaption>形式化方法四层架构：底层统一的逻辑与迁移模型支撑中层的规约精化与通用验证引擎，并向上服务五大专门系统领域。</figcaption>
</figure>

各层之间的划分依据严格正交：

- **数学模型与逻辑基础**：提供描述状态演化、并发交互、程序含义与时间性质的统一形式语言，与具体载体无关。
- **规约与构造**：解决如何把目标系统写成无歧义规约、如何定义高低层抽象之间的一致性（精化与模拟），以及如何从规约推导或合成实现。
- **通用验证与分析引擎**：提供判定 $M \models \varphi$、$\Gamma \vdash \varphi$ 与等价性的机械化算法和逻辑工具箱，凡是能翻译成状态机、逻辑公式或程序语义的对象皆可直接接入。
- **专门系统领域模型**：当普通离散状态迁移系统不足以刻画系统物理规律时，需要在底座之上引入新公理或连续/概率变量——例如硬件电路的门级时序、分布式协议的异步网络与故障模型、实时混成系统的连续实数时钟、概率系统的转移分布以及密码协议的符号攻击者代数。

---

## 模型论与证明论两条主线

形式化验证内部最根本的方法论分水岭，在于把正确性问题归约为**语义求值（模型论路线）**还是**公理推导（证明论路线）**。[1][2]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 280" role="img" aria-labelledby="fm-ov-t-dual fm-ov-d-dual">
			<title id="fm-ov-t-dual">模型论路线与证明论路线的对偶机理</title>
			<desc id="fm-ov-d-dual">左侧展示模型论路线：在具体数学结构 M 的有限状态图上穷举搜索，判断语义满足关系 M ⊨ φ，失败时直接输出具体反例路径。右侧展示证明论路线：从公理集合与推理规则出发构造演绎证明树，推导语法可证关系 Γ ⊢ φ，覆盖无限状态与任意参数。底部由可靠性与完备性连接两条主线。</desc>
			<defs>
				<marker id="fm-ov-d-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-ov-d-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-ov-d-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-ctx" x="24" y="24" width="376" height="184" rx="10"/>
			<text class="t-kicker t-ctx" x="44" y="48">MODEL-THEORETIC · 模型论路线</text>
			<text class="t-b t-ink" x="44" y="70">在数学结构上求值与搜索</text>
			<text class="t-math t-s t-ctx t-sb" x="380" y="70" text-anchor="end">M ⊨ φ</text>
			<circle class="r-ctx-hi" cx="76" cy="124" r="14"/><text class="t-xs t-math t-ink" x="76" y="128" text-anchor="middle">s₀</text>
			<path class="ln" d="M90 120L148 102" marker-end="url(#fm-ov-d-ah)"/>
			<path class="ln-bd" d="M90 130L148 148" marker-end="url(#fm-ov-d-bd)"/>
			<circle class="hollow" cx="164" cy="100" r="12"/><text class="t-xs t-math t-m" x="164" y="104" text-anchor="middle">s₁</text>
			<circle class="r-bd-soft" cx="164" cy="150" r="12"/><text class="t-xs t-math t-bd" x="164" y="154" text-anchor="middle">s₂</text>
			<path class="ln-bd" d="M176 150L234 150" marker-end="url(#fm-ov-d-bd)"/>
			<rect class="r-bd" x="240" y="134" width="136" height="32" rx="6"/>
			<text class="t-xs t-b t-bd" x="308" y="154" text-anchor="middle">输出具体反例轨迹</text>
			<text class="t-xs t-m" x="44" y="192">全自动运行 · 受限于有界模型规模与状态爆炸</text>
			<rect class="r-model" x="460" y="24" width="376" height="184" rx="10"/>
			<text class="t-kicker t-model" x="480" y="48">PROOF-THEORETIC · 证明论路线</text>
			<text class="t-b t-ink" x="480" y="70">在公理系统内做演绎推导</text>
			<text class="t-math t-s t-model t-sb" x="816" y="70" text-anchor="end">Γ ⊢ φ</text>
			<rect class="card" x="488" y="88" width="320" height="82" rx="8"/>
			<text class="t-xs t-math t-ink" x="648" y="114" text-anchor="middle">{P} C₁ {R}        {R} C₂ {Q}</text>
			<line class="ln-model" x1="528" y1="126" x2="768" y2="126"/>
			<text class="t-xs t-math t-b t-model" x="648" y="150" text-anchor="middle">{P} C₁ ; C₂ {Q}</text>
			<text class="t-xs t-m" x="480" y="192">覆盖无限状态与任意参数 · 需构造不变量与证明</text>
			<path class="ln-model" d="M212 208L212 244L648 244L648 214" marker-end="url(#fm-ov-d-mod)"/>
			<rect class="lbl-chip" x="284" y="228" width="292" height="30" rx="6"/>
			<text class="t-xs t-b t-ink" x="430" y="247" text-anchor="middle">可靠性（⊢ ⇒ ⊨）与完备性（⊨ ⇒ ⊢）桥接</text>
		</svg>
	</div>
	<figcaption>形式化验证的两条核心主线：模型论路线在具体状态空间上自动搜索与证伪，证明论路线在公理与推理规则体系下完成无限域演绎证明。</figcaption>
</figure>

围绕这两条主线，结合自动求解器与格理论近似，演化出四类代表性的通用验证范式：

| 验证范式 | 所属主线 | 数学基础 | 自动化与表达权衡 |
| --- | --- | --- | --- |
| 模型检测 | 模型论 | 迁移系统、时序逻辑、自动机与不动点 | 全自动判定并给出反例；受限于有限或有界状态空间 |
| SAT / SMT 求解 | 逻辑判定引擎 | 命题可满足性、一阶背景理论判定过程 | 全自动求可满足赋值或反例；带量词与非线性理论易超时 |
| 演绎验证与定理证明 | 证明论 | 霍尔逻辑、分离逻辑、高阶逻辑与依赖类型论 | 可证明无限状态与任意规模系统；常需人工提供循环不变量或证明策略 |
| 抽象解释与类型系统 | 近似静态分析 | 完备格、Galois 连接、不动点迭代与类型推理 | 全自动且可扩展至大型代码库；为保证可靠而做过近似，会引入保守误报 |

---

## 可判定性与理论边界

形式化方法并不是寻找一把能够自动判定一切程序正确性的万能算法。由图灵停机问题推导出的**赖斯定理（Rice's Theorem）**指出：对于图灵完备的计算模型，关于其语义行为的**任意非平凡性质都是不可判定的**。

这一根本极限决定了任何形式化验证工具都必须在以下三项理想属性之间舍弃至少一项：

- **可靠性（Soundness）**：验证器宣称“性质成立”时，系统确实满足该性质（零漏报）。
- **完备性（Completeness）**：系统确实满足该性质时，验证器一定能够证出成立（零误报）。
- **全自动终止（Termination）**：无需人工干预，算法总能在有限时间内停机给出明确答案。

各类形式化技术本质上是对这组不可能三角的不同解法：模型检测通过限制为有限状态机换取全自动与可判定性；抽象解释通过保守过近似守住可靠性与全自动，接受一定比例的误报；交互式定理证明则保留无限状态表达力与严格可靠性，把不可自动化的归纳与证明构思交回人类或证明策略搜索。[1][2]

---

## 参考文献

- [1] [Jeannette M. Wing：A Specifier's Introduction to Formal Methods](https://www.cs.cmu.edu/~wing/publications/Wing90a.pdf)：形式化方法的学科定义、规约与验证分类体系及基础理论框架（IEEE Computer, 1990）。
- [2] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：状态机建模、行为规约、精化映射与模型检测的系统化教材。
- [3] [Leslie Lamport：The Temporal Logic of Actions](https://lamport.azurewebsites.net/tla/tla.html)：将系统行为、精化关系与逻辑推导统一在同一形式体系中的奠基论文（ACM TOPLAS, 1994）。
