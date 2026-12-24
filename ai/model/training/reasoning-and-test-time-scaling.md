---
pageClass: cs-article
---

# 推理模型与测试期缩放

在很长一段时间里，提升大语言模型能力的唯一主路径是**训练期缩放**：投入更多参数与预训练词元，上线后无论问题简单还是复杂，每个输出词元都只执行固定次数的单遍前向计算。**测试期缩放**（Test-Time Compute Scaling）开辟了第二条正交维度——固定已训练好的模型权重，在推理期按题目难度动态追加额外计算预算，通过多路径并行搜索或更长的串行内部思考，把推理算力直接兑换为复杂任务的准确率 [1][2]。

---

## 训练期与测试期缩放

单遍自回归生成在面对多步数学证明、算法竞赛或跨文件代码重构时存在结构性短板：一旦模型在中间某一步草率吐出错误词元，后续生成只能沿着错误前提继续强行圆场，没有纠错机会。引入思维链（CoT，Chain-of-Thought）允许模型把中间推导外化到文本流中，相当于把固定的网络深度扩展为可变的串行计算步数 [3]。

将测试期算力预算 $C_{\text{test}}$ 显式纳入系统设计后，计算分配沿两条彼此正交的轴线展开：

- **并行广度轴**（Parallel Sampling & Search）：对同一道难题独立采样 $N$ 条候选解题轨迹，或按步骤维护多条候选分支，再借助多数投票或验证器模型筛选出最优路径 [1][4][5][6]。
- **串行深度轴**（Sequential Thinking & RLVR）：让模型在单条轨迹内部延长隐式或显式思考过程，自发执行步骤拆解、假设检验、反向验算与错误回溯，直至收敛后再输出最终结论 [2]。

两条轴线的算力代价形态截然不同：并行广度可以借助批处理在单次延迟窗口内并发完成，瓶颈落在显存吞吐与验证器精度；串行深度则严格按词元顺序拉长端到端耗时，但每一步都能直接看到此前所有尝试与报错信息，具备跨步骤状态积累能力。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 324" role="img" aria-labelledby="rts-t-axes rts-d-axes">
			<title id="rts-t-axes">训练期算力缩放与测试期双轴缩放机制对照</title>
			<desc id="rts-d-axes">左侧展示传统训练期缩放：扩大权重规模 N 与预训练词元 D，推理期仅执行固定深度的单遍生成。右侧展示固定权重下的测试期双轴缩放：上轨沿并行广度同时采样 N 条轨迹并由验证器打分选优或树搜索剪枝；下轨沿串行深度执行生成思考、自我校验与遇错回溯的迭代内循环，消耗更多思考词元后再吐出最终答案。</desc>
			<defs>
				<marker id="rts-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rts-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rts-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="286" height="292" rx="10"/>
			<text class="t-kicker t-ctx" x="34" y="38">01 · TRAIN-TIME SCALING</text>
			<text class="t-xs t-b t-ink" x="34" y="60">训练期堆大权重 · 推理单遍直出</text>
			<rect class="r-ctx" x="34" y="80" width="52" height="52" rx="6"/>
			<text class="t-xs t-m" x="60" y="110" text-anchor="middle">小 N</text>
			<path class="ln" d="M90 106 H118" marker-end="url(#rts-ah)"/>
			<rect class="r-ctx-hi" x="122" y="68" width="160" height="76" rx="8"/>
			<text class="t-s t-b t-ctx" x="202" y="100" text-anchor="middle">更大 N × 更多 D</text>
			<text class="t-xs t-m" x="202" y="120" text-anchor="middle">离线投入一次性训练算力</text>
			<path class="ln" d="M202 144 V180" marker-end="url(#rts-ah)"/>
			<rect class="card" x="34" y="186" width="248" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="158" y="206" text-anchor="middle">推理：固定单遍前向 → 直接作答</text>
			<text class="t-xs t-m" x="158" y="222" text-anchor="middle">简单题与难题消耗相同单字算力</text>
			<rect class="card-soft" x="34" y="246" width="248" height="44" rx="6"/>
			<text class="t-xs t-m" x="158" y="265" text-anchor="middle">受限于高质量语料与巨型集群上限</text>
			<text class="t-xs t-m" x="158" y="281" text-anchor="middle">单步算错后缺乏中途纠正机会</text>
			<rect class="zone-subtle" x="320" y="16" width="584" height="292" rx="10"/>
			<text class="t-kicker t-model" x="338" y="38">02 · TEST-TIME SCALING · 固定权重，按题目难度动态追加推理预算</text>
			<rect class="r-model" x="338" y="122" width="110" height="76" rx="8"/>
			<text class="t-xs t-b t-model" x="393" y="152" text-anchor="middle">固定基座模型</text>
			<text class="t-xs t-m" x="393" y="172" text-anchor="middle">按需拨给算力</text>
			<path class="ln" d="M448 144 C478 144 480 96 510 96" marker-end="url(#rts-ah)"/>
			<path class="ln-exec" d="M448 176 C478 176 480 232 510 232" marker-end="url(#rts-ah-ex)"/>
			<rect class="r-obs" x="514" y="54" width="218" height="84" rx="8"/>
			<text class="t-xs t-b t-obs" x="528" y="76">轴 A · 并行广度搜索（Best-of-N）</text>
			<rect class="tok" x="528" y="88" width="54" height="16" rx="3"/><text class="t-xs t-m" x="555" y="100" text-anchor="middle">轨迹 1</text>
			<rect class="tok-ok" x="588" y="88" width="54" height="16" rx="3"/><text class="t-xs t-ok" x="615" y="100" text-anchor="middle">轨迹 2</text>
			<rect class="tok-bd" x="648" y="88" width="54" height="16" rx="3"/><text class="t-xs t-bd" x="675" y="100" text-anchor="middle">轨迹 N</text>
			<text class="t-xs t-m" x="528" y="126">多数投票 / ORM / PRM 树搜索筛选</text>
			<path class="ln-ok" d="M732 96 H778" marker-end="url(#rts-ah-ok)"/>
			<rect class="r-ok" x="782" y="66" width="104" height="60" rx="7"/>
			<text class="t-xs t-b t-ok" x="834" y="92" text-anchor="middle">择优输出</text>
			<text class="t-xs t-m" x="834" y="110" text-anchor="middle">高并行吞吐</text>
			<rect class="r-exec" x="514" y="182" width="218" height="104" rx="8"/>
			<text class="t-xs t-b t-exec" x="528" y="204">轴 B · 串行深度思考（RLVR）</text>
			<rect class="card" x="528" y="216" width="56" height="26" rx="4"/><text class="t-xs t-ink" x="556" y="233" text-anchor="middle">推导</text>
			<rect class="card" x="594" y="216" width="56" height="26" rx="4"/><text class="t-xs t-ink" x="622" y="233" text-anchor="middle">验算</text>
			<rect class="r-wn" x="660" y="216" width="58" height="26" rx="4"/><text class="t-xs t-wn t-sb" x="689" y="233" text-anchor="middle">回溯</text>
			<path class="ln-exec dash" d="M689 242 V264 H556 V246" marker-end="url(#rts-ah-ex)"/>
			<text class="t-xs t-m" x="622" y="278" text-anchor="middle">发现矛盾自动换路重推</text>
			<path class="ln-ok" d="M732 234 H778" marker-end="url(#rts-ah-ok)"/>
			<rect class="r-ok" x="782" y="204" width="104" height="60" rx="7"/>
			<text class="t-xs t-b t-ok" x="834" y="230" text-anchor="middle">收敛终稿</text>
			<text class="t-xs t-m" x="834" y="248" text-anchor="middle">长思维链</text>
		</svg>
	</div>
	<figcaption>示意：测试期缩放无需改动模型参数，而是沿并行多路验证与串行自我反思两条轴线，按题目难度弹性投入推理算力。</figcaption>
</figure>

---

## 并行采样与验证器

### Best-of-N 与多数投票

并行缩放最基础的假设是**覆盖率与单次命中率之间的指数级落差**。设基座模型在非零采样温度下，独立求解某道难题的单次通过率为 $p \in (0, 1)$，那么独立采样 $N$ 条候选轨迹中**至少出现一条正确解**的概率（即 $\text{pass@}N$ 上界）为：

$$
\text{pass@}N = 1 - (1 - p)^N
$$

算一笔直观的数值账：如果一道竞赛数学题的单次求解准确率只有 $p = 0.10$（单次作答十有九错），采样 $N = 16$ 条独立轨迹后，候选池里包含正确解的概率立刻跃升至 $1 - 0.9^{16} \approx 81.5\%$；扩至 $N = 64$ 条时，$\text{pass@}64 = 1 - 0.9^{64} \approx 99.9\%$。模型并非「完全不会做」，而是正确推理路径只占其采样分布的一小块概率质量。

要把 $\text{pass@}N$ 的理论覆盖率真正兑现为可交付的单条答案（$\text{cons@}N$ 或 $\text{BoN@}N$），工程上采用两类聚合机制：

- **多数投票**（Self-Consistency / Majority Voting）[4]：抽取全部 $N$ 条轨迹的最终答案，直接选出现频次最高者作为输出。它零额外训练成本，在数学和选择题上收益立竿见影；短板是仅适用于可规约到标准答案的任务，且当模型存在系统性误解（例如 70% 的路径都掉进同一个经典陷阱）时，多数投票反而会以更高置信度锁定错解。
- **Best-of-N 与验证器加权投票**[1][5]：引入专门训练的验证器模型 $V(x, y)$ 为每条候选轨迹打分，取得分最高者，或把相同最终答案对应轨迹的验证分数累加后取最大（Weighted Majority Voting）。加权投票兼具验证器的纠偏能力与多路径的一致性防噪，通常显著优于单纯取最高分或纯多数投票。

### 结果奖励与过程奖励

并行验证系统的天花板取决于验证器如何定位错误，按打分粒度分为两代路线：

- **结果奖励模型**（ORM，Outcome Reward Model）[5]：只读取整条完整解答 $(x, y)$，在末尾输出单个二元正确概率 $r_{\text{ORM}} \in [0, 1]$。其训练标注只需比对最终答案，极易大规模自动构建；但面对 20 步的长推导，ORM 既无法区分「推理全错却碰巧蒙对答案」的伪正解，也必须在所有候选分支全部生成到末尾后才能评分，无法中途止损。
- **过程奖励模型**（PRM，Process Reward Model）[6]：对思维链中的每一个中间推理步骤 $s_1, s_2, \dots, s_k$ 逐一打分 $r_j \in [0, 1]$，整条路径的综合质量常取逐步乘积或短板最小值 $\min_j r_j$。Lightman 等人在竞赛数学数据集上证实，逐步过程监督在复杂难题上显著胜过纯结果监督，并且天然解锁**束搜索**（Beam Search）与树搜索剪枝 [1][6]——每推进一步就由 PRM 立刻裁掉低分死胡同，把全部剩余词元预算集中投入最有希望的中间节点。

| 对比维度 | ORM（结果奖励模型） [5] | PRM（过程奖励模型） [6] |
| --- | --- | --- |
| **评分粒度** | 整条完整轨迹末尾单次打分 | 每个中间推导步骤实时打分 |
| **标注成本** | 极低（只需最终答案自动核对） | 较高（需人工逐步标注或蒙特卡洛展开估计步级胜率） |
| **防蒙对能力** | 弱（易奖励推导错但终值碰巧吻合的路径） | 强（直接惩罚逻辑断裂的中间步骤） |
| **适配搜索方式** | 仅支持全量生成后的 Best-of-N 排序 | 支持 Beam Search、Lookahead 与树搜索提前剪枝 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 318" role="img" aria-labelledby="rts-t-tree rts-d-tree">
			<title id="rts-t-tree">ORM 终端打分与 PRM 逐步验证树搜索剪枝对比</title>
			<desc id="rts-d-tree">左右并排展示同一道三步推理题的搜索树：左侧 ORM 在前两步没有任何评判信号，必须把所有包含早期算错的分支完整生成到叶节点，再统一打分并丢弃无效算力；右侧 PRM 在第一步就为各中间节点打分，立即剪掉得分 0.14 的错误分支，并将束搜索预算集中扩展得分 0.92 的正确分支直至高效抵达正确答案。</desc>
			<defs>
				<marker id="rts-tr-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rts-tr-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rts-tr-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="434" height="286" rx="10"/>
			<text class="t-kicker t-wn" x="34" y="38">01 · ORM（仅在末尾打分 · 无法中途止损）</text>
			<rect class="r-user" x="34" y="138" width="56" height="44" rx="6"/>
			<text class="t-xs t-b t-user" x="62" y="164" text-anchor="middle">题干 x</text>
			<path class="ln" d="M90 152 L134 102" marker-end="url(#rts-tr-ah)"/>
			<path class="ln" d="M90 168 L134 218" marker-end="url(#rts-tr-ah)"/>
			<rect class="tok" x="138" y="82" width="66" height="36" rx="5"/><text class="t-xs t-ink" x="171" y="104" text-anchor="middle">步 1A</text>
			<rect class="tok-bd" x="138" y="202" width="66" height="36" rx="5"/><text class="t-xs t-bd" x="171" y="224" text-anchor="middle">步 1B(错)</text>
			<path class="ln" d="M204 100 H244" marker-end="url(#rts-tr-ah)"/>
			<path class="ln-bd dash" d="M204 220 H244" marker-end="url(#rts-tr-ah-bd)"/>
			<rect class="tok" x="248" y="82" width="66" height="36" rx="5"/><text class="t-xs t-ink" x="281" y="104" text-anchor="middle">步 2A</text>
			<rect class="tok-muted" x="248" y="202" width="66" height="36" rx="5"/><text class="t-xs t-m" x="281" y="224" text-anchor="middle">空跑步 2B</text>
			<path class="ln" d="M314 100 H352" marker-end="url(#rts-tr-ah)"/>
			<path class="ln-bd dash" d="M314 220 H352" marker-end="url(#rts-tr-ah-bd)"/>
			<rect class="r-ok" x="356" y="78" width="76" height="44" rx="6"/>
			<text class="t-xs t-b t-ok" x="394" y="97" text-anchor="middle">终值 ✓</text>
			<text class="t-xs t-mono t-m" x="394" y="113" text-anchor="middle">r = 0.91</text>
			<rect class="r-bd-soft" x="356" y="198" width="76" height="44" rx="6"/>
			<text class="t-xs t-b t-bd" x="394" y="217" text-anchor="middle">终值 ✕</text>
			<text class="t-xs t-mono t-m" x="394" y="233" text-anchor="middle">r = 0.08</text>
			<text class="t-xs t-bd" x="234" y="274" text-anchor="middle">步 1B 早已算错，却仍消耗完整后续算力跑到底</text>
			<rect class="zone-subtle" x="470" y="16" width="434" height="286" rx="10"/>
			<text class="t-kicker t-ok" x="488" y="38">02 · PRM（逐步骤评分 · 提前剪枝聚焦预算）</text>
			<rect class="r-user" x="488" y="138" width="56" height="44" rx="6"/>
			<text class="t-xs t-b t-user" x="516" y="164" text-anchor="middle">题干 x</text>
			<path class="ln-ok" d="M544 152 L588 102" marker-end="url(#rts-tr-ah-ok)"/>
			<path class="ln-bd dash" d="M544 168 L588 218" marker-end="url(#rts-tr-ah-bd)"/>
			<rect class="r-ok" x="592" y="78" width="76" height="44" rx="6"/>
			<text class="t-xs t-b t-ok" x="630" y="97" text-anchor="middle">步 1A</text>
			<text class="t-xs t-mono t-ok" x="630" y="113" text-anchor="middle">p = 0.92</text>
			<rect class="r-bd" x="592" y="198" width="76" height="44" rx="6"/>
			<text class="t-xs t-b t-bd" x="630" y="217" text-anchor="middle">步 1B</text>
			<text class="t-xs t-mono t-bd" x="630" y="233" text-anchor="middle">p = 0.14 ✕</text>
			<rect class="r-bd-soft dash" x="688" y="204" width="116" height="32" rx="5"/>
			<text class="t-xs t-bd t-sb" x="746" y="224" text-anchor="middle">立刻剪枝 · 停算</text>
			<path class="ln-ok" d="M668 92 L708 76" marker-end="url(#rts-tr-ah-ok)"/>
			<path class="ln" d="M668 108 L708 134" marker-end="url(#rts-tr-ah)"/>
			<rect class="r-ok" x="712" y="56" width="76" height="42" rx="6"/>
			<text class="t-xs t-b t-ok" x="750" y="74" text-anchor="middle">步 2A₁</text>
			<text class="t-xs t-mono t-ok" x="750" y="90" text-anchor="middle">p = 0.95</text>
			<rect class="tok-muted" x="712" y="116" width="76" height="42" rx="6"/>
			<text class="t-xs t-m" x="750" y="134" text-anchor="middle">步 2A₂</text>
			<text class="t-xs t-mono t-m" x="750" y="150" text-anchor="middle">p = 0.31</text>
			<path class="ln-ok" d="M788 77 H816" marker-end="url(#rts-tr-ah-ok)"/>
			<rect class="r-ok" x="820" y="56" width="66" height="42" rx="6"/>
			<text class="t-xs t-b t-ok" x="853" y="81" text-anchor="middle">正解 ✓</text>
			<text class="t-xs t-ok t-sb" x="688" y="274" text-anchor="middle">省下坏分支算力，集中扩展高分节点提升命中率</text>
		</svg>
	</div>
	<figcaption>示意：面对同一推理树，ORM 必须跑完所有轨迹才能终端判别，而 PRM 通过步级打分提前剪除错误分支，把测试期预算集中到高胜率路径。</figcaption>
</figure>

---

## RLVR 激发串行反思

外部 PRM 与树搜索虽能显著拉升解题上限，但在超大规模部署与迭代中面临两道障碍：一是步级过程标注极其昂贵，二是当策略模型不断升级后，固定外部 PRM 容易被新策略找到漏洞引发奖励劫持 [2]。

新一代推理模型（以 DeepSeek-R1 路线为代表 [2]）转向了一条更彻底的端到端思路——**把搜索、验算与纠错直接内化为模型自身的串行思考策略**，核心驱动力是**基于可验证奖励的强化学习**（RLVR，Reinforcement Learning with Verifiable Rewards）。

其训练机制摒弃了复杂的神经过程奖励模型，直接把策略接入确定性规则验证器：数学题比对最终解析值，编程题运行编译与单元测试套件，答对记 $+1$、答错记 $0$，辅以轻量格式奖励约束思考标签结构，再借助去 Critic 的组相对策略优化（GRPO）在大规模题目上直接强化。

这一极简反馈环在大规模训练中涌现出三类未曾用手工模板硬教过的关键推理行为 [2]：

1. **思考时长随能力同步自然伸长**：无需人为奖励「写得越长分越高」，模型为了在难题上赢得最终答对奖励，自发拉长思考词元预算，把隐含跳步展开为细致推导。
2. **自我校验与反证**（Self-Verification）：推出初步答案后，主动将结果代回原方程、核对量纲或构造边界用例自查，在最终落笔前拦下低级算术与逻辑错误。
3. **中途反思与回溯**（Reflection & Backtracking）：当推演陷入矛盾或死循环时，主动中断当前思路（例如在思考流中显式转折复盘前期假设），回退到分叉点切换全新解法。

需要区分的是，直接在纯基座上跑端到端 RL（如 DeepSeek-R1-Zero）虽能激发强推理与回溯行为，但容易伴随语种混杂、排版晦涩等可读性缺陷；完整产品级配方（DeepSeek-R1）通常在强化学习之前加入少量高质量长思维链**冷启动微调**（Cold-Start SFT），再衔接大规模 RLVR、拒绝采样筛选与通用人类偏好对齐，兼顾深度推理与自然可读性 [2]。

---

## 算力最优配比与边界

测试期缩放并不是对预训练缩放的简单替代，两者之间存在清晰的算力最优边界与失效前提：

- **题目难度决定小模型能否反超大模型**[1]：Snell 等人的系统研究表明，测试期最优算力分配高度依赖问题难度。在简单与中等难度题上，给参数小一个数量级的模型分配测试期验证或修正预算，往往能以更低的总推理浮点量追平甚至反超单遍直出的巨型模型；但在触及小模型知识盲区（单次命中率 $p \approx 0$）的极难题上，盲目堆砌采样次数几乎零收益，此时仍必须靠扩大预训练基座规模突破下限。
- **验证器上限**（Verifier Ceiling）：无论是并行搜索还是串行 RLVR，能靠额外算力换取准确率的前提都是**验证显著容易于生成**——数学等式可以代回检验、代码可以交给编译器跑测试。面对缺乏客观真值的开放式创意写作、战略研判或主观审美任务，找不到可靠验证信号，追加测试期算力既难以保证方向正确，也可能放大模型自圆其说的偏见。
- **过度思考与延迟代价**（Overthinking）[7]：Chen 等人针对类 o1 推理模型的系统测评指出，强化的长思维链习惯在面对 `2 + 3 = ?` 等极简常识题时常出现明显过度思考——模型消耗数百甚至数千个思考词元反复切换解法、反复验算十余轮，不仅成倍推高延迟与计费账单，偶尔还会因冗余自我怀疑推翻原本正确的第一直觉。生产系统因此需要为推理模型配备**难度感知的思考预算控制**（Thinking Budget）与置信度早停机制，避免在简单请求上浪费昂贵的串行解码算力。

---

## 参考文献

- [1] [Snell et al. (2024)：Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314)：建立按题目难度动态分配测试期算力的缩放框架，定量对比小模型加搜索与大模型单遍推理的效率边界。
- [2] [DeepSeek-AI (2025)：DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)：披露纯 RLVR 激发长思维链、自我校验与回溯的完整训练配方及向小模型蒸馏的实证结果。
- [3] [Wei et al. (2022)：Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)：首次系统展示将中间推导步骤外化为思维链对复杂推理能力的显著增益。
- [4] [Wang et al. (2022)：Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)：提出多路径采样与多数投票聚合，开启无验证器并行测试期缩放。
- [5] [Cobbe et al. (2021)：Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)：提出 GSM8K 与基于结果验证器的 Best-of-N 采样筛选范式。
- [6] [Lightman et al. (2023)：Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)：系统对比结果奖励模型（ORM）与过程奖励模型（PRM），证明步级监督在复杂数学推理上的优势。
- [7] [Chen et al. (2024)：Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs](https://arxiv.org/abs/2412.21187)：定量剖析推理模型在简单问题上的过度思考现象、算力浪费与准确率波动边界。
