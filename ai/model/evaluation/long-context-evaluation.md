---
pageClass: cs-article
---

# 长上下文评估

长上下文能力不能用单个标称窗口数字（如 $128\text{k}$ 或 $1\text{M}$ 词元）概括，而是由上下文长度 $L$、关键证据相对位置 $p \in [0, 1]$ 与任务类型 $\kappa$ 共同决定的质量与成本曲面 $S(L, p, \kappa)$。输入不被截断、找到一段特定字符串、跨文档整合多条证据与追踪状态演化属于逐级抬升的能力阶梯，最简单的单点定位绝不能代表完整的长上下文理解。

---

## 从捞针到全局整合

### 大海捞针局限

**大海捞针（NIAH，Needle in a Haystack）**与**口令检索（Passkey Retrieval）**[1] 在数万词元的无关背景文本中埋入一句随机事实或随机编号，再要求模型准确复述。这类合成探针只适合做最底层的连通性排障：验证输入是否发生静默截断、位置编码在远距离是否崩溃，以及是否存在明显的局部盲区。

单靠 NIAH 全绿就宣称模型「真正支持 1M 上下文」会严重高估实际能力。原因有三：其一，随机口令或风格突兀的句子在背景语料里像荧光灯一样显眼，仅凭浅层词汇匹配即可定位；其二，任务不要求比较多个相似干扰项，回避了注意力稀释的真正压力；其三，单一事实复述不需要跨段落推理或全局统计。

### 多跳与全局聚合

要测量接近真实业务的长上下文处理能力，评测基准必须沿复杂度阶梯逐级加压（如 RULER [2]、BABILong [3] 与 LongBench [4] 所覆盖的任务族）：

| 能力层级 | 典型任务形式 | 考察的底层机制 | 常见退化表现 |
| --- | --- | --- | --- |
| **L1 · 单点精确检索** | Passkey / 单针 NIAH | 远距离注意力寻址、无静默截断 | 仅在极端超长或窗口溢出时失效 |
| **L2 · 多针与干扰抑制** | 多键值检索、同类相似干扰项 | 精准区分高相似键名、抵抗注意力稀释 | 干扰项增多后漏召回或串值 |
| **L3 · 多跳变量追踪** | 跨段赋值链（$x_1 \to x_2 \to \dots \to x_k$） | 跨远距离保持中间状态并顺序链接 | 长度翻倍时准确率呈断崖式下跌 |
| **L4 · 全局频率与聚合** | 全文高频词统计、跨文档对比排序 | 覆盖全窗口无遗漏扫描，无法靠局部偷看 | 仅统计首尾片段，漏掉中段计数 |
| **L5 · 状态演化与冲突裁决** | 追踪长对话或代码库多次覆盖修改 | 识别时间先后与最新生效状态 | 被旧版本锚定，或混淆冲突来源 |

RULER 的系统实测表明，许多标称支持 $32\text{k}$ 至 $128\text{k}$ 窗口的模型在单针检索上接近满分，一旦切换到多跳追踪或全局词频聚合任务，准确率会在远低于标称上限的长度上大幅滑落 [2]。因此长上下文评测必须分任务级别汇报，绝不能把 L1 的全绿热力图当成 L3–L5 的能力担保。

---

## 位置衰减矩阵

### 中间迷失效应

在多文档问答与长键值检索实验中，模型对不同深度证据的利用并不均匀：**当关键证据位于上下文开头（首因效应）或结尾（近因效应）时准确率最高，一旦移入上下文中段，性能往往明显塌陷，形成典型的 U 型衰减曲线——即「中间迷失（Lost in the Middle）」现象**[5]。

实际曲线形状会随模型架构与训练配比变化：部分模型经特定长文微调后，尾部衰减可能反而比中段更剧烈。要严格隔离位置效应，实验必须保持总词元长度、背景干扰文档集合与问题措辞完全不变，**只轮换目标证据在序列中的相对位置 $p$**；如果移动位置时连带改变了相邻段落的语义连贯性或文档分隔符，测出的差异就会混入内容难度噪声。此外，还应交换相互支持与相互反驳段落的前后顺序，检查模型是否机械偏信最后出现的陈述。

### 长度位置矩阵

一份可复核的长上下文评测至少需要覆盖**长度 $\times$ 位置**二维矩阵：横轴按实际分词器产生的真实词元数（绝不用字符数粗估替代）覆盖训练长度内外多个档位（如 $4\text{k}, 16\text{k}, 64\text{k}, 128\text{k}$），纵轴覆盖开头、中段与结尾多个相对深度（如 $10\%, 30\%, 50\%, 70\%, 90\%$）。每个单元格必须使用多组互不重复的随机内容、模板与干扰项，防止模型背诵固定提示句式。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 320" role="img" aria-labelledby="lc-t-heat lc-d-heat">
			<title id="lc-t-heat">长上下文长度与位置二维衰减热力图及 U 型曲线示意</title>
			<desc id="lc-d-heat">左侧为 4 档上下文长度乘以 5 档证据相对位置的定性准确率热力矩阵，4k 与 16k 保持全段高位，64k 与 128k 在中段 30% 至 70% 位置明显转为警告与失效色块；右侧同步绘制 4k、32k 与 128k 三条位置准确率曲线并叠加 85% 达标阈值横线，直观展示 128k 中段远低于可用阈值而首尾仍接近高位的 U 型衰减特征。</desc>
			<rect class="zone" x="18" y="16" width="446" height="288" rx="10"/>
			<text class="t-kicker t-ctx" x="36" y="38">01 · LENGTH × POSITION · 多跳任务定性热力矩阵</text>
			<text class="t-xs t-mono t-m" x="128" y="66" text-anchor="middle">10%</text>
			<text class="t-xs t-mono t-m" x="196" y="66" text-anchor="middle">30%</text>
			<text class="t-xs t-mono t-m" x="264" y="66" text-anchor="middle">50%</text>
			<text class="t-xs t-mono t-m" x="332" y="66" text-anchor="middle">70%</text>
			<text class="t-xs t-mono t-m" x="400" y="66" text-anchor="middle">90%</text>
			<text class="t-xs t-mono t-b t-ink" x="82" y="98" text-anchor="end">4k</text>
			<rect class="r-ok" x="98" y="76" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok t-b" x="128" y="98" text-anchor="middle">97%</text>
			<rect class="r-ok" x="166" y="76" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok t-b" x="196" y="98" text-anchor="middle">95%</text>
			<rect class="r-ok" x="234" y="76" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok t-b" x="264" y="98" text-anchor="middle">94%</text>
			<rect class="r-ok" x="302" y="76" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok t-b" x="332" y="98" text-anchor="middle">95%</text>
			<rect class="r-ok" x="370" y="76" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok t-b" x="400" y="98" text-anchor="middle">98%</text>
			<text class="t-xs t-mono t-b t-ink" x="82" y="142" text-anchor="end">16k</text>
			<rect class="r-ok" x="98" y="120" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok t-b" x="128" y="142" text-anchor="middle">94%</text>
			<rect class="r-ok" x="166" y="120" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok" x="196" y="142" text-anchor="middle">89%</text>
			<rect class="r-ctx" x="234" y="120" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ctx t-sb" x="264" y="142" text-anchor="middle">86%</text>
			<rect class="r-ok" x="302" y="120" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok" x="332" y="142" text-anchor="middle">89%</text>
			<rect class="r-ok" x="370" y="120" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok t-b" x="400" y="142" text-anchor="middle">95%</text>
			<text class="t-xs t-mono t-b t-ink" x="82" y="186" text-anchor="end">64k</text>
			<rect class="r-ctx" x="98" y="164" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ctx t-sb" x="128" y="186" text-anchor="middle">88%</text>
			<rect class="r-wn" x="166" y="164" width="60" height="34" rx="4"/><text class="t-xs t-mono t-wn t-sb" x="196" y="186" text-anchor="middle">76%</text>
			<rect class="r-bd-soft" x="234" y="164" width="60" height="34" rx="4"/><text class="t-xs t-mono t-bd t-b" x="264" y="186" text-anchor="middle">68%</text>
			<rect class="r-wn" x="302" y="164" width="60" height="34" rx="4"/><text class="t-xs t-mono t-wn t-sb" x="332" y="186" text-anchor="middle">74%</text>
			<rect class="r-ok" x="370" y="164" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ok t-b" x="400" y="186" text-anchor="middle">90%</text>
			<text class="t-xs t-mono t-b t-ink" x="82" y="230" text-anchor="end">128k</text>
			<rect class="r-wn" x="98" y="208" width="60" height="34" rx="4"/><text class="t-xs t-mono t-wn t-sb" x="128" y="230" text-anchor="middle">79%</text>
			<rect class="r-bd" x="166" y="208" width="60" height="34" rx="4"/><text class="t-xs t-mono t-bd t-b" x="196" y="230" text-anchor="middle">58%</text>
			<rect class="r-bd" x="234" y="208" width="60" height="34" rx="4"/><text class="t-xs t-mono t-bd t-b" x="264" y="230" text-anchor="middle">49%</text>
			<rect class="r-bd" x="302" y="208" width="60" height="34" rx="4"/><text class="t-xs t-mono t-bd t-b" x="332" y="230" text-anchor="middle">55%</text>
			<rect class="r-ctx" x="370" y="208" width="60" height="34" rx="4"/><text class="t-xs t-mono t-ctx t-sb" x="400" y="230" text-anchor="middle">83%</text>
			<text class="t-xs t-m" x="264" y="268" text-anchor="middle">关键证据相对位置 p（从首部到尾部）</text>
			<text class="t-xs t-m" x="264" y="286" text-anchor="middle">定性示意：首尾维持高位，中段随长度拉长率先塌陷</text>
			<rect class="zone" x="484" y="16" width="398" height="288" rx="10"/>
			<text class="t-kicker t-bd" x="502" y="38">02 · U-SHAPED DECAY · 位置衰减与阈值线</text>
			<line class="ln-soft" x1="538" y1="242" x2="854" y2="242"/>
			<line class="ln-soft" x1="538" y1="64" x2="538" y2="242"/>
			<text class="t-xs t-mono t-m" x="530" y="68" text-anchor="end">100%</text>
			<text class="t-xs t-mono t-m" x="530" y="156" text-anchor="end">70%</text>
			<text class="t-xs t-mono t-m" x="530" y="246" text-anchor="end">40%</text>
			<line class="ln-wn dash" x1="538" y1="108" x2="854" y2="108"/>
			<text class="t-xs t-wn t-sb" x="850" y="102" text-anchor="end">任务阈值 γ = 85%</text>
			<path class="ln-ok" d="M558 72 C620 79 756 80 834 70"/>
			<text class="t-xs t-ok t-b" x="838" y="72">4k</text>
			<path class="ln-ctx" d="M558 96 C628 148 752 152 834 90"/>
			<text class="t-xs t-ctx t-b" x="838" y="92">64k</text>
			<path class="ln-bd" d="M558 124 C636 224 748 228 834 114"/>
			<text class="t-xs t-bd t-b" x="838" y="120">128k</text>
			<circle class="f-bd" cx="696" cy="214" r="4.5"/>
			<text class="t-xs t-bd t-sb" x="696" y="232" text-anchor="middle">中段盲区（49%）</text>
			<text class="t-xs t-mono t-m" x="558" y="262" text-anchor="middle">10%</text>
			<text class="t-xs t-mono t-m" x="696" y="262" text-anchor="middle">50%</text>
			<text class="t-xs t-mono t-m" x="834" y="262" text-anchor="middle">90%</text>
			<text class="t-xs t-m" x="696" y="284" text-anchor="middle">有效上下文长度须保证全位置高于 γ</text>
		</svg>
	</div>
	<figcaption>定性示意：左侧长度×位置矩阵与右侧 U 型衰减曲线共同刻画「中间迷失」效应；当 64k 与 128k 中段跌破任务阈值 γ 时，实际可用长度远小于标称窗口。</figcaption>
</figure>

---

## 有效长度与成本

在工程选型中，真正可交付的指标不是模型配置文件里写的 `max_position_embeddings`，而是**有效上下文长度（Effective / Usable Context Length）**[2]。为每类目标任务 $\kappa \in \mathcal{K}$ 预先设定最低可接受准确率阈值 $\gamma_\kappa$，在已测试的离散长度网格 $\mathcal{L}_{\text{test}}$ 与位置集合 $\mathcal{P}$ 上，有效上下文长度定义为：

$$
L_{\text{usable}} = \max\!\left\{ L \in \mathcal{L}_{\text{test}} : \forall L' \le L,\; \forall p \in \mathcal{P},\; \forall \kappa \in \mathcal{K},\; S(L', p, \kappa) \ge \gamma_\kappa \right\}
$$

该定义包含两条硬约束：其一，**要求全位置、全任务同时达标**，不能拿 $90\%$ 位置的单针高分去掩盖 $50\%$ 位置的多跳塌陷；其二，**要求从短到长连续达标**（$\forall L' \le L$），防止把某个偶然过线的孤立长点包装成「稳定支持长度」。若网格中没有任何长度满足约束，则应如实报告未达标。

沿用上图矩阵并设多跳任务阈值 $\gamma = 85\%$：尽管模型标称窗口为 $128\text{k}$，但 $64\text{k}$ 在中段 $50\%$ 处已跌至 $68\% < 85\%$，只有 $4\text{k}$ 与 $16\text{k}$ 在所有五个位置上均高于 $85\%$，因此该模型在此任务上的**有效上下文长度仅为 $16\text{k}$**，只有标称窗口的八分之一。

**计算与显存成本同样属于能力边界本身。** 即使模型在 $128\text{k}$ 上勉强维持质量，每个长度档位也必须同步报告五项系统代价：

- **预填充延迟（Prefill Latency / TTFT）**：标准全注意力随长度呈二次增长 $O(L^2)$，超长输入的首字响应时间可能飙升至数十秒；
- **逐词元解码延迟（Decode TPOT）**：每生成一个新词元都需扫描全量历史键值缓存（KV Cache），受显存带宽瓶颈约束呈线性增长 $O(L)$；
- **峰值显存与 KV Cache 占用**：随上下文长度与并发批大小线性膨胀，直接压缩单卡并发度；
- **输入计费与缓存命中率**：长前缀每次未命中缓存的重复全价输入成本；
- **相对短上下文的质量留存率**：扩长后短窗口内的原有能力是否出现回退。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 282" role="img" aria-labelledby="lc-t-cost lc-d-cost">
			<title id="lc-t-cost">有效上下文长度截断线与全量塞窗和检索裁剪的成本边界对比</title>
			<desc id="lc-d-cost">左侧折线图横轴为上下文长度 4k 至 128k，两条曲线分别代表多跳整合准确率下降与 KV 显存及首字延迟上升，竖虚线标出有效上下文长度 16k 截断位，右侧区域标记为低质量高开销的无效超长区；右侧对比卡直出两种工程策略在同一 128k 语料上的取舍——全量塞窗面临高延迟与中段衰减，先检索裁剪至 Top-K 再送入短窗则留在高效可用区内。</desc>
			<rect class="zone" x="20" y="16" width="528" height="250" rx="10"/>
			<text class="t-kicker t-model" x="38" y="38">01 · EFFECTIVE LENGTH VS COST · 质量跌破阈值与开销陡升</text>
			<line class="ln-soft" x1="74" y1="216" x2="520" y2="216"/>
			<line class="ln-soft" x1="74" y1="60" x2="74" y2="216"/>
			<rect class="r-ok" x="74" y="60" width="150" height="156" opacity="0.18"/>
			<rect class="r-bd-soft" x="224" y="60" width="296" height="156" opacity="0.22"/>
			<line class="ln-ok dash" x1="224" y1="54" x2="224" y2="222"/>
			<text class="t-xs t-ok t-b" x="149" y="76" text-anchor="middle">有效可用区</text>
			<text class="t-xs t-bd t-b" x="372" y="76" text-anchor="middle">质量塌陷 + 高成本区（标称但低效）</text>
			<line class="ln-wn dash" x1="74" y1="104" x2="520" y2="104"/>
			<text class="t-xs t-wn" x="82" y="98">阈值 γ</text>
			<path class="ln-ctx" d="M84 74 L164 84 L224 104 L348 156 L504 198"/>
			<text class="t-xs t-ctx t-b" x="504" y="190" text-anchor="end">多跳中段准确率</text>
			<path class="ln-exec" d="M84 208 L164 202 L224 192 L348 148 L504 70"/>
			<text class="t-xs t-exec t-b" x="504" y="66" text-anchor="end">Prefill / KV 开销</text>
			<text class="t-xs t-mono t-m" x="84" y="236" text-anchor="middle">4k</text>
			<text class="t-xs t-mono t-b t-ok" x="224" y="236" text-anchor="middle">16k (L_usable)</text>
			<text class="t-xs t-mono t-m" x="348" y="236" text-anchor="middle">64k</text>
			<text class="t-xs t-mono t-m" x="504" y="236" text-anchor="middle">128k (标称)</text>
			<rect class="zone" x="568" y="16" width="292" height="250" rx="10"/>
			<text class="t-kicker t-exec" x="586" y="38">02 · SYSTEM TRADEOFF · 工程选型对照</text>
			<rect class="r-bd-soft" x="586" y="56" width="256" height="86" rx="8"/>
			<text class="t-xs t-b t-bd" x="602" y="78">全量塞入 128k 窗口</text>
			<text class="t-xs t-m" x="602" y="98">· 承受高 TTFT 与大 KV 显存占用</text>
			<text class="t-xs t-m" x="602" y="116">· 中段噪音稀释注意力，准确度反降</text>
			<text class="t-xs t-m" x="602" y="134">· 仅适合必须全篇扫描的全局汇总</text>
			<rect class="r-ok" x="586" y="160" width="256" height="88" rx="8"/>
			<text class="t-xs t-b t-ok" x="602" y="182">检索 / 分块压缩至有效区内</text>
			<text class="t-xs t-m" x="602" y="202">· 将关键片段压回 4k–16k 高置信段</text>
			<text class="t-xs t-m" x="602" y="220">· 显著压低延迟、费用与位置衰减</text>
			<text class="t-xs t-m" x="602" y="238">· 须同步核验上游召回是否漏证据</text>
		</svg>
	</div>
	<figcaption>定性示意：标称窗口之内往往存在质量跌破阈值、开销却陡峭爬升的低效区间；当检索或分块能把有效证据压回高置信短窗时，不应盲目全量塞窗。</figcaption>
</figure>

---

## 反事实对照规范

长上下文得分很容易被模型的参数记忆或表面格式线索「作弊」抬高，因此完整实验必须包含四组反事实对照：

1. **无上下文基线**：去掉长文档直接提问。如果无上下文与给全长文档的得分接近，说明模型靠预训练参数记忆答对，不能作为长上下文利用的证据；
2. **打乱与冲突证据对照**：将正确证据替换为虚构的新值，或加入两条时间先后不同的冲突陈述，检验模型是否真正依据当前输入覆盖参数先验；
3. **全文塞窗 vs 检索增强对照**：在同一预算与同一基础模型下，比较「全文直接输入」与「检索 Top-K 片段输入」的质量与延迟，验证扩窗相对检索的净收益；
4. **短上下文回归检查**：经过位置编码插值或长文继续预训练后，必须重新评测 $2\text{k}\text{–}4\text{k}$ 短任务，确认没有以牺牲基础推理质量为代价换取窗口长度。

比较不同长上下文配置时，应严格固定提示词模板、输出长度上限、批大小与底层注意力算子。如果扩长同时换了量化精度或推理引擎，测得的延迟变化就无法归因。最终报告须以长度曲线、位置矩阵和样本级置信区间呈现，并标明有效上下文长度 $L_{\text{usable}}$ 所依赖的具体任务集与阈值 $\gamma_\kappa$。

---

## 参考文献

- [1] [Mohtashami & Jaggi (2023)：Landmark Attention: Random-Access Infinite Context Length for Transformers](https://arxiv.org/abs/2305.16300)：引入口令检索（Passkey Retrieval）作为长距离精确寻址的最小验证探针。
- [2] [Hsieh et al. (2024)：RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)：构建超越单针检索的多跳追踪与全局聚合基准，系统揭示有效上下文长度远小于标称窗口。
- [3] [Kuratov et al. (2024)：BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack](https://arxiv.org/abs/2406.10149)：将多步推理事实分散埋入超长背景文本，评测长距离跨段推理的衰减边界。
- [4] [Bai et al. (2024)：LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding](https://arxiv.org/abs/2308.14508)：涵盖单文档问答、多文档推理、摘要与代码补全的双语长上下文综合评测基准。
- [5] [Liu et al. (2024)：Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)：通过控制长度与内容只轮换证据位置，系统刻画语言模型对中段信息利用衰减的 U 型曲线。
