<script setup lang="ts">
import { computed, ref, useId } from "vue"
import { withBase } from "vitepress"

const selected = ref(0)
const id = useId()
const layers = [
	{
		name: "Model",
		label: "表示 · 机制 · 架构 · 评估",
		question: "原始对象怎样进入计算，机制如何组合成完整模型，能力如何被可靠验证？",
		index: "/ai/model/",
		paths: [
			["基础（数学与训练闭环）", "/ai/model/foundations/", "符号约定、梯度更新、Tensor 内存与数值稳定性"],
			["表示（分词与向量空间）", "/ai/model/representation/", "Tokenization、Embedding、多模态对齐与向量检索"],
			["机制（注意力与参数组织）", "/ai/model/mechanism/", "Attention、RoPE、长上下文、Norm/FFN、MoE 与 LoRA"],
			["架构（序列模型演进）", "/ai/model/architecture/", "N-gram、RNN、Seq2Seq、Transformer、BERT/GPT 与 SSM"],
			["评估（证据与口径边界）", "/ai/model/evaluation/", "语言概率、表示几何、检索、生成与长上下文评测"]
		],
		check: "能从输入表示一路追踪到前向输出、梯度更新与评测边界，区分原论文定义与工程变体。"
	},
	{
		name: "Infra",
		label: "显存 · 带宽 · 并行 · 算子",
		question: "算力、显存带宽与跨卡通信三笔账怎么算清，如何把模型变成高吞吐系统？",
		index: "/ai/infra/mini-transformer-and-kv-cache",
		paths: [
			["最小 Decoder 与 KV Cache", "/ai/infra/mini-transformer-and-kv-cache", "张量流转、因果不变性与增量缓存"],
			["单卡训练显存与 Roofline", "/ai/infra/training-memory-and-roofline", "显存四块账、混合精度、重算与 FlashAttention"],
			["推理带宽、量化与分页 KV", "/ai/infra/inference-bandwidth-and-kv-paging", "Prefill/Decode 分裂、低比特量化与 PagedAttention"],
			["在线推理调度与引擎架构", "/ai/infra/serving-scheduling-and-engines", "连续批处理、Chunked Prefill、PD 分离与投机采样"],
			["分布式训练与 5D 并行", "/ai/infra/distributed-training-parallelism", "Collective、ZeRO/FSDP、TP/PP/CP/EP 与 RL 协同"],
			["GPU 执行模型与 Triton 算子", "/ai/infra/gpu-and-triton-kernels", "存储层级、算子融合与块级编程"]
		],
		check: "能手算显存与带宽账，并用真实实验与 Profiler 证据验证系统优化收益。"
	},
	{
		name: "Agent",
		label: "范式 · 上下文 · 工具 · 工程接入",
		question: "如何围绕无状态模型构建上下文供给、工具执行与权限管控闭环？",
		index: "/ai/agent/paradigms",
		paths: [
			["执行范式", "/ai/agent/paradigms", "单次生成、多轮、工具调用、工作流、自主 Agent 与多 Agent 协作"],
			["模型调用接口", "/ai/agent/model", "请求结构、响应分流、流式解析、状态续接与延迟成本边界"],
			["Prompt 与上下文工程", "/ai/agent/context-engineering", "指令组织、上下文筛选、压缩、记忆与领域知识库"],
			["工具、Skills 与扩展机制", "/ai/agent/tool-mechanics", "工具调用、渐进式技能加载与扩展治理"],
			["工程接入", "/ai/agent/integration", "运行时集成、权限审批边界与失败兜底"]
		],
		check: "能划分模型与宿主程序的职责边界，用外部状态验收完成并在无权限或失败时安全中止。"
	}
] as const
const current = computed(() => layers[selected.value])
</script>
<template>
	<section class="learning-map" :aria-labelledby="`${id}-title`">
		<header>
			<span>AI · 三层知识导航</span>
			<h2 :id="`${id}-title`">按 Model / Infra / Agent 三层建立全局视角</h2>
			<p>先选定抽象层级，再沿该层主干路径深入；各层通过清晰接口衔接，互不混淆职责。</p>
		</header>
		<div class="learning-map__tabs" role="group" aria-label="选择 AI 抽象层级">
			<button
				v-for="(layer, i) in layers"
				:key="layer.name"
				type="button"
				:aria-pressed="selected === i"
				:aria-controls="`${id}-content`"
				@click="selected = i"
			>
				<span class="learning-map__tab-num">{{ String(i + 1).padStart(2, "0") }}</span>
				<strong>{{ layer.name }}</strong>
			</button>
		</div>
		<div :id="`${id}-content`" class="learning-map__content">
			<p class="learning-map__label">{{ current.label }}</p>
			<h3>{{ current.question }}</h3>
			<ol>
				<li v-for="([name, href, question], i) in current.paths" :key="href">
					<span>{{ i + 1 }}</span>
					<div>
						<a :href="withBase(href)">{{ name }}</a>
						<p>{{ question }}</p>
					</div>
				</li>
			</ol>
			<p class="learning-map__check"><strong>读完应能：</strong>{{ current.check }}</p>
			<a :href="withBase(current.index)" class="learning-map__all">进入 {{ current.name }} 层入口 →</a>
		</div>
	</section>
</template>
<style scoped>
.learning-map { margin: 1.5rem 0 2rem; border: 1px solid var(--cs-color-border); border-radius: var(--cs-radius-md); background: var(--cs-color-bg); overflow: hidden; }
.learning-map header { padding: 1.4rem; background: var(--cs-color-bg-soft); }
.learning-map header > span, .learning-map__label { font-size: var(--cs-text-xs); letter-spacing: .04em; color: var(--cs-color-brand); }
.learning-map header h2 { margin: .45rem 0; padding: 0; border: 0; font-size: 1.35rem; line-height: 1.5; }
.learning-map header p { margin: .4rem 0 0; color: var(--cs-color-text-muted); font-size: var(--cs-text-md); }
.learning-map__tabs { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); border-block: 1px solid var(--cs-color-border); }
.learning-map__tabs button { display: flex; align-items: baseline; justify-content: center; gap: .4rem; min-height: 54px; padding: .6rem .75rem; font-size: var(--cs-text-sm); cursor: pointer; border: 0; border-bottom: 2px solid transparent; background: transparent; color: var(--cs-color-text-muted); transition: var(--cs-transition-colors); }
.learning-map__tabs button:hover { background: var(--cs-color-bg-soft); color: var(--cs-color-text); }
.learning-map__tab-num { font-family: var(--cs-font-mono); font-size: var(--cs-text-2xs); color: var(--cs-color-text-subtle); }
.learning-map__tabs button strong { color: var(--cs-color-text); font-weight: var(--cs-font-weight-semibold); }
.learning-map__tabs button[aria-pressed='true'] { border-bottom-color: var(--cs-color-brand); background: var(--cs-color-brand-soft); }
.learning-map__tabs button[aria-pressed='true'] strong,
.learning-map__tabs button[aria-pressed='true'] .learning-map__tab-num { color: var(--cs-color-brand); }
.learning-map button:focus-visible, .learning-map a:focus-visible { outline: 2px solid var(--cs-color-brand); outline-offset: -2px; }
.learning-map__content { padding: 1.25rem 1.4rem; }
.learning-map__label { margin: 0; }
.learning-map__content h3 { margin: .35rem 0 1.2rem; font-size: 1.12rem; }
.learning-map ol { list-style: none; margin: 0; padding: 0; }
.learning-map li { display: flex; gap: var(--cs-space-6); margin: 0; padding: .75rem 0; border-top: 1px solid var(--cs-color-border); }
.learning-map li > span { color: var(--cs-color-text-subtle); font-family: var(--cs-font-mono); }
.learning-map li p { margin: .2rem 0 0; font-size: var(--cs-text-sm); color: var(--cs-color-text-muted); }
.learning-map__check { font-size: var(--cs-text-base); padding-top: .8rem; border-top: 1px solid var(--cs-color-border); }
.learning-map__all { display: inline-block; padding: .5rem 0; font-size: var(--cs-text-md); }
@media (max-width: 640px) {
	.learning-map header, .learning-map__content { padding: 1rem; }
	.learning-map header h2 { font-size: 1.2rem; }
	.learning-map__tabs button { padding: .55rem .4rem; }
}
</style>
