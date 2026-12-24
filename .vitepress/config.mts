import { existsSync, readdirSync } from 'node:fs'
import path from 'node:path'
import { defineConfig, type DefaultTheme } from 'vitepress'
import texmath from 'markdown-it-texmath'
import katex from 'katex'
import { withMermaid } from 'vitepress-plugin-mermaid'
import { installCodexMarkdown } from './markdown/codex-markdown'
import { csThemeInlineScript } from './theme/theme-registry'

const repoName = 'computer-science'

const sectionMeta = [
	{ key: 'ai', text: 'AI', link: '/ai/model/foundations/math-notation' },
	{ key: 'fundamentals', text: '基础', link: '/fundamentals/README' },
	{ key: 'language', text: '语言', link: '/language/golang/README' },
	{ key: 'middleware', text: '中间件', link: '/middleware/redis/redis' },
	{ key: 'distributed', text: '分布式', link: '/distributed/theory' },
	{ key: 'system_design', text: '系统设计', link: '/system_design/README' },
	{ key: 'design_patterns', text: '设计模式', link: '/design_patterns/CreationalPatterns' }
] as const

function shouldIgnoreFile(relativeDir: string, fileName: string) {
	if (fileName === 'AGENTS.md') {
		return true
	}

	return relativeDir === '' && (fileName === 'README.md' || fileName === 'CONTRIBUTING.md')
}

function sortEntries(left: string, right: string) {
	const leftIsDir = existsSync(path.join(process.cwd(), left)) && !path.extname(left)
	const rightIsDir = existsSync(path.join(process.cwd(), right)) && !path.extname(right)

	if (leftIsDir !== rightIsDir) {
		return leftIsDir ? -1 : 1
	}

	return left.localeCompare(right, 'zh-CN')
}

function formatText(name: string) {
	return name
		.replace(/\.md$/i, '')
		.replace(/[-_]/g, ' ')
}

function normalizeLink(relativePath: string) {
	const normalized = relativePath.split(path.sep).join('/')
	const withoutExtension = normalized.replace(/\.md$/i, '')

	if (withoutExtension === 'index') {
		return '/'
	}

	if (withoutExtension.endsWith('/index')) {
		return `/${withoutExtension.replace(/\/(README|index)$/i, '')}/`
	}

	return `/${withoutExtension}`
}

function buildItems(relativeDir: string, depth = 0): DefaultTheme.SidebarItem[] {
	const absoluteDir = path.join(process.cwd(), relativeDir)
	const entries = readdirSync(absoluteDir, { withFileTypes: true })
		.filter((entry) => !entry.name.startsWith('.'))
		.filter((entry) => {
			if (entry.isDirectory()) {
				return true
			}

			return entry.name.endsWith('.md') && !shouldIgnoreFile(relativeDir, entry.name)
		})
		.sort((left, right) => sortEntries(path.join(relativeDir, left.name), path.join(relativeDir, right.name)))

	const items: DefaultTheme.SidebarItem[] = []

	for (const entry of entries) {
		const nextRelativePath = path.join(relativeDir, entry.name)

		if (entry.isDirectory()) {
			const children = buildItems(nextRelativePath, depth + 1)

			if (children.length > 0) {
				items.push({
					text: formatText(entry.name),
					collapsed: depth >= 1,
					items: children
				})
			}

			continue
		}

		items.push({
			text: formatText(entry.name),
			link: normalizeLink(nextRelativePath)
		})
	}

	return items
}

function installBracketMathBlock(md: {
	core: {
		ruler: {
			before: (
				beforeName: string,
				ruleName: string,
				rule: (state: { src: string }) => void
			) => void
		}
	}
}) {
	md.core.ruler.before('normalize', 'normalize_bracket_math_block', (state) => {
		const lines = state.src.split('\n')
		const normalized: string[] = []
		let inFence = false

		for (let index = 0; index < lines.length; index += 1) {
			const line = lines[index]
			const trimmed = line.trim()

			if (/^(```|~~~)/.test(trimmed)) {
				inFence = !inFence
				normalized.push(line)
				continue
			}

			if (!inFence && trimmed === '\\[') {
				const formulaLines: string[] = []
				let cursor = index + 1

				while (cursor < lines.length && lines[cursor].trim() !== '\\]') {
					formulaLines.push(lines[cursor])
					cursor += 1
				}

				if (cursor < lines.length) {
					const formula = formulaLines.join(' ').trim()
					let previousIndex = normalized.length - 1

					while (previousIndex >= 0 && normalized[previousIndex].trim() === '') {
						previousIndex -= 1
					}

					const previousLine = previousIndex >= 0 ? normalized[previousIndex] : ''
					const isListContext = /^\s*(?:[-+*]|\d+\.)\s+/.test(previousLine)

					if (isListContext) {
						normalized[previousIndex] = `${previousLine} $${formula}$`
					} else {
						normalized.push('$$')
						normalized.push(...formulaLines)
						normalized.push('$$')
					}

					index = cursor
					continue
				}
			}

			normalized.push(line)
		}

		state.src = normalized.join('\n')
	})
}

type AiLayer = 'model' | 'infra' | 'agent'

function buildAiSidebar(activeLayer: AiLayer): DefaultTheme.SidebarItem[] {
	return [
		{
			text: 'Model',
			collapsed: activeLayer !== 'model',
			items: [
				{
					text: '基础',
					collapsed: true,
					items: [
						{ text: '数学与符号约定', link: '/ai/model/foundations/math-notation' },
						{ text: '学习问题与分类', link: '/ai/model/foundations/learning-problem-map' },
						{ text: '神经网络训练基础', link: '/ai/model/foundations/neural-network-basics' },
						{ text: 'Tensor、形状与内存', link: '/ai/model/foundations/tensor-and-memory' },
						{ text: '数值计算', link: '/ai/model/foundations/numerical-computing' },
						{ text: 'NLP 方法演化', link: '/ai/model/foundations/nlp-history' }
					]
				},
				{
					text: '表示',
					collapsed: true,
					items: [
						{ text: 'Tokenization', link: '/ai/model/representation/tokenization' },
						{ text: 'Embedding', link: '/ai/model/representation/embedding' },
						{ text: 'word2vec', link: '/ai/model/representation/word2vec' },
						{ text: '矩阵分解视角', link: '/ai/model/representation/embedding-matrix-factorization' },
						{ text: '文本嵌入', link: '/ai/model/representation/text-embedding' },
						{ text: '多模态对齐', link: '/ai/model/representation/multimodal-alignment' },
						{ text: '向量检索', link: '/ai/model/representation/vector-retrieval' }
					]
				},
				{
					text: '机制',
					collapsed: true,
					items: [
						{ text: 'Attention', link: '/ai/model/mechanism/attention' },
						{ text: 'Self-Attention', link: '/ai/model/mechanism/self-attention' },
						{ text: 'MHA、MQA、GQA 与 MLA', link: '/ai/model/mechanism/attention-head-sharing' },
						{ text: '位置表示', link: '/ai/model/mechanism/positional-encoding' },
						{ text: 'RoPE', link: '/ai/model/mechanism/rope' },
						{ text: '长上下文位置扩展', link: '/ai/model/mechanism/long-context' },
						{ text: '稀疏注意力', link: '/ai/model/mechanism/sparse-attention' },
						{ text: '归一化、残差与 Dropout', link: '/ai/model/mechanism/normalization-and-residual' },
						{ text: '前馈网络与门控激活', link: '/ai/model/mechanism/feed-forward-and-gating' },
						{ text: 'MoE', link: '/ai/model/mechanism/moe' }
					]
				},
				{
					text: '架构',
					collapsed: true,
					items: [
						{ text: 'N-gram', link: '/ai/model/architecture/n-gram' },
						{ text: 'NPLM', link: '/ai/model/architecture/nplm' },
						{ text: 'RNN', link: '/ai/model/architecture/rnn' },
						{ text: 'LSTM', link: '/ai/model/architecture/lstm' },
						{ text: 'Seq2Seq', link: '/ai/model/architecture/seq2seq' },
						{ text: 'Transformer', link: '/ai/model/architecture/transformer' },
						{ text: 'BERT', link: '/ai/model/architecture/bert' },
						{ text: 'GPT', link: '/ai/model/architecture/gpt' },
						{ text: '状态空间模型', link: '/ai/model/architecture/state-space-model' },
						{ text: '视觉语言模型', link: '/ai/model/architecture/vlm' },
						{ text: '扩散模型与流匹配', link: '/ai/model/architecture/diffusion' }
					]
				},
				{
					text: '训练与对齐',
					collapsed: true,
					items: [
						{ text: '缩放定律与预训练', link: '/ai/model/training/scaling-laws' },
						{ text: '指令微调', link: '/ai/model/training/sft' },
						{ text: 'LoRA 与参数高效微调', link: '/ai/model/training/lora' },
						{ text: '偏好对齐：RLHF、DPO 与 GRPO', link: '/ai/model/training/alignment' },
						{ text: '推理模型与测试期缩放', link: '/ai/model/training/reasoning-and-test-time-scaling' },
						{ text: '知识蒸馏', link: '/ai/model/training/distillation' }
					]
				},
				{
					text: '评估',
					collapsed: true,
					items: [
						{ text: '语言模型评估', link: '/ai/model/evaluation/language-model-evaluation' },
						{ text: '向量表示分析', link: '/ai/model/evaluation/embedding-geometry' },
						{ text: '检索评估', link: '/ai/model/evaluation/retrieval-evaluation' },
						{ text: '生成评估', link: '/ai/model/evaluation/generation-evaluation' },
						{ text: '长上下文评估', link: '/ai/model/evaluation/long-context-evaluation' },
						{ text: '基准污染、校准与可靠性评估', link: '/ai/model/evaluation/benchmark-and-calibration' }
					]
				}
			]
		},
		{
			text: 'Infra',
			collapsed: activeLayer !== 'infra',
			items: [
				{
					text: '骨架与演进',
					collapsed: false,
					items: [
						{ text: '最小 Decoder 与 KV Cache', link: '/ai/infra/mini-transformer-and-kv-cache' },
						{ text: '现代 Decoder 的 Infra 演进', link: '/ai/infra/modern-decoder-evolution' }
					]
				},
				{
					text: '推理系统',
					collapsed: false,
					items: [
						{ text: '推理带宽、量化与分页 KV', link: '/ai/infra/inference-bandwidth-and-kv-paging' },
						{ text: '在线推理调度与引擎架构', link: '/ai/infra/serving-scheduling-and-engines' }
					]
				},
				{
					text: '训练系统',
					collapsed: false,
					items: [
						{ text: '单卡训练显存与 Roofline', link: '/ai/infra/training-memory-and-roofline' },
						{ text: '分布式训练与 5D 并行', link: '/ai/infra/distributed-training-parallelism' }
					]
				},
				{
					text: '硬件与算子',
					collapsed: false,
					items: [
						{ text: 'GPU 执行模型与 Triton 算子', link: '/ai/infra/gpu-and-triton-kernels' }
					]
				}
			]
		},
		{
			text: 'Agent',
			collapsed: activeLayer !== 'agent',
			items: [
				{ text: '执行范式', link: '/ai/agent/paradigms' },
				{ text: '模型调用接口', link: '/ai/agent/model' },
				{ text: 'Prompt 工程', link: '/ai/agent/prompt-engineering' },
				{ text: '工具调用机制', link: '/ai/agent/tool-mechanics' },
				{ text: 'Skills', link: '/ai/agent/skills' },
				{ text: '上下文工程', link: '/ai/agent/context-engineering' },
				{ text: '上下文压缩', link: '/ai/agent/compression' },
				{ text: '记忆系统', link: '/ai/agent/memory' },
				{ text: '领域知识库', link: '/ai/agent/knowledge' },
				{ text: '扩展机制', link: '/ai/agent/extensions' },
				{ text: '工程接入', link: '/ai/agent/integration' }
			]
		}
	]
}

const sidebar: DefaultTheme.SidebarMulti = {
	'/ai/model/': buildAiSidebar('model'),
	'/ai/infra/': buildAiSidebar('infra'),
	'/ai/agent/': buildAiSidebar('agent'),
	...Object.fromEntries(
		sectionMeta
			.filter(({ key }) => key !== 'ai')
			.map(({ key }) => [`/${key}/`, buildItems(key)])
	)
}

const navItems: DefaultTheme.NavItem[] = [
	{
		text: 'AI',
		activeMatch: '^/ai/',
		items: [
			{ text: 'Model', link: '/ai/model/foundations/math-notation' },
			{ text: 'Infra', link: '/ai/infra/mini-transformer-and-kv-cache' },
			{ text: 'Agent', link: '/ai/agent/paradigms' }
		]
	},
	{
		text: '基础',
		activeMatch: '^/fundamentals/',
		items: [
			{ text: '操作系统', link: '/fundamentals/os/memory_layout' },
			{ text: '计算机网络', link: '/fundamentals/network/network' },
			{ text: '编译原理', link: '/fundamentals/compiler/classic-pipeline' },
			{ text: '数据结构', link: '/fundamentals/data_structures/bloom_filter' },
			{ text: '算法', link: '/fundamentals/algorithms/topk' }
		]
	},
	{
		text: '语言',
		activeMatch: '^/language/',
		items: [
			{ text: '运行时', link: '/language/golang/runtime/gmp' },
			{ text: '类型系统', link: '/language/golang/type/base' },
			{ text: '控制流', link: '/language/golang/control_flow/select' },
			{ text: '标准库', link: '/language/golang/package/context' }
		]
	},
	{
		text: '中间件',
		activeMatch: '^/middleware/',
		items: [
			{ text: 'Redis', link: '/middleware/redis/redis' },
			{ text: 'MySQL', link: '/middleware/mysql/mysql' },
			{ text: '消息队列', link: '/middleware/mq/mq' },
			{ text: 'MongoDB', link: '/middleware/mongodb' },
			{ text: 'ZooKeeper', link: '/middleware/zookeeper' }
		]
	},
	{
		text: '分布式',
		activeMatch: '^/distributed/',
		items: [
			{ text: '理论基础', link: '/distributed/theory' },
			{ text: '一致性协议', link: '/distributed/protocol' },
			{ text: '分布式锁', link: '/distributed/lock' },
			{ text: '数据分片', link: '/distributed/data_sharding' },
			{ text: '分布式 ID', link: '/distributed/id' },
			{ text: '分布式调度', link: '/distributed/scheduler' }
		]
	},
	{
		text: '系统设计',
		activeMatch: '^/system_design/',
		items: [
			{ text: '学习路线', link: '/system_design/learning_map' },
			{ text: '基础架构', link: '/system_design/base/TOPICS' },
			{ text: '核心组件', link: '/system_design/components/cache_component/cache_component' },
			{ text: '业务场景', link: '/system_design/scenarios/TOPICS' },
			{ text: '工程治理', link: '/system_design/governance/TOPICS' }
		]
	},
	{
		text: '设计模式',
		link: '/design_patterns/CreationalPatterns',
		activeMatch: '^/design_patterns/'
	}
]

export default withMermaid(
	defineConfig({
		lang: 'zh-CN',
		title: 'Computer Science',
		description: '计算机科学知识库',
		base: `/${repoName}/`,
		lastUpdated: true,
		cleanUrls: true,
		// 首屏同步写入 data-cs-theme，避免默认主题先绘制一帧再切换造成闪烁
		head: [['script', {}, csThemeInlineScript]],
		srcExclude: [
			'**/AGENTS.md',
			// 面向贡献者的工程文档，与 CONTRIBUTING.md 同类，不作为站点页面构建
			'docs/**',
			// 独立可运行的实验代码目录，保留同仓维护但不纳入文档站点构建
			'ai/infra/labs/**'
		],
		ignoreDeadLinks: [
			/^https?:\/\//
		],
		markdown: {
			languages: ['proto'],
			languageAlias: {
				thrift: 'proto'
			},
			lineNumbers: true,
			config(md) {
				installBracketMathBlock(md)
				installCodexMarkdown(md)

				md.use(texmath, {
					engine: katex,
					delimiters: ['brackets', 'dollars', 'beg_end'],
					katexOptions: {
						output: 'html',
						throwOnError: false,
						strict: 'ignore'
					}
				})
			}
		},
		vue: {
			template: {
				compilerOptions: {
					isCustomElement: (tag) => tag === 'eq' || tag === 'eqn'
				}
			}
		},
		themeConfig: {
			nav: navItems,
			sidebar,
			search: {
				provider: 'local',
				options: {
					translations: {
						button: {
							buttonText: '搜索',
							buttonAriaLabel: '搜索文档'
						},
						modal: {
							displayDetails: '显示详情',
							resetButtonTitle: '清除搜索条件',
							backButtonTitle: '返回',
							noResultsText: '没有找到相关结果',
							footer: {
								selectText: '选择',
								navigateText: '切换',
								closeText: '关闭'
							}
						}
					}
				}
			},
			outline: {
				level: [2, 3],
				label: '本页目录'
			},
			docFooter: {
				prev: '上一页',
				next: '下一页'
			},
			returnToTopLabel: '回到顶部',
			sidebarMenuLabel: '导航',
			darkModeSwitchLabel: '主题',
			lightModeSwitchTitle: '切换到浅色模式',
			darkModeSwitchTitle: '切换到深色模式'
		},
		mermaid: {
			flowchart: {
				useMaxWidth: true,
				htmlLabels: true,
				curve: 'linear'
			},
			sequence: {
				useMaxWidth: true
			}
		}
	})
)
