import { defineConfig, type DefaultTheme } from 'vitepress'
import texmath from 'markdown-it-texmath'
import katex from 'katex'
import { installCodexMarkdown } from './markdown/codex-markdown'
import { csThemeInlineScript } from './theme/theme-registry'

const repoName = 'computer-science'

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
					collapsed: true,
					items: [
						{ text: '最小 Decoder 与 KV Cache', link: '/ai/infra/mini-transformer-and-kv-cache' },
						{ text: '现代 Decoder 的 Infra 演进', link: '/ai/infra/modern-decoder-evolution' }
					]
				},
				{
					text: '推理系统',
					collapsed: true,
					items: [
						{ text: '推理带宽、量化与分页 KV', link: '/ai/infra/inference-bandwidth-and-kv-paging' },
						{ text: '在线推理调度与引擎架构', link: '/ai/infra/serving-scheduling-and-engines' }
					]
				},
				{
					text: '训练系统',
					collapsed: true,
					items: [
						{ text: '单卡训练显存与 Roofline', link: '/ai/infra/training-memory-and-roofline' },
						{ text: '分布式训练与 5D 并行', link: '/ai/infra/distributed-training-parallelism' }
					]
				},
				{
					text: '硬件与算子',
					collapsed: true,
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
				{ text: 'Harness 工程', link: '/ai/agent/harness' }
			]
		}
	]
}

const fundamentalsSidebar: DefaultTheme.SidebarItem[] = [
	{
		text: '操作系统',
		collapsed: true,
		items: [
			{ text: '程序的内存布局', link: '/fundamentals/os/memory_layout' },
			{ text: '从进程启动到 main', link: '/fundamentals/os/process_startup_to_main' },
			{ text: '网络 I/O 与零拷贝', link: '/fundamentals/os/network' }
		]
	},
	{
		text: '计算机网络',
		collapsed: true,
		items: [
			{ text: '网络分层模型', link: '/fundamentals/network/network' },
			{ text: 'IP 协议', link: '/fundamentals/network/ip' },
			{ text: 'TCP 协议', link: '/fundamentals/network/tcp' },
			{ text: 'HTTP 与 HTTPS', link: '/fundamentals/network/http' },
			{ text: '消息推送机制', link: '/fundamentals/network/push_message' },
			{ text: 'Thrift RPC', link: '/fundamentals/network/rpc/thrift' }
		]
	},
	{
		text: '编译与链接',
		collapsed: true,
		items: [
			{ text: '编译与链接路线', link: '/fundamentals/compilation' },
			{ text: '经典编译流水线', link: '/fundamentals/compiler/classic-pipeline' },
			{ text: '编译器前端', link: '/fundamentals/compiler/frontend' },
			{ text: '中间表示、优化与后端', link: '/fundamentals/compiler/intermediate-and-backend' },
			{ text: '链接', link: '/fundamentals/compiler/linking' },
			{ text: '虚拟机、JIT 与运行时', link: '/fundamentals/compiler/vm-jit-runtime' },
			{ text: '语言编译运行取舍', link: '/fundamentals/compiler/language-runtime-tradeoffs' }
		]
	},
	{
		text: '形式化方法',
		collapsed: true,
		items: [
			{
				text: '基础',
				collapsed: true,
				items: [
					{ text: '形式化方法概论', link: '/fundamentals/formal-methods/foundations/overview' },
					{ text: '状态迁移系统', link: '/fundamentals/formal-methods/foundations/transition-systems' },
					{ text: '时序逻辑', link: '/fundamentals/formal-methods/foundations/temporal-logic' }
				]
			},
			{
				text: '规约与精化',
				collapsed: true,
				items: [
					{ text: '形式化规约', link: '/fundamentals/formal-methods/specification/formal-specification' },
					{ text: '精化', link: '/fundamentals/formal-methods/specification/refinement' }
				]
			},
			{
				text: '形式化验证',
				collapsed: true,
				items: [
					{ text: '模型检测', link: '/fundamentals/formal-methods/verification/model-checking' }
				]
			}
		]
	},
	{
		text: '数据结构与算法',
		collapsed: true,
		items: [
			{ text: '布隆过滤器', link: '/fundamentals/data_structures/bloom_filter' },
			{ text: 'Trie 前缀树', link: '/fundamentals/data_structures/trie' },
			{ text: 'TopK 问题', link: '/fundamentals/algorithms/topk' },
			{ text: 'Round Robin 调度', link: '/fundamentals/algorithms/round_robin' },
			{ text: '红包拆分算法', link: '/fundamentals/algorithms/red_packet_split' },
			{ text: 'Rete 算法', link: '/fundamentals/algorithms/rete' }
		]
	},
	{
		text: '通用基础',
		collapsed: true,
		items: [
			{ text: '缓存原理与一致性', link: '/fundamentals/cache' },
			{ text: '字符编码', link: '/fundamentals/character_encoding' },
			{ text: '正则表达式', link: '/fundamentals/regular' }
		]
	}
]

const languageSidebar: DefaultTheme.SidebarItem[] = [
	{
		text: '运行时与编译',
		collapsed: true,
		items: [
			{ text: 'GMP 调度模型', link: '/language/golang/runtime/gmp' },
			{ text: '垃圾回收（GC）', link: '/language/golang/runtime/gc' },
			{ text: '编译过程', link: '/language/golang/others/compile' },
			{ text: '函数调用约定', link: '/language/golang/others/function' }
		]
	},
	{
		text: '类型与数据结构',
		collapsed: true,
		items: [
			{ text: '基础类型', link: '/language/golang/type/base' },
			{ text: '数组与切片', link: '/language/golang/type/array & slice' },
			{ text: '字符串', link: '/language/golang/type/string' },
			{ text: '哈希表（Map）', link: '/language/golang/type/map' },
			{ text: 'Channel', link: '/language/golang/type/channel' }
		]
	},
	{
		text: '控制流',
		collapsed: true,
		items: [
			{ text: 'Defer', link: '/language/golang/control_flow/defer' },
			{ text: 'Panic 与 Recover', link: '/language/golang/control_flow/panic & recover' },
			{ text: 'For-Range', link: '/language/golang/control_flow/for-range' },
			{ text: 'Select', link: '/language/golang/control_flow/select' }
		]
	},
	{
		text: '标准库与并发',
		collapsed: true,
		items: [
			{ text: 'Context', link: '/language/golang/package/context' },
			{ text: 'Sync 同步原语', link: '/language/golang/package/sync' }
		]
	}
]

const middlewareSidebar: DefaultTheme.SidebarItem[] = [
	{
		text: 'Redis',
		collapsed: true,
		items: [
			{ text: '概览', link: '/middleware/redis/redis' },
			{ text: '数据结构', link: '/middleware/redis/data_type' },
			{ text: '线程模型', link: '/middleware/redis/thread_model' },
			{ text: '持久化', link: '/middleware/redis/persistence' },
			{ text: '过期与淘汰算法', link: '/middleware/redis/expiration_algorithm' },
			{ text: '主从复制', link: '/middleware/redis/replication' },
			{ text: '哨兵（Sentinel）', link: '/middleware/redis/sentinel' },
			{ text: '集群（Cluster）', link: '/middleware/redis/cluster' }
		]
	},
	{
		text: 'MySQL',
		collapsed: true,
		items: [
			{ text: '执行架构', link: '/middleware/mysql/execution' },
			{ text: '存储引擎', link: '/middleware/mysql/storage' },
			{ text: '索引原理', link: '/middleware/mysql/' },
			{ text: '事务与锁', link: '/middleware/mysql/transaction' },
			{ text: '日志系统', link: '/middleware/mysql/log' },
			{ text: '主从复制', link: '/middleware/mysql/replication' },
			{ text: '分库分表', link: '/middleware/mysql/sharding' }
		]
	},
	{
		text: '消息队列',
		collapsed: true,
		items: [
			{ text: '消息队列概览', link: '/middleware/mq/mq' },
			{ text: 'Kafka', link: '/middleware/mq/kafka' },
			{ text: 'RocketMQ', link: '/middleware/mq/rocketMQ' }
		]
	},
	{
		text: '文档与协调服务',
		collapsed: true,
		items: [
			{ text: 'MongoDB', link: '/middleware/mongodb' },
			{ text: 'ZooKeeper', link: '/middleware/zookeeper' }
		]
	}
]

const distributedSidebar: DefaultTheme.SidebarItem[] = [
	{
		text: '理论与共识',
		collapsed: true,
		items: [
			{ text: '分布式理论', link: '/distributed/theory' },
			{ text: '分布式协议', link: '/distributed/protocol' }
		]
	},
	{
		text: '分布式基础设施',
		collapsed: true,
		items: [
			{ text: '分布式锁', link: '/distributed/lock' },
			{ text: 'Redis 分布式锁', link: '/distributed/lock_redis' },
			{ text: '分布式 ID', link: '/distributed/id' },
			{ text: '数据分片', link: '/distributed/data_sharding' },
			{ text: '分布式调度', link: '/distributed/scheduler' }
		]
	}
]

const systemDesignSidebar: DefaultTheme.SidebarItem[] = [
	{
		text: '方法论',
		collapsed: true,
		items: [
			{ text: '设计可扩展分布式系统的方法论', link: '/system_design/scalable-distributed-systems' }
		]
	},
	{
		text: '通用机制',
		collapsed: true,
		items: [
			{ text: '负载均衡', link: '/system_design/base/high_availability/load_balancing' },
			{ text: '限流', link: '/system_design/base/high_availability/rate_limiting' },
			{ text: '熔断', link: '/system_design/base/high_availability/circuit_breaker' },
			{ text: '降级', link: '/system_design/base/high_availability/degradation' },
			{ text: '幂等性', link: '/system_design/base/idempotence' },
			{ text: '微服务治理', link: '/system_design/base/microservices' },
			{ text: '认证（Authentication）', link: '/system_design/base/security/authentication' },
			{ text: '授权（Authorization）', link: '/system_design/base/security/authorization' }
		]
	},
	{
		text: '核心组件',
		collapsed: true,
		items: [
			{ text: '规则引擎', link: '/system_design/components/rule_engine/rule_engine' },
			{ text: 'Rete 工程化落地', link: '/system_design/components/rule_engine/rete' }
		]
	},
	{
		text: '业务专题',
		collapsed: true,
		items: [
			{ text: '营销系统', link: '/system_design/scenarios/marketing/marketing_system' }
		]
	}
]

const sidebar: DefaultTheme.SidebarMulti = {
	'/ai/model/': buildAiSidebar('model'),
	'/ai/infra/': buildAiSidebar('infra'),
	'/ai/agent/': buildAiSidebar('agent'),
	'/fundamentals/': fundamentalsSidebar,
	'/language/': languageSidebar,
	'/middleware/': middlewareSidebar,
	'/distributed/': distributedSidebar,
	'/system_design/': systemDesignSidebar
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
			{ text: '形式化方法', link: '/fundamentals/formal-methods/foundations/overview' },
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
			{ text: 'MySQL', link: '/middleware/mysql/execution' },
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
			{ text: '方法论', link: '/system_design/scalable-distributed-systems' },
			{ text: '高可用与安全', link: '/system_design/base/high_availability/load_balancing' },
			{ text: '规则引擎', link: '/system_design/components/rule_engine/rule_engine' },
			{ text: '营销系统', link: '/system_design/scenarios/marketing/marketing_system' }
		]
	}
]

export default defineConfig({
		lang: 'zh-CN',
		title: 'Computer Science',
		description: '计算机科学知识库',
		base: `/${repoName}/`,
		lastUpdated: true,
		cleanUrls: true,
		// 首屏同步写入 data-cs-theme，避免默认主题先绘制一帧再切换造成闪烁
		head: [['script', {}, csThemeInlineScript]],
		// 全站正文默认启用与 AI 专题一致的 cs-article 版头与排版框架
		transformPageData(pageData) {
			if (pageData.frontmatter.layout !== 'page' && !pageData.frontmatter.pageClass) {
				pageData.frontmatter.pageClass = 'cs-article'
			}
		},
		srcExclude: [
			'**/AGENTS.md',
			'**/CLAUDE.md',
			// 面向仓库浏览者与贡献者的根说明文件，不作为站点页面构建
			'README.md',
			'CONTRIBUTING.md',
			'docs/**',
			// 独立可运行的实验与示例代码目录，保留同仓维护但不纳入文档站点构建
			'ai/infra/labs/**',
			'system_design/components/rule_engine/src/**'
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
		}
	})
