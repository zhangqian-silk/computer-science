import type MarkdownIt from 'markdown-it'
import type Token from 'markdown-it/lib/token.mjs'

const SKIP_HTML_TAGS = new Set(['svg', 'pre', 'code', 'a', 'script', 'style', 'sup'])
const REF_ITEM_PREFIX = /^\[(\d+)\]\s*/
const CITE_RE = /\[(\d+)\]/g
const CJK_LETTER_RE = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u
const CJK_PUNCT_RE = /[\u3001-\u303F\uFF01-\uFF0F\uFF1A-\uFF20\uFF3B-\uFF40\uFF5B-\uFF60“”‘’]/
const CJK_PATCHED = Symbol('cs_cjk_emphasis_patched')

/**
 * 修正 CommonMark 在中文无空格排版下的 `*` / `**` 定界符判定盲区：
 * 当闭合 `**` 前紧贴全角标点（如 `）`、`”`、`》`）且后紧跟中文字符，
 * 或起始 `**` 前紧贴中文字符且后紧跟标点时，按中文排版习惯允许正常开合。
 * 仅作用于 `*`（0x2A），不影响下划线 `_`、代码块、行内代码与数学公式。
 */
function installCjkFriendlyEmphasis(md: MarkdownIt) {
	const proto = md.inline.State.prototype as typeof md.inline.State.prototype & {
		[CJK_PATCHED]?: boolean
	}
	if (proto[CJK_PATCHED]) return
	proto[CJK_PATCHED] = true

	const origScanDelims = proto.scanDelims
	proto.scanDelims = function (start: number, canSplitWord: boolean) {
		const res = origScanDelims.call(this, start, canSplitWord)
		if (this.src.charCodeAt(start) !== 0x2A) return res

		const posAfter = start + res.length
		const lastCh = start > 0 ? this.src[start - 1] : ' '
		const nextCh = posAfter < this.posMax ? this.src[posAfter] : ' '

		if (!res.can_open && !/\s/.test(nextCh) && (CJK_LETTER_RE.test(lastCh) || CJK_PUNCT_RE.test(nextCh))) {
			res.can_open = true
		}
		if (!res.can_close && !/\s/.test(lastCh) && (CJK_LETTER_RE.test(nextCh) || CJK_PUNCT_RE.test(lastCh))) {
			res.can_close = true
		}
		return res
	}
}

function replaceHtmlBlockCitations(
	html: string,
	definedRefs: Set<string>,
	nextCiteId: (num: string) => string,
): string {
	// 仅替换 HTML 文本节点中的 [N]，严格跳过标签属性及 svg/pre/code/a/sup 子树
	const tagOrText = /(<\/?[a-zA-Z][^>]*>|<!--[\s\S]*?-->)|([^<]+)/g
	const stack: string[] = []

	return html.replace(tagOrText, (segment, tag: string | undefined, text: string | undefined) => {
		if (tag) {
			if (tag.startsWith('<!--') || tag.endsWith('/>')) {
				return tag
			}
			const closeMatch = /^<\/([a-zA-Z0-9-]+)/.exec(tag)
			if (closeMatch) {
				const name = closeMatch[1].toLowerCase()
				for (let i = stack.length - 1; i >= 0; i--) {
					if (stack[i] === name) {
						stack.splice(i, 1)
						break
					}
				}
				return tag
			}
			const openMatch = /^<([a-zA-Z0-9-]+)/.exec(tag)
			if (openMatch) {
				const name = openMatch[1].toLowerCase()
				if (SKIP_HTML_TAGS.has(name)) {
					stack.push(name)
				}
			}
			return tag
		}

		if (!text || stack.length > 0 || !text.includes('[')) {
			return segment
		}

		return text.replace(CITE_RE, (full, num: string) => {
			if (!definedRefs.has(num)) return full
			const citeId = nextCiteId(num)
			return `<sup class="cs-cite" id="${citeId}"><a class="cs-cite__link" href="#ref-${num}" title="查看参考文献 [${num}]">[${num}]</a></sup>`
		})
	})
}

function installCitationLinks(md: MarkdownIt) {
	md.core.ruler.push('cs_citations', (state) => {
		const tokens = state.tokens

		// Pass 1：定位「## 参考文献」区块及其中的 `[N]` 条目
		let refHeadingIdx = -1
		for (let i = 0; i < tokens.length - 1; i++) {
			const tok = tokens[i]
			const next = tokens[i + 1]
			if (
				tok.type === 'heading_open'
				&& tok.tag === 'h2'
				&& next?.type === 'inline'
				&& next.content.trim() === '参考文献'
			) {
				refHeadingIdx = i
				break
			}
		}
		if (refHeadingIdx < 0) return

		let refEndIdx = tokens.length
		for (let i = refHeadingIdx + 3; i < tokens.length; i++) {
			if (tokens[i].type === 'heading_open' && (tokens[i].tag === 'h1' || tokens[i].tag === 'h2')) {
				refEndIdx = i
				break
			}
		}

		interface RefEntry {
			num: string
			lastInline: Token
		}
		const refEntries = new Map<string, RefEntry>()
		const definedRefs = new Set<string>()

		let listDepth = 0
		let currentListOpen: Token | null = null
		let currentLiOpen: Token | null = null
		let currentEntry: RefEntry | null = null
		let sawFirstInline = false

		for (let i = refHeadingIdx + 3; i < refEndIdx; i++) {
			const tok = tokens[i]
			if (tok.type === 'bullet_list_open' || tok.type === 'ordered_list_open') {
				if (listDepth === 0) currentListOpen = tok
				listDepth++
				continue
			}
			if (tok.type === 'bullet_list_close' || tok.type === 'ordered_list_close') {
				listDepth = Math.max(0, listDepth - 1)
				if (listDepth === 0) currentListOpen = null
				continue
			}
			if (listDepth !== 1) continue

			if (tok.type === 'list_item_open') {
				currentLiOpen = tok
				currentEntry = null
				sawFirstInline = false
				continue
			}
			if (tok.type === 'list_item_close') {
				currentLiOpen = null
				currentEntry = null
				continue
			}
			if (tok.type === 'inline' && currentLiOpen && tok.children && tok.children.length > 0) {
				if (!sawFirstInline) {
					sawFirstInline = true
					const first = tok.children[0]
					if (first.type === 'text') {
						const match = REF_ITEM_PREFIX.exec(first.content)
						if (match) {
							const num = match[1]
							first.content = first.content.slice(match[0].length)
							const numTok = new state.Token('html_inline', '', 0)
							numTok.content = `<span class="cs-ref-num">[${num}]</span>`
							tok.children.unshift(numTok)

							currentLiOpen.attrSet('id', `ref-${num}`)
							currentLiOpen.attrJoin('class', 'cs-ref-item')
							currentListOpen?.attrJoin('class', 'cs-ref-list')

							definedRefs.add(num)
							currentEntry = { num, lastInline: tok }
							refEntries.set(num, currentEntry)
						}
					}
				} else if (currentEntry) {
					currentEntry.lastInline = tok
				}
			}
		}

		if (definedRefs.size === 0) return

		// Pass 2：将正文中的 `[N]` 转为可点击上标角标（严格跳过代码、公式、链接内部）
		const citeCounts = new Map<string, number>()
		const nextCiteId = (num: string) => {
			const count = (citeCounts.get(num) ?? 0) + 1
			citeCounts.set(num, count)
			return `cite-${num}-${count}`
		}

		for (let i = 0; i < refHeadingIdx; i++) {
			const tok = tokens[i]
			if (tok.type === 'inline' && tok.children && tok.children.length > 0) {
				const nextChildren: Token[] = []
				let linkDepth = 0
				let modified = false

				for (const child of tok.children) {
					if (child.type === 'link_open') {
						linkDepth++
						nextChildren.push(child)
						continue
					}
					if (child.type === 'link_close') {
						linkDepth = Math.max(0, linkDepth - 1)
						nextChildren.push(child)
						continue
					}
					if (child.type !== 'text' || linkDepth > 0 || !child.content.includes('[')) {
						nextChildren.push(child)
						continue
					}

					CITE_RE.lastIndex = 0
					let lastPos = 0
					let m: RegExpExecArray | null
					let childChanged = false

					while ((m = CITE_RE.exec(child.content)) !== null) {
						const num = m[1]
						if (!definedRefs.has(num)) continue
						childChanged = true
						modified = true

						if (m.index > lastPos) {
							const t = new state.Token('text', '', 0)
							t.content = child.content.slice(lastPos, m.index)
							nextChildren.push(t)
						}

						const citeId = nextCiteId(num)
						const sup = new state.Token('html_inline', '', 0)
						sup.content = `<sup class="cs-cite" id="${citeId}"><a class="cs-cite__link" href="#ref-${num}" title="查看参考文献 [${num}]">[${num}]</a></sup>`
						nextChildren.push(sup)
						lastPos = m.index + m[0].length
					}

					if (!childChanged) {
						nextChildren.push(child)
					} else if (lastPos < child.content.length) {
						const tail = new state.Token('text', '', 0)
						tail.content = child.content.slice(lastPos)
						nextChildren.push(tail)
					}
				}

				if (modified) {
					tok.children = nextChildren
				}
			} else if (tok.type === 'html_block' && tok.content.includes('[')) {
				tok.content = replaceHtmlBlockCitations(tok.content, definedRefs, nextCiteId)
			}
		}

		// Pass 3：在被正文引用过的参考文献末尾补充返回阅读位置锚点
		for (const [num, entry] of refEntries) {
			if (!citeCounts.has(num) || !entry.lastInline.children) continue
			const back = new state.Token('html_inline', '', 0)
			back.content = `<a class="cs-ref-back" href="#cite-${num}-1" aria-label="返回正文引用 ${num}" title="返回正文引用">↩</a>`
			entry.lastInline.children.push(back)
		}
	})
}

/**
 * 统一替换常见 Markdown 语法的默认渲染结构：
 * - 表格：包裹带横向滚动与键盘焦点的 `.cs-md-table` 容器，弃用原生斑马纹网格表
 * - 有序列表：标记 `.cs-md-ol`（及嵌套类），渲染为极简印刷序号（与首行汉字居中对齐）
 * - 无序列表：标记 `.cs-md-ul`（及嵌套类），渲染为极简 5px 居中圆点标记
 * - 引用块 / 分隔线：标记 `.cs-md-quote` / `.cs-md-hr`，统一长文阅读质感
 * - 参考文献角标：将正文 `[N]` 自动转为可点击上标跳转链接，并在文末提供回跳锚点
 *
 * 仅作用于 markdown-it 生成的文档元素，不侵入自定义 Vue 组件与显式声明类名的 HTML。
 */
export function installCodexMarkdown(md: MarkdownIt) {
	installCjkFriendlyEmphasis(md)
	installCitationLinks(md)

	md.renderer.rules.table_open = () => {
		return '<div class="cs-md-table" tabindex="0"><table class="cs-md-table__el">\n'
	}

	md.renderer.rules.table_close = () => {
		return '</table></div>\n'
	}

	const defaultOrderedOpen = md.renderer.rules.ordered_list_open
		?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options))

	md.renderer.rules.ordered_list_open = (tokens, idx, options, env, self) => {
		const token = tokens[idx]
		token.attrJoin('class', token.level > 0 ? 'cs-md-ol cs-md-ol--nested' : 'cs-md-ol')

		const startAttr = token.attrGet('start')
		if (startAttr) {
			const parsed = Number.parseInt(startAttr, 10)
			if (Number.isFinite(parsed) && parsed > 1) {
				token.attrJoin('style', `--cs-ol-start: ${parsed - 1}`)
			}
		}

		return defaultOrderedOpen(tokens, idx, options, env, self)
	}

	const defaultBulletOpen = md.renderer.rules.bullet_list_open
		?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options))

	md.renderer.rules.bullet_list_open = (tokens, idx, options, env, self) => {
		const token = tokens[idx]
		token.attrJoin('class', token.level > 0 ? 'cs-md-ul cs-md-ul--nested' : 'cs-md-ul')
		return defaultBulletOpen(tokens, idx, options, env, self)
	}

	const defaultBlockquoteOpen = md.renderer.rules.blockquote_open
		?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options))

	md.renderer.rules.blockquote_open = (tokens, idx, options, env, self) => {
		tokens[idx].attrJoin('class', 'cs-md-quote')
		return defaultBlockquoteOpen(tokens, idx, options, env, self)
	}

	const defaultHr = md.renderer.rules.hr
		?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options))

	md.renderer.rules.hr = (tokens, idx, options, env, self) => {
		tokens[idx].attrJoin('class', 'cs-md-hr')
		return defaultHr(tokens, idx, options, env, self)
	}
}
