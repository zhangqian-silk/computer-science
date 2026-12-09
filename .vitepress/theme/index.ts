import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import { defineAsyncComponent, h, type Component } from 'vue'
import 'katex/dist/katex.min.css'
import 'markdown-it-texmath/css/texmath.css'
import './styles/index.css'
import ThemeSwitch from './system/ThemeSwitch.vue'

// components/ 下的组件按需异步注册，供 Markdown 直接书写标签使用；
// system/ 下的站点外壳组件不进入这个注册表，避免被重复打包。
const componentModules = import.meta.glob<{ default: Component }>('./components/*.vue')

// 模块加载早于 VitePress router 注册全局捕获监听，可先拦截同页目录与引用角标点击，
// 让 VitePress router 见 defaultPrevented 自动退让，避免其强制瞬移覆盖平滑滚动。
if (typeof window !== 'undefined' && !(window as Window & { __csAnchorScrollBound?: boolean }).__csAnchorScrollBound) {
	;(window as Window & { __csAnchorScrollBound?: boolean }).__csAnchorScrollBound = true

	let scrollRafId = 0
	const cancelSmoothScroll = () => {
		if (scrollRafId) {
			cancelAnimationFrame(scrollRafId)
			scrollRafId = 0
		}
	}
	window.addEventListener('wheel', cancelSmoothScroll, { passive: true })
	window.addEventListener('touchstart', cancelSmoothScroll, { passive: true })

	const smoothScrollTo = (targetTop: number) => {
		cancelSmoothScroll()
		const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
		const startTop = window.scrollY
		const delta = targetTop - startTop
		if (reduceMotion || Math.abs(delta) < 2) {
			window.scrollTo({ top: targetTop, behavior: 'auto' })
			return
		}

		const duration = Math.min(520, Math.max(260, Math.abs(delta) * 0.16))
		const startTime = performance.now()
		const easeOutCubic = (t: number) => 1 - (1 - t) ** 3

		const step = (now: number) => {
			const progress = Math.min(1, (now - startTime) / duration)
			window.scrollTo({ top: startTop + delta * easeOutCubic(progress), behavior: 'auto' })
			if (progress < 1) {
				scrollRafId = requestAnimationFrame(step)
			} else {
				scrollRafId = 0
			}
		}
		scrollRafId = requestAnimationFrame(step)
	}

	const highlightCiteTarget = (id: string) => {
		document.querySelectorAll('.is-cite-target').forEach((el) => el.classList.remove('is-cite-target'))
		const target = document.getElementById(id)
		if (target) target.classList.add('is-cite-target')
	}

	window.addEventListener(
		'click',
		(event) => {
			if (
				event.defaultPrevented ||
				event.button !== 0 ||
				event.metaKey ||
				event.ctrlKey ||
				event.shiftKey ||
				event.altKey
			) {
				return
			}

			const link = (event.target as Element | null)?.closest<HTMLAnchorElement>(
				'a.outline-link[href^="#"], a.cs-cite__link[href^="#"], a.cs-ref-back[href^="#"]'
			)
			if (!link) return

			const href = link.getAttribute('href')
			if (!href || href.length <= 1) return
			const targetId = decodeURIComponent(href.slice(1))
			const target = document.getElementById(targetId)
			if (!target) return

			if (link.classList.contains('cs-cite__link')) {
				const citeId = link.closest('sup.cs-cite')?.id
				const back = document.querySelector<HTMLAnchorElement>(`#${CSS.escape(targetId)} a.cs-ref-back`)
				if (citeId && back) back.setAttribute('href', `#${citeId}`)
			}
			if (link.classList.contains('cs-cite__link') || link.classList.contains('cs-ref-back')) {
				highlightCiteTarget(targetId)
			}

			event.preventDefault()
			const marginTop = parseFloat(getComputedStyle(target).scrollMarginTop) || 88
			const top = Math.max(0, target.getBoundingClientRect().top + window.scrollY - marginTop)
			smoothScrollTo(top)
			if (window.location.hash !== href) {
				history.pushState({}, '', href)
			}
		},
		{ capture: true }
	)
}

export default {
	...DefaultTheme,
	// 把配色切换器放进导航栏右侧，与浅色 / 深色开关并列
	Layout: () => h(DefaultTheme.Layout, null, {
		'nav-bar-content-after': () => h(ThemeSwitch)
	}),
	enhanceApp(context) {
		DefaultTheme.enhanceApp?.(context)
		const { app } = context

		for (const [componentPath, loader] of Object.entries(componentModules)) {
			const componentName = componentPath.split('/').at(-1)?.replace(/\.vue$/, '')

			if (componentName) {
				app.component(componentName, defineAsyncComponent(async () => (await loader()).default))
			}
		}

		// 顶栏下拉菜单：桌面端悬停展开子菜单，直接点击一级标题本身则跳转到该模块第一项；
		// 无 hover 的触屏端首次点击先展开，菜单已展开时再点跳转。
		if (typeof window !== 'undefined') {
			document.addEventListener(
				'click',
				(event) => {
					const navButton = (event.target as Element | null)?.closest<HTMLButtonElement>(
						'.VPNavBarMenu .VPNavBarMenuGroup > .button'
					)
					if (!navButton) return

					const group = navButton.closest('.VPNavBarMenuGroup')
					const firstLink = group?.querySelector<HTMLAnchorElement>('.menu a.VPLink[href]')
					const href = firstLink?.getAttribute('href')
					if (!href) return

					const supportsHover = window.matchMedia('(hover: hover)').matches
					const isExpanded = navButton.getAttribute('aria-expanded') === 'true'
					if (!supportsHover && !isExpanded) return

					event.preventDefault()
					event.stopImmediatePropagation()
					navButton.blur()
					void context.router.go(href)
				},
				true
			)

			// VitePress 内置的目录高亮只在 >= 1280px 生效；
			// 站点在 1060px–1279px 已放开右侧「本页目录」，此处补齐该区间的滚动高亮与滑块跟随。
			const midAsideMedia = window.matchMedia('(min-width: 1060px) and (max-width: 1279.98px)')
			let outlineRafId = 0

			const syncMidWidthOutline = () => {
				outlineRafId = 0
				if (!midAsideMedia.matches) return

				const nav = document.querySelector<HTMLElement>('.VPDocAsideOutline')
				const content = nav?.querySelector<HTMLElement>('.content')
				const marker = nav?.querySelector<HTMLElement>('.outline-marker')
				if (!nav || !content || !marker) return

				const links = Array.from(nav.querySelectorAll<HTMLAnchorElement>('a.outline-link[href^="#"]'))
				if (!links.length) {
					marker.style.opacity = '0'
					return
				}

				const scrollY = window.scrollY
				const anchors = links
					.map((link) => {
						const rawHash = link.getAttribute('href') ?? ''
						const id = decodeURIComponent(rawHash.slice(1))
						const heading = id ? document.getElementById(id) : null
						if (!heading) return null
						return {
							link,
							heading,
							top: heading.getBoundingClientRect().top + scrollY
						}
					})
					.filter((item): item is NonNullable<typeof item> => item !== null)
					.sort((a, b) => a.top - b.top)

				if (!anchors.length) {
					marker.style.opacity = '0'
					return
				}

				const isBottom =
					scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2
				let activeLink: HTMLAnchorElement

				if (isBottom) {
					activeLink = anchors[anchors.length - 1].link
				} else {
					const offset =
						(parseFloat(getComputedStyle(anchors[0].heading).scrollMarginTop) || 96) + 24
					const anchorLine = scrollY + offset
					activeLink = anchors[0].link
					for (const item of anchors) {
						if (item.top > anchorLine) break
						activeLink = item.link
					}
				}

				for (const link of links) {
					link.classList.toggle('active', link === activeLink)
				}

				const contentRect = content.getBoundingClientRect()
				const linkRect = activeLink.getBoundingClientRect()
				const markerHeight = marker.offsetHeight || 18
				const top = Math.round(linkRect.top - contentRect.top + (linkRect.height - markerHeight) / 2)
				marker.style.top = `${top}px`
				marker.style.opacity = '1'
			}

			const scheduleOutlineSync = () => {
				if (outlineRafId) return
				outlineRafId = requestAnimationFrame(syncMidWidthOutline)
			}

			window.addEventListener('scroll', scheduleOutlineSync, { passive: true })
			window.addEventListener('resize', scheduleOutlineSync, { passive: true })
			midAsideMedia.addEventListener('change', scheduleOutlineSync)

			const prevAfterRouteChange = context.router.onAfterRouteChange
			context.router.onAfterRouteChange = async (to) => {
				await prevAfterRouteChange?.(to)
				requestAnimationFrame(() => requestAnimationFrame(syncMidWidthOutline))
			}

			requestAnimationFrame(() => requestAnimationFrame(syncMidWidthOutline))
		}
	}
} satisfies Theme
