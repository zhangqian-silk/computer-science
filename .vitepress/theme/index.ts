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

		// VitePress 站内锚点跳转走 history.pushState，不会触发原生 :target；
		// 在点击引用角标与回跳按钮时同步高亮目标，并记住最近点击的正文位置供一键返回。
		if (typeof window !== 'undefined') {
			const highlightTarget = (id: string) => {
				document.querySelectorAll('.is-cite-target').forEach((el) => el.classList.remove('is-cite-target'))
				const target = document.getElementById(id)
				if (target) target.classList.add('is-cite-target')
			}

			// 顶栏下拉菜单：桌面端悬停展开子菜单，直接点击一级标题本身则跳转到该模块第一项；
			// 无 hover 的触屏端首次点击先展开，菜单已展开时再点跳转。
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

			document.addEventListener('click', (event) => {
				const link = (event.target as Element | null)?.closest<HTMLAnchorElement>('a.cs-cite__link, a.cs-ref-back')
				if (!link) return
				const href = link.getAttribute('href')
				if (!href || !href.startsWith('#')) return
				const targetId = href.slice(1)

				if (link.classList.contains('cs-cite__link')) {
					const citeId = link.closest('sup.cs-cite')?.id
					const back = document.querySelector<HTMLAnchorElement>(`#${CSS.escape(targetId)} a.cs-ref-back`)
					if (citeId && back) back.setAttribute('href', `#${citeId}`)
				}
				highlightTarget(targetId)
			})
		}
	}
} satisfies Theme
