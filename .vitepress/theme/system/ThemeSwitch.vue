<script setup lang="ts">
/**
 * 站点外观控制组：统一承载明暗模式一键切换与主题配色切换（data-cs-theme）。
 *
 * 与 VitePress 原生 isDark 状态双向同步，替代默认矮胖的 VPNavBarAppearance 滑块
 * 与 768–1279px 的冗余 VPNavBarExtra 折叠菜单，保证全断点视觉与交互一致。
 */
import { computed, inject, onBeforeUnmount, onMounted, ref, useId } from 'vue'
import { useData } from 'vitepress'
import {
	CS_THEME_ATTRIBUTE,
	CS_THEME_STORAGE_KEY,
	csThemes,
	defaultCsTheme,
	isCsThemeId,
	type CsThemeId
} from '../theme-registry'

const { isDark, theme } = useData()
const toggleAppearance = inject('toggle-appearance', () => {
	isDark.value = !isDark.value
})

const current = ref<CsThemeId>(defaultCsTheme)
const open = ref(false)
const id = useId()
const root = ref<HTMLElement | null>(null)
const trigger = ref<HTMLButtonElement | null>(null)

const modeTitle = computed(() =>
	isDark.value
		? theme.value.lightModeSwitchTitle || '切换到浅色模式'
		: theme.value.darkModeSwitchTitle || '切换到深色模式'
)

const currentThemeLabel = computed(
	() => csThemes.find((item) => item.id === current.value)?.label ?? ''
)

function apply(themeId: CsThemeId) {
	current.value = themeId
	document.documentElement.setAttribute(CS_THEME_ATTRIBUTE, themeId)

	try {
		localStorage.setItem(CS_THEME_STORAGE_KEY, themeId)
	} catch {
		// 隐私模式下 localStorage 不可写；本次会话内仍生效，只是不持久化
	}
}

function select(themeId: CsThemeId) {
	apply(themeId)
	open.value = false
	trigger.value?.focus()
}

function onPointerDown(event: MouseEvent) {
	if (root.value && !root.value.contains(event.target as Node)) {
		open.value = false
	}
}

function onKeydown(event: KeyboardEvent) {
	if (event.key === 'Escape' && open.value) {
		open.value = false
		trigger.value?.focus()
	}
}

onMounted(() => {
	// 内联脚本已写入属性，这里只读取，避免二次赋值造成闪烁
	const fromDom = document.documentElement.getAttribute(CS_THEME_ATTRIBUTE)

	if (isCsThemeId(fromDom)) {
		current.value = fromDom
	} else {
		apply(defaultCsTheme)
	}

	document.addEventListener('pointerdown', onPointerDown)
	document.addEventListener('keydown', onKeydown)
})

onBeforeUnmount(() => {
	document.removeEventListener('pointerdown', onPointerDown)
	document.removeEventListener('keydown', onKeydown)
})
</script>

<template>
	<div ref="root" class="cs-theme-switch" role="group" aria-label="外观与主题设置">
		<button
			type="button"
			class="cs-theme-switch__btn cs-theme-switch__btn--mode"
			:title="modeTitle"
			:aria-label="modeTitle"
			:aria-pressed="isDark"
			@click="toggleAppearance"
		>
			<svg
				class="cs-theme-switch__icon cs-theme-switch__sun"
				viewBox="0 0 24 24"
				fill="none"
				stroke="currentColor"
				stroke-width="1.8"
				stroke-linecap="round"
				stroke-linejoin="round"
				aria-hidden="true"
			>
				<circle cx="12" cy="12" r="4" />
				<path d="M12 2.5v2M12 19.5v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2.5 12h2M19.5 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
			</svg>
			<svg
				class="cs-theme-switch__icon cs-theme-switch__moon"
				viewBox="0 0 24 24"
				fill="none"
				stroke="currentColor"
				stroke-width="1.8"
				stroke-linecap="round"
				stroke-linejoin="round"
				aria-hidden="true"
			>
				<path d="M20.2 14.4A8.5 8.5 0 1 1 9.6 3.8a6.8 6.8 0 0 0 10.6 10.6Z" />
			</svg>
		</button>

		<button
			ref="trigger"
			type="button"
			class="cs-theme-switch__btn cs-theme-switch__btn--palette"
			:class="{ 'is-open': open }"
			:aria-expanded="open"
			:aria-controls="`${id}-menu`"
			aria-haspopup="listbox"
			:title="`切换配色主题（当前：${currentThemeLabel}）`"
			:aria-label="`切换配色主题（当前：${currentThemeLabel}）`"
			@click="open = !open"
		>
			<span class="cs-theme-switch__ring" aria-hidden="true">
				<span class="cs-theme-switch__dot" />
			</span>
		</button>

		<div v-show="open" :id="`${id}-menu`" class="cs-theme-switch__menu">
			<div class="cs-theme-switch__header">
				<span>配色主题</span>
				<span class="cs-theme-switch__current">{{ currentThemeLabel }}</span>
			</div>
			<ul class="cs-theme-switch__list" role="listbox" aria-label="配色主题">
				<li v-for="item in csThemes" :key="item.id" role="none">
					<button
						type="button"
						role="option"
						:aria-selected="current === item.id"
						class="cs-theme-switch__option"
						@click="select(item.id)"
					>
						<span class="cs-theme-switch__swatch" :style="{ background: item.swatch }" aria-hidden="true" />
						<span class="cs-theme-switch__text">
							<strong>{{ item.label }}</strong>
							<small>{{ item.description }}</small>
						</span>
						<svg
							v-if="current === item.id"
							class="cs-theme-switch__check"
							viewBox="0 0 16 16"
							fill="none"
							stroke="currentColor"
							stroke-width="2"
							stroke-linecap="round"
							stroke-linejoin="round"
							aria-hidden="true"
						>
							<path d="M3.5 8.5 6.5 11.5 12.5 5" />
						</svg>
					</button>
				</li>
			</ul>
		</div>
	</div>
</template>

<style scoped>
.cs-theme-switch {
	position: relative;
	display: inline-flex;
	align-items: center;
	gap: var(--cs-space-1);
	margin-left: var(--cs-space-1);
}

/* 桌面端在主导航与外观控制组之间放置一条克制的细竖线 */
@media (min-width: 768px) {
	.cs-theme-switch {
		margin-left: var(--cs-space-3);
		padding-left: var(--cs-space-3);
	}

	.cs-theme-switch::before {
		content: "";
		position: absolute;
		left: 0;
		top: 50%;
		transform: translateY(-50%);
		width: 1px;
		height: 16px;
		background: var(--cs-color-border);
	}
}

.cs-theme-switch__btn {
	position: relative;
	display: inline-flex;
	align-items: center;
	justify-content: center;
	width: 32px;
	height: 32px;
	padding: 0;
	border: 0;
	border-radius: var(--cs-radius-sm);
	background: transparent;
	color: var(--cs-color-text-muted);
	cursor: pointer;
	transition: var(--cs-transition-colors);
}

.cs-theme-switch__btn:hover,
.cs-theme-switch__btn.is-open {
	background: var(--cs-color-bg-soft);
	color: var(--cs-color-text);
}

.cs-theme-switch__btn:focus-visible {
	outline: var(--cs-focus-ring-width) solid color-mix(in srgb, var(--cs-color-brand) 32%, transparent);
	outline-offset: var(--cs-focus-ring-offset);
}

.cs-theme-switch__icon {
	position: absolute;
	width: 16px;
	height: 16px;
	transition: opacity var(--cs-duration-fast) var(--cs-ease-standard);
}

.cs-theme-switch__ring {
	display: inline-flex;
	align-items: center;
	justify-content: center;
	width: 18px;
	height: 18px;
	border-radius: var(--cs-radius-circle);
	background: var(--cs-color-brand-soft);
	box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--cs-color-brand) 32%, transparent);
	transition: var(--cs-transition-colors);
}

.cs-theme-switch__dot {
	width: 9px;
	height: 9px;
	border-radius: var(--cs-radius-circle);
	background: var(--cs-color-brand);
}

.cs-theme-switch__menu {
	position: absolute;
	top: calc(100% + var(--cs-space-2));
	right: 0;
	z-index: var(--cs-z-popover);
	width: 244px;
	padding: var(--cs-space-2);
	border: var(--cs-border);
	border-radius: var(--cs-radius-lg);
	background: var(--cs-color-bg-elevated);
	box-shadow: var(--cs-shadow-md);
}

.cs-theme-switch__header {
	display: flex;
	align-items: center;
	justify-content: space-between;
	padding: var(--cs-space-1) var(--cs-space-3) var(--cs-space-2);
	margin-bottom: var(--cs-space-1);
	border-bottom: var(--cs-border);
	color: var(--cs-color-text-subtle);
	font-size: var(--cs-text-2xs);
	font-weight: var(--cs-font-weight-semibold);
	letter-spacing: 0.04em;
}

.cs-theme-switch__current {
	color: var(--cs-color-brand);
	font-weight: var(--cs-font-weight-medium);
}

.cs-theme-switch__list {
	margin: 0;
	padding: 0;
	list-style: none;
	display: flex;
	flex-direction: column;
	gap: 2px;
}

.cs-theme-switch__option {
	display: flex;
	align-items: center;
	gap: var(--cs-space-3);
	width: 100%;
	padding: var(--cs-space-2) var(--cs-space-3);
	border: 0;
	border-radius: var(--cs-radius-sm);
	background: transparent;
	color: var(--cs-color-text);
	text-align: left;
	cursor: pointer;
	transition: var(--cs-transition-colors);
}

.cs-theme-switch__option:hover {
	background: var(--cs-color-bg-soft);
}

.cs-theme-switch__option[aria-selected='true'] {
	background: var(--cs-color-brand-soft);
}

.cs-theme-switch__option:focus-visible {
	outline: var(--cs-focus-ring-width) solid color-mix(in srgb, var(--cs-color-brand) 32%, transparent);
	outline-offset: calc(var(--cs-focus-ring-offset) * -1);
}

.cs-theme-switch__swatch {
	flex: 0 0 auto;
	width: 12px;
	height: 12px;
	border-radius: var(--cs-radius-circle);
	box-shadow: 0 0 0 2px var(--cs-color-bg-elevated), 0 0 0 3px var(--cs-color-border);
}

.cs-theme-switch__text {
	display: flex;
	flex-direction: column;
	gap: 1px;
	min-width: 0;
}

.cs-theme-switch__text strong {
	font-size: var(--cs-text-sm);
	font-weight: var(--cs-font-weight-semibold);
	line-height: var(--cs-leading-tight);
}

.cs-theme-switch__text small {
	color: var(--cs-color-text-muted);
	font-size: var(--cs-text-3xs);
	line-height: var(--cs-leading-tight);
	white-space: normal;
}

.cs-theme-switch__check {
	flex: 0 0 auto;
	width: 14px;
	height: 14px;
	margin-left: auto;
	color: var(--cs-color-brand);
}
</style>
