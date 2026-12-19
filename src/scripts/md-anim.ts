/**
 * 文章动画演示（.md-anim）控制器。
 *
 * - 视频使用 preload="none" + poster，只有进入视口附近才加载并播放
 * - 离屏、切换标签页自动暂停，释放解码与合成资源
 * - prefers-reduced-motion 或低功耗设备默认只展示静态封面，用户可手动播放
 * - 点击视频或“暂停/播放”按钮切换状态（WCAG 2.2.2：循环动画必须可暂停）
 * - 所有全局监听只注册一次；Swup 切页时断开旧 observer，避免泄漏
 */

interface AnimState {
	el: HTMLElement;
	video: HTMLVideoElement;
	button: HTMLButtonElement;
	text: HTMLElement | null;
	userPaused: boolean;
	optIn: boolean;
	visible: boolean;
	failed: boolean;
}

let observer: IntersectionObserver | null = null;
let mediaListeners: AbortController | null = null;
const states = new Map<HTMLElement, AnimState>();
let bound = false;
let reduceMotion = false;
let lowPower = false;
let motionQuery: MediaQueryList | null = null;

function autoplayAllowed(): boolean {
	return !reduceMotion && !lowPower;
}

function syncUI(state: AnimState): void {
	const playing = !state.failed && !state.video.paused;
	state.el.classList.toggle("is-playing", playing);
	state.el.classList.toggle("is-error", state.failed);
	if (state.failed) {
		state.button.setAttribute("aria-label", "无法播放动画");
		state.button.setAttribute("aria-pressed", "false");
		state.button.disabled = true;
		if (state.text) state.text.textContent = "无法播放";
		return;
	}
	state.button.setAttribute("aria-label", playing ? "暂停动画" : "播放动画");
	state.button.setAttribute("aria-pressed", playing ? "true" : "false");
	if (state.text) state.text.textContent = playing ? "暂停" : "播放";
}

function fail(state: AnimState): void {
	if (state.failed) return;
	state.failed = true;
	state.video.pause();
	syncUI(state);
}

function playState(state: AnimState): void {
	if (state.failed) return;
	const { video } = state;
	// preload="none" 时在真正要播放前再放开预加载；play() 会自动开始拉取媒体
	video.preload = "auto";
	video.muted = true;
	video.loop = true;
	video.playsInline = true;
	try {
		const promise = video.play();
		if (promise && typeof promise.then === "function") {
			promise.catch(() => {
				if (states.get(state.el) !== state) return;
				// 自动播放被拦截或解码失败：保持封面态；若媒体本身出错则禁用按钮
				if (video.error) fail(state);
				else syncUI(state);
			});
		}
	} catch {
		if (video.error) fail(state);
		else syncUI(state);
	}
}

function updatePlayback(state: AnimState): void {
	if (state.failed) return;
	const shouldPlay =
		state.visible &&
		!state.userPaused &&
		!document.hidden &&
		(autoplayAllowed() || state.optIn);
	if (shouldPlay) {
		if (state.video.paused) playState(state);
	} else if (!state.video.paused) {
		state.video.pause();
	}
}

function toggleState(state: AnimState): void {
	if (state.failed) return;
	if (state.video.paused) {
		state.userPaused = false;
		state.optIn = true;
		updatePlayback(state);
	} else {
		state.userPaused = true;
		state.optIn = false;
		state.video.pause();
		syncUI(state);
	}
}

function ensureObserver(): void {
	if (observer || !("IntersectionObserver" in window)) return;
	observer = new IntersectionObserver(
		(entries) => {
			for (const entry of entries) {
				const state = states.get(entry.target as HTMLElement);
				if (!state) continue;
				state.visible = entry.isIntersecting;
				updatePlayback(state);
			}
		},
		{ rootMargin: "200px 0px", threshold: 0.01 },
	);
}

function bindGlobal(): void {
	if (bound) return;
	bound = true;
	motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
	reduceMotion = motionQuery.matches;
	lowPower =
		(window as unknown as { __lowPower?: boolean }).__lowPower === true;

	const onMotionChange = (event: MediaQueryListEvent) => {
		reduceMotion = event.matches;
		if (reduceMotion) {
			for (const state of states.values()) state.optIn = false;
		}
		for (const state of states.values()) updatePlayback(state);
	};
	if (typeof motionQuery.addEventListener === "function") {
		motionQuery.addEventListener("change", onMotionChange);
	} else if (typeof motionQuery.addListener === "function") {
		motionQuery.addListener(onMotionChange);
	}

	document.addEventListener("visibilitychange", () => {
		for (const state of states.values()) updatePlayback(state);
	});

	document.addEventListener("click", (event) => {
		const target = event.target instanceof Element ? event.target : null;
		if (!target) return;
		const toggle = target.closest("[data-anim-toggle]");
		if (toggle) {
			const figure = toggle.closest<HTMLElement>(".md-anim");
			const state = figure ? states.get(figure) : undefined;
			if (state) {
				event.preventDefault();
				toggleState(state);
			}
			return;
		}
		const video = target.closest<HTMLVideoElement>("video.md-anim-media");
		if (video) {
			const figure = video.closest<HTMLElement>(".md-anim");
			const state = figure ? states.get(figure) : undefined;
			if (state) toggleState(state);
		}
	});
}

function teardown(): void {
	observer?.disconnect();
	observer = null;
	mediaListeners?.abort();
	mediaListeners = null;
	for (const state of states.values()) {
		if (!state.video.paused) {
			state.video.pause();
			syncUI(state);
		}
	}
	states.clear();
}

/** Swup 离场时调用：暂停并释放当前页的 observer。 */
export function resetMarkdownAnimations(): void {
	teardown();
}

/** 初始化当前页面的所有动画演示（Swup page:view 与首屏各调用一次）。 */
export function initMarkdownAnimations(): void {
	teardown();
	const figures = document.querySelectorAll<HTMLElement>(".custom-md .md-anim");
	if (!figures.length) return;
	bindGlobal();
	ensureObserver();
	mediaListeners = new AbortController();
	const { signal } = mediaListeners;

	for (const el of figures) {
		const video = el.querySelector<HTMLVideoElement>("video.md-anim-media");
		const button = el.querySelector<HTMLButtonElement>("[data-anim-toggle]");
		if (!video || !button) continue;
		const state: AnimState = {
			el,
			video,
			button,
			text: button.querySelector<HTMLElement>(".md-anim-toggle-text"),
			userPaused: false,
			optIn: false,
			visible: false,
			failed: false,
		};
		states.set(el, state);
		video.muted = true;
		video.loop = true;
		video.playsInline = true;
		video.addEventListener("play", () => syncUI(state), { signal });
		video.addEventListener("pause", () => syncUI(state), { signal });
		// <source> 加载失败时 error 不冒泡，候选源耗尽后才判定播放失败。
		video.addEventListener(
			"error",
			(event) => {
				if (
					event.target === video ||
					video.networkState === video.NETWORK_NO_SOURCE
				) {
					fail(state);
				}
			},
			{ capture: true, signal },
		);
		syncUI(state);
		if (observer) {
			observer.observe(el);
		} else {
			state.visible = true;
			updatePlayback(state);
		}
	}
}
