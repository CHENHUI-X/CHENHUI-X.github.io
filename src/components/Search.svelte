<script lang="ts">
import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";
import { url } from "@utils/url-utils.ts";
import { onMount } from "svelte";
import { runVerifiedSearch, type SearchHit } from "@/scripts/search-core";

type SearchStatus = "idle" | "searching" | "ready" | "empty" | "error";

let keywordDesktop = "";
let keywordMobile = "";
let result: SearchHit[] = [];
let isSearching = false;
let pagefindLoaded = false;
let pagefindFailed = false;
let initialized = false;
let status: SearchStatus = "idle";
let statusText = "";
let activeIndex = -1;

$: if (result.length === 0) activeIndex = -1;
$: if (activeIndex >= result.length) activeIndex = result.length - 1;

$: statusText = isSearching
	? "正在搜索…"
	: status === "ready"
		? `找到 ${result.length} 篇相关文章`
		: status === "empty"
			? "未找到相关内容，试试更短的关键词"
			: status === "error"
				? "搜索暂时不可用，请稍后重试"
				: "";

let desktopInputEl: HTMLInputElement | null = null;
let mobileInputEl: HTMLInputElement | null = null;
let pagefindPromise: Promise<void> | null = null;
let searchSeq = 0;

const syncPagefindFlags = () => {
	initialized = true;
	pagefindLoaded =
		typeof window !== "undefined" &&
		!!window.pagefind &&
		typeof window.pagefind.search === "function" &&
		!pagefindFailed;
};

const ensurePagefindLoaded = async (): Promise<void> => {
	if (import.meta.env.DEV) {
		initialized = true;
		return;
	}
	if (window.pagefind?.search) {
		syncPagefindFlags();
		return;
	}
	if (!pagefindPromise) {
		const loader = (window as { __ensurePagefind?: () => Promise<unknown> })
			.__ensurePagefind;
		pagefindPromise = Promise.resolve(loader ? loader() : undefined).then(
			() => {
				syncPagefindFlags();
			},
			() => {
				pagefindFailed = true;
				syncPagefindFlags();
			},
		);
	}
	await pagefindPromise;
};

const fakeResult: SearchHit[] = [
	{
		url: url("/"),
		title: "开发环境示例结果",
		excerpt: "全文搜索索引仅在生产构建时生成（使用 <mark>pnpm build</mark>）。",
	},
	{
		url: url("/topics/"),
		title: "按专题浏览全部文章",
		excerpt: "可在开发阶段直接通过主题目录或时间归档浏览内容。",
	},
];

const togglePanel = () => {
	const panel = document.getElementById("search-panel");
	const opening = !!panel?.classList.contains("float-panel-closed");
	panel?.classList.toggle("float-panel-closed");
	document
		.getElementById("search-switch")
		?.setAttribute("aria-expanded", String(opening));
	if (opening) {
		requestAnimationFrame(() => mobileInputEl?.focus());
	}
};

const closePanel = () => {
	document.getElementById("search-panel")?.classList.add("float-panel-closed");
	document
		.getElementById("search-switch")
		?.setAttribute("aria-expanded", "false");
};

const setPanelVisibility = (show: boolean, isDesktop: boolean): void => {
	if (!isDesktop) return;
	const panel = document.getElementById("search-panel");
	if (!panel) return;
	if (show) {
		panel.classList.remove("float-panel-closed");
	} else {
		closePanel();
	}
};

const search = async (keyword: string, isDesktop: boolean): Promise<void> => {
	const seq = ++searchSeq;
	const query = keyword.trim();
	if (!query) {
		setPanelVisibility(false, isDesktop);
		result = [];
		status = "idle";
		isSearching = false;
		return;
	}

	// 一旦开始搜索就保持面板打开；0 命中时展示空状态而不是把面板收起来
	setPanelVisibility(true, isDesktop);
	status = "searching";
	isSearching = true;

	if (!initialized || (import.meta.env.PROD && !pagefindLoaded)) {
		await ensurePagefindLoaded();
		if (seq !== searchSeq) return;
	}

	if (import.meta.env.DEV) {
		result = fakeResult;
		status = "ready";
		isSearching = false;
		return;
	}

	if (!initialized || pagefindFailed || !pagefindLoaded || !window.pagefind) {
		result = [];
		status = "error";
		isSearching = false;
		setPanelVisibility(true, isDesktop);
		return;
	}

	try {
		const hits = await runVerifiedSearch(query, window.pagefind);
		if (seq !== searchSeq) return;
		result = hits;
		status = hits.length > 0 ? "ready" : "empty";
	} catch (error) {
		if (seq !== searchSeq) return;
		console.error("Search error:", error);
		result = [];
		status = "error";
	} finally {
		if (seq === searchSeq) isSearching = false;
	}
	if (seq === searchSeq) {
		setPanelVisibility(true, isDesktop);
	}
};

let desktopSearchTimer: ReturnType<typeof setTimeout> | undefined;
let mobileSearchTimer: ReturnType<typeof setTimeout> | undefined;
const SEARCH_DEBOUNCE_MS = 180;

const clearSearchTimer = (isDesktop: boolean) => {
	const timer = isDesktop ? desktopSearchTimer : mobileSearchTimer;
	if (timer) clearTimeout(timer);
	if (isDesktop) desktopSearchTimer = undefined;
	else mobileSearchTimer = undefined;
};

// 输入时防抖，避免每个字符都触发一次 Pagefind 查询与候选校验
const scheduleSearch = (keyword: string, isDesktop: boolean): void => {
	clearSearchTimer(isDesktop);
	if (!keyword.trim()) {
		void search(keyword, isDesktop);
		return;
	}
	const timer = setTimeout(() => {
		if (isDesktop) desktopSearchTimer = undefined;
		else mobileSearchTimer = undefined;
		void search(keyword, isDesktop);
	}, SEARCH_DEBOUNCE_MS);
	if (isDesktop) desktopSearchTimer = timer;
	else mobileSearchTimer = timer;
};

// change / focus 等提交时机立即查询，并取消排队的防抖查询
const flushSearch = (keyword: string, isDesktop: boolean): void => {
	clearSearchTimer(isDesktop);
	void search(keyword, isDesktop);
};

onMount(() => {
	const initializeSearch = () => {
		syncPagefindFlags();
		if (keywordDesktop) search(keywordDesktop, true);
		if (keywordMobile) search(keywordMobile, false);
	};
	const onPagefindReady = () => {
		pagefindFailed = false;
		initializeSearch();
	};
	const onPagefindLoadError = () => {
		pagefindFailed = true;
		initializeSearch();
	};

	const onKeydown = (e: KeyboardEvent) => {
		if (e.isComposing) return;
		const target = e.target as HTMLElement | null;
		const inInput =
			!!target &&
			(target.tagName === "INPUT" ||
				target.tagName === "TEXTAREA" ||
				target.isContentEditable);

		if (
			((e.key === "k" || e.key === "K") && (e.metaKey || e.ctrlKey)) ||
			(e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey && !inInput)
		) {
			if (desktopInputEl && window.innerWidth >= 1024) {
				e.preventDefault();
				void ensurePagefindLoaded();
				desktopInputEl.focus();
				desktopInputEl.select();
			} else if (window.innerWidth < 1024) {
				e.preventDefault();
				void ensurePagefindLoaded();
				const panel = document.getElementById("search-panel");
				if (panel?.classList.contains("float-panel-closed")) togglePanel();
			}
			return;
		}

		const panel = document.getElementById("search-panel");
		const panelOpen =
			!!panel && !panel.classList.contains("float-panel-closed");
		if (panelOpen && result.length > 0 && (inInput || panel.contains(target))) {
			if (e.key === "ArrowDown") {
				e.preventDefault();
				activeIndex = activeIndex < result.length - 1 ? activeIndex + 1 : 0;
				panel
					.querySelectorAll<HTMLElement>(".search-result")
					[activeIndex]?.scrollIntoView({ block: "nearest" });
				return;
			}
			if (e.key === "ArrowUp") {
				e.preventDefault();
				activeIndex = activeIndex > 0 ? activeIndex - 1 : result.length - 1;
				panel
					.querySelectorAll<HTMLElement>(".search-result")
					[activeIndex]?.scrollIntoView({ block: "nearest" });
				return;
			}
			if (e.key === "Home") {
				e.preventDefault();
				activeIndex = 0;
				panel
					.querySelectorAll<HTMLElement>(".search-result")[0]
					?.scrollIntoView({ block: "nearest" });
				return;
			}
			if (e.key === "End") {
				e.preventDefault();
				activeIndex = result.length - 1;
				panel
					.querySelectorAll<HTMLElement>(".search-result")
					[activeIndex]?.scrollIntoView({ block: "nearest" });
				return;
			}
			if (e.key === "Enter" && activeIndex >= 0 && result[activeIndex]) {
				e.preventDefault();
				panel
					.querySelectorAll<HTMLAnchorElement>(".search-result")
					[activeIndex]?.click();
				return;
			}
		}

		if (e.key === "Escape") {
			const inputFocused =
				document.activeElement === desktopInputEl ||
				document.activeElement === mobileInputEl;
			if (panelOpen || inputFocused) {
				closePanel();
				desktopInputEl?.blur();
				mobileInputEl?.blur();
				if (panelOpen && window.innerWidth < 1024) {
					document.getElementById("search-switch")?.focus();
				}
			}
		}
	};
	window.addEventListener("keydown", onKeydown);

	if (import.meta.env.DEV || window.pagefind?.search) {
		initializeSearch();
	} else {
		document.addEventListener("pagefindready", onPagefindReady);
		document.addEventListener("pagefindloaderror", onPagefindLoadError);
	}

	return () => {
		clearSearchTimer(true);
		clearSearchTimer(false);
		window.removeEventListener("keydown", onKeydown);
		document.removeEventListener("pagefindready", onPagefindReady);
		document.removeEventListener("pagefindloaderror", onPagefindLoadError);
	};
});
</script>

<!-- search bar for desktop view -->
<div id="search-bar" role="search" aria-label="站内搜索" class="group hidden lg:flex relative transition-[background-color,box-shadow,border-color] duration-200 items-center h-10 mr-1.5 rounded-[var(--radius-btn)] border border-[var(--border-subtle)]
      bg-black/[0.035] hover:bg-black/[0.055] focus-within:bg-black/[0.045] focus-within:border-[var(--primary)]/40 focus-within:ring-2 focus-within:ring-[var(--primary)]/15
      dark:bg-white/[0.045] dark:hover:bg-white/[0.08] dark:focus-within:bg-white/[0.07]
">
    <svg viewBox="0 0 24 24" class="absolute w-[1.15rem] h-[1.15rem] pointer-events-none ml-3 transition-colors my-auto text-black/55 dark:text-white/55" aria-hidden="true"><path fill="currentColor" d="m19.6 21l-6.3-6.3q-.75.6-1.725.95T9.5 16q-2.725 0-4.612-1.888T3 9.5t1.888-4.612T9.5 3t4.613 1.888T16 9.5q0 1.1-.35 2.075T14.7 13.3l6.3 6.3zM9.5 14q1.875 0 3.188-1.312T14 9.5t-1.312-3.187T9.5 5T6.313 6.313T5 9.5t1.313 3.188T9.5 14"/></svg>
    <input bind:this={desktopInputEl} type="search" aria-label="搜索文章" aria-activedescendant={activeIndex >= 0 ? `search-hit-${activeIndex}` : undefined} enterkeyhint="search" autocomplete="off" spellcheck="false" placeholder="{i18n(I18nKey.search)}" bind:value={keywordDesktop} on:input={(e) => scheduleSearch((e.currentTarget as HTMLInputElement).value, true)} on:change={(e) => flushSearch((e.currentTarget as HTMLInputElement).value, true)} on:focus={() => void ensurePagefindLoaded()}
           class="transition-[width] duration-250 ease-[cubic-bezier(0.22,1,0.36,1)] pl-9 pr-8 text-sm bg-transparent outline-0 placeholder:text-black/55 dark:placeholder:text-white/55
         h-full w-32 active:w-44 focus:w-44 xl:w-40 xl:active:w-52 xl:focus:w-52 text-black/80 dark:text-white/85"
    >
    {#if keywordDesktop}
        <button type="button" aria-label="清空搜索" on:click={() => { keywordDesktop = ""; flushSearch("", true); desktopInputEl?.focus(); }}
                class="absolute right-2 flex items-center justify-center w-6 h-6 rounded-md text-black/50 hover:text-black/85 dark:text-white/50 dark:hover:text-white/90">
            <svg viewBox="0 0 24 24" class="w-3.5 h-3.5" aria-hidden="true"><path fill="currentColor" d="m12 13.4l-4.9 4.9q-.275.275-.7.275t-.7-.275t-.275-.7t.275-.7l4.9-4.9l-4.9-4.9q-.275-.275-.275-.7t.275-.7t.7-.275t.7.275l4.9 4.9l4.9-4.9q.275-.275.7-.275t.7.275t.275.7t-.275.7L13.4 12l4.9 4.9q.275.275.275.7t-.275.7t-.7.275t-.7-.275z"/></svg>
        </button>
    {:else}
        <kbd aria-hidden="true" class="pointer-events-none absolute right-2.5 text-[11px] font-mono px-1.5 py-0.5 rounded border border-[var(--border-subtle)] text-black/60 dark:text-white/60 group-focus-within:opacity-0 transition-opacity">/</kbd>
    {/if}
</div>

<!-- toggle btn for phone/tablet view -->
<button on:click={() => { void ensurePagefindLoaded(); togglePanel(); }} aria-label="搜索" title="搜索" id="search-switch" aria-controls="search-panel" aria-expanded="false"
        class="btn-plain scale-animation lg:!hidden rounded-[var(--radius-btn)] w-10 h-10">
    <svg viewBox="0 0 24 24" class="w-[1.25rem] h-[1.25rem] block" aria-hidden="true"><path fill="currentColor" d="m19.6 21l-6.3-6.3q-.75.6-1.725.95T9.5 16q-2.725 0-4.612-1.888T3 9.5t1.888-4.612T9.5 3t4.613 1.888T16 9.5q0 1.1-.35 2.075T14.7 13.3l6.3 6.3zM9.5 14q1.875 0 3.188-1.312T14 9.5t-1.312-3.187T9.5 5T6.313 6.313T5 9.5t1.313 3.188T9.5 14"/></svg>
</button>

<!-- search panel -->
<div id="search-panel" class="float-panel float-panel-closed search-panel absolute md:w-[32rem]
top-20 left-4 md:left-[unset] right-4 shadow-2xl rounded-2xl p-2" aria-busy={isSearching}>

    <!-- search bar inside panel for phone/tablet -->
    <div id="search-bar-inside" role="search" aria-label="站内搜索" class="flex relative lg:hidden transition-colors items-center h-11 rounded-[var(--radius-btn)]
      border border-[var(--border-subtle)]
      bg-black/[0.04] hover:bg-black/[0.06] focus-within:bg-black/[0.06]
      dark:bg-white/5 dark:hover:bg-white/10 dark:focus-within:bg-white/10
  ">
        <svg viewBox="0 0 24 24" class="absolute w-[1.25rem] h-[1.25rem] pointer-events-none ml-3 transition-colors my-auto text-black/55 dark:text-white/55" aria-hidden="true"><path fill="currentColor" d="m19.6 21l-6.3-6.3q-.75.6-1.725.95T9.5 16q-2.725 0-4.612-1.888T3 9.5t1.888-4.612T9.5 3t4.613 1.888T16 9.5q0 1.1-.35 2.075T14.7 13.3l6.3 6.3zM9.5 14q1.875 0 3.188-1.312T14 9.5t-1.312-3.187T9.5 5T6.313 6.313T5 9.5t1.313 3.188T9.5 14"/></svg>
        <input bind:this={mobileInputEl} type="search" aria-label="搜索文章" aria-activedescendant={activeIndex >= 0 ? `search-hit-${activeIndex}` : undefined} enterkeyhint="search" autocomplete="off" spellcheck="false" placeholder="{i18n(I18nKey.search)}" bind:value={keywordMobile} on:input={(e) => scheduleSearch((e.currentTarget as HTMLInputElement).value, false)} on:change={(e) => flushSearch((e.currentTarget as HTMLInputElement).value, false)} on:focus={() => void ensurePagefindLoaded()}
               class="pl-10 pr-9 w-full h-full text-sm bg-transparent outline-0 placeholder:text-black/55 dark:placeholder:text-white/55 text-black/80 dark:text-white/85"
        >
        {#if keywordMobile}
            <button type="button" aria-label="清空搜索" on:click={() => { keywordMobile = ""; flushSearch("", false); mobileInputEl?.focus(); }}
                    class="absolute right-2 flex items-center justify-center w-8 h-8 rounded-md text-black/50 hover:text-black/85 dark:text-white/50 dark:hover:text-white/90">
                <svg viewBox="0 0 24 24" class="w-4 h-4" aria-hidden="true"><path fill="currentColor" d="m12 13.4l-4.9 4.9q-.275.275-.7.275t-.7-.275t-.275-.7t.275-.7l4.9-4.9l-4.9-4.9q-.275-.275-.275-.7t.275-.7t.7-.275t.7.275l4.9 4.9l4.9-4.9q.275-.275.7-.275t.7.275t.275.7t-.275.7L13.4 12l4.9 4.9q.275.275.275.7t-.275.7t-.7.275t-.7-.275z"/></svg>
            </button>
        {/if}
    </div>

    <!-- 结果数量 / 加载 / 空状态：常驻 live region，读屏可播报变化 -->
    <div class="search-status" class:is-idle={status === "idle" && !isSearching} role="status" aria-live="polite" aria-atomic="true">
        {#if isSearching}<span class="search-spinner" aria-hidden="true"></span>{/if}
        <span>{statusText}</span>
    </div>

    {#if status === "empty"}
        <div class="flex flex-wrap items-center gap-2 px-3 pb-2.5 pt-1 text-xs">
            <span class="text-[var(--secondary)]">直达入口：</span>
            <a href={url("/topics/")} on:click={closePanel} class="tag-pill px-2.5 py-1 rounded-full bg-[var(--btn-regular-bg)] text-[var(--primary-strong)] hover:bg-[var(--btn-regular-bg-hover)]">主题目录</a>
            <a href={url("/archive/")} on:click={closePanel} class="tag-pill px-2.5 py-1 rounded-full bg-[var(--btn-regular-bg)] text-[var(--primary-strong)] hover:bg-[var(--btn-regular-bg-hover)]">时间归档</a>
        </div>
    {/if}

    <!-- search results -->
    {#if result.length > 0}
        <ul class="search-results" aria-label="搜索结果">
            {#each result as item, idx (item.url)}
                <li>
                    <a id={`search-hit-${idx}`} href={item.url}
                       on:click={closePanel}
                       class:is-active={idx === activeIndex}
                       aria-selected={idx === activeIndex}
                       class="button-row search-result group block rounded-xl px-3 py-2.5 hover:bg-[var(--btn-plain-bg-hover)] active:bg-[var(--btn-plain-bg-active)]"
                       class:bg-[var(--btn-plain-bg-hover)]={idx === activeIndex}>
                        <span class="search-result-title">
                            <span class="search-result-name">{item.title}</span>
                            <svg viewBox="0 0 320 512" aria-hidden="true"><path fill="currentColor" d="M310.6 233.4c12.5 12.5 12.5 32.8 0 45.3l-192 192c-12.5 12.5-32.8 12.5-45.3 0s-12.5-32.8 0-45.3L242.7 256L73.4 86.6c-12.5-12.5-12.5-32.8 0-45.3s32.8-12.5 45.3 0l192 192z"/></svg>
                        </span>
                        {#if item.excerpt}
                            <span class="search-result-excerpt">{@html item.excerpt}</span>
                        {/if}
                    </a>
                </li>
            {/each}
        </ul>
    {/if}
</div>

<style>
  input:focus {
    outline: 0;
  }
  input::-webkit-search-cancel-button {
    -webkit-appearance: none;
    appearance: none;
  }
  .search-panel {
    max-height: calc(100vh - 100px);
    overflow-y: auto;
    overscroll-behavior: contain;
  }
  .search-status {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.6rem 0.75rem 0.25rem;
    font-family: var(--font-mono-ui);
    font-size: 0.72rem;
    line-height: 1.5;
    letter-spacing: 0.01em;
    color: var(--secondary);
  }
  .search-status.is-idle {
    padding-top: 0;
    padding-bottom: 0;
    height: 0;
    overflow: hidden;
  }
  .search-spinner {
    width: 11px;
    height: 11px;
    flex: none;
    border-radius: 9999px;
    border: 1.5px solid color-mix(in oklab, var(--primary) 25%, transparent);
    border-top-color: var(--primary);
    animation: search-spin 700ms linear infinite;
  }
  @keyframes search-spin {
    to {
      transform: rotate(360deg);
    }
  }
  .search-results {
    list-style: none;
    margin: 0.25rem 0 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .search-result {
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: 0.22rem;
    text-decoration: none;
  }
  .search-result-title {
    display: flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 1rem;
    font-weight: 700;
    line-height: 1.45;
    color: var(--deep-text);
    transition: color 180ms ease;
  }
  .search-result-name {
    min-width: 0;
    overflow-wrap: anywhere;
  }
  .search-result-title svg {
    width: 0.72rem;
    height: 0.72rem;
    flex: none;
    color: var(--primary-strong, var(--primary));
    transition: transform 200ms ease;
  }
  .search-result:hover .search-result-title {
    color: var(--primary-strong, var(--primary));
  }
  .search-result:hover .search-result-title svg {
    transform: translateX(3px);
  }
  .search-result-excerpt {
    font-size: 0.8125rem;
    line-height: 1.65;
    color: var(--secondary);
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    overflow-wrap: anywhere;
  }
  @media (prefers-reduced-motion: reduce) {
    .search-spinner {
      animation: none;
    }
    .search-result-title,
    .search-result-title svg {
      transition: none;
    }
    .search-result:hover .search-result-title svg {
      transform: none;
    }
  }
</style>
