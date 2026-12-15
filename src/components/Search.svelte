<script lang="ts">
import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";
import { url } from "@utils/url-utils.ts";
import { onMount } from "svelte";
import type { SearchResult } from "@/global";

let keywordDesktop = "";
let keywordMobile = "";
let result: SearchResult[] = [];
let isSearching = false;
let pagefindLoaded = false;
let initialized = false;

let desktopInputEl: HTMLInputElement | null = null;
let mobileInputEl: HTMLInputElement | null = null;
let pagefindPromise: Promise<void> | null = null;
let searchSeq = 0;

const syncPagefindFlags = () => {
	initialized = true;
	pagefindLoaded =
		typeof window !== "undefined" &&
		!!window.pagefind &&
		typeof window.pagefind.search === "function";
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
				syncPagefindFlags();
			},
		);
	}
	await pagefindPromise;
};

const fakeResult: SearchResult[] = [
	{
		url: url("/"),
		meta: {
			title: "开发环境示例结果",
		},
		excerpt: "全文搜索索引仅在生产构建时生成（使用 <mark>pnpm build</mark>）。",
	},
	{
		url: url("/topics/"),
		meta: {
			title: "按专题浏览全部文章",
		},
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
	const panel = document.getElementById("search-panel");
	if (!panel || !isDesktop) return;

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
		isSearching = false;
		return;
	}

	if (!initialized || (import.meta.env.PROD && !pagefindLoaded)) {
		await ensurePagefindLoaded();
		if (seq !== searchSeq) return;
	}

	if (!initialized) {
		return;
	}

	isSearching = true;

	try {
		let searchResults: SearchResult[] = [];

		if (import.meta.env.PROD && pagefindLoaded && window.pagefind) {
			const response = await window.pagefind.search(query);
			if (seq !== searchSeq) return;
			searchResults = await Promise.all(
				response.results.map((item) => item.data()),
			);
			if (seq !== searchSeq) return;
		} else if (import.meta.env.DEV) {
			searchResults = fakeResult;
		} else {
			searchResults = [];
			console.error("Pagefind is not available in production environment.");
		}

		result = searchResults;
		setPanelVisibility(result.length > 0, isDesktop);
	} catch (error) {
		if (seq !== searchSeq) return;
		console.error("Search error:", error);
		result = [];
		setPanelVisibility(false, isDesktop);
	} finally {
		if (seq === searchSeq) isSearching = false;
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

// 输入时防抖，避免每个字符都触发一次 Pagefind 查询与结果解码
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
		initialized = true;
		pagefindLoaded =
			typeof window !== "undefined" &&
			!!window.pagefind &&
			typeof window.pagefind.search === "function";
		if (keywordDesktop) search(keywordDesktop, true);
		if (keywordMobile) search(keywordMobile, false);
	};

	const onKeydown = (e: KeyboardEvent) => {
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
			}
			return;
		}

		if (e.key === "Escape") {
			const panel = document.getElementById("search-panel");
			if (panel && !panel.classList.contains("float-panel-closed")) {
				closePanel();
				desktopInputEl?.blur();
				mobileInputEl?.blur();
				// 移动端把焦点还给触发按钮，键盘操作可预测
				if (window.innerWidth < 1024) {
					document.getElementById("search-switch")?.focus();
				}
			}
		}
	};
	window.addEventListener("keydown", onKeydown);

	if (import.meta.env.DEV || window.pagefind?.search) {
		initializeSearch();
	} else {
		document.addEventListener("pagefindready", initializeSearch);
		document.addEventListener("pagefindloaderror", initializeSearch);
	}

	return () => {
		clearSearchTimer(true);
		clearSearchTimer(false);
		window.removeEventListener("keydown", onKeydown);
		document.removeEventListener("pagefindready", initializeSearch);
		document.removeEventListener("pagefindloaderror", initializeSearch);
	};
});
</script>

<!-- search bar for desktop view -->
<div id="search-bar" on:pointerenter={() => void ensurePagefindLoaded()} class="group hidden lg:flex relative transition-[background-color,box-shadow,border-color] duration-200 items-center h-10 mr-1.5 rounded-[var(--radius-btn)] border border-[var(--border-subtle)]
      bg-black/[0.035] hover:bg-black/[0.055] focus-within:bg-black/[0.045] focus-within:border-[var(--primary)]/40 focus-within:ring-2 focus-within:ring-[var(--primary)]/15
      dark:bg-white/[0.045] dark:hover:bg-white/[0.08] dark:focus-within:bg-white/[0.07]
">
    <svg viewBox="0 0 24 24" class="absolute w-[1.15rem] h-[1.15rem] pointer-events-none ml-3 transition-colors my-auto text-black/40 dark:text-white/40" aria-hidden="true"><path fill="currentColor" d="m19.6 21l-6.3-6.3q-.75.6-1.725.95T9.5 16q-2.725 0-4.612-1.888T3 9.5t1.888-4.612T9.5 3t4.613 1.888T16 9.5q0 1.1-.35 2.075T14.7 13.3l6.3 6.3zM9.5 14q1.875 0 3.188-1.312T14 9.5t-1.312-3.187T9.5 5T6.313 6.313T5 9.5t1.313 3.188T9.5 14"/></svg>
    <input bind:this={desktopInputEl} placeholder="{i18n(I18nKey.search)}" bind:value={keywordDesktop} on:input={(e) => scheduleSearch((e.currentTarget as HTMLInputElement).value, true)} on:change={(e) => flushSearch((e.currentTarget as HTMLInputElement).value, true)} on:focus={(e) => { void ensurePagefindLoaded(); flushSearch((e.currentTarget as HTMLInputElement).value, true); }}
           class="transition-[width] duration-250 ease-[cubic-bezier(0.22,1,0.36,1)] pl-9 pr-8 text-sm bg-transparent outline-0
         h-full w-28 active:w-32 focus:w-32 xl:w-32 xl:active:w-44 xl:focus:w-44 text-black/75 dark:text-white/80"
    >
    <kbd class="pointer-events-none absolute right-2.5 text-[10px] font-mono px-1.5 py-0.5 rounded border border-[var(--border-subtle)] text-black/40 dark:text-white/40 group-focus-within:opacity-0 transition-opacity">/</kbd>
</div>

<!-- toggle btn for phone/tablet view -->
<button on:pointerenter={() => void ensurePagefindLoaded()} on:click={() => { void ensurePagefindLoaded(); togglePanel(); }} aria-label="Search Panel" id="search-switch" aria-controls="search-panel" aria-expanded="false"
        class="btn-plain scale-animation lg:!hidden rounded-[var(--radius-btn)] w-10 h-10">
    <svg viewBox="0 0 24 24" class="w-[1.25rem] h-[1.25rem] block" aria-hidden="true"><path fill="currentColor" d="m19.6 21l-6.3-6.3q-.75.6-1.725.95T9.5 16q-2.725 0-4.612-1.888T3 9.5t1.888-4.612T9.5 3t4.613 1.888T16 9.5q0 1.1-.35 2.075T14.7 13.3l6.3 6.3zM9.5 14q1.875 0 3.188-1.312T14 9.5t-1.312-3.187T9.5 5T6.313 6.313T5 9.5t1.313 3.188T9.5 14"/></svg>
</button>

<!-- search panel -->
<div id="search-panel" class="float-panel float-panel-closed search-panel absolute md:w-[30rem]
top-20 left-4 md:left-[unset] right-4 shadow-2xl rounded-2xl p-2">

    <!-- search bar inside panel for phone/tablet -->
    <div id="search-bar-inside" class="flex relative lg:hidden transition-colors items-center h-11 rounded-[var(--radius-btn)]
      border border-[var(--border-subtle)]
      bg-black/[0.04] hover:bg-black/[0.06] focus-within:bg-black/[0.06]
      dark:bg-white/5 dark:hover:bg-white/10 dark:focus-within:bg-white/10
  ">
        <svg viewBox="0 0 24 24" class="absolute w-[1.25rem] h-[1.25rem] pointer-events-none ml-3 transition-colors my-auto text-black/35 dark:text-white/35" aria-hidden="true"><path fill="currentColor" d="m19.6 21l-6.3-6.3q-.75.6-1.725.95T9.5 16q-2.725 0-4.612-1.888T3 9.5t1.888-4.612T9.5 3t4.613 1.888T16 9.5q0 1.1-.35 2.075T14.7 13.3l6.3 6.3zM9.5 14q1.875 0 3.188-1.312T14 9.5t-1.312-3.187T9.5 5T6.313 6.313T5 9.5t1.313 3.188T9.5 14"/></svg>
        <input bind:this={mobileInputEl} placeholder="{i18n(I18nKey.search)}" bind:value={keywordMobile} on:input={(e) => scheduleSearch((e.currentTarget as HTMLInputElement).value, false)} on:change={(e) => flushSearch((e.currentTarget as HTMLInputElement).value, false)} on:focus={() => void ensurePagefindLoaded()}
               class="pl-10 pr-3 w-full h-full text-sm bg-transparent outline-0 text-black/75 dark:text-white/80"
        >
    </div>

    <!-- search results -->
    {#each result as item}
        <a href={item.url}
           on:click={closePanel}
           class="button-row first-of-type:mt-2 lg:first-of-type:mt-0 group block
       rounded-xl text-lg px-3 py-2 hover:bg-[var(--btn-plain-bg-hover)] active:bg-[var(--btn-plain-bg-active)]">
            <div class="transition text-90 inline-flex font-bold group-hover:text-[var(--primary)]">
                {item.meta.title}<svg viewBox="0 0 320 512" class="transition w-[0.75rem] h-[0.75rem] translate-x-1 my-auto text-[var(--primary)] shrink-0" aria-hidden="true"><path fill="currentColor" d="M310.6 233.4c12.5 12.5 12.5 32.8 0 45.3l-192 192c-12.5 12.5-32.8 12.5-45.3 0s-12.5-32.8 0-45.3L242.7 256L73.4 86.6c-12.5-12.5-12.5-32.8 0-45.3s32.8-12.5 45.3 0l192 192z"/></svg>
            </div>
            <div class="transition text-sm text-50">
                {@html item.excerpt}
            </div>
        </a>
    {/each}
</div>

<style>
  input:focus {
    outline: 0;
  }
  .search-panel {
    max-height: calc(100vh - 100px);
    overflow-y: auto;
  }
</style>
