import {
	AUTO_MODE,
	DARK_MODE,
	DEFAULT_THEME,
	LIGHT_MODE,
} from "@constants/constants.ts";
import { expressiveCodeConfig, siteConfig } from "@/config";
import type { LIGHT_DARK_MODE } from "@/types/config";

export function getDefaultHue(): number {
	const fallback = String(siteConfig.themeColor.hue ?? 250);
	if (typeof document === "undefined") return Number.parseInt(fallback, 10);
	const configCarrier = document.getElementById("config-carrier");
	return Number.parseInt(configCarrier?.dataset.hue || fallback, 10);
}

export function getHue(): number {
	if (typeof localStorage === "undefined") return getDefaultHue();
	let stored: string | null = null;
	try {
		stored = localStorage.getItem("hue");
	} catch {
		stored = null;
	}
	if (!stored) return getDefaultHue();
	const parsed = Number.parseInt(stored, 10);
	return Number.isFinite(parsed) ? parsed : getDefaultHue();
}

let hueSaveTimer: ReturnType<typeof setTimeout> | undefined;

export function setHue(hue: number): void {
	const r = document.querySelector(":root") as HTMLElement | null;
	if (!r) return;
	r.style.setProperty("--hue", String(hue));
	// 拖动滑杆时每步都同步写 localStorage 会拖慢输入，合并到一次写入
	if (hueSaveTimer) clearTimeout(hueSaveTimer);
	hueSaveTimer = setTimeout(() => {
		hueSaveTimer = undefined;
		try {
			localStorage.setItem("hue", String(hue));
		} catch {
			// private mode / quota
		}
	}, 120);
}

export function applyThemeToDocument(theme: LIGHT_DARK_MODE): void {
	switch (theme) {
		case LIGHT_MODE:
			document.documentElement.classList.remove("dark");
			break;
		case DARK_MODE:
			document.documentElement.classList.add("dark");
			break;
		case AUTO_MODE:
			if (window.matchMedia("(prefers-color-scheme: dark)").matches) {
				document.documentElement.classList.add("dark");
			} else {
				document.documentElement.classList.remove("dark");
			}
			break;
	}

	// Set the theme for Expressive Code
	document.documentElement.setAttribute(
		"data-theme",
		expressiveCodeConfig.theme,
	);
}

export function setTheme(theme: LIGHT_DARK_MODE): void {
	localStorage.setItem("theme", theme);
	applyThemeToDocument(theme);
	document.dispatchEvent(new CustomEvent("theme-change"));
}

export function getStoredTheme(): LIGHT_DARK_MODE {
	return (localStorage.getItem("theme") as LIGHT_DARK_MODE) || DEFAULT_THEME;
}
