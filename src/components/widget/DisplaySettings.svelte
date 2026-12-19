<script lang="ts">
import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";
import { getDefaultHue, getHue, setHue } from "@utils/setting-utils";
import { onMount } from "svelte";

// SSR 输出默认色相，组件空闲水合后再读取 localStorage，避免 client:only 留下空面板
let hue = getDefaultHue();
let mounted = false;
let hueFrame = 0;
const defaultHue = getDefaultHue();
const presets = [
	{ name: "玫瑰", value: 345 },
	{ name: "科研蓝", value: 235 },
	{ name: "靛青", value: 195 },
	{ name: "松绿", value: 155 },
	{ name: "赤铜", value: 42 },
];

function resetHue() {
	hue = getDefaultHue();
}

// A high-rate drag can deliver several values before the next paint.
function scheduleHue() {
	if (hueFrame) return;
	hueFrame = requestAnimationFrame(() => {
		hueFrame = 0;
		setHue(hue);
	});
}

onMount(() => {
	mounted = true;
	hue = getHue();
});

$: if (mounted && Number.isFinite(hue)) scheduleHue();
</script>

<div id="display-setting" class="float-panel float-panel-closed absolute w-80 max-w-[calc(100vw-2rem)] right-4 px-4 py-4">
    <div class="flex flex-row gap-2 mb-3 items-center justify-between">
        <div class="flex gap-2 font-bold text-lg text-neutral-900 dark:text-neutral-100 relative ml-3
            before:w-1 before:h-4 before:rounded-md before:bg-[var(--primary)]
            before:absolute before:-left-3 before:top-[0.33rem]"
        >
            {i18n(I18nKey.themeColor)}
            <button aria-label="Reset to Default" disabled={hue === defaultHue} class="reset-btn btn-tonal w-7 h-7 rounded-md"
                    class:opacity-0={hue === defaultHue} class:pointer-events-none={hue === defaultHue} on:click={resetHue}>
                <div class="text-[var(--btn-content)]">
                    <svg viewBox="0 0 512 512" class="w-[0.875rem] h-[0.875rem] block" aria-hidden="true"><path fill="currentColor" d="M125.7 160H176c17.7 0 32 14.3 32 32s-14.3 32-32 32H48c-17.7 0-32-14.3-32-32V64c0-17.7 14.3-32 32-32s32 14.3 32 32v51.2l17.6-17.6c87.5-87.5 229.3-87.5 316.8 0s87.5 229.3 0 316.8s-229.3 87.5-316.8 0c-12.5-12.5-12.5-32.8 0-45.3s32.8-12.5 45.3 0c62.5 62.5 163.8 62.5 226.3 0s62.5-163.8 0-226.3s-163.8-62.5-226.3 0z"/></svg>
                </div>
            </button>
        </div>
        <div class="flex gap-1">
            <div id="hueValue" class="bg-[var(--btn-regular-bg)] border border-[var(--border-subtle)] w-10 h-7 rounded-md flex justify-center
            font-bold text-sm items-center text-[var(--btn-content)] tabular-nums">
                {hue}
            </div>
        </div>
    </div>
    <div class="w-full h-6 bg-[var(--color-selection-bar)] rounded-lg overflow-hidden select-none mb-3">
        <input aria-label={i18n(I18nKey.themeColor)} type="range" min="0" max="360" bind:value={hue}
               class="slider" id="colorSlider" step="5" style="width: 100%; background: transparent;">
    </div>
    <div class="flex items-center justify-between gap-1.5">
        {#each presets as preset}
            <button
                type="button"
                on:click={() => (hue = preset.value)}
                aria-pressed={hue === preset.value}
                class="preset-btn flex-1 inline-flex items-center justify-center gap-1.5 h-7 rounded-md text-xs font-medium border whitespace-nowrap"
                class:bg-[var(--btn-regular-bg)]={hue === preset.value}
                class:text-[var(--primary)]={hue === preset.value}
                class:border-[var(--primary)]={hue === preset.value}
                class:border-[var(--border-subtle)]={hue !== preset.value}
                class:text-[var(--text-75)]={hue !== preset.value}
            >
                <span class="w-2 h-2 rounded-full shrink-0" style={`background: oklch(0.68 0.15 ${preset.value})`}></span>
                <span>{preset.name}</span>
            </button>
        {/each}
    </div>
</div>


<style lang="stylus">
    #display-setting
      @media (pointer: coarse), (max-width: 360px)
        .preset-btn
          flex-direction column
          gap 4px
          min-height 44px

      .preset-btn[aria-pressed="true"] > span:first-child
        box-shadow 0 0 0 2px var(--card-bg), 0 0 0 3px var(--primary)

      input[type="range"]
        -webkit-appearance none
        height 1.5rem
        background-image var(--color-selection-bar)
        transition background-image 0.15s ease-in-out

        /* Input Thumb */
        &::-webkit-slider-thumb
          -webkit-appearance none
          height 1rem
          width 1rem
          border-radius 9999px
          background var(--primary)
          border 2px solid #fff
          box-shadow 0 1px 4px rgba(0, 0, 0, 0.3)
          &:hover
            transform scale(1.08)
          &:active
            transform scale(0.95)

        &::-moz-range-thumb
          -webkit-appearance none
          height 1rem
          width 1rem
          border-radius 9999px
          background var(--primary)
          border 2px solid #fff
          box-shadow 0 1px 4px rgba(0, 0, 0, 0.3)

        &::-ms-thumb
          -webkit-appearance none
          height 1rem
          width 1rem
          border-radius 9999px
          background var(--primary)
          border 2px solid #fff
          box-shadow 0 1px 4px rgba(0, 0, 0, 0.3)

</style>
