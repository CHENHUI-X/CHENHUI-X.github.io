// A quick tap can start and end between paints. Hold only its visual state,
// never the click, and let native scrolling cancel the press immediately.
let pressed: HTMLElement | null = null;
let pointer = -1;
let started = 0;
let releaseTimer = 0;

function release() {
	window.clearTimeout(releaseTimer);
	pressed?.removeAttribute("data-press");
	pressed = null;
	pointer = -1;
}

document.addEventListener("pointerdown", (event) => {
	if (!event.isPrimary || event.button !== 0) return;
	release();
	if (event.pointerType === "mouse" || !(event.target instanceof Element))
		return;
	const control = event.target.closest<HTMLElement>("button, a[href]");
	if (!control || control.matches(':disabled, [aria-disabled="true"]')) return;
	pressed = control;
	pointer = event.pointerId;
	started = performance.now();
	pressed.setAttribute("data-press", "");
});

document.addEventListener("pointerup", (event) => {
	if (pointer !== event.pointerId) return;
	const remaining = 95 - (performance.now() - started);
	if (remaining > 0) releaseTimer = window.setTimeout(release, remaining);
	else release();
});

document.addEventListener("pointercancel", (event) => {
	if (pointer === event.pointerId) release();
});
window.addEventListener("blur", release);
window.addEventListener("pagehide", release);
