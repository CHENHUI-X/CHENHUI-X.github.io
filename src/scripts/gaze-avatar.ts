/**
 * Ultra-lightweight WebGL1 2.5D Live2D-style Avatar Rig (zero external libraries).
 *
 * Features:
 * - True continuous 60/120fps starry-iris cursor tracking inside pixel-exact eye sockets
 *   (zero frame switching, zero crossfade ghosting, preserves real eyelashes & bangs).
 * - 2-pass relief-depth 2.5D head-turn parallax + subtle specular starlight catchlight.
 * - Natural curved anime eyelid blinking (with occasional cute double-blink).
 * - Zero idle CPU/GPU usage: rAF stops completely when gaze settles and between blinks;
 *   IntersectionObserver pauses off-screen avatars; respects prefers-reduced-motion.
 */

const VERT_SRC = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
	vUv = vec2(aPos.x * 0.5 + 0.5, 0.5 - aPos.y * 0.5);
	gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const FRAG_SRC = `
precision mediump float;
varying vec2 vUv;
uniform sampler2D uTex;
uniform sampler2D uMask;
uniform vec2 uGaze;
uniform float uBlink;
uniform float uHover;

void main() {
	// Safe subtle inner zoom so 2.5D parallax never clamps borders
	vec2 uv = (vUv - 0.5) * 0.962 + 0.5;

	// 2-step relief depth parallax for authentic 2.5D head turn
	float d0 = texture2D(uMask, uv).b;
	vec2 roughShift = -uGaze * (d0 - 0.35) * vec2(0.020, 0.016);
	float d1 = texture2D(uMask, clamp(uv + roughShift, 0.002, 0.998)).b;
	float depth = mix(d0, d1, 0.55);

	vec2 headShift = -uGaze * (depth - 0.35) * vec2(0.024, 0.019);
	vec2 wuv = clamp(uv + headShift, 0.002, 0.998);

	vec3 col = texture2D(uTex, wuv).rgb;
	vec3 m = texture2D(uMask, wuv).rgb;
	float aperture = m.r;

	if (aperture > 0.008) {
		// Exact eye-socket local coordinates aligned to character's -10.7 deg head tilt
		vec2 eyeC = wuv.x < 0.5 ? vec2(0.3164, 0.5000) : vec2(0.6895, 0.4355);
		vec2 eyeR = wuv.x < 0.5 ? vec2(0.0898, 0.0820) : vec2(0.0938, 0.0840);
		vec2 dEye = wuv - eyeC;
		const float CS = 0.9820;
		const float SN = 0.1889;
		float lx = (dEye.x * CS - dEye.y * SN) / eyeR.x;
		float ly = (dEye.x * SN + dEye.y * CS) / eyeR.y;

		// Continuous starry-iris slide inside clipped eye socket
		vec2 irisShift = uGaze * vec2(0.0195, 0.0145);
		vec2 irisUv = clamp(wuv - irisShift, 0.002, 0.998);
		float irisMask = smoothstep(0.08, 0.72, texture2D(uMask, irisUv).g);
		vec3 irisCol = texture2D(uTex, irisUv).rgb;

		// Realistic anime sclera with cool upper-lid ambient shadow
		float lidAo = smoothstep(-0.82, 0.18, ly);
		vec3 scleraCol = mix(vec3(0.73, 0.76, 0.87), vec3(0.948, 0.928, 0.952), lidAo);
		scleraCol *= 1.0 - 0.055 * min(1.2, lx * lx);

		vec3 eyeCol = mix(scleraCol, irisCol, irisMask);

		// Dynamic wet-eye optical catchlight tracking slightly faster than iris
		vec2 glintPos = vec2(-0.20, -0.28) + uGaze * vec2(0.30, 0.22);
		vec2 dg = (vec2(lx, ly) - glintPos) * 5.0;
		float glint = exp(-dot(dg, dg));
		eyeCol += vec3(0.96, 0.98, 1.0) * glint * (0.24 + 0.20 * uHover) * irisMask;

		// Curved anime eyelid blink sweep
		if (uBlink > 0.002) {
			float arch = -0.20 * (1.0 - min(1.0, lx * lx));
			float lidEdge = mix(-1.12, 0.78, uBlink) + arch * (1.0 - 0.55 * uBlink);
			float lowerEdge = mix(1.08, 0.75, uBlink);

			float upperClosed = 1.0 - smoothstep(lidEdge - 0.065, lidEdge + 0.065, ly);
			float lowerClosed = smoothstep(lowerEdge - 0.055, lowerEdge + 0.055, ly);
			float closed = clamp(upperClosed + lowerClosed, 0.0, 1.0);

			vec3 lidSkin = mix(vec3(0.80, 0.72, 0.79), vec3(0.875, 0.775, 0.815), smoothstep(-0.9, 0.7, ly));
			float lashDist = (ly - lidEdge) / 0.08;
			float lash = exp(-lashDist * lashDist) * smoothstep(0.02, 0.18, uBlink) * (1.0 - smoothstep(0.72, 1.04, abs(lx)));
			vec3 closedCol = mix(lidSkin, vec3(0.14, 0.17, 0.30), lash * 0.92);

			eyeCol = mix(eyeCol, closedCol, closed);
		}

		col = mix(col, eyeCol, smoothstep(0.05, 0.86, aperture));
	}

	// Subtle directional specular sheen across hair & face as head turns
	vec2 lit = (vUv - 0.5) * 2.0;
	float rim = dot(lit, uGaze) * 0.028 * depth;
	col = clamp(col + vec3(rim), 0.0, 1.0);

	gl_FragColor = vec4(col, 1.0);
}
`;

const RADIUS_X = 270;
const RADIUS_Y = 230;
const IDLE_RETURN_MS = 3800;
const BLINK_DURATION_MS = 175;

interface RigInstance {
	canvas: HTMLCanvasElement;
	uGazeLoc: WebGLUniformLocation | null;
	uBlinkLoc: WebGLUniformLocation | null;
	uHoverLoc: WebGLUniformLocation | null;
	ready: boolean;
	visible: boolean;
	cx: number;
	cy: number;
	rectDirty: boolean;
	lastRectAt: number;
	dynamicRect: boolean;
	gx: number;
	gy: number;
	tx: number;
	ty: number;
	hover: number;
	targetHover: number;
	blinkStart: number;
	blinkVal: number;
	doubleBlinkPending: boolean;
	blinkTimer: number;
	idleTimer: number;
	lastMoveAt: number;
	rafId: number;
	lastTime: number;
	tiltDegX: number;
	tiltDegY: number;
	destroy: (releaseContext?: boolean) => void;
	refresh: () => void;
}

const instances = new WeakMap<HTMLCanvasElement, RigInstance>();
const imageCache = new Map<string, Promise<HTMLImageElement>>();

function loadImage(src: string): Promise<HTMLImageElement> {
	const cached = imageCache.get(src);
	if (cached) return cached;
	const promise = new Promise<HTMLImageElement>((resolve, reject) => {
		const img = new Image();
		img.decoding = "async";
		img.onload = () => {
			if (typeof img.decode === "function") {
				img.decode().then(
					() => resolve(img),
					() => resolve(img),
				);
			} else {
				resolve(img);
			}
		};
		img.onerror = (err) => {
			imageCache.delete(src);
			reject(err);
		};
		img.src = src;
	});
	imageCache.set(src, promise);
	return promise;
}

function compileShader(
	gl: WebGLRenderingContext,
	type: number,
	source: string,
): WebGLShader | null {
	const shader = gl.createShader(type);
	if (!shader) return null;
	gl.shaderSource(shader, source);
	gl.compileShader(shader);
	if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
		gl.deleteShader(shader);
		return null;
	}
	return shader;
}

function uploadTexture(
	gl: WebGLRenderingContext,
	unit: number,
	img: HTMLImageElement,
): WebGLTexture | null {
	const tex = gl.createTexture();
	if (!tex) return null;
	gl.activeTexture(gl.TEXTURE0 + unit);
	gl.bindTexture(gl.TEXTURE_2D, tex);
	gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
	gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
	return tex;
}

function findBaseImageSrc(canvas: HTMLCanvasElement): string | null {
	if (canvas.dataset.gazeSrc) return canvas.dataset.gazeSrc;
	const siblingImg =
		canvas.parentElement?.querySelector<HTMLImageElement>("img");
	return siblingImg?.currentSrc || siblingImg?.getAttribute("src") || null;
}

function mountGazeCanvas(canvas: HTMLCanvasElement): void {
	if (instances.has(canvas)) return;
	if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

	const maskSrc = canvas.dataset.gazeMask;
	const baseSrc = findBaseImageSrc(canvas);
	if (!maskSrc || !baseSrc) return;

	const gl = canvas.getContext("webgl", {
		alpha: false,
		antialias: false,
		depth: false,
		stencil: false,
		preserveDrawingBuffer: false,
		powerPreference: "low-power",
	});
	if (!gl) return;

	const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
	const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
	const program = vs && fs ? gl.createProgram() : null;
	if (!program || !vs || !fs) {
		gl.deleteShader(vs);
		gl.deleteShader(fs);
		return;
	}
	gl.attachShader(program, vs);
	gl.attachShader(program, fs);
	gl.linkProgram(program);
	gl.deleteShader(vs);
	gl.deleteShader(fs);
	if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
		gl.deleteProgram(program);
		return;
	}

	const buf = gl.createBuffer();
	if (!buf) {
		gl.deleteProgram(program);
		return;
	}
	gl.bindBuffer(gl.ARRAY_BUFFER, buf);
	// Single fullscreen triangle covering [-1, 1] with zero seam
	gl.bufferData(
		gl.ARRAY_BUFFER,
		new Float32Array([-1, -1, 3, -1, -1, 3]),
		gl.STATIC_DRAW,
	);

	gl.useProgram(program);
	const aPos = gl.getAttribLocation(program, "aPos");
	gl.enableVertexAttribArray(aPos);
	gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

	gl.uniform1i(gl.getUniformLocation(program, "uTex"), 0);
	gl.uniform1i(gl.getUniformLocation(program, "uMask"), 1);

	const dpr = Math.min(window.devicePixelRatio || 1, 2);
	const cssExtent = Math.max(
		canvas.clientWidth || 180,
		canvas.clientHeight || 180,
	);
	const size = Math.min(512, Math.max(128, Math.round(cssExtent * dpr)));
	canvas.width = size;
	canvas.height = size;
	gl.viewport(0, 0, size, size);

	const inst: RigInstance = {
		canvas,
		uGazeLoc: gl.getUniformLocation(program, "uGaze"),
		uBlinkLoc: gl.getUniformLocation(program, "uBlink"),
		uHoverLoc: gl.getUniformLocation(program, "uHover"),
		ready: false,
		visible: true,
		cx: 0,
		cy: 0,
		rectDirty: true,
		lastRectAt: 0,
		dynamicRect: canvas.dataset.gazeDynamic === "true",
		gx: 0,
		gy: 0,
		tx: 0,
		ty: 0,
		hover: 0,
		targetHover: 0,
		blinkStart: 0,
		blinkVal: 0,
		doubleBlinkPending: false,
		blinkTimer: 0,
		idleTimer: 0,
		lastMoveAt: 0,
		rafId: 0,
		lastTime: 0,
		tiltDegX: Number(canvas.dataset.gazeTiltX ?? "4.8"),
		tiltDegY: Number(canvas.dataset.gazeTiltY ?? "5.8"),
		destroy: () => {},
		refresh: () => {},
	};

	let texBase: WebGLTexture | null = null;
	let texMask: WebGLTexture | null = null;

	const updateRect = (now: number) => {
		if (!inst.rectDirty && (!inst.dynamicRect || now - inst.lastRectAt < 180)) {
			return;
		}
		const rect = canvas.getBoundingClientRect();
		if (rect.width === 0 || rect.height === 0) return;
		inst.cx = rect.left + rect.width * 0.5;
		inst.cy = rect.top + rect.height * 0.5;
		inst.rectDirty = false;
		inst.lastRectAt = now;
	};

	// This canvas owns one program. WebGL keeps uniforms across draws, including
	// blink-only frames where the gaze, hover and CSS transform stay unchanged.
	let lastX = Number.NaN;
	let lastY = Number.NaN;
	let lastBlink = Number.NaN;
	let lastHover = Number.NaN;
	const drawFrame = () => {
		if (!inst.ready) return;
		const gazeChanged = lastX !== inst.gx || lastY !== inst.gy;
		const hoverChanged = lastHover !== inst.hover;
		if (gazeChanged) {
			gl.uniform2f(inst.uGazeLoc, inst.gx, inst.gy);
			lastX = inst.gx;
			lastY = inst.gy;
		}
		if (lastBlink !== inst.blinkVal) {
			gl.uniform1f(inst.uBlinkLoc, inst.blinkVal);
			lastBlink = inst.blinkVal;
		}
		if (hoverChanged) {
			gl.uniform1f(inst.uHoverLoc, inst.hover);
			lastHover = inst.hover;
		}
		gl.drawArrays(gl.TRIANGLES, 0, 3);

		if (!gazeChanged && !hoverChanged) return;
		const rotY = (inst.gx * inst.tiltDegY).toFixed(2);
		const rotX = (-inst.gy * inst.tiltDegX).toFixed(2);
		const scale = (1.02 + inst.hover * 0.02).toFixed(3);
		canvas.style.transform = `perspective(560px) scale(${scale}) rotateY(${rotY}deg) rotateX(${rotX}deg)`;
	};

	// Swup 保留侧栏卡片时，画布会被移出再插回，需要按新位置重绘一帧
	inst.refresh = () => {
		inst.rectDirty = true;
		drawFrame();
	};

	const scheduleNextBlink = (delayMs?: number) => {
		if (inst.blinkTimer) {
			window.clearTimeout(inst.blinkTimer);
			inst.blinkTimer = 0;
		}
		if (!inst.visible || document.hidden) return;
		const wait = delayMs ?? 3400 + Math.random() * 2800;
		inst.blinkTimer = window.setTimeout(() => {
			inst.blinkTimer = 0;
			if (!canvas.isConnected) {
				inst.destroy();
				return;
			}
			if (inst.ready && inst.visible && !document.hidden) {
				inst.blinkStart = performance.now();
				inst.doubleBlinkPending = delayMs === undefined && Math.random() < 0.2;
				scheduleTick();
			} else if (inst.visible && !document.hidden) {
				scheduleNextBlink();
			}
		}, wait);
	};

	const tick = (now: number) => {
		inst.rafId = 0;
		if (!canvas.isConnected) {
			inst.destroy();
			return;
		}
		if (!inst.ready || !inst.visible || document.hidden) return;

		const dt =
			inst.lastTime > 0
				? Math.min(48, Math.max(4, now - inst.lastTime))
				: 16.67;
		inst.lastTime = now;

		// Exponential damping + velocity clamp for silky 60/120fps tracking
		const factor = 1 - Math.exp(-dt / 88);
		const maxStep = 0.16 * (dt / 16.67);
		inst.gx += Math.max(
			-maxStep,
			Math.min(maxStep, (inst.tx - inst.gx) * factor),
		);
		inst.gy += Math.max(
			-maxStep,
			Math.min(maxStep, (inst.ty - inst.gy) * factor),
		);
		inst.hover += (inst.targetHover - inst.hover) * (1 - Math.exp(-dt / 110));

		// Smooth fast-close, spring-open anime blink curve
		let blinking = false;
		if (inst.blinkStart > 0) {
			const p = (now - inst.blinkStart) / BLINK_DURATION_MS;
			if (p >= 1) {
				inst.blinkStart = 0;
				inst.blinkVal = 0;
				if (inst.doubleBlinkPending) {
					inst.doubleBlinkPending = false;
					scheduleNextBlink(135);
				} else {
					scheduleNextBlink();
				}
			} else {
				blinking = true;
				// Close quickly (first 38%), open smoothly (remaining 62%)
				inst.blinkVal =
					p < 0.38
						? Math.sin((p / 0.38) * Math.PI * 0.5)
						: Math.cos(((p - 0.38) / 0.62) * Math.PI * 0.5);
			}
		}

		const rem =
			Math.abs(inst.tx - inst.gx) +
			Math.abs(inst.ty - inst.gy) +
			Math.abs(inst.targetHover - inst.hover);

		if (!blinking && rem < 0.0018) {
			inst.gx = inst.tx;
			inst.gy = inst.ty;
			inst.hover = inst.targetHover;
			inst.blinkVal = 0;
			drawFrame();
			scheduleIdleReturn(now);
			return;
		}

		drawFrame();
		inst.rafId = window.requestAnimationFrame(tick);
	};

	const scheduleTick = () => {
		if (!inst.ready || !inst.visible || inst.rafId !== 0) return;
		inst.lastTime = 0;
		inst.rafId = window.requestAnimationFrame(tick);
	};

	const scheduleIdleReturn = (now: number) => {
		if (inst.idleTimer) {
			window.clearTimeout(inst.idleTimer);
			inst.idleTimer = 0;
		}
		if (inst.tx === 0 && inst.ty === 0) return;
		const delay = Math.max(50, IDLE_RETURN_MS - (now - inst.lastMoveAt));
		inst.idleTimer = window.setTimeout(() => {
			inst.idleTimer = 0;
			if (!canvas.isConnected) {
				inst.destroy();
				return;
			}
			const elapsed = performance.now() - inst.lastMoveAt;
			if (elapsed < IDLE_RETURN_MS - 32) {
				scheduleIdleReturn(performance.now());
				return;
			}
			inst.tx = 0;
			inst.ty = 0;
			scheduleTick();
		}, delay);
	};

	const onPointerMove = (e: PointerEvent) => {
		if (!canvas.isConnected) {
			inst.destroy();
			return;
		}
		if (!inst.ready || !inst.visible) return;
		const now = performance.now();
		updateRect(now);
		const dx = e.clientX - inst.cx;
		const dy = e.clientY - inst.cy;
		// 光标远离头像时 tanh 已饱和（误差 < 0.5%），直接用 ±1 让目标恒定，
		// 这样鼠标在远处移动时 rAF 能及时停下，观感无差异
		const farX = Math.abs(dx) > RADIUS_X * 3;
		const farY = Math.abs(dy) > RADIUS_Y * 3;
		const nextX = farX ? Math.sign(dx) : Math.tanh(dx / RADIUS_X);
		const nextY = farY ? Math.sign(dy) : Math.tanh(dy / RADIUS_Y);
		inst.lastMoveAt = now;
		// Saturated target + settled gaze: no rAF or canvas write is needed.
		if (nextX === inst.tx && nextY === inst.ty && inst.rafId === 0) return;
		inst.tx = nextX;
		inst.ty = nextY;
		if (inst.idleTimer) {
			window.clearTimeout(inst.idleTimer);
			inst.idleTimer = 0;
		}
		scheduleTick();
		if (inst.rafId === 0) {
			scheduleIdleReturn(now);
		}
	};

	const onPointerLeave = () => {
		inst.tx = 0;
		inst.ty = 0;
		inst.targetHover = 0;
		scheduleTick();
	};

	const hoverTarget = canvas.parentElement ?? canvas;
	const onHoverEnter = () => {
		inst.targetHover = 1;
		scheduleTick();
	};
	const onHoverLeave = () => {
		inst.targetHover = 0;
		scheduleTick();
	};

	const onViewportChange = () => {
		inst.rectDirty = true;
	};

	const onVisibilityChange = () => {
		if (!inst.ready) return;
		if (!inst.visible || document.hidden) {
			if (inst.rafId) window.cancelAnimationFrame(inst.rafId);
			if (inst.blinkTimer) window.clearTimeout(inst.blinkTimer);
			inst.rafId = 0;
			inst.blinkTimer = 0;
			return;
		}
		inst.rectDirty = true;
		if (!inst.blinkTimer && !inst.blinkStart) {
			scheduleNextBlink(2200 + Math.random() * 1400);
		}
		// Finish an interrupted blink or tilt even when the pointer stays still.
		if (
			inst.blinkStart ||
			inst.targetHover !== inst.hover ||
			inst.tx !== inst.gx ||
			inst.ty !== inst.gy
		) {
			scheduleTick();
		}
	};

	const observer = new IntersectionObserver(
		(entries) => {
			const entry = entries[entries.length - 1];
			if (!entry) return;
			inst.visible = entry.isIntersecting;
			onVisibilityChange();
		},
		{ rootMargin: "120px" },
	);
	observer.observe(canvas);

	window.addEventListener("pointermove", onPointerMove, { passive: true });
	document.documentElement.addEventListener("mouseleave", onPointerLeave, {
		passive: true,
	});
	window.addEventListener("blur", onPointerLeave, { passive: true });
	window.addEventListener("resize", onViewportChange, { passive: true });
	window.addEventListener("scroll", onViewportChange, { passive: true });
	document.addEventListener("visibilitychange", onVisibilityChange);
	hoverTarget.addEventListener("mouseenter", onHoverEnter, { passive: true });
	hoverTarget.addEventListener("mouseleave", onHoverLeave, { passive: true });

	const onContextLost = (event: Event) => {
		event.preventDefault();
		inst.destroy(false);
		canvas.addEventListener(
			"webglcontextrestored",
			() => {
				if (canvas.isConnected) mountGazeCanvas(canvas);
			},
			{ once: true },
		);
	};
	canvas.addEventListener("webglcontextlost", onContextLost);

	inst.destroy = (releaseContext = true) => {
		if (instances.get(canvas) !== inst) return;
		inst.ready = false;
		delete canvas.dataset.gazeReady;
		canvas.removeEventListener("webglcontextlost", onContextLost);
		if (inst.rafId !== 0) window.cancelAnimationFrame(inst.rafId);
		if (inst.idleTimer) window.clearTimeout(inst.idleTimer);
		if (inst.blinkTimer) window.clearTimeout(inst.blinkTimer);
		observer.disconnect();
		window.removeEventListener("pointermove", onPointerMove);
		document.documentElement.removeEventListener("mouseleave", onPointerLeave);
		window.removeEventListener("blur", onPointerLeave);
		window.removeEventListener("resize", onViewportChange);
		window.removeEventListener("scroll", onViewportChange);
		document.removeEventListener("visibilitychange", onVisibilityChange);
		hoverTarget.removeEventListener("mouseenter", onHoverEnter);
		hoverTarget.removeEventListener("mouseleave", onHoverLeave);
		if (texBase) gl.deleteTexture(texBase);
		if (texMask) gl.deleteTexture(texMask);
		gl.deleteBuffer(buf);
		gl.deleteProgram(program);
		// Only discard the context when retiring the canvas. A failed image load
		// can be retried on the same profile card on the next Swup visit.
		if (releaseContext) gl.getExtension("WEBGL_lose_context")?.loseContext();
		instances.delete(canvas);
	};

	instances.set(canvas, inst);

	Promise.all([loadImage(baseSrc), loadImage(maskSrc)])
		.then(([baseImg, maskImg]) => {
			if (instances.get(canvas) !== inst) return;
			if (!canvas.isConnected) {
				inst.destroy();
				return;
			}
			texBase = uploadTexture(gl, 0, baseImg);
			texMask = uploadTexture(gl, 1, maskImg);
			if (!texBase || !texMask) {
				inst.destroy(false);
				return;
			}
			inst.ready = true;
			inst.rectDirty = true;
			drawFrame();
			canvas.dataset.gazeReady = "true";
			if (inst.visible && !document.hidden) {
				scheduleNextBlink(2600 + Math.random() * 1400);
			}
		})
		.catch(() => {
			inst.destroy(false);
		});
}

export function destroyGazeAvatars(): void {
	const canvases = document.querySelectorAll<HTMLCanvasElement>(
		"canvas[data-gaze-mask]",
	);
	for (const canvas of canvases) {
		instances.get(canvas)?.destroy();
	}
}

export function initGazeAvatars(): void {
	const canvases = document.querySelectorAll<HTMLCanvasElement>(
		"canvas[data-gaze-mask]",
	);
	for (const canvas of canvases) {
		const existing = instances.get(canvas);
		if (existing) {
			existing.refresh();
			continue;
		}
		mountGazeCanvas(canvas);
	}
}
