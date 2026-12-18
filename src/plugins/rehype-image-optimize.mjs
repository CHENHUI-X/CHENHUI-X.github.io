import { existsSync } from "node:fs";
import path from "node:path";
import sharp from "sharp";
import { visit } from "unist-util-visit";

const PUBLIC_DIR = path.resolve(process.cwd(), "public");
const dimCache = new Map();
const RESPONSIVE_WIDTHS = [480, 720, 1080, 1440];
const IMAGE_SIZES = "(max-width: 767px) calc(100vw - 3.75rem), 744px";
/** 宽幅动画在手机上保留可读细节，由外层容器横向滚动查看 */
const WIDE_ANIMATION_MIN_ASPECT = 1.9;

async function getDimensions(absPath) {
	if (dimCache.has(absPath)) {
		return dimCache.get(absPath);
	}
	const promise = (async () => {
		try {
			const meta = await sharp(absPath).metadata();
			const width = meta.width;
			const height = meta.pageHeight || meta.height;
			if (!width || !height) return null;
			return { width, height };
		} catch {
			return null;
		}
	})();
	dimCache.set(absPath, promise);
	return promise;
}

function el(tagName, properties, children = []) {
	return { type: "element", tagName, properties, children };
}

function cleanProperties(properties) {
	const result = {};
	for (const [key, value] of Object.entries(properties)) {
		if (value !== undefined && value !== null) result[key] = value;
	}
	return result;
}

function iconSvg(kind) {
	const paths =
		kind === "play"
			? [
					el("path", {
						d: "M2 1.4v11.2a.65.65 0 0 0 .99.55l9.1-5.6a.65.65 0 0 0 0-1.1L2.99.85A.65.65 0 0 0 2 1.4Z",
						fill: "currentColor",
					}),
				]
			: [
					el("rect", {
						x: 1.6,
						y: 1,
						width: 3.1,
						height: 12,
						rx: 1,
						fill: "currentColor",
					}),
					el("rect", {
						x: 7.3,
						y: 1,
						width: 3.1,
						height: 12,
						rx: 1,
						fill: "currentColor",
					}),
				];
	return el(
		"svg",
		{
			xmlns: "http://www.w3.org/2000/svg",
			viewBox: "0 0 12 14",
			className: ["md-anim-icon", `md-anim-icon--${kind}`],
			ariaHidden: "true",
			focusable: "false",
		},
		paths,
	);
}

/**
 * 将 GIF 替换为自托管的轻量视频（WebM + MP4 回退）：
 * - 使用 poster 只在进入视口后按需加载视频，尊重 reduced-motion / 低功耗设备
 * - 始终提供暂停/播放按钮（满足自动播放的可访问性要求）
 * - 宽幅演示在手机端保持最小可读宽度，可横向滑动
 */
function buildAnimationFigure({ alt, dims, poster, sources, wide }) {
	const figureProps = {
		className: wide ? ["md-anim", "md-anim--wide"] : ["md-anim"],
		dataAnim: "",
	};
	if (dims) {
		figureProps.style = `--anim-w:${dims.width}px;--anim-h:${dims.height}px;`;
	}

	const stageProps = { className: "md-anim-stage" };
	if (wide) {
		stageProps.tabIndex = 0;
		stageProps.role = "region";
		const spokenAlt = (alt || "示意图").trim();
		const joiner = /[。！？.!?，,；;：:]$/.test(spokenAlt) ? "" : "，";
		stageProps.ariaLabel = `动画演示：${spokenAlt}${joiner}可横向滑动查看完整画面`;
	}

	const video = el(
		"video",
		cleanProperties({
			className: "md-anim-media",
			muted: true,
			loop: true,
			playsInline: true,
			preload: "none",
			poster,
			width: dims?.width,
			height: dims?.height,
			ariaLabel: alt || "动画演示",
			tabIndex: -1,
			disablePictureInPicture: true,
			controlsList: "nodownload noplaybackrate",
		}),
		sources.map(([src, type]) => el("source", { src, type })),
	);

	const toggle = el(
		"button",
		{
			type: "button",
			className: "md-anim-toggle",
			ariaLabel: "播放动画",
			ariaPressed: "false",
			dataAnimToggle: "",
		},
		[
			iconSvg("play"),
			iconSvg("pause"),
			el("span", { className: "md-anim-toggle-text" }, [
				{ type: "text", value: "播放" },
			]),
		],
	);

	const actionsChildren = [];
	if (wide) {
		actionsChildren.push(
			el("span", { className: "md-anim-hint", ariaHidden: "true" }, [
				{ type: "text", value: "左右滑动" },
			]),
		);
	}
	actionsChildren.push(toggle);

	const caption = el(
		"figcaption",
		{ className: "md-anim-bar", dataPagefindIgnore: "" },
		[
			el("span", { className: "md-anim-label", ariaHidden: "true" }, [
				{ type: "text", value: "动态演示" },
			]),
			el("span", { className: "md-anim-actions" }, actionsChildren),
		],
	);

	return el("figure", figureProps, [
		el("div", stageProps, [el("div", { className: "md-anim-frame" }, [video])]),
		caption,
	]);
}

/**
 * Rehype plugin to
 * - transcode-<video> replace animated GIFs with lightweight self-hosted videos
 * - serve companion WebP images for <img> elements while leaving <a> links untouched
 * - expose responsive WebP srcset candidates for large diagrams
 * - inject intrinsic dimensions + lazy/async hints
 */
export function rehypeImageOptimize() {
	return async (tree, file) => {
		const hasCover = Boolean(file?.data?.astro?.frontmatter?.image);
		const imgTasks = [];
		visit(tree, "element", (node, index, parent) => {
			if (
				node.tagName === "img" &&
				node.properties?.src &&
				parent &&
				typeof index === "number"
			) {
				imgTasks.push({ node, index, parent });
			}
		});

		let eagerAssigned = hasCover;
		for (const { node, index, parent } of imgTasks) {
			const props = node.properties;
			const rawSrc = String(props.src);
			if (!rawSrc.startsWith("/")) return;

			let cleanPath = rawSrc.split(/[?#]/)[0];
			try {
				cleanPath = decodeURIComponent(cleanPath);
			} catch {
				// keep raw path if malformed URI sequence
			}

			if (cleanPath.startsWith("/images/") && /\.png$/i.test(cleanPath)) {
				const webpRel = cleanPath
					.replace(/^\/images\//, "/images/_webp/")
					.replace(/\.png$/i, ".webp");
				const webpAbs = path.join(PUBLIC_DIR, webpRel.slice(1));
				if (existsSync(webpAbs)) {
					const suffix = rawSrc.slice(rawSrc.split(/[?#]/)[0].length);
					props.src = `${webpRel}${suffix}`;
					cleanPath = webpRel;
				}
			}

			// Animated GIF → lightweight <video> with poster (WebM + MP4 fallback)
			if (cleanPath.startsWith("/images/") && /\.gif$/i.test(cleanPath)) {
				const baseRel = cleanPath.replace(/\.gif$/i, "");
				const webmAbs = path.join(PUBLIC_DIR, `${baseRel.slice(1)}.webm`);
				const mp4Abs = path.join(PUBLIC_DIR, `${baseRel.slice(1)}.mp4`);
				const posterAbs = path.join(PUBLIC_DIR, `${baseRel.slice(1)}.webp`);
				if (existsSync(webmAbs) || existsSync(mp4Abs)) {
					const hasWebm = existsSync(webmAbs);
					const hasMp4 = existsSync(mp4Abs);
					const posterRel = existsSync(posterAbs)
						? `${baseRel}.webp`
						: undefined;
					const dims =
						(posterRel ? await getDimensions(posterAbs) : null) ??
						(await getDimensions(
							path.join(PUBLIC_DIR, `${baseRel.slice(1)}.gif`),
						));
					const alt = props.alt ? String(props.alt) : "";
					const wide =
						!!dims &&
						dims.width >= 1100 &&
						dims.width / dims.height >= WIDE_ANIMATION_MIN_ASPECT;
					const sources = [];
					if (hasWebm) sources.push([`${baseRel}.webm`, "video/webm"]);
					if (hasMp4) sources.push([`${baseRel}.mp4`, "video/mp4"]);
					parent.children[index] = buildAnimationFigure({
						alt,
						dims,
						poster: posterRel,
						sources,
						wide,
					});
					return;
				}
			}

			const absPath = path.join(PUBLIC_DIR, cleanPath.slice(1));
			if (existsSync(absPath)) {
				const dims = await getDimensions(absPath);
				if (dims) {
					const hasW = props.width !== undefined && props.width !== null;
					const hasH = props.height !== undefined && props.height !== null;
					if (!hasW && !hasH) {
						props.width = dims.width;
						props.height = dims.height;
					} else if (hasW && !hasH) {
						const w = Number(props.width);
						if (Number.isFinite(w) && w > 0) {
							props.height = Math.round((w * dims.height) / dims.width);
						}
					} else if (!hasW && hasH) {
						const h = Number(props.height);
						if (Number.isFinite(h) && h > 0) {
							props.width = Math.round((h * dims.width) / dims.height);
						}
					}
					// Keep full-resolution dimensions for the PhotoSwipe lightbox even when
					// the inline image loads a smaller responsive candidate.
					props.dataPswpWidth = dims.width;
					props.dataPswpHeight = dims.height;
				}
			}

			// Responsive candidates for large diagrams (generated by scripts/optimize-images.mjs)
			if (cleanPath.startsWith("/images/")) {
				const key = cleanPath
					.replace(/^\/images\//, "")
					.replace(/\.[^./]+$/, "");
				const candidates = RESPONSIVE_WIDTHS.map((width) => {
					const rel = `/images/_responsive/${key}-${width}.webp`;
					return existsSync(path.join(PUBLIC_DIR, rel.slice(1)))
						? `${rel} ${width}w`
						: null;
				}).filter(Boolean);
				if (candidates.length >= 2 && !props.srcset) {
					props.srcset = candidates.join(", ");
					props.sizes = IMAGE_SIZES;
				}
			}

			if (props.loading === undefined) {
				if (!eagerAssigned) {
					eagerAssigned = true;
					props.loading = "eager";
					props.fetchpriority = "high";
				} else {
					props.loading = "lazy";
				}
			}
			if (props.decoding === undefined) {
				props.decoding = "async";
			}
		}
	};
}
