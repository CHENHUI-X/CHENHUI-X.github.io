import { existsSync } from "node:fs";
import path from "node:path";
import sharp from "sharp";
import { visit } from "unist-util-visit";

const PUBLIC_DIR = path.resolve(process.cwd(), "public");
const dimCache = new Map();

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

/**
 * Rehype plugin to serve companion WebP images for <img> elements while leaving
 * <a> links untouched, and inject intrinsic dimensions + lazy/async hints.
 */
export function rehypeImageOptimize() {
	return async (tree) => {
		const imgNodes = [];
		visit(tree, "element", (node) => {
			if (node.tagName === "img" && node.properties?.src) {
				imgNodes.push(node);
			}
		});

		await Promise.all(
			imgNodes.map(async (node) => {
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
					}
				}

				if (props.loading === undefined) {
					props.loading = "lazy";
				}
				if (props.decoding === undefined) {
					props.decoding = "async";
				}
			}),
		);
	};
}
