/**
 * Mark content blocks and section shapes at build time.
 *
 * Runtime `:has()` selectors over every paragraph are expensive during style
 * recalc on long math-heavy posts. Emitting the structural classes once here
 * keeps the containment rules cheap to match in the browser.
 */

function addClass(node, className) {
	if (!node.properties) node.properties = {};
	const properties = node.properties;
	const current = properties.className;
	const classes = Array.isArray(current)
		? current
		: current
			? String(current).split(/\s+/)
			: [];
	if (!classes.includes(className)) classes.push(className);
	properties.className = classes;
}

function hasClass(node, className) {
	if (node.type === "element") {
		const current = node.properties?.className;
		if (
			(Array.isArray(current) && current.includes(className)) ||
			(typeof current === "string" && current.split(/\s+/).includes(className))
		) {
			return true;
		}
	}
	return (node.children || []).some((child) => hasClass(child, className));
}

function isElement(node, tagName) {
	return node.type === "element" && node.tagName === tagName;
}

function isMediaElement(node) {
	if (node.type !== "element") return false;
	return (
		node.tagName === "img" ||
		node.tagName === "figure" ||
		node.tagName === "video" ||
		node.tagName === "picture"
	);
}

function hasMediaContent(node) {
	if (isMediaElement(node)) return true;
	if (node.type === "element" && node.children) {
		if (node.children.some((child) => hasMediaContent(child))) return true;
	}
	if (node.type === "raw" && typeof node.value === "string") {
		return /<(?:img|figure|video|picture)\b/i.test(node.value);
	}
	return false;
}

function rawAnchorTag(node) {
	if (node.type !== "raw" || typeof node.value !== "string") return null;
	const match =
		/^<(span|a)\b[^>]*\bid\s*=\s*["'][^"']+["'][^>]*>\s*<\/\1>$/i.exec(
			node.value.trim(),
		);
	return match ? match[1].toLowerCase() : null;
}

function markParagraph(node) {
	const children = node.children || [];
	const elements = children.filter((child) => child.type === "element");
	const rawNodes = children.filter((child) => child.type === "raw");
	const hasText = children.some(
		(child) => child.type === "text" && child.value.trim().length > 0,
	);

	const anchors = [];
	let hasOtherElement = false;
	for (const child of elements) {
		const isAnchor =
			child.properties?.id &&
			(child.tagName === "span" || child.tagName === "a") &&
			(child.children || []).length === 0;
		if (isAnchor) anchors.push(child.tagName);
		else hasOtherElement = true;
	}
	if (rawNodes.length > 0) {
		// Markdown raw HTML can arrive as separate open/close raw nodes.
		const rawHtml = rawNodes.map((child) => child.value || "").join("");
		const tag = rawAnchorTag({ type: "raw", value: rawHtml });
		if (tag) anchors.push(tag);
		else if (rawHtml.trim().length > 0) hasOtherElement = true;
	}

	// Legacy document anchors are zero-height paragraphs whose margins collapse
	// with their neighbours. Keep their existing margin compensation targeted.
	if (!hasText && !hasOtherElement && anchors.length === 1) {
		if (anchors[0] === "span") addClass(node, "md-span-anchor");
		return;
	}
	if (hasMediaContent(node)) return;
	if (!hasText && !hasOtherElement) return;
	addClass(node, "md-flow-block");
}

function walkSection(section, depth) {
	const children = (section.children || []).filter(
		(child) => child.type === "element",
	);
	const first = children[0];
	const last = children[children.length - 1];

	if (
		depth === 2 &&
		isElement(first, "h3") &&
		isElement(last, "p") &&
		hasClass(section, "katex")
	) {
		addClass(section, "md-katex-subsection");
	}
	if (depth === 3 && isElement(first, "h4") && isElement(last, "p")) {
		addClass(section, "md-h4-subsection");
	}

	for (const child of children) {
		if (isElement(child, "section")) {
			walkSection(child, depth + 1);
		} else if (isElement(child, "p")) {
			markParagraph(child);
		} else if (isElement(child, "table")) {
			addClass(child, "md-table-block");
		}
	}
}

export function rehypeContentBlocks() {
	return (tree) => {
		for (const child of tree.children || []) {
			if (isElement(child, "section")) walkSection(child, 1);
		}
	};
}
