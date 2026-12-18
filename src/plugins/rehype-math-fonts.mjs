import { visit } from "unist-util-visit";

// Inspect rendered math across the whole post (`hasMath`) and preloads for the
// opening blocks so non-math posts skip KaTeX CSS entirely.
export function rehypeMathFonts() {
	return (tree, { data }) => {
		let hasMath = false;
		visit(tree, "element", ({ properties }) => {
			if (properties?.className?.includes("katex")) {
				hasMath = true;
			}
		});
		data.astro.frontmatter.hasMath = hasMath;
		const first = tree.children.find((node) => node.tagName === "section");
		if (!first) return;
		const blocks = first.children
			.filter((node) => node.type === "element")
			.slice(0, 8);
		const fonts = new Set();
		for (const block of blocks) {
			if (block.tagName === "section") break;
			visit(block, "element", ({ properties }) => {
				const classes = properties?.className;
				if (classes?.includes("katex")) fonts.add("main");
				if (classes?.includes("mathnormal")) fonts.add("italic");
			});
		}
		data.astro.frontmatter.mathFonts = [...fonts];
	};
}
