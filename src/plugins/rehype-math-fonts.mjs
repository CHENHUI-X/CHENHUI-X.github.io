import { visit } from "unist-util-visit";

// Inspect rendered math, so dollar signs in code and formulas near the end
// of a post don't trigger speculative font downloads.
export function rehypeMathFonts() {
	return (tree, { data }) => {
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
