import { definePlugin } from "@expressive-code/core";
import type { Element } from "hast";

/**
 * Adds a dedicated top bar above every code block containing the language label
 * and the copy button. Placing both controls in normal flow (instead of
 * absolutely overlaying the first code lines) keeps mobile code readable and
 * gives the copy button a proper touch target.
 */
export function pluginCustomCopyButton(): ReturnType<typeof definePlugin> {
	return definePlugin({
		name: "Custom Copy Button",
		hooks: {
			postprocessRenderedBlock: (context) => {
				const root = context.renderData.blockAst;
				if (!root || root.type !== "element") return;

				const findPre = (
					node: Element,
				): { pre: Element; parent: Element } | null => {
					for (const child of node.children ?? []) {
						if (child.type !== "element") continue;
						if (child.tagName === "pre") {
							return { pre: child, parent: node };
						}
						const nested = findPre(child);
						if (nested) return nested;
					}
					return null;
				};
				const found = findPre(root);
				if (!found) return;
				const preNode = found.pre;
				const preParent = found.parent;

				const rawLanguage =
					preNode.properties?.dataLanguage ??
					preNode.properties?.["data-language"];
				const language = (
					Array.isArray(rawLanguage)
						? String(rawLanguage[0] ?? "")
						: String(rawLanguage ?? "")
				).trim();

				const copyButton: Element = {
					type: "element",
					tagName: "button",
					properties: {
						type: "button",
						className: ["copy-btn"],
						ariaLabel: "复制代码",
					},
					children: [
						{
							type: "element",
							tagName: "span",
							properties: {
								className: ["copy-btn-icon", "copy-icon"],
								ariaHidden: "true",
							},
							children: [],
						},
						{
							type: "element",
							tagName: "span",
							properties: {
								className: ["copy-btn-icon", "success-icon"],
								ariaHidden: "true",
							},
							children: [],
						},
					],
				};

				const toolbarChildren: Element[] = [];
				if (language) {
					toolbarChildren.push({
						type: "element",
						tagName: "span",
						properties: {
							className: ["code-lang"],
						},
						children: [{ type: "text", value: language }],
					});
				}
				toolbarChildren.push(copyButton);

				const toolbar: Element = {
					type: "element",
					tagName: "div",
					properties: {
						className: ["code-toolbar"],
					},
					children: toolbarChildren,
				};

				const preIndex = preParent.children.indexOf(preNode);
				preParent.children.splice(preIndex >= 0 ? preIndex : 0, 0, toolbar);
			},
		},
	});
}
