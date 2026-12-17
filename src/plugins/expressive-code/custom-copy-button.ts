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
							tagName: "div",
							properties: {
								className: ["copy-btn-icon"],
							},
							children: [
								{
									type: "element",
									tagName: "svg",
									properties: {
										viewBox: "0 -960 960 960",
										xmlns: "http://www.w3.org/2000/svg",
										className: ["copy-btn-icon", "copy-icon"],
										ariaHidden: "true",
										focusable: "false",
									},
									children: [
										{
											type: "element",
											tagName: "path",
											properties: {
												d: "M368.37-237.37q-34.48 0-58.74-24.26-24.26-24.26-24.26-58.74v-474.26q0-34.48 24.26-58.74 24.26-24.26 58.74-24.26h378.26q34.48 0 58.74 24.26 24.26 24.26 24.26 58.74v474.26q0 34.48-24.26 58.74-24.26 24.26-58.74 24.26H368.37Zm0-83h378.26v-474.26H368.37v474.26Zm-155 238q-34.48 0-58.74-24.26-24.26-24.26-24.26-58.74v-515.76q0-17.45 11.96-29.48 11.97-12.02 29.33-12.02t29.54 12.02q12.17 12.03 12.17 29.48v515.76h419.76q17.45 0 29.48 11.96 12.02 11.97 12.02 29.33t-12.02 29.54q-12.03 12.17-29.48 12.17H213.37Zm155-238v-474.26 474.26Z",
											},
											children: [],
										},
									],
								},
								{
									type: "element",
									tagName: "svg",
									properties: {
										viewBox: "0 -960 960 960",
										xmlns: "http://www.w3.org/2000/svg",
										className: ["copy-btn-icon", "success-icon"],
										ariaHidden: "true",
										focusable: "false",
									},
									children: [
										{
											type: "element",
											tagName: "path",
											properties: {
												d: "m389-377.13 294.7-294.7q12.58-12.67 29.52-12.67 16.93 0 29.61 12.67 12.67 12.68 12.67 29.53 0 16.86-12.28 29.14L419.07-288.41q-12.59 12.67-29.52 12.67-16.94 0-29.62-12.67L217.41-430.93q-12.67-12.68-12.79-29.45-.12-16.77 12.55-29.45 12.68-12.67 29.62-12.67 16.93 0 29.28 12.67L389-377.13Z",
											},
											children: [],
										},
									],
								},
							],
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
