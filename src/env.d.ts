/// <reference types="astro/client" />
/// <reference path="../.astro/types.d.ts" />

declare module "three";
declare module "*?url" {
	const src: string;
	export default src;
}
