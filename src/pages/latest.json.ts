import { getCollection } from "astro:content";

export async function GET() {
	const posts = await getCollection("posts", ({ data }) => !data.draft);
	const latest = posts.sort(
		(a, b) => b.data.published.getTime() - a.data.published.getTime(),
	)[0];
	return Response.json(
		latest
			? {
					title: latest.data.title,
					date: latest.data.published.toISOString().slice(0, 10),
				}
			: {},
	);
}
