#!/usr/bin/env node
/**
 * 将文章中的大体积 GIF 转码为轻量 WebM / MP4 并生成 WebP 封面图。
 * 依赖本机 ffmpeg（含 libvpx-vp9 / libx264）与项目已安装的 sharp。
 *
 * 用法：node scripts/optimize-animations.mjs
 * 转码结果与源 GIF 放在同一目录，rehype-image-optimize 会自动替换为 <video>。
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DIR = path.join(ROOT, "public/images/llm-series/sourced");

/** 需要优化的 GIF：poster 为截取封面的帧序号。 */
const TARGETS = [
  { name: "huggingface-ppl-full", poster: 4 },
  { name: "huggingface-ppl-chunked", poster: 4 },
  { name: "huggingface-ppl-sliding", poster: 4 },
  { name: "inverse-transform-davidjessop-original", poster: 620 },
  { name: "jay-alammar-autoregression", poster: 26 },
  { name: "jay-gpt2-generation", poster: 25 },
];

function run(cmd, args) {
  const res = spawnSync(cmd, args, { stdio: "inherit" });
  if (res.status !== 0) {
    throw new Error(`${cmd} exited with code ${res.status}`);
  }
}

for (const { name, poster } of TARGETS) {
  const src = path.join(DIR, `${name}.gif`);
  const webm = path.join(DIR, `${name}.webm`);
  const mp4 = path.join(DIR, `${name}.mp4`);
  const posterPath = path.join(DIR, `${name}.webp`);
  if (!existsSync(src)) {
    console.warn(`skip missing ${src}`);
    continue;
  }
  // WebM (VP9)：现代浏览器首选，保留 GIF 的可变帧时长
  run("ffmpeg", [
    "-v", "error", "-y", "-i", src,
    "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "36",
    "-an", "-row-mt", "1", "-pix_fmt", "yuv420p", "-vsync", "0",
    webm,
  ]);
  // MP4 (H.264)：Safari / 旧设备回退；-bf 0 + vsync 0 保留原始帧时长
  run("ffmpeg", [
    "-v", "error", "-y", "-i", src,
    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
    "-c:v", "libx264", "-crf", "26", "-preset", "slow",
    "-pix_fmt", "yuv420p", "-bf", "0", "-an", "-vsync", "0",
    "-movflags", "+faststart",
    mp4,
  ]);
  // WebP 封面：从指定帧导出 PNG 再压缩
  const tmpPng = path.join(DIR, `${name}.poster.tmp.png`);
  run("ffmpeg", [
    "-v", "error", "-y", "-i", src,
    "-vf", `select=eq(n\\,${poster})`, "-vsync", "0", "-frames:v", "1",
    tmpPng,
  ]);
  mkdirSync(DIR, { recursive: true });
  await sharp(tmpPng).webp({ quality: 82, effort: 6 }).toFile(posterPath);
  spawnSync("rm", ["-f", tmpPng]);

  const kb = (p) => `${Math.round(statSync(p).size / 1024)}KB`;
  console.log(
    `${name}: gif=${kb(src)} webm=${kb(webm)} mp4=${kb(mp4)} poster=${kb(posterPath)}`,
  );
}
