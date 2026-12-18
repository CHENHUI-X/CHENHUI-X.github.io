/** @type {import('tailwindcss').Config} */
const defaultTheme = require("tailwindcss/defaultTheme")
module.exports = {
  content: ["./src/**/*.{astro,html,js,jsx,md,mdx,svelte,ts,tsx,vue,mjs}"],
  darkMode: "class", // allows toggling dark mode manually
  future: {
    // 触摸设备不生成 sticky :hover：所有 hover:/group-hover: 工具类仅在精确指针上生效
    hoverOnlyWhenSupported: true,
  },
  theme: {
    extend: {
      fontFamily: {
        sans: ["ui-sans-serif", '"Inter"', '"PingFang SC"', '"Hiragino Sans GB"', '"Microsoft YaHei"', '"Noto Sans SC"', ...defaultTheme.fontFamily.sans],
        display: ['var(--font-lxgw, "LXGW 975 Yuan SC")', '"LXGW 975 Yuan SC"', '"Yuanti SC"', "ui-rounded", '"PingFang SC"', '"Hiragino Sans GB"', '"Noto Sans SC"', ...defaultTheme.fontFamily.sans],
      },
    },
  },
  plugins: [require("@tailwindcss/typography")],
}
