import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}", "../nlp-app-ui/src/**/*.{ts,tsx}", "../nlp-app-ui/node_modules/@moritzbrantner/analysis-workbench/dist/**/*.js"],
  theme: {
    extend: {},
  },
  plugins: [],
} satisfies Config;
