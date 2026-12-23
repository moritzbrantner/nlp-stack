import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  optimizeDeps: {
    exclude: ["@moritzbrantner/text-transcripts-wasm"],
  },
  plugins: [react()],
});
