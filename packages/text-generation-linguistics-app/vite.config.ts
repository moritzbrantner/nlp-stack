import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  optimizeDeps: {
    exclude: ["@moritzbrantner/text-generation-linguistics-wasm"],
  },
  plugins: [react()],
});
