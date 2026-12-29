import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { existsSync, cpSync } from "node:fs";
export default defineConfig({
  base: "./",
  plugins: [
    react(),
    {
      name: "copy-bp-data",
      writeBundle() {
        if (existsSync("data"))
          cpSync("data", "dist/data", { recursive: true });
      },
    },
  ],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("/zrender/")) return "renderer";
          if (id.includes("/echarts/")) return "echarts";
        },
      },
    },
  },
});
