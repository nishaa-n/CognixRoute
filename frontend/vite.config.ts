import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks: { graph: ["@xyflow/react"], charts: ["recharts"] },
      },
    },
  },
  server: { port: Number(process.env.NEUROROUTE_FRONTEND_PORT || 5173), proxy: { "/api": process.env.NEUROROUTE_API_URL || "http://127.0.0.1:8000" } },
});
