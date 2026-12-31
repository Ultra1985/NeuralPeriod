import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
declare const process: { env: Record<string, string | undefined> };

// Served from https://<user>.github.io/NeuralPeriod/ on GitHub Pages.
export default defineConfig({
  base: process.env.VERCEL ? "/" : "/NeuralPeriod/",
  plugins: [react(), tailwindcss()],
});
