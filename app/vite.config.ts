import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [svelte()],
  // The face decoder and its weights live elsewhere in the repository.
  assetsInclude: ["**/*.bin"],
  server: {
    fs: { allow: [".."] },
    proxy: { "/api": "http://localhost:3000" },
  },
  build: { target: "es2022" },
});
