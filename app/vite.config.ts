import { fileURLToPath } from "node:url";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [tailwindcss(), svelte()],
  resolve: {
    // How the design package's own files name each other, as shadcn-svelte writes them.
    alias: { $design: fileURLToPath(new URL("packages/design/src", import.meta.url)) },
    dedupe: ["svelte"],
  },
  // The face decoder and its weights live elsewhere in the repository.
  assetsInclude: ["**/*.bin"],
  server: {
    fs: { allow: [".."] },
    proxy: { "/api": "http://localhost:3000" },
  },
  build: { target: "es2022" },
});
