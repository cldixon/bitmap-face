/**
 * Assemble kernel.wat and write it into kernel.wasm.js as base64.
 *
 *   bun web/face32/build-kernel.ts
 *
 * The assembler (wabt's wat2wasm) is fetched by bunx for this one step. It is
 * deliberately not a dependency of the repo: the output is a kilobyte, it is
 * committed, and nothing at run time needs the tool.
 */
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const here = new URL(".", import.meta.url).pathname;
const tmp = await mkdtemp(join(tmpdir(), "face32-kernel-"));
const wasm = join(tmp, "kernel.wasm");

const built = Bun.spawnSync(
  ["bunx", "--package", "wabt", "wat2wasm", join(here, "kernel.wat"), "-o", wasm],
  { stdout: "inherit", stderr: "inherit" },
);
if (built.exitCode !== 0) process.exit(built.exitCode ?? 1);

const bytes = await readFile(wasm);
await rm(tmp, { recursive: true });
await writeFile(
  join(here, "kernel.wasm.js"),
  `// Generated from kernel.wat by build-kernel.ts -- do not edit.\n` +
    `export const KERNEL_WASM =\n  "${bytes.toString("base64")}";\n`,
);
console.log(`wrote web/face32/kernel.wasm.js (${bytes.length} bytes of wasm)`);
