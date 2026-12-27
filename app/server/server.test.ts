import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtemp, mkdir, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { jsonLines } from "../src/lib/api.ts";
import { Limiter, issue, valid } from "./auth.ts";
import { handler } from "./index.ts";

const password = "correct horse";
let model: ReturnType<typeof Bun.serve>;
let handle: ReturnType<typeof handler>;
let calls: { path: string; encoding: string | null; key: string | null; secret: string | null; body: string }[] = [];

beforeAll(async () => {
  model = Bun.serve({
    port: 0,
    async fetch(request) {
      const { pathname } = new URL(request.url);
      const body = await request.text();
      const { headers } = request;
      calls.push({
        path: pathname,
        encoding: headers.get("accept-encoding"),
        key: headers.get("modal-key"),
        secret: headers.get("modal-secret"),
        body,
      });
      if (pathname === "/wake") return new Response(null, { status: 204 });
      if (body.includes("break")) return new Response("private detail", { status: 500 });
      return new Response('{"text":"hi"}\n{"done":true}\n');
    },
  });
  const dist = await mkdtemp(join(tmpdir(), "face-chat-"));
  await mkdir(join(dist, "assets"));
  await writeFile(join(dist, "index.html"), "<p>page</p>");
  await writeFile(join(dist, "assets", "a-1.js"), "1");
  await writeFile(join(dist, "..", "secret.txt"), "no");
  handle = handler({ password, modelUrl: `${model.url}`, modelKey: "wk", modelSecret: "ws", dist });
});
afterAll(() => model.stop(true));

const post = (path: string, body: unknown = {}, headers: Record<string, string> = {}) =>
  handle(new Request(`http://app${path}`, { method: "POST", body: JSON.stringify(body), headers }));

async function signIn(): Promise<string> {
  const response = await post("/api/login", { password });
  expect(response.status).toBe(200);
  return response.headers.get("set-cookie")!.split(";")[0]!;
}

test("nothing reaches the model without signing in", async () => {
  calls = [];
  for (const path of ["/api/chat", "/api/sit", "/api/wake"]) {
    expect((await post(path)).status).toBe(401);
    expect((await post(path, {}, { cookie: "face_session=9999999999.x" })).status).toBe(401);
  }
  expect(calls).toEqual([]);
});

test("the password gives a cookie, and the cookie gives the model with its key", async () => {
  const cookie = await signIn();
  calls = [];
  expect((await post("/api/wake", {}, { cookie })).status).toBe(204);
  const response = await post("/api/chat", { messages: [1] }, { cookie });
  expect(await response.text()).toBe('{"text":"hi"}\n{"done":true}\n');
  expect(calls.map((c) => c.path)).toEqual(["/wake", "/chat"]);
  expect(calls[1]).toMatchObject({ key: "wk", secret: "ws", body: '{"messages":[1]}' });
  // Anything else and the reply arrives whole instead of streaming.
  expect(calls[1]!.encoding).toBe("identity");
});

test("the cookie is Secure behind https", async () => {
  const plain = await post("/api/login", { password });
  expect(plain.headers.get("set-cookie")).not.toContain("Secure");
  const https = await post("/api/login", { password }, { "x-forwarded-proto": "https" });
  expect(https.headers.get("set-cookie")).toContain("; Secure");
  expect(https.headers.get("set-cookie")).toContain("HttpOnly");
});

test("a model failure is reported without its details", async () => {
  const response = await post("/api/chat", "break", { cookie: await signIn() });
  expect(response.status).toBe(502);
  expect(await response.text()).not.toContain("private");
});

test("wrong passwords run out, for that address only", async () => {
  const from = { "x-real-ip": "10.0.0.1" };
  for (let i = 0; i < 10; i++) {
    expect((await post("/api/login", { password: "x" }, from)).status).toBe(401);
  }
  expect((await post("/api/login", { password }, from)).status).toBe(429);
  expect((await post("/api/login", { password }, { "x-real-ip": "10.0.0.2" })).status).toBe(200);
});

test("cookies expire, and die with the password", () => {
  const token = issue(password, 0);
  expect(valid(token, password, 0)).toBe(true);
  expect(valid(token, password, 31 * 24 * 3600 * 1000)).toBe(false);
  expect(valid(token, "another", 0)).toBe(false);
  expect(valid("", password)).toBe(false);
});

test("the limiter forgets", () => {
  const limiter = new Limiter(1, 100);
  limiter.add("a", 0);
  expect(limiter.full("a", 50)).toBe(true);
  expect(limiter.full("a", 200)).toBe(false);
});

test("pages are served, and nothing above them", async () => {
  const get = (path: string) => handle(new Request(`http://app${path}`));
  expect(await (await get("/")).text()).toBe("<p>page</p>");
  expect((await get("/assets/a-1.js")).headers.get("cache-control")).toContain("immutable");
  for (const path of ["/nope", "/..%2fsecret.txt", "/assets", "/%2e%2e/secret.txt"]) {
    expect((await get(path)).status).toBe(404);
  }
});

test("lines survive being cut anywhere, inside a character too", async () => {
  const bytes = new TextEncoder().encode('{"text":"é🙂"}\n{"text":"b"}\n');
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      for (const b of bytes) c.enqueue(Uint8Array.of(b));
      c.close();
    },
  });
  const found = [];
  for await (const event of jsonLines(body)) found.push(event);
  expect(found).toEqual([{ text: "é🙂" }, { text: "b" }]);
});
