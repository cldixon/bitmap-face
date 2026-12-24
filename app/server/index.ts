/**
 * Serves the built page, and stands between it and the model.
 *
 * The browser signs in with one password and gets a cookie. The model's URL and
 * key stay here: /api/chat and /api/wake pass through to bitmap_face/express/modal_serve.py.
 *
 *   APP_PASSWORD   what to type to get in
 *   MODEL_URL      the URL `modal deploy` printed
 *   MODEL_KEY      a Modal proxy token's id (wk-...)
 *   MODEL_SECRET   and its secret (ws-...)
 *   PORT           default 3000
 */
import { join, normalize } from "node:path";
import { Limiter, check, cookie, issue, matches } from "./auth.ts";

export type Config = {
  password: string;
  modelUrl: string;
  modelKey: string;
  modelSecret: string;
  dist: string;
};

const MAX_BODY = 64 * 1024;

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  Response.json(body, { status, headers: { "cache-control": "no-store", ...headers } });

export function handler(config: Config) {
  const failures = new Limiter(10, 15 * 60_000);

  async function login(request: Request): Promise<Response> {
    // Railway's proxy sets this; without one, everybody shares a count.
    const who = request.headers.get("x-real-ip") ?? "";
    if (failures.full(who)) return json({ error: "too many tries; wait 15 minutes" }, 429);
    const body = (await request.json().catch(() => null)) as { password?: unknown } | null;
    if (typeof body?.password !== "string" || !matches(body.password, config.password)) {
      failures.add(who);
      return json({ error: "wrong password" }, 401);
    }
    const secure = request.headers.get("x-forwarded-proto") === "https";
    return json({ ok: true }, 200, { "set-cookie": cookie(issue(config.password), secure) });
  }

  async function model(path: string, request: Request): Promise<Response> {
    let upstream: Response;
    try {
      upstream = await fetch(config.modelUrl.replace(/\/$/, "") + path, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          // Compressed, the reply arrives all at once instead of a token at a time.
          "accept-encoding": "identity",
          "modal-key": config.modelKey,
          "modal-secret": config.modelSecret,
        },
        body: await request.text(),
        signal: request.signal, // the page went away; stop paying for the reply
      });
    } catch (e) {
      if (!request.signal.aborted) console.error(`model ${path}:`, e);
      return json({ error: "could not reach the model" }, 502);
    }
    if (!upstream.ok) {
      console.error(`model ${path}: ${upstream.status} ${await upstream.text()}`);
      return json({ error: `the model service said ${upstream.status}` }, 502);
    }
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": "application/x-ndjson", "cache-control": "no-store" },
    });
  }

  async function page(pathname: string): Promise<Response> {
    const path = normalize(pathname === "/" ? "/index.html" : pathname);
    const file = Bun.file(join(config.dist, path));
    if (path.includes("..") || !(await file.exists())) return new Response("not found", { status: 404 });
    // Vite puts a hash of the contents in the name of everything under assets/.
    const cache = path.startsWith("/assets/") ? "public, max-age=31536000, immutable" : "no-cache";
    return new Response(file, { headers: { "cache-control": cache } });
  }

  return async (request: Request): Promise<Response> => {
    const { pathname } = new URL(request.url);
    if (!pathname.startsWith("/api/")) {
      return request.method === "GET" || request.method === "HEAD"
        ? page(pathname)
        : json({ error: "not found" }, 404);
    }
    if (request.method === "GET" && pathname === "/api/health") return json({ ok: true });
    if (request.method === "GET" && pathname === "/api/session") {
      return check(request, config.password) ? json({ ok: true }) : json({ error: "sign in" }, 401);
    }
    if (request.method !== "POST") return json({ error: "not found" }, 404);
    if (pathname === "/api/login") return login(request);
    if (!check(request, config.password)) return json({ error: "sign in" }, 401);
    if (pathname === "/api/chat") return model("/chat", request);
    if (pathname === "/api/wake") return model("/wake", request);
    return json({ error: "not found" }, 404);
  };
}

if (import.meta.main) {
  const need = (name: string): string => {
    const value = Bun.env[name];
    if (!value) throw new Error(`${name} is not set; see server/index.ts`);
    return value;
  };
  const handle = handler({
    password: need("APP_PASSWORD"),
    modelUrl: need("MODEL_URL"),
    modelKey: need("MODEL_KEY"),
    modelSecret: need("MODEL_SECRET"),
    dist: join(import.meta.dir, "..", "dist"),
  });
  const server = Bun.serve({
    port: Number(Bun.env.PORT ?? 3000),
    maxRequestBodySize: MAX_BODY,
    fetch(request, server) {
      server.timeout(request, 0); // a model that is waking up says nothing for a while
      return handle(request);
    },
  });
  console.log(`listening on ${server.port}`);
}
