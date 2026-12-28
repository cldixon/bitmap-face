/**
 * Serves the built page, and stands between it and the model.
 *
 * Anyone may see the pages, and what the home page and the Datasets page show. Chat and Annotate take
 * one password, for which the browser gets a cookie. The page only asks for it: what keeps others out
 * is that everything else under /api/ is refused here without the cookie. The model's URL and key stay here: /api/chat, /api/sit and /api/wake pass through to bitmap_face/express/modal_serve.py.
 *
 *   APP_PASSWORD   what to type to get in
 *   MODEL_URL      the URL `modal deploy` printed
 *   MODEL_KEY      a Modal proxy token's id (wk-...)
 *   MODEL_SECRET   and its secret (ws-...)
 *   PORT           default 3000
 *
 * It also keeps the lines and answers of the annotation pages, in annotations.db:
 *   DATA_DIR         where; default the Railway volume. Without either, those pages are off
 *   ANNOTATIONS_KEY  lets a script add lines and fetch answers (bitmap_face/annotations.py)
 * The same folder and key serve the examples of the Datasets page (bitmap_face/datasets.py), and,
 * sent the same way as idle-<character>, the quiet moments of the face in the tab (src/lib/idle.ts).
 */
import { join, normalize } from "node:path";
import { MODES, type Answer, type Mode } from "../src/lib/tasks.ts";
import { Annotations, type Line, Refused } from "./annotations.ts";
import { Limiter, check, cookie, issue, matches, network, signingKey } from "./auth.ts";
import { Examples } from "./datasets.ts";

export type Config = {
  password: string;
  modelUrl: string;
  modelKey: string;
  modelSecret: string;
  dist: string;
  annotations?: Annotations;
  annotationsKey?: string;
  examples?: Examples;
};

const MAX_BODY = 96 * 1024;
/** Lines arrive with their pictures. */
const MAX_IMPORT = 16 * 1024 * 1024;

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  Response.json(body, { status, headers: { "cache-control": "no-store", ...headers } });

/** Only an import may be large, and only a body that says its length is let in. */
const tooLong = ({ headers }: Request) =>
  headers.has("transfer-encoding") || Number(headers.get("content-length") ?? 0) > MAX_BODY;

export function handler(config: Config) {
  const key = signingKey(config.password, config.modelSecret);
  const signedIn = (request: Request) => check(request, key);
  const failures = new Limiter(10, 15 * 60_000);
  /** From everywhere together, for a guesser with many addresses. Whoever has a cookie doesn't notice. */
  const allFailures = new Limiter(300, 15 * 60_000);

  async function login(request: Request): Promise<Response> {
    // Railway's proxy sets this; without one, everybody shares a count.
    const who = network(request.headers.get("x-real-ip") ?? "");
    if (failures.full(who) || allFailures.full("")) return json({ error: "too many tries; wait 15 minutes" }, 429);
    const body = (await request.json().catch(() => null)) as { password?: unknown } | null;
    if (typeof body?.password !== "string" || !matches(body.password, config.password)) {
      failures.add(who);
      allFailures.add("");
      return json({ error: "wrong password" }, 401);
    }
    const secure = request.headers.get("x-forwarded-proto") === "https";
    return json({ ok: true }, 200, { "set-cookie": cookie(issue(key), secure) });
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

  /** Scripts carry a key where the page has its cookie. */
  function script(request: Request): boolean {
    const given = request.headers.get("authorization")?.match(/^Bearer (.+)$/)?.[1];
    return !!given && !!config.annotationsKey && matches(given, config.annotationsKey);
  }

  async function annotate(path: string, request: Request, url: URL): Promise<Response> {
    const store = config.annotations;
    if (!store) return json({ error: "no place to keep annotations; see server/index.ts" }, 503);
    try {
      switch (`${request.method} ${path}`) {
        case "POST lines":
          return json(store.add((await request.json()) as Line[]));
        case "GET export": {
          const set = url.searchParams.get("set") ?? "train";
          if (set !== "train" && set !== "test") return json({ error: "set is train or test" }, 400);
          return new Response(store.export(set), {
            headers: { "content-type": "application/x-ndjson", "cache-control": "no-store" },
          });
        }
        case "GET progress":
          return json(store.progress());
        case "GET next": {
          const mode = url.searchParams.get("mode") ?? "";
          if (!Object.hasOwn(MODES, mode)) return json({ error: "no such task" }, 400);
          return json(store.next(mode as Mode, url.searchParams.getAll("pending")));
        }
        case "POST answer":
          store.answer((await request.json()) as Answer);
          return json({ ok: true });
        case "POST undo":
          store.undo(String(((await request.json()) as { id?: unknown }).id));
          return json({ ok: true });
      }
      const key = request.method === "GET" && path.match(/^clip\/(\w+)$/)?.[1];
      const frames = key && store.frames(key);
      if (!frames) return json({ error: "not found" }, 404);
      return new Response(frames, {
        headers: {
          "content-type": "application/octet-stream",
          "content-encoding": "gzip",
          "cache-control": "private, max-age=31536000, immutable",
        },
      });
    } catch (e) {
      if (e instanceof Refused || e instanceof SyntaxError) return json({ error: e.message }, 400);
      console.error(`annotate ${path}:`, e);
      return json({ error: "could not do that" }, 500);
    }
  }

  /** Examples of a dataset: anyone may read them, and only a script may send them. */
  async function datasets(id: string, request: Request): Promise<Response> {
    const store = config.examples;
    if (!store) return json({ error: "no place to keep examples; see server/index.ts" }, 503);
    if (request.method === "PUT") {
      const sent = await request.json().catch(() => null);
      return (await store.put(id, sent)) ? json({ ok: true }) : json({ error: "expected a list of examples" }, 400);
    }
    const found = request.method === "GET" ? await store.get(id) : null;
    if (found === null) return json({ error: "not found" }, 404);
    return new Response(found, { headers: { "content-type": "application/json", "cache-control": "no-store" } });
  }

  /** A character's quiet moments. */
  async function idle(id: string): Promise<Response> {
    const found = await config.examples?.get(`idle-${id}`);
    if (!found) return json({ error: "not found" }, 404);
    return new Response(Bun.gzipSync(found), {
      headers: {
        "content-type": "application/json",
        "content-encoding": "gzip",
        "cache-control": "public, max-age=3600",
      },
    });
  }

  return async (request: Request): Promise<Response> => {
    const url = new URL(request.url);
    const { pathname } = url;
    if (!pathname.startsWith("/api/")) {
      return request.method === "GET" || request.method === "HEAD"
        ? page(pathname)
        : json({ error: "not found" }, 404);
    }
    if (request.method === "GET" && pathname === "/api/health") return json({ ok: true });
    if (request.method === "GET" && pathname === "/api/session") {
      return json({ signedIn: signedIn(request) });
    }
    if (request.method === "GET" && pathname.startsWith("/api/idle/")) return idle(pathname.slice("/api/idle/".length));
    const importing = pathname === "/api/annotate/lines" && (script(request) || signedIn(request));
    if (pathname.startsWith("/api/datasets/")) {
      if (request.method !== "GET" && !script(request)) return json({ error: "sign in" }, 401);
      return datasets(pathname.slice("/api/datasets/".length), request);
    }
    if (!importing && tooLong(request)) return json({ error: "too long" }, 413);
    if (pathname.startsWith("/api/annotate/")) {
      const path = pathname.slice("/api/annotate/".length);
      const scripted = (path === "lines" || path === "export") && script(request);
      if (!scripted && !signedIn(request)) return json({ error: "sign in" }, 401);
      return annotate(path, request, url);
    }
    if (request.method !== "POST") return json({ error: "not found" }, 404);
    if (pathname === "/api/login") return login(request);
    if (!signedIn(request)) return json({ error: "sign in" }, 401);
    if (pathname === "/api/chat") return model("/chat", request);
    if (pathname === "/api/sit") return model("/sit", request);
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
  const folder = Bun.env.DATA_DIR ?? Bun.env.RAILWAY_VOLUME_MOUNT_PATH;
  if (!folder) console.warn("no DATA_DIR or volume: the annotation pages and the datasets' examples are off");
  const handle = handler({
    password: need("APP_PASSWORD"),
    modelUrl: need("MODEL_URL"),
    modelKey: need("MODEL_KEY"),
    modelSecret: need("MODEL_SECRET"),
    dist: join(import.meta.dir, "..", "dist"),
    annotations: folder ? new Annotations(join(folder, "annotations.db")) : undefined,
    annotationsKey: Bun.env.ANNOTATIONS_KEY,
    examples: folder ? new Examples(join(folder, "datasets")) : undefined,
  });
  const server = Bun.serve({
    port: Number(Bun.env.PORT ?? 3000),
    maxRequestBodySize: MAX_IMPORT,
    fetch(request, server) {
      server.timeout(request, 0); // a model that is waking up says nothing for a while
      return handle(request);
    },
  });
  console.log(`listening on ${server.port}`);
}
