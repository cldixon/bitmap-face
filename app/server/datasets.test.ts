import { expect, test } from "bun:test";
import { mkdtemp, readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { issue } from "./auth.ts";
import { Examples } from "./datasets.ts";
import { handler } from "./index.ts";

const password = "correct horse";
const key = { authorization: "Bearer a script's key" };
const cookie = { cookie: `face_session=${issue(password)}` };

async function app() {
  const folder = join(await mkdtemp(join(tmpdir(), "datasets-")), "datasets");
  const handle = handler({
    password, modelUrl: "", modelKey: "", modelSecret: "", dist: "",
    annotationsKey: "a script's key", examples: new Examples(folder),
  });
  const get = (id: string, headers: Record<string, string> = cookie) =>
    handle(new Request(`http://app/api/datasets/${id}`, { headers }));
  const put = (id: string, body: string, headers: Record<string, string> = key) =>
    handle(new Request(`http://app/api/datasets/${id}`, { method: "PUT", body, headers }));
  return { folder, get, put, handle };
}

test("a script sends examples, and the page reads the newest", async () => {
  const { folder, get, put } = await app();
  expect(await (await get("cast")).json()).toEqual([]);
  expect((await put("cast", '[{"title":"a"}]')).status).toBe(200);
  expect((await put("cast", '[{"title":"b"}]')).status).toBe(200);
  expect(await (await get("cast")).json()).toEqual([{ title: "b" }]);
  expect(await readdir(folder)).toEqual(["cast.json"]);
});

test("reading takes the password, and sending takes the key", async () => {
  const { get, put } = await app();
  expect((await get("cast", {})).status).toBe(401);
  expect((await get("cast", key)).status).toBe(401);
  expect((await put("cast", "[]", {})).status).toBe(401);
  expect((await put("cast", "[]", cookie)).status).toBe(401);
});

test("only lists under plain names are kept", async () => {
  const { get, put } = await app();
  for (const body of ["{}", "nonsense", "null"]) expect((await put("cast", body)).status).toBe(400);
  for (const id of ["..%2fannotations", "a/b", "A", ""]) {
    expect((await put(id, "[]")).status).toBe(400);
    expect((await get(id)).status).toBe(404);
  }
});

test("the tab's quiet moments need no password, and give away nothing else", async () => {
  const { put, handle } = await app();
  await put("idle-frog", '[{"pictures":[],"takes":[]}]');
  await put("cast", '[{"title":"a"}]');
  const idle = async (id: string) => handle(new Request(`http://app/api/idle/${id}`));
  const response = await idle("frog");
  expect(JSON.parse(new TextDecoder().decode(Bun.gunzipSync(await response.arrayBuffer())))).toEqual([{ pictures: [], takes: [] }]);
  expect((await idle("..%2fcast")).status).toBe(404);
  expect(Bun.gunzipSync(await (await idle("cast")).arrayBuffer()).length).toBe(2);
});
