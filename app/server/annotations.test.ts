import { beforeEach, expect, test } from "bun:test";
import type { Answer, Mode } from "../src/lib/tasks.ts";
import { Annotations, type Line } from "./annotations.ts";
import { issue } from "./auth.ts";
import { handler } from "./index.ts";

const password = "correct horse";
const cookie = `face_session=${issue(password)}`;
const pictures = (seed: number) => Buffer.alloc(256, seed).toString("base64");

const line = (id: string, set: "train" | "test", clips: number): Line => ({
  id,
  set,
  source: "test",
  user: "How was it?",
  reply: "Not bad.",
  said: [0.5, 0.8],
  fps: 15,
  clips: Array.from({ length: clips }, (_, i) => ({ id: `${id}/${i}`, made_by: `model-${i}`, frames: pictures(i), seed: i })),
});

let store: Annotations;
let handle: ReturnType<typeof handler>;
beforeEach(() => {
  store = new Annotations(":memory:");
  store.add([line("a", "train", 3), line("b", "train", 3), line("t", "test", 2)]);
  handle = handler({
    password, modelUrl: "", modelKey: "", modelSecret: "", dist: "", annotations: store, annotationsKey: "script key",
  });
});

let count = 0;
const reply = (mode: Mode, clips: string[], verdict: string, more: Partial<Answer> = {}): Answer => ({
  id: `answer-${count++}`, mode, clips, verdict, tags: [], marks: [], note: "", seconds: 1, plays: 1, ...more,
});
const call = (path: string, init: RequestInit = {}, headers: Record<string, string> = { cookie }) =>
  handle(new Request(`http://app/api/annotate/${path}`, { ...init, headers }));
const exported = (set: "train" | "test") => store.export(set).split("\n").filter(Boolean).map((l) => JSON.parse(l));

test("every pair is asked once, all lines before any line again", () => {
  const seen = new Set<string>();
  for (let i = 0; i < 6; i++) {
    const item = store.next("compare")!;
    seen.add([...item.clips].sort().join());
    store.answer(reply("compare", item.clips, "first"));
    if (i === 1) expect(store.progress().compare).toEqual({ answers: 2, covered: 2, of: 2 });
  }
  expect(seen.size).toBe(6);
  expect(store.next("compare")).toBeNull();
});

test("lines from a source with its own task are asked about there, and nowhere else", () => {
  expect(store.next("takes")).toBeNull();
  store.add([{ ...line("d", "train", 2), source: "dot-takes" }]);
  expect(store.progress().takes).toEqual({ answers: 0, covered: 0, of: 1 });
  expect(store.progress().compare.of).toBe(2);
  expect(store.progress().rate.of).toBe(6);
  store.answer(reply("takes", store.next("takes")!.clips, "first"));
  expect(store.next("takes")).toBeNull();
  expect(exported("train")).toMatchObject([{ mode: "takes", line: "d", source: "dot-takes" }]);
});

test("a question the page holds is not handed out again", () => {
  const held = store.next("test")!;
  expect(store.next("test", [held.clips.join()])).toBeNull();
  expect(store.next("test", ["unknown"])).not.toBeNull();
});

test("the test set stays out of training answers", async () => {
  const { clips } = store.next("test")!;
  store.answer(reply("test", clips, "second"));
  store.answer(reply("rate", store.next("rate")!.clips, "good"));
  expect(exported("train").map((r) => r.set)).toEqual(["train"]);
  expect(exported("test").map((r) => r.mode)).toEqual(["test"]);
  expect(() => store.answer(reply("compare", clips, "first"))).toThrow("not for this task");
});

test("nothing sent to the page says which model acted, or gives the words away when naming", async () => {
  const compare = await (await call("next?mode=compare")).text();
  expect(compare).toContain("Not bad.");
  expect(compare).not.toMatch(/model-|a\/|b\//);
  expect(await (await call("next?mode=name")).json()).not.toHaveProperty("words");
});

test("an answer sent twice is saved once, and undo takes it back", () => {
  const item = store.next("rate")!;
  const sent = reply("rate", item.clips, "wrong", { tags: ["too flat"], marks: [1.2], note: "stiff" });
  store.answer(sent);
  store.answer(sent);
  expect(exported("train")).toMatchObject([{ verdict: "wrong", tags: ["too flat"], marks: [1.2], note: "stiff", repeat: false }]);
  expect(exported("train")[0].a_made_by).toStartWith("model-");
  store.undo(sent.id);
  expect(exported("train")).toEqual([]);
  expect(store.progress().rate.answers).toBe(0);
});

test("old questions come back with the sides swapped", () => {
  store.add(Array.from({ length: 40 }, (_, i) => line(`n${i}`, "train", 2)));
  const asked: string[][] = [];
  for (let i = 0; i < 40; i++) {
    const item = store.next("compare")!;
    asked.push(item.clips);
    store.answer(reply("compare", item.clips, "both"));
  }
  const repeats = exported("train").flatMap((r, i) => (r.repeat ? [i] : []));
  expect(repeats).toEqual([29]);
  expect(asked.slice(0, 11)).toContainEqual([...asked[29]!].reverse());
});

test("bad answers are refused", async () => {
  const { clips } = store.next("rate")!;
  const bad = [
    reply("rate", clips, "first"),
    reply("rate", ["nope"], "good"),
    reply("rate", clips, "good", { tags: ["made up"] }),
    reply("rate", clips, "good", { marks: [-1] }),
    reply("compare", [clips[0]!, clips[0]!], "first"),
    { ...reply("rate", clips, "good"), mode: "toString" as Mode },
  ];
  for (const x of bad) expect((await call("answer", { method: "POST", body: JSON.stringify(x) })).status).toBe(400);
  expect((await call("answer", { method: "POST", body: "null" })).status).toBe(400);
  expect((await call("answer", { method: "POST", body: "{" })).status).toBe(400);
  expect(exported("train")).toEqual([]);
});

test("adding again changes nothing, and nothing already here can be changed", () => {
  expect(store.add([line("a", "train", 4)])).toEqual({ lines: 0, clips: 1 });
  expect(() => store.add([line("a", "test", 3)])).toThrow("other set");
  const other = line("a", "train", 1);
  other.clips[0]!.frames = pictures(9);
  expect(() => store.add([line("z", "train", 1), other])).toThrow("other pictures");
  expect(store.add([line("z", "train", 1)]).lines).toBe(1); // the refused batch left nothing behind
  expect(() => store.add([{ ...line("y", "train", 1), said: [1] }])).toThrow("2 words, 1 times");
});

test("clips arrive as they were sent", async () => {
  const { clips } = store.next("rate")!;
  const response = await call(`clip/${clips[0]}`);
  const bytes = Bun.gunzipSync(new Uint8Array(await response.arrayBuffer()));
  expect(bytes.length).toBe(256);
  expect((await call("clip/none")).status).toBe(404);
});

test("the page needs its cookie; a script's key adds and exports, and does nothing else", async () => {
  const key = { authorization: "Bearer script key" };
  for (const path of ["next?mode=rate", "progress", "export", "clip/x"]) expect((await call(path, {}, {})).status).toBe(401);
  expect((await call("export", {}, { authorization: "Bearer wrong" })).status).toBe(401);
  expect((await call("export", {}, key)).status).toBe(200);
  expect((await call("progress", {}, key)).status).toBe(401);
  const added = await call("lines", { method: "POST", body: JSON.stringify([line("c", "train", 1)]) }, key);
  expect(await added.json()).toEqual({ lines: 1, clips: 1 });
});

test("only a signed-in import may be large", async () => {
  const big = { "content-length": String(1024 * 1024) };
  expect((await call("lines", { method: "POST", body: "[]" }, big)).status).toBe(413);
  expect((await call("answer", { method: "POST", body: "[]" }, { ...big, cookie })).status).toBe(413);
  expect((await call("lines", { method: "POST", body: "[]" }, { ...big, cookie })).status).toBe(200);
});

test("without a place to keep them, annotations say so and nothing else changes", async () => {
  const bare = handler({ password, modelUrl: "", modelKey: "", modelSecret: "", dist: "" });
  const get = (path: string) => bare(new Request(`http://app${path}`, { headers: { cookie } }));
  expect((await get("/api/annotate/progress")).status).toBe(503);
  expect((await get("/api/session")).status).toBe(200);
});

test("models are named only where nothing is left to judge", async () => {
  const named = async () => (await call("named")).json();
  const extra = line("t", "test", 0);
  extra.clips = [{ id: "t/shown", made_by: "shown", frames: pictures(7), asked: false }];
  store.add([extra, { ...line("u", "test", 2), source: "other" }, line("v", "test", 2)]);
  expect(await named()).toEqual({ lines: [], waiting: 3 });

  const pairs = [];
  for (let item = store.next("test"); item; item = store.next("test")) {
    pairs.push(item.clips);
    store.answer(reply("test", item.clips, "both", { id: `named-test-${pairs.length}` }));
    if (pairs.length === 1) {
      // One line of a source with two, or the only one of the other.
      const { lines, waiting } = await named();
      expect(waiting).toBe(2);
      expect(lines.every((l: { clips: object }) => Object.keys(l.clips).length === 2)).toBe(true);
      expect(lines.length).toBeLessThan(2);
    }
  }
  expect(pairs.length).toBe(3); // the clip that is only shown made no question
  const { lines, waiting } = await named();
  expect(waiting).toBe(0);
  expect(lines.map((l: { clips: object }) => Object.keys(l.clips))).toEqual([
    ["model-0", "model-1", "shown"], ["model-0", "model-1"], ["model-0", "model-1"],
  ]);
  expect(lines[0]).toMatchObject({ fps: 15, words: { user: "How was it?", reply: "Not bad.", said: [0.5, 0.8] } });
  expect((await call("named", {}, {})).status).toBe(401);

  store.undo("named-test-1");
  expect((await named()).waiting).toBe(1);
});
