/**
 * Lines acted out by the face, and what was thought of each: one SQLite file.
 *
 * A line is one exchange (what the user says, what the face replies) in one of two
 * sets. `train` answers may be learned from; `test` ones only ever compare models, and
 * the two are never handed out together. A clip is one performance of a line. Which
 * model made it is stored and exported, and never sent with a question: only `named`
 * tells it, about lines with no question left.
 *
 * Answers are only added. Undo marks one as undone.
 */
import { Database } from "bun:sqlite";
import { randomBytes } from "node:crypto";
import { MODES, type Answer, type Item, type Mode, type Named, type Progress, allowed } from "../src/lib/tasks.ts";

export type Line = {
  id: string;
  set: "train" | "test";
  /** Where the words come from. */
  source: string;
  user: string;
  reply: string;
  /** When each word of the reply starts, in seconds from the first frame. */
  said: number[];
  fps: number;
  /** The source's own label, if it has one. */
  feeling?: string;
  clips: {
    id: string;
    /** The model and settings that acted it. */
    made_by: string;
    /** Base64 of 128 bytes a frame: 32 rows of 32 pixels, first pixel in the high bit, 1 is ink. */
    frames: string;
    /** False for a clip that is only there to be looked at, by name. No question is made of it. */
    asked?: boolean;
    [more: string]: unknown;
  }[];
};

type ClipRow = { id: string; key: string; line: string };
type AnswerRow = { id: string; line: string; a: string; b: string | null };

const FRAME_BYTES = 128;
/** After this many answers, every REPEAT_EVERY-th question is an old one, to see how steady the answers are. */
const REPEAT_AFTER = 20;
const REPEAT_EVERY = 15;

/** The one source a mode asks about, if it has one. */
const sourceOf = (mode: Mode): string | undefined => {
  const m = MODES[mode];
  return "source" in m ? m.source : undefined;
};
const OWN_SOURCES = new Set((Object.keys(MODES) as Mode[]).map(sourceOf).filter((s) => s !== undefined));

/** Something wrong with what was sent, worth telling the sender. */
export class Refused extends Error {}

const pairKey = (a: string, b: string | null) => (b === null ? a : [a, b].sort().join("|"));

export class Annotations {
  private db: Database;

  constructor(
    path: string,
    private random: () => number = Math.random,
  ) {
    this.db = new Database(path, { create: true, strict: true });
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA foreign_keys = ON;
      CREATE TABLE IF NOT EXISTS lines (
        id TEXT PRIMARY KEY, "set" TEXT NOT NULL CHECK ("set" IN ('train', 'test')),
        source TEXT NOT NULL, user TEXT NOT NULL, reply TEXT NOT NULL, said TEXT NOT NULL,
        fps REAL NOT NULL, feeling TEXT, added TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS clips (
        id TEXT PRIMARY KEY, key TEXT NOT NULL UNIQUE, line TEXT NOT NULL REFERENCES lines(id),
        made_by TEXT NOT NULL, frames BLOB NOT NULL, more TEXT NOT NULL, added TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS clips_line ON clips(line);
      CREATE TABLE IF NOT EXISTS answers (
        id TEXT PRIMARY KEY, mode TEXT NOT NULL, line TEXT NOT NULL REFERENCES lines(id),
        a TEXT NOT NULL REFERENCES clips(id), b TEXT REFERENCES clips(id),
        verdict TEXT NOT NULL, tags TEXT NOT NULL, marks TEXT NOT NULL, note TEXT NOT NULL,
        seconds REAL NOT NULL, plays INTEGER NOT NULL, repeat INTEGER NOT NULL,
        at TEXT NOT NULL, undone INTEGER NOT NULL DEFAULT 0
      );
      CREATE INDEX IF NOT EXISTS answers_mode ON answers(mode, undone);
    `);
  }

  close(): void {
    this.db.close();
  }

  /** Adds what is new. A line or clip that is already here has to be the same one. */
  add(lines: Line[]): { lines: number; clips: number } {
    const now = new Date().toISOString();
    const added = { lines: 0, clips: 0 };
    this.db.transaction(() => {
      for (const { clips, ...line } of lines) {
        const words = line.reply.split(" ").length;
        if (line.said.length !== words) throw new Refused(`${line.id}: ${words} words, ${line.said.length} times`);
        if (line.set !== "train" && line.set !== "test") throw new Refused(`${line.id}: set is train or test`);
        const old = this.db
          .query<{ set: string; user: string; reply: string }, [string]>(`SELECT "set", user, reply FROM lines WHERE id = ?`)
          .get(line.id);
        if (!old) {
          this.db
            .query(`INSERT INTO lines VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`)
            .run(line.id, line.set, line.source, line.user, line.reply, JSON.stringify(line.said), line.fps, line.feeling ?? null, now);
          added.lines++;
        } else if (old.set !== line.set || old.user !== line.user || old.reply !== line.reply) {
          throw new Refused(`${line.id} is already here with other words or in the other set`);
        }
        for (const { id, made_by, frames, ...more } of clips) {
          const bytes = Buffer.from(frames, "base64");
          if (!bytes.length || bytes.length % FRAME_BYTES) throw new Refused(`${id}: frames are ${FRAME_BYTES} bytes each`);
          const had = this.db
            .query<{ line: string; frames: Uint8Array<ArrayBuffer> }, [string]>(`SELECT line, frames FROM clips WHERE id = ?`)
            .get(id);
          if (had) {
            if (had.line !== line.id || !bytes.equals(Bun.gunzipSync(had.frames)))
              throw new Refused(`${id} is already here with other pictures`);
            continue;
          }
          this.db
            .query(`INSERT INTO clips VALUES (?, ?, ?, ?, ?, ?, ?)`)
            .run(id, randomBytes(8).toString("hex"), line.id, made_by, Bun.gzipSync(bytes), JSON.stringify(more), now);
          added.clips++;
        }
      }
    })();
    return added;
  }

  /** A clip's frames, gzipped. */
  frames(key: string): Uint8Array<ArrayBuffer> | null {
    return this.db.query<{ frames: Uint8Array<ArrayBuffer> }, [string]>(`SELECT frames FROM clips WHERE key = ?`).get(key)?.frames ?? null;
  }

  /** The clips that questions are made of. */
  private clips(mode: Mode): ClipRow[] {
    const clips = this.db
      .query<ClipRow & { source: string }, [string]>(
        `SELECT c.id, c.key, c.line, l.source FROM clips c JOIN lines l ON l.id = c.line
         WHERE l."set" = ? AND json_extract(c.more, '$.asked') IS NOT 0`,
      )
      .all(MODES[mode].set);
    const own = sourceOf(mode);
    if (own) return clips.filter((c) => c.source === own);
    return MODES[mode].task === "compare" ? clips.filter((c) => !OWN_SOURCES.has(c.source)) : clips;
  }

  private answers(mode: Mode): AnswerRow[] {
    return this.db
      .query<AnswerRow, [string]>(`SELECT id, line, a, b FROM answers WHERE mode = ? AND NOT undone ORDER BY rowid`)
      .all(mode);
  }

  /**
   * What to ask next: the line asked about least, and of its clips the ones seen least.
   * `pending` is what the page already holds and has not answered.
   */
  next(mode: Mode, pending: string[] = []): Item | null {
    const clips = this.clips(mode);
    const byKey = new Map(clips.map((c) => [c.key, c]));
    const answers = this.answers(mode);
    const held = pending.map((p) => p.split(",").map((key) => byKey.get(key))).filter((p) => p[0]);
    const asked = [
      ...answers,
      ...held.map(([a, b]) => ({ id: "", line: a!.line, a: a!.id, b: b?.id ?? null })),
    ];
    const two = MODES[mode].task === "compare";

    if (asked.length >= REPEAT_AFTER && asked.length % REPEAT_EVERY === REPEAT_EVERY - 1) {
      const times = new Map<string, number>();
      for (const x of asked) times.set(pairKey(x.a, x.b), (times.get(pairKey(x.a, x.b)) ?? 0) + 1);
      const old = asked.slice(0, asked.length - REPEAT_AFTER + 1).filter((x) => times.get(pairKey(x.a, x.b)) === 1);
      const again = old[Math.floor(this.random() * old.length)];
      // Sides swapped, so a habit of picking one side does not look like steadiness.
      if (again) return this.item(mode, again.b === null ? [again.a] : [again.b, again.a]);
    }

    const perLine = new Map<string, number>();
    const perClip = new Map<string, number>();
    const seen = new Set<string>();
    const count = (map: Map<string, number>, key: string) => map.set(key, (map.get(key) ?? 0) + 1);
    for (const x of asked) {
      count(perLine, x.line);
      count(perClip, x.a);
      if (x.b) count(perClip, x.b);
      seen.add(pairKey(x.a, x.b));
    }
    const lines = new Map<string, ClipRow[]>();
    for (const c of clips) lines.set(c.line, [...(lines.get(c.line) ?? []), c]);
    let best: { score: number[]; ids: string[] } | null = null;
    for (const [line, mine] of lines) {
      for (let i = 0; i < mine.length; i++) {
        for (let j = two ? i + 1 : i; j < (two ? mine.length : i + 1); j++) {
          const ids = two ? [mine[i]!.id, mine[j]!.id] : [mine[i]!.id];
          if (seen.has(pairKey(ids[0]!, ids[1] ?? null))) continue;
          const uses = ids.reduce((n, id) => n + (perClip.get(id) ?? 0), 0);
          const score = [perLine.get(line) ?? 0, uses, this.random()];
          if (!best || less(score, best.score)) best = { score, ids };
        }
      }
    }
    if (!best) return null;
    return this.item(mode, this.random() < 0.5 ? best.ids : best.ids.reverse());
  }

  private item(mode: Mode, ids: string[]): Item {
    const keys = ids.map((id) => this.db.query<ClipRow, [string]>(`SELECT id, key, line FROM clips WHERE id = ?`).get(id)!);
    const line = this.db
      .query<{ user: string; reply: string; said: string; fps: number }, [string]>(`SELECT user, reply, said, fps FROM lines WHERE id = ?`)
      .get(keys[0]!.line)!;
    const item: Item = { mode, clips: keys.map((k) => k.key), fps: line.fps };
    // Naming a feeling is about the face alone, so the words stay here.
    if (MODES[mode].task !== "name") item.words = { user: line.user, reply: line.reply, said: JSON.parse(line.said) };
    return item;
  }

  /**
   * The test lines with the name of what made each clip. Seeing a model by name gives
   * away its hand, so a source's lines are kept back until every pair in it is judged.
   */
  named(): Named {
    const judged = new Set(this.answers("test").map((x) => pairKey(x.a, x.b)));
    const asked = new Map<string, string[]>();
    for (const c of this.clips("test")) asked.set(c.line, [...(asked.get(c.line) ?? []), c.id]);
    const lines = this.db
      .query<{ id: string; source: string; user: string; reply: string; said: string; fps: number; feeling: string | null }, []>(
        `SELECT id, source, user, reply, said, fps, feeling FROM lines WHERE "set" = 'test' ORDER BY rowid`,
      )
      .all();
    let waiting = 0;
    const closed = new Set<string>();
    for (const { id, source } of lines) {
      const mine = asked.get(id) ?? [];
      const left = mine.flatMap((a, i) => mine.slice(i + 1).filter((b) => !judged.has(pairKey(a, b)))).length;
      waiting += left;
      if (left) closed.add(source);
    }
    const clips = this.db.query<{ key: string; made_by: string }, [string]>(`SELECT key, made_by FROM clips WHERE line = ? ORDER BY rowid`);
    return {
      waiting,
      lines: lines
        .filter((l) => !closed.has(l.source))
        .map(({ id, user, reply, said, fps, feeling }) => ({
          fps,
          feeling,
          words: { user, reply, said: JSON.parse(said) },
          clips: Object.fromEntries(clips.all(id).map((c) => [c.made_by, c.key])),
        })),
    };
  }

  /** Saves an answer. Sending the same one twice, after a lost reply, saves it once. */
  answer(answer: Answer): void {
    const wrong = allowed(answer);
    if (wrong) throw new Refused(wrong);
    const clips = answer.clips.map((key) =>
      this.db
        .query<ClipRow & { set: string }, [string]>(
          `SELECT c.id, c.key, c.line, l."set" FROM clips c JOIN lines l ON l.id = c.line WHERE c.key = ?`,
        )
        .get(key),
    );
    const [a, b = null] = clips;
    if (!a || (clips.length === 2 && (!b || b.line !== a.line || b.id === a.id))) throw new Refused("no such clips");
    if (a.set !== MODES[answer.mode].set) throw new Refused("that line is not for this task");
    const repeat = this.answers(answer.mode).some((x) => pairKey(x.a, x.b) === pairKey(a.id, b?.id ?? null));
    this.db
      .query(`INSERT OR IGNORE INTO answers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)`)
      .run(
        answer.id, answer.mode, a.line, a.id, b?.id ?? null, answer.verdict,
        JSON.stringify(answer.tags), JSON.stringify(answer.marks), answer.note,
        answer.seconds, answer.plays, repeat ? 1 : 0, new Date().toISOString(),
      );
  }

  undo(id: string): void {
    this.db.query(`UPDATE answers SET undone = 1 WHERE id = ?`).run(id);
  }

  /** How far each task has come: lines for comparisons, clips for the others. */
  progress(): Record<Mode, Progress> {
    const of = (mode: Mode): Progress => {
      const clips = this.clips(mode);
      const answers = this.answers(mode);
      return MODES[mode].task === "compare"
        ? { answers: answers.length, covered: new Set(answers.map((x) => x.line)).size, of: new Set(clips.map((c) => c.line)).size }
        : { answers: answers.length, covered: new Set(answers.map((x) => x.a)).size, of: clips.length };
    };
    return Object.fromEntries((Object.keys(MODES) as Mode[]).map((m) => [m, of(m)])) as Record<Mode, Progress>;
  }

  /** One set's answers, a JSON object a line, with the words and what made each clip. */
  export(set: "train" | "test"): string {
    const rows = this.db
      .query<Record<string, unknown>, [string]>(
        `SELECT x.id, x.mode, l."set", x.line, l.source, l.user, l.reply, l.feeling, x.verdict, x.tags, x.marks, x.note,
                x.seconds, x.plays, x.repeat, x.at, x.a, ca.made_by AS a_made_by, x.b, cb.made_by AS b_made_by
         FROM answers x JOIN lines l ON l.id = x.line JOIN clips ca ON ca.id = x.a LEFT JOIN clips cb ON cb.id = x.b
         WHERE l."set" = ? AND NOT x.undone ORDER BY x.rowid`,
      )
      .all(set);
    return rows
      .map((r) => JSON.stringify({ ...r, tags: JSON.parse(r.tags as string), marks: JSON.parse(r.marks as string), repeat: !!r.repeat }) + "\n")
      .join("");
  }
}

function less(a: number[], b: number[]): boolean {
  const i = a.findIndex((x, k) => x !== b[k]);
  return i >= 0 && a[i]! < b[i]!;
}
