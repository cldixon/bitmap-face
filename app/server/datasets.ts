/**
 * Examples for the Datasets page: one JSON file for each dataset, on the volume beside
 * annotations.db. They come from a script (bitmap_face/datasets.py), and a new push of a
 * dataset replaces its old examples.
 */
import { mkdir, rename } from "node:fs/promises";
import { join } from "node:path";

const ID = /^[a-z0-9-]{1,40}$/;

export class Examples {
  constructor(private folder: string) {}

  private path = (id: string) => join(this.folder, `${id}.json`);

  async put(id: string, examples: unknown): Promise<boolean> {
    if (!ID.test(id) || !Array.isArray(examples)) return false;
    await mkdir(this.folder, { recursive: true });
    // Renamed into place, so that nobody is sent half a file.
    const half = `${this.path(id)}.${crypto.randomUUID()}`;
    await Bun.write(half, JSON.stringify(examples));
    await rename(half, this.path(id));
    return true;
  }

  /** The examples of a dataset as JSON; an empty list before any have been sent. */
  async get(id: string): Promise<string | null> {
    if (!ID.test(id)) return null;
    const file = Bun.file(this.path(id));
    return (await file.exists()) ? file.text() : "[]";
  }
}
