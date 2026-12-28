import { expect, test } from "bun:test";
import { VERSIONS, shortName } from "./versions.ts";

test("every version has a short name of its own to sign its replies with", () => {
  const names = VERSIONS.map(shortName);
  expect(names).toContain("Bit 1.1");
  expect(names.join()).not.toContain("·");
  expect(new Set(names).size).toBe(VERSIONS.length);
});
