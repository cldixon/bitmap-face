/** One password, and a signed cookie that says it was given. */
import { createHash, createHmac, timingSafeEqual } from "node:crypto";

const NAME = "face_session";
const LIFETIME_S = 30 * 24 * 60 * 60;

const digest = (text: string) => createHash("sha256").update(text).digest();

/** Compares in constant time, whatever the lengths. */
export function matches(given: string, wanted: string): boolean {
  return timingSafeEqual(digest(given), digest(wanted));
}

// Signed with the password itself, so changing it signs every browser out.
const sign = (expires: string, password: string) =>
  createHmac("sha256", password).update(`${NAME}.${expires}`).digest("base64url");

export function issue(password: string, now = Date.now()): string {
  const expires = String(Math.floor(now / 1000) + LIFETIME_S);
  return `${expires}.${sign(expires, password)}`;
}

export function valid(token: string, password: string, now = Date.now()): boolean {
  const [expires = "", signature = ""] = token.split(".");
  return matches(signature, sign(expires, password)) && Number(expires) * 1000 > now;
}

export function cookie(token: string, secure: boolean): string {
  const flags = `Path=/; Max-Age=${LIFETIME_S}; HttpOnly; SameSite=Lax`;
  return `${NAME}=${token}; ${flags}${secure ? "; Secure" : ""}`;
}

export function check(request: Request, password: string): boolean {
  const cookies = (request.headers.get("cookie") ?? "").split(/;\s*/);
  const found = cookies.find((c) => c.startsWith(`${NAME}=`));
  return found !== undefined && valid(found.slice(NAME.length + 1), password);
}

/** Counts events per key over a window. */
export class Limiter {
  private seen = new Map<string, number[]>();
  constructor(
    private max: number,
    private windowMs: number,
  ) {}

  full(key: string, now = Date.now()): boolean {
    const recent = (this.seen.get(key) ?? []).filter((t) => now - t < this.windowMs);
    if (recent.length) this.seen.set(key, recent);
    else this.seen.delete(key);
    return recent.length >= this.max;
  }

  add(key: string, now = Date.now()): void {
    this.seen.set(key, [...(this.seen.get(key) ?? []), now]);
  }
}
