/** One password, and a signed cookie that says it was given. */
import { createHash, createHmac, timingSafeEqual } from "node:crypto";

const NAME = "face_session";
const LIFETIME_S = 30 * 24 * 60 * 60;

const digest = (text: string) => createHash("sha256").update(text).digest();

/** Compares in constant time, whatever the lengths. */
export function matches(given: string, wanted: string): boolean {
  return timingSafeEqual(digest(given), digest(wanted));
}

/**
 * What cookies are signed with. A new password signs every browser out. The password alone would not
 * do: whoever can make up cookies could try one guess after another with them, past the limit on signing in.
 */
export const signingKey = (password: string, secret: string) =>
  createHmac("sha256", secret).update(password).digest("base64url");

const sign = (expires: string, key: string) =>
  createHmac("sha256", key).update(`${NAME}.${expires}`).digest("base64url");

export function issue(key: string, now = Date.now()): string {
  const expires = String(Math.floor(now / 1000) + LIFETIME_S);
  return `${expires}.${sign(expires, key)}`;
}

export function valid(token: string, key: string, now = Date.now()): boolean {
  const [expires = "", signature = ""] = token.split(".");
  return matches(signature, sign(expires, key)) && Number(expires) * 1000 > now;
}

export function cookie(token: string, secure: boolean): string {
  const flags = `Path=/; Max-Age=${LIFETIME_S}; HttpOnly; SameSite=Lax`;
  return `${NAME}=${token}; ${flags}${secure ? "; Secure" : ""}`;
}

export function check(request: Request, key: string): boolean {
  const cookies = (request.headers.get("cookie") ?? "").split(/;\s*/);
  const found = cookies.find((c) => c.startsWith(`${NAME}=`));
  return found !== undefined && valid(found.slice(NAME.length + 1), key);
}

/** Who is asking, for counting their tries. One home has a whole /64 of IPv6 addresses to try from. */
export function network(ip: string): string {
  if (!ip.includes(":")) return ip;
  const [start = "", end] = ip.split("::");
  const head = start.split(":").filter(Boolean);
  const tail = end?.split(":").filter(Boolean) ?? [];
  const groups = [...head, ...Array<string>(Math.max(0, 8 - head.length - tail.length)).fill("0"), ...tail];
  return groups.slice(0, 4).map((g) => parseInt(g, 16)).join(":");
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
