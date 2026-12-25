export interface RateLimitResult {
  allowed: boolean;
  retryAfterSec: number;
  hourlyCount: number;
  dailyCount: number;
}

export const HOURLY_LIMIT = 5;
export const DAILY_LIMIT = 15;
export const POLL_MINUTE_LIMIT = 120;
export const MAX_AUDIO_BYTES = 25 * 1024 * 1024;

export interface MinimalKV {
  get(key: string): Promise<string | null>;
  put(
    key: string,
    value: string,
    options?: { expirationTtl?: number },
  ): Promise<void>;
}

/**
 * Fixed-window IP quota check backed by Cloudflare KV (free tier compatible).
 */
export async function checkAndIncrementIpQuota(
  kv: MinimalKV | undefined,
  clientIp: string,
  nowMs = Date.now(),
): Promise<RateLimitResult> {
  if (!kv) {
    return { allowed: false, retryAfterSec: 60, hourlyCount: 0, dailyCount: 0 };
  }
  const safeIp = clientIp.trim() || "unknown";
  const hourBucket = Math.floor(nowMs / 3_600_000);
  const dayBucket = Math.floor(nowMs / 86_400_000);
  const hourKey = `rl:h:${safeIp}:${hourBucket}`;
  const dayKey = `rl:d:${safeIp}:${dayBucket}`;

  const [hRaw, dRaw] = await Promise.all([kv.get(hourKey), kv.get(dayKey)]);
  const hourlyCount = hRaw ? Number.parseInt(hRaw, 10) || 0 : 0;
  const dailyCount = dRaw ? Number.parseInt(dRaw, 10) || 0 : 0;

  if (hourlyCount >= HOURLY_LIMIT) {
    const nextHourMs = (hourBucket + 1) * 3_600_000;
    return {
      allowed: false,
      retryAfterSec: Math.max(1, Math.ceil((nextHourMs - nowMs) / 1000)),
      hourlyCount,
      dailyCount,
    };
  }
  if (dailyCount >= DAILY_LIMIT) {
    const nextDayMs = (dayBucket + 1) * 86_400_000;
    return {
      allowed: false,
      retryAfterSec: Math.max(1, Math.ceil((nextDayMs - nowMs) / 1000)),
      hourlyCount,
      dailyCount,
    };
  }

  await Promise.all([
    kv.put(hourKey, String(hourlyCount + 1), { expirationTtl: 3900 }),
    kv.put(dayKey, String(dailyCount + 1), { expirationTtl: 90_000 }),
  ]);

  return {
    allowed: true,
    retryAfterSec: 0,
    hourlyCount: hourlyCount + 1,
    dailyCount: dailyCount + 1,
  };
}

export async function checkPollIpRate(
  kv: MinimalKV | undefined,
  clientIp: string,
  nowMs = Date.now(),
): Promise<{ allowed: boolean; retryAfterSec: number }> {
  if (!kv) {
    return { allowed: false, retryAfterSec: 60 };
  }
  const safeIp = clientIp.trim() || "unknown";
  const minuteBucket = Math.floor(nowMs / 60_000);
  const key = `rl:p:${safeIp}:${minuteBucket}`;
  const raw = await kv.get(key);
  const count = raw ? Number.parseInt(raw, 10) || 0 : 0;
  if (count >= POLL_MINUTE_LIMIT) {
    const nextMinMs = (minuteBucket + 1) * 60_000;
    return {
      allowed: false,
      retryAfterSec: Math.max(1, Math.ceil((nextMinMs - nowMs) / 1000)),
    };
  }
  await kv.put(key, String(count + 1), { expirationTtl: 120 });
  return { allowed: true, retryAfterSec: 0 };
}

export async function verifyTurnstileToken(
  secret: string | undefined,
  token: string,
  clientIp: string,
  fetchImpl: typeof fetch = fetch,
): Promise<boolean> {
  if (!secret) return false;
  if (!token.trim()) return false;

  const form = new URLSearchParams();
  form.set("secret", secret);
  form.set("response", token);
  if (clientIp) form.set("remoteip", clientIp);

  try {
    const res = await fetchImpl(
      "https://challenges.cloudflare.com/turnstile/v0/siteverify",
      {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: form.toString(),
        signal: AbortSignal.timeout(10_000),
      },
    );
    if (!res.ok) return false;
    const data = (await res.json()) as { success?: boolean };
    return data.success === true;
  } catch {
    return false;
  }
}
