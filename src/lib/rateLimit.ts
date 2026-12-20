export type RateLimitResult = {
  allowed: boolean;
  remaining: number;
  retryAfterSeconds: number;
};

export function createRateLimiter({
  limit,
  windowMs,
}: {
  limit: number;
  windowMs: number;
}) {
  const hits = new Map<string, number[]>();

  return {
    check(key: string, now = Date.now()): RateLimitResult {
      const cutoff = now - windowMs;
      const recent = (hits.get(key) ?? []).filter((ts) => ts > cutoff);

      if (recent.length >= limit) {
        const oldest = recent[0];
        const retryAfterSeconds = Math.max(
          1,
          Math.ceil((oldest + windowMs - now) / 1000),
        );
        hits.set(key, recent);
        return { allowed: false, remaining: 0, retryAfterSeconds };
      }

      recent.push(now);
      hits.set(key, recent);

      if (hits.size > 1_000) {
        for (const [k, timestamps] of hits) {
          if (timestamps.every((ts) => ts <= cutoff)) {
            hits.delete(k);
          }
        }
      }

      return {
        allowed: true,
        remaining: Math.max(0, limit - recent.length),
        retryAfterSeconds: 0,
      };
    },
    reset() {
      hits.clear();
    },
  };
}

export function getClientIp(request: Request): string {
  const forwarded = request.headers.get("x-forwarded-for");
  if (forwarded) {
    const first = forwarded.split(",")[0]?.trim();
    if (first) return first;
  }
  const realIp = request.headers.get("x-real-ip")?.trim();
  if (realIp) return realIp;
  return "unknown";
}
