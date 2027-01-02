/**
 * Explicit brand for player-safe error messages intentionally written for UI display.
 * Any unbranded native, Capacitor, DOM, or network exception is replaced by a calm
 * fallback message via `toFriendlyMobileError` at screen boundaries.
 */
export class UserFacingError extends Error {
  readonly isUserFacing = true;

  constructor(message: string) {
    super(message);
    this.name = "UserFacingError";
  }
}

export function toFriendlyMobileError(err: unknown, fallback: string): string {
  if (err instanceof UserFacingError) {
    const trimmed = err.message.trim();
    if (trimmed.length > 0) return trimmed;
  }
  return fallback;
}
