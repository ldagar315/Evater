const KEYS = [
  "utm_source",
  "utm_medium",
  "utm_campaign",
  "utm_content",
  "utm_term",
] as const;

export type Attribution = Partial<Record<(typeof KEYS)[number], string>>;

const STORAGE_KEY = "evater.attribution";
const MAX_LENGTH = 120;

function clean(value: string | null): string | undefined {
  if (!value) return undefined;
  const trimmed = value.trim().slice(0, MAX_LENGTH);
  return trimmed.length > 0 ? trimmed : undefined;
}

/**
 * Keeps the campaign parameters from the first page a visitor lands on, so a
 * signup that happens several pages later can still be traced back to the
 * Short or the email that brought them. Only these five parameters are kept:
 * no cookies, no identifiers, no third-party analytics.
 */
export function rememberAttribution(): void {
  if (typeof window === "undefined") return;
  try {
    const params = new URLSearchParams(window.location.search);
    const found: Attribution = {};
    for (const key of KEYS) {
      const value = clean(params.get(key));
      if (value) found[key] = value;
    }
    if (Object.keys(found).length === 0) return;

    const stored = readAttribution();
    // First touch wins: a later internal link without parameters must not
    // wipe out the campaign that actually brought the visitor.
    const merged: Attribution = { ...found, ...stored };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(merged));
  } catch {
    // Blocked storage must never stop the app from loading.
  }
}

export function readAttribution(): Attribution {
  if (typeof window === "undefined") return {};
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const out: Attribution = {};
    for (const key of KEYS) {
      const value = parsed[key];
      if (typeof value === "string") {
        const cleaned = clean(value);
        if (cleaned) out[key] = cleaned;
      }
    }
    return out;
  } catch {
    return {};
  }
}

/** The attribution fields to attach to a signup, ready to spread into metadata. */
export function attributionFields(): Record<string, string> {
  return readAttribution() as Record<string, string>;
}
