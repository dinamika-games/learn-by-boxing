// The texts of the game in the chosen language (i18n/<code>.json), with
// English as the fallback. The content of the decks is not translated: a deck
// is in the language its author wrote it in.

import en from "../i18n/en.json" with { type: "json" };

export interface LanguageFile {
  readonly language: { readonly code: string; readonly name: string };
  readonly status: string;
  readonly texts: Record<string, string>;
}

// Every file in i18n/, sorted by the name of the language (in itself).
const FILES: readonly LanguageFile[] = Object.values(
  import.meta.glob<LanguageFile>("../i18n/*.json", { eager: true, import: "default" }),
).sort((a, b) => a.language.name.localeCompare(b.language.name, "en"));

/** The languages, each named in itself, in alphabetical order. */
export const LANGUAGES: readonly { code: string; name: string }[] = FILES.map((file) => file.language);

const STORAGE_KEY = "learn-by-boxing-language";

/** Languages written from right to left. */
const RIGHT_TO_LEFT = new Set(["ar"]);

let current: LanguageFile = en;

export function setLanguage(code: string, remember = true): void {
  current = FILES.find((file) => file.language.code === code) ?? en;
  document.documentElement.lang = current.language.code === "hbs" ? "sh" : current.language.code;
  document.documentElement.dir = RIGHT_TO_LEFT.has(current.language.code) ? "rtl" : "ltr";
  if (remember) {
    try {
      localStorage.setItem(STORAGE_KEY, current.language.code);
    } catch {
      // NOTE: Without the storage, the language holds until the page closes.
    }
  }
}

/** The language chosen before, else the first of the browser's which the game has, else English. */
export function initLanguage(): void {
  let saved: string | null = null;
  try {
    saved = localStorage.getItem(STORAGE_KEY);
  } catch {
    saved = null;
  }
  if (saved !== null && FILES.some((file) => file.language.code === saved)) {
    setLanguage(saved, false);
    return;
  }
  for (const tag of navigator.languages ?? [navigator.language]) {
    const base = tag.toLowerCase().split("-")[0];
    const code = ["bs", "hr", "sr", "sh", "cnr"].includes(base) ? "hbs" : base;
    if (FILES.some((file) => file.language.code === code)) {
      setLanguage(code, false);
      return;
    }
  }
  setLanguage("en", false);
}

export function language(): string {
  return current.language.code;
}

export function languageName(): string {
  return current.language.name;
}

/** A text by its key, with {name} replaced by `params.name` (as it is: escape it before it goes into markup). */
export function t(key: string, params: Record<string, string | number> = {}): string {
  const text = current.texts[key] ?? (en.texts as Record<string, string>)[key] ?? key;
  return text.replace(/\{(\w+)\}/g, (_, name: string) => String(params[name] ?? `{${name}}`));
}

/** A text which depends on a count: the key with ".one" or ".other" (as the plural rules of the language pick), and {count}. */
export function tn(key: string, count: number, params: Record<string, string | number> = {}): string {
  const category = new Intl.PluralRules(current.language.code === "hbs" ? "sr-Latn" : current.language.code).select(count);
  const texts = current.texts;
  const english = en.texts as Record<string, string>;
  const chosen = [`${key}.${category}`, `${key}.other`].find((k) => texts[k] !== undefined || english[k] !== undefined) ?? `${key}.other`;
  return t(chosen, { count, ...params });
}

/** A number in the way of the language (the decimal comma, say). */
export function formatNumber(value: number, digits = 0): string {
  return value.toLocaleString(current.language.code === "hbs" ? "sr-Latn" : current.language.code, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

const ESCAPES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const escape = (value: string) => value.replace(/[&<>"']/g, (c) => ESCAPES[c]);

/**
 * A text as markup: the text of a key ending in "_html" may hold <b>, <i> and <br> (the files in i18n/ are ours);
 * any other text is escaped. The params are always escaped.
 */
export function th(key: string, params: Record<string, string | number> = {}): string {
  if (!key.endsWith("_html")) {
    return escape(t(key, params));
  }
  return t(key, Object.fromEntries(Object.entries(params).map(([name, value]) => [name, escape(String(value))])));
}
