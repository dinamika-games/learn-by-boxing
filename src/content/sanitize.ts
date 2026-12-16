// Sanitize the HTML of the cards: the prompts and the answers may hold
// formatting, images by URL and tables, but nothing which runs or reaches out
// otherwise (no <script>, no event handlers, no javascript: URLs, no frames,
// forms, SVG, MathML or links, no style which could cover the page).
//
// The HTML is parsed in an inert document (nothing in it runs or loads), and
// a new tree is built from the parsed one with an allowlist: only the known
// elements and attributes are copied, one by one, and every attribute value is
// checked. The result is never parsed from a string again on the way to the
// screen; the screen gets the nodes themselves (see `renderInto`), so that the
// browser cannot reinterpret the markup on a second parse (mutation XSS).

/** The elements which are kept, with their own attributes (on top of GLOBAL_ATTRIBUTES). */
const ELEMENTS: Record<string, readonly string[]> = {
  b: [], strong: [], i: [], em: [], u: [], s: [], del: [], ins: [], mark: [], small: [], sub: [], sup: [],
  br: [], wbr: [], hr: [], p: [], div: [], span: [], code: [], kbd: [], samp: [], var: [], q: [], cite: [], abbr: [],
  blockquote: [], pre: [], h1: [], h2: [], h3: [], h4: [], h5: [], h6: [], figure: [], figcaption: [],
  ruby: [], rt: [], rp: [], bdi: [], bdo: [],
  ul: [], ol: ["start", "type"], li: [],
  table: [], caption: [], thead: [], tbody: [], tfoot: [], tr: [], th: ["colspan", "rowspan"], td: ["colspan", "rowspan"],
  img: ["src", "alt", "width", "height"],
};

const GLOBAL_ATTRIBUTES = ["lang", "dir", "title", "style"];

/** The elements dropped with all they contain; any other unknown element is dropped, but its content kept. */
const DROPPED = new Set([
  "script", "style", "template", "noscript", "iframe", "frame", "frameset", "object", "embed", "applet", "svg", "math",
  "textarea", "select", "option", "title", "head", "xmp", "noembed", "noframes", "plaintext", "link", "meta", "base",
  "form", "input", "button", "audio", "video", "source", "track", "canvas", "map", "area", "portal", "dialog", "slot",
]);

/** The CSS properties which are kept in a style attribute; nothing positions, nothing loads. */
const STYLE_PROPERTIES = new Set([
  "color", "background-color", "font-size", "font-weight", "font-style", "font-family", "font-variant",
  "text-decoration", "text-decoration-line", "text-decoration-color", "text-align", "vertical-align", "text-transform",
  "line-height", "letter-spacing", "word-spacing", "white-space",
  "width", "height", "max-width", "max-height", "min-width", "min-height",
  "margin", "margin-top", "margin-bottom", "margin-left", "margin-right",
  "padding", "padding-top", "padding-bottom", "padding-left", "padding-right",
  "border", "border-radius", "border-color", "border-width", "border-style", "border-collapse",
  "opacity",
]);

/** The CSS functions a value may use: colors only (no url(), no image(), no var(), no expression()). */
const STYLE_FUNCTIONS = new Set(["rgb", "rgba", "hsl", "hsla"]);

const MAX_DEPTH = 24;

/** The longest HTML of one prompt or answer (an image as a data URL takes most of it). */
export const MAX_HTML_LENGTH = 400_000;

/**
 * Whether a URL may be the source of an image: http(s), or an inline image (raster or SVG).
 * NOTE: An SVG is safe as the source of an <img>, and only there: the browser shows it in its secure image mode, where
 * no script runs and nothing external loads. As markup of its own (<svg>), it is never allowed.
 */
export function safeImageUrl(value: string): string | null {
  const url = value.trim();
  if (/^data:image\/(png|jpeg|gif|webp|avif|svg\+xml);base64,[a-z0-9+/=\s]+$/i.test(url)) {
    return url.replace(/\s+/g, "");
  }
  if (!/^https?:\/\//i.test(url)) {
    return null;
  }
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
  } catch {
    return null;
  }
}

/** Keep only the allowed declarations of a style attribute; empty if nothing is left. */
export function safeStyle(value: string): string {
  const kept: string[] = [];
  for (const declaration of value.split(";")) {
    const colon = declaration.indexOf(":");
    if (colon < 0) {
      continue;
    }
    const property = declaration.slice(0, colon).trim().toLowerCase();
    const raw = declaration.slice(colon + 1).trim();
    if (!STYLE_PROPERTIES.has(property) || raw === "" || raw.length > 200) {
      continue;
    }
    // NOTE: Plain words, numbers, units, colors and commas only: no quotes, no escapes, no comments, no at-rules.
    if (!/^[a-z0-9#%.,\s()+-]+$/i.test(raw)) {
      continue;
    }
    const functions = [...raw.matchAll(/([a-z-]*)\s*\(/gi)].map((m) => m[1].toLowerCase());
    if (functions.some((f) => !STYLE_FUNCTIONS.has(f))) {
      continue;
    }
    kept.push(`${property}: ${raw}`);
  }
  return kept.join("; ");
}

function safeAttribute(tag: string, name: string, value: string): string | null {
  switch (name) {
    case "src":
      return tag === "img" ? safeImageUrl(value) : null;
    case "style": {
      const style = safeStyle(value);
      return style === "" ? null : style;
    }
    case "width":
    case "height":
      return /^\d{1,4}%?$/.test(value.trim()) ? value.trim() : null;
    case "colspan":
    case "rowspan":
    case "start":
      return /^\d{1,3}$/.test(value.trim()) ? value.trim() : null;
    case "type":
      return /^[1aAiI]$/.test(value.trim()) ? value.trim() : null;
    case "dir":
      return ["ltr", "rtl", "auto"].includes(value.trim().toLowerCase()) ? value.trim().toLowerCase() : null;
    case "lang":
      return /^[a-z]{1,8}(-[a-z0-9]{1,8})*$/i.test(value.trim()) ? value.trim() : null;
    case "alt":
    case "title":
      return value.slice(0, 500);
    default:
      return null;
  }
}

/** Parse in a document where nothing runs and nothing loads. */
function parseInert(html: string): Document {
  return new DOMParser().parseFromString(`<!DOCTYPE html><html><body>${html}</body></html>`, "text/html");
}

/** What sanitizing left out, to tell the author. */
interface Report {
  removed: boolean;
}

/** Whether the nodes are built to be shown (then the images load), rather than to be stored. */
const isLive = (doc: Document) => doc !== inert;

/** Copy the allowed part of `source` into `target`, building the nodes with `doc`. */
function copyAllowed(source: Node, target: Node, doc: Document, depth: number, report: Report): void {
  for (const child of Array.from(source.childNodes)) {
    if (child.nodeType === 3) {
      target.appendChild(doc.createTextNode(child.nodeValue ?? ""));
      continue;
    }
    if (child.nodeType !== 1) {
      // NOTE: Comments, processing instructions and the like are dropped.
      continue;
    }
    const element = child as Element;
    // NOTE: Only HTML elements: an element of SVG or MathML of the same name is no HTML element.
    if (element.namespaceURI !== "http://www.w3.org/1999/xhtml") {
      report.removed = true;
      continue;
    }
    const tag = element.localName.toLowerCase();
    if (DROPPED.has(tag)) {
      report.removed = true;
      continue;
    }
    const own = ELEMENTS[tag];
    if (own === undefined || depth >= MAX_DEPTH) {
      // NOTE: An unknown element (or one nested too deep) gives way to its content.
      report.removed = true;
      copyAllowed(element, target, doc, depth, report);
      continue;
    }
    const copy = doc.createElement(tag);
    if (tag === "img" && isLive(doc)) {
      // NOTE: Before the source, which starts the loading: the image server learns nothing of where it is shown.
      copy.setAttribute("referrerpolicy", "no-referrer");
      copy.setAttribute("draggable", "false");
    }
    for (const attribute of Array.from(element.attributes)) {
      const name = attribute.name.toLowerCase();
      if (!GLOBAL_ATTRIBUTES.includes(name) && !own.includes(name)) {
        report.removed = true;
        continue;
      }
      const value = safeAttribute(tag, name, attribute.value);
      if (value !== null) {
        copy.setAttribute(name, value);
      }
      if (value === null || (name === "style" && value.split(";").length < attribute.value.split(";").filter((d) => d.trim() !== "").length)) {
        report.removed = true;
      }
    }
    if (tag === "img") {
      if (!copy.hasAttribute("src")) {
        report.removed = true;
        continue;
      }
    }
    copyAllowed(element, copy, doc, depth + 1, report);
    target.appendChild(copy);
  }
}

/** An inert document to build the sanitized nodes in, when they are not to be shown (no image loads). */
let inert: Document | null = null;
function inertDocument(): Document {
  inert ??= document.implementation.createHTMLDocument("");
  return inert;
}

/** The sanitized nodes of `html`, built with `doc` (the page's document to show them; the default builds them inert). */
export function sanitizeToFragment(html: string, doc: Document = inertDocument(), report: Report = { removed: false }): DocumentFragment {
  const fragment = doc.createDocumentFragment();
  if (html.length > MAX_HTML_LENGTH) {
    report.removed = true;
  }
  copyAllowed(parseInert(html.slice(0, MAX_HTML_LENGTH)).body, fragment, doc, 0, report);
  return fragment;
}

/** The sanitized HTML, and whether anything was left out (for the editor to say so). */
export function sanitizeChecked(html: string): { html: string; removed: boolean } {
  const report = { removed: false };
  const holder = inertDocument().createElement("div");
  holder.appendChild(sanitizeToFragment(html, inertDocument(), report));
  return { html: holder.innerHTML, removed: report.removed };
}

/** The sanitized HTML, to store; it is sanitized again whenever it is shown. */
export function sanitize(html: string): string {
  return sanitizeChecked(html).html;
}

/** Show the sanitized `html` in `element`, as nodes (never through innerHTML). */
export function renderInto(element: Element, html: string): void {
  element.replaceChildren(sanitizeToFragment(html, element.ownerDocument));
}

/** The text of the HTML, without the markup (the alt text stands for an image). */
export function plainText(html: string): string {
  const fragment = sanitizeToFragment(html);
  const parts: string[] = [];
  const walk = (node: Node) => {
    for (const child of Array.from(node.childNodes)) {
      if (child.nodeType === 3) {
        parts.push(child.nodeValue ?? "");
      } else if (child.nodeType === 1) {
        const el = child as Element;
        if (el.localName === "img") {
          parts.push(el.getAttribute("alt") || "🖼");
        } else if (el.localName === "br" || el.localName === "p" || el.localName === "div") {
          parts.push(" ");
          walk(el);
        } else {
          walk(el);
        }
      }
    }
  };
  walk(fragment);
  return parts.join("").replace(/\s+/g, " ").trim();
}

/** Escape plain text for HTML (the names and titles of the screens, and the text of the cards typed as text). */
export function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}
