// The address to write to for hosting the game. It is never in the source or
// the built files as text: it is put together only when the page shows it, so
// that the scrapers which read the files do not harvest it.

// NOTE: The characters of the address, backwards, each shifted by 7.
const CODES = [111, 106, 53, 117, 112, 123, 122, 112, 121, 71, 118, 114, 121, 104, 116];

export function contactAddress(): string {
  return String.fromCharCode(...CODES.map((c) => c - 7).reverse());
}

/** A link which writes to the address, built as nodes (the address never goes through markup). */
export function contactLink(): HTMLAnchorElement {
  const link = document.createElement("a");
  const address = contactAddress();
  link.href = `mailto:${address}`;
  link.textContent = address;
  link.className = "contact";
  return link;
}
