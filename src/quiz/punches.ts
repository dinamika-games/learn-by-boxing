// The punches which pick the answers: two choices are the hooks, four the
// hooks and the uppercuts, six the hooks, the jabs and the uppercuts. On the
// screen and on the keys, the answers sit where the punches go: the left hand
// on the left, the hooks on top (to the head, from the side), the jabs in the
// middle (straight ahead) and the uppercuts at the bottom (up from below).

import type { Choices } from "../content/model";
import { t } from "../i18n";

/** All punches, in the order of the answer slots: a level of n choices uses the first n. */
export const PUNCHES = ["hook_left", "hook_right", "uppercut_left", "uppercut_right", "straight_left", "straight_right"] as const;
export type Punch = (typeof PUNCHES)[number];

/** The name of a punch, in capitals (as on the answers), in the language of the game. */
export function punchLabel(punch: Punch): string {
  return t(`punch.${punch}`);
}

/** The punches of a level, in the order of its answer slots. */
export function punchesOf(choices: Choices): readonly Punch[] {
  return PUNCHES.slice(0, choices);
}

/** The rows on the screen, top to bottom, as pairs of slots (left, right). */
export function rowsOf(choices: Choices): [number, number][] {
  switch (choices) {
    case 2:
      return [[0, 1]];
    case 4:
      return [[0, 1], [2, 3]];
    case 6:
      return [[0, 1], [4, 5], [2, 3]];
  }
}

/** The keys of the rows, top to bottom, as the rows lie on the keyboard. */
const KEY_ROWS: [string, string][] = [["KeyQ", "KeyE"], ["KeyA", "KeyD"], ["KeyZ", "KeyC"]];
const NUMPAD_ROWS: [string, string][] = [["Numpad7", "Numpad9"], ["Numpad4", "Numpad6"], ["Numpad1", "Numpad3"]];

/** Which slot a key picks: the rows of Q/E, A/D and Z/C (or of the number pad) map onto the rows on the screen; 1–6 count the slots. */
export function keyMap(choices: Choices): Record<string, number> {
  const map: Record<string, number> = {};
  const rows = rowsOf(choices);
  rows.forEach(([left, right], r) => {
    map[KEY_ROWS[r][0]] = left;
    map[KEY_ROWS[r][1]] = right;
    map[NUMPAD_ROWS[r][0]] = left;
    map[NUMPAD_ROWS[r][1]] = right;
  });
  for (let i = 0; i < choices; i++) {
    map[`Digit${i + 1}`] = i;
  }
  return map;
}

/** The letter of the key of a slot, for the hints. */
export function keyLabelOf(choices: Choices, slot: number): string {
  const rows = rowsOf(choices);
  for (let r = 0; r < rows.length; r++) {
    const side = rows[r].indexOf(slot);
    if (side >= 0) {
      return KEY_ROWS[r][side].slice(3);
    }
  }
  return "";
}

/** Whether the screen is touched rather than pointed at with a mouse (a phone, a tablet): then "keys" means taps. */
export function touchScreen(): boolean {
  return typeof matchMedia === "function" && matchMedia("(pointer: coarse)").matches;
}

/** How to answer with the keys, for the levels screen. */
export function keyHelp(choices: Choices): string {
  return rowsOf(choices)
    .map((pair) => pair.map((slot) => t("keys.pair", { key: keyLabelOf(choices, slot), punch: t(`punch.${PUNCHES[slot]}.lower`) })).join(", "))
    .join("; ");
}

/**
 * The keys of two players at one keyboard, row by row as on the screen: the first on the left of the keyboard (Q/E,
 * A/D, Z/C), the second on its right (U/O, J/L, M/.; or the number pad). No digits: they would be of either.
 */
const DUEL_ROWS: [string, string][][] = [
  KEY_ROWS,
  [["KeyU", "KeyO"], ["KeyJ", "KeyL"], ["KeyM", "Period"]],
];

/** Which player and slot a key picks, when two play at one keyboard. */
export function duelKeyMap(choices: Choices): Record<string, { player: number; slot: number }> {
  const map: Record<string, { player: number; slot: number }> = {};
  rowsOf(choices).forEach(([left, right], r) => {
    for (let player = 0; player < 2; player++) {
      map[DUEL_ROWS[player][r][0]] = { player, slot: left };
      map[DUEL_ROWS[player][r][1]] = { player, slot: right };
    }
    map[NUMPAD_ROWS[r][0]] = { player: 1, slot: left };
    map[NUMPAD_ROWS[r][1]] = { player: 1, slot: right };
  });
  return map;
}

/** The letters of the keys of a slot for two players ("Q · U"), for the hints. */
export function duelKeyLabelOf(choices: Choices, slot: number): string {
  const rows = rowsOf(choices);
  for (let r = 0; r < rows.length; r++) {
    const side = rows[r].indexOf(slot);
    if (side >= 0) {
      return DUEL_ROWS.map((keys) => (keys[r][side] === "Period" ? "." : keys[r][side].slice(3))).join(" · ");
    }
  }
  return "";
}
