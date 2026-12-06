// The punches which pick the answers: two choices are the hooks, four the
// hooks and the uppercuts, six the hooks, the jabs and the uppercuts. On the
// screen and on the keys, the answers sit where the punches go: the left hand
// on the left, the hooks on top (to the head, from the side), the jabs in the
// middle (straight ahead) and the uppercuts at the bottom (up from below).

import type { Choices } from "../content/model";

/** All punches, in the order of the answer slots: a level of n choices uses the first n. */
export const PUNCHES = ["hook_left", "hook_right", "uppercut_left", "uppercut_right", "straight_left", "straight_right"] as const;
export type Punch = (typeof PUNCHES)[number];

export const PUNCH_LABELS: Record<Punch, string> = {
  hook_left: "LEFT HOOK",
  hook_right: "RIGHT HOOK",
  uppercut_left: "LEFT UPPERCUT",
  uppercut_right: "RIGHT UPPERCUT",
  straight_left: "LEFT JAB",
  straight_right: "RIGHT JAB",
};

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

/** How to answer with the keys, for the levels screen. */
export function keyHelp(choices: Choices): string {
  return rowsOf(choices)
    .map(([l, r]) => `${keyLabelOf(choices, l)} = ${PUNCH_LABELS[PUNCHES[l]].toLowerCase()}, ${keyLabelOf(choices, r)} = ${PUNCH_LABELS[PUNCHES[r]].toLowerCase()}`)
    .join("; ");
}
