// The boxers: the player, and an opponent of our own for every level, each
// tougher-looking than the last (a deck of more levels meets the last again).

import type { Looks } from "./boxer";
import type { Body } from "./boxerModel";
import type { BoxerColors } from "../storage";

export const PLAYER_LOOKS: Looks = {
  name: "You",
  skin: 0xe0ac7e,
  trunks: 0xc8102e,
  trim: 0xffd23f,
  gloves: 0xd0122b,
  boots: 0xf4f4f4,
  hair: 0x1a1210,
  hairStyle: "short",
  band: null,
  size: 1,
  bulk: 1,
};

/** The player's boxer, with the figure and the colors they picked for their session. */
export function playerLooks(body: Body, colors?: BoxerColors): Looks {
  const looks: Looks = { ...PLAYER_LOOKS, ...colors, body };
  return body === "female" ? { ...looks, size: 0.96, bulk: 0.92 } : looks;
}

/** The colors to pick from for the player's boxer, the default of each first. */
export const PALETTES: Record<keyof BoxerColors, number[]> = {
  hair: [0x1a1210, 0x4e342e, 0x8d5a3b, 0xe6c068, 0xc2461b, 0x9e9e9e, 0xf5f5f5, 0x2f6bff, 0xff6f9c],
  trunks: [0xc8102e, 0x1f4fd1, 0x2e7d32, 0xffd23f, 0x111111, 0xf4f4f4, 0x6a1b9a, 0xff8fb1, 0xf28c28],
  gloves: [0xd0122b, 0x1f4fd1, 0x2e7d32, 0xffd23f, 0x111111, 0xf4f4f4, 0x6a1b9a, 0xff6f9c, 0xf28c28],
  boots: [0xf4f4f4, 0x111111, 0xc8102e, 0x1f4fd1, 0x2e7d32, 0xffd23f, 0x9e9e9e, 0xff8fb1, 0x6a1b9a],
};

export interface Opponent {
  looks: Looks;
  /** A nickname for the announcer. */
  title: string;
}

const o = (name: string, title: string, looks: Partial<Looks>): Opponent => ({
  title,
  looks: {
    name,
    skin: 0xd9a27a,
    trunks: 0x1f4fd1,
    trim: 0xffffff,
    gloves: 0x1f4fd1,
    boots: 0x111111,
    hair: 0x222222,
    hairStyle: "short",
    band: null,
    size: 1,
    bulk: 1,
    ...looks,
  },
});

export const OPPONENTS: Opponent[] = [
  o("Pia Peach", "The Peach Puncher", { body: "female", trunks: 0xff8fb1, gloves: 0xff6f9c, trim: 0xffffff, hair: 0x5a3b28, size: 0.96, bulk: 0.92 }),
  o("Ken Gale", "The Gust", { trunks: 0x2bb3a3, gloves: 0x1d8f82, hair: 0x111111, hairStyle: "spiky" }),
  o("Sky Sato", "Blue Sky Bruiser", { trunks: 0x3a7bff, gloves: 0x3a7bff, band: 0xffffff, hair: 0x2a1a10 }),
  o("Tom Drummond", "The Drum", { trunks: 0xf28c28, gloves: 0xe0661b, trim: 0x222222, bulk: 1.12, hairStyle: "bald", skin: 0xc98d62 }),
  o("Nia Waves", "Tidal Wave", { body: "female", trunks: 0x1565c0, gloves: 0x42a5f5, trim: 0xb3e5fc, hairStyle: "topknot", hair: 0x101010 }),
  o("Hugo Blaze", "Fireworks", { trunks: 0xff3d00, gloves: 0xffab00, trim: 0x212121, hairStyle: "mohawk", hair: 0xff6d00 }),
  o("Mika Pine", "The Pine", { body: "female", trunks: 0x2e7d32, gloves: 0x43a047, trim: 0xffeb3b, hair: 0x3e2723, band: 0xffeb3b }),
  o("Yuri Summit", "The Mountain", { trunks: 0xeceff1, gloves: 0x90a4ae, trim: 0x37474f, size: 1.08, bulk: 1.2, hairStyle: "bald", skin: 0xe8c2a0 }),
  o("Ray Thunder", "Thunder Fist", { trunks: 0xfdd835, gloves: 0x212121, trim: 0x6a1b9a, hairStyle: "spiky", hair: 0xfff176 }),
  o("Wanda Eagle", "The Eagle", { body: "female", trunks: 0x5d4037, gloves: 0x8d6e63, trim: 0xffffff, hairStyle: "mohawk", hair: 0xf5f5f5 }),
  o("Gus Granite", "The Wall", { trunks: 0x263238, gloves: 0x455a64, trim: 0x00e676, size: 1.1, bulk: 1.25, hairStyle: "short", skin: 0xb07a52 }),
  o("Dina Dumpling", "Sweet Dumpling", { body: "female", trunks: 0xf8bbd0, gloves: 0x81c784, trim: 0xffffff, bulk: 1.18, hairStyle: "topknot" }),
  o("Bo Boom", "The Bomb", { trunks: 0x111111, gloves: 0xd50000, trim: 0xff6d00, hairStyle: "mohawk", hair: 0xd50000 }),
  o("Kit Ninetails", "Nine Tails", { trunks: 0xff9100, gloves: 0xfff3e0, trim: 0x6d4c41, hairStyle: "spiky", hair: 0xffcc80, band: 0xd50000 }),
  o("Jo Quake", "The Earthquake", { trunks: 0x4e342e, gloves: 0xffd600, trim: 0x000000, size: 1.06, bulk: 1.15, hairStyle: "bald", skin: 0x8d5a3b }),
  o("Sam Steel", "The Contender", { trunks: 0x000000, gloves: 0xffd700, trim: 0xffd700, size: 1.1, bulk: 1.22, hairStyle: "topknot", band: 0xffd700 }),
  o("Lex Wordsmith", "The Wordsmith", { trunks: 0x4a148c, gloves: 0xce93d8, trim: 0xffffff, hairStyle: "spiky", hair: 0x7e57c2, band: 0xffffff }),
  o("Greta Grammar", "The Grammar Giant", { body: "female", trunks: 0x3e2723, gloves: 0xff7043, trim: 0xffd54f, size: 1.12, bulk: 1.28, hairStyle: "bald", skin: 0xa86b45, band: 0xff7043 }),
  o("Max Mastermind", "Undisputed Champion", { trunks: 0xfafafa, gloves: 0x111111, trim: 0xd50000, size: 1.08, bulk: 1.2, hairStyle: "topknot", hair: 0xe0e0e0 }),
];

/** The opponent of a level of a deck: the deck goes from the first to the champion, who waits in its last level. */
export function opponentOf(levelIndex: number, levelCount: number): Opponent {
  const last = OPPONENTS.length - 1;
  if (levelCount <= OPPONENTS.length) {
    return OPPONENTS[Math.round((levelIndex * last) / Math.max(1, levelCount - 1))];
  }
  return levelIndex >= levelCount - 1 ? OPPONENTS[last] : OPPONENTS[levelIndex % last];
}
