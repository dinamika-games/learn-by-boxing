// A boxer, built of faceted polygons and moved by poses: the torso twists and
// leans, the head snaps, and the arms and legs follow their gloves and feet by
// two-bone inverse kinematics. The poses are a handful of numbers, so the
// moves are keyframes which blend smoothly into each other.
//
// Locally, the boxer faces +z, with their left side at +x and y up (meters).

import * as THREE from "three";
import { type Body, BoxerModel, boxerModelsReady } from "./boxerModel";

export type Vec = [number, number, number];

export interface BoxerPose {
  /** Step forward (+) or back (-), and sideways, in meters. */
  stepZ: number;
  stepX: number;
  /** How far the hips sink. */
  crouch: number;
  /** The torso: twist (+ turns the chest to the boxer's left), lean forward, lean sideways (+ to the right). */
  twist: number;
  lean: number;
  side: number;
  /** The head: turn (+ to the left), nod (+ down), tilt. */
  yaw: number;
  pitch: number;
  roll: number;
  /** The gloves, in the space of the chest, and where the elbows point. */
  gloveL: Vec;
  gloveR: Vec;
  elbowL: Vec;
  elbowR: Vec;
  /** Falling backwards, in radians (0 standing, ~1.5 flat on the canvas). */
  fall: number;
}

export interface Looks {
  name: string;
  skin: number;
  trunks: number;
  trim: number;
  gloves: number;
  boots: number;
  hair: number;
  /** "short", "mohawk", "bald", "topknot", "spiky". */
  hairStyle: string;
  /** A belt / headband color, or null. */
  band: number | null;
  /** Scale of the whole body (1 = 1.8 m). */
  size: number;
  /** The figure: the male or the female body (male if left out). */
  body?: Body;
  /** How broad the shoulders and the torso are. */
  bulk: number;
}

const SHOULDER_Y = 0.45;
const SHOULDER_X = 0.23;
const UPPER_ARM = 0.3;
const FOREARM = 0.29;
const THIGH = 0.42;
const SHIN = 0.41;
const HIP_HEIGHT = 0.93;
// NOTE: The footwork is measured from the boxing of the CMU motion capture database (mocap.cs.cmu.edu, takes
// 13_17, 13_18, 14_01-03 and 15_13): the boxers stand with their feet 0.6-0.7 m apart, step 0.15-0.25 m in
// 0.25 s with the foot 3-4 cm off the canvas, and step in pairs, the other foot following 0.25 s later
// (0.12-0.18 s to the side, the two moving at once); their hips move all the time and bob 5-10 cm at about 1 Hz.

/** Where the feet stand in the guard, under the body: the left forward, the right back. */
const FEET: Vec[] = [
  [0.24, 0, 0.16],
  [-0.24, 0, -0.16],
];
/** A foot steps when the body has moved this far from it (m), takes this long (s) and lifts this high (m). */
const STEP_AT = 0.14;
const STEP_TIME = 0.24;
const STEP_LIFT = 0.04;
/** The other foot follows if it is this far from its place (m), starting when the first is this far through its step. */
const FOLLOW_AT = 0.03;
const FOLLOW_AFTER = 0.95;
const FOLLOW_AFTER_SIDEWAYS = 0.6;
/** A step aims where the body will be this much later (s), so that the feet keep up with the body. */
const STEP_AHEAD = 0.3;

export const GUARD: BoxerPose = {
  stepZ: 0,
  stepX: 0,
  crouch: 0.06,
  twist: 0.12,
  lean: 0.12,
  side: 0,
  yaw: -0.1,
  pitch: 0.12,
  roll: 0,
  gloveL: [0.14, 0.56, 0.3],
  gloveR: [-0.1, 0.52, 0.22],
  elbowL: [0.6, -1, -0.1],
  elbowR: [-0.6, -1, -0.1],
  fall: 0,
};

/** The same pose for the other hand: the hooks and the uppercuts of the right are those of the left, mirrored. */
export function mirror(p: BoxerPose): BoxerPose {
  const m = (v: Vec): Vec => [-v[0], v[1], v[2]];
  return {
    ...p,
    stepX: -p.stepX,
    twist: -p.twist,
    side: -p.side,
    yaw: -p.yaw,
    roll: -p.roll,
    gloveL: m(p.gloveR),
    gloveR: m(p.gloveL),
    elbowL: m(p.elbowR),
    elbowR: m(p.elbowL),
  };
}

export function blend(a: BoxerPose, b: BoxerPose, w: number): BoxerPose {
  const n = (x: number, y: number) => x + (y - x) * w;
  const v = (x: Vec, y: Vec): Vec => [n(x[0], y[0]), n(x[1], y[1]), n(x[2], y[2])];
  return {
    stepZ: n(a.stepZ, b.stepZ),
    stepX: n(a.stepX, b.stepX),
    crouch: n(a.crouch, b.crouch),
    twist: n(a.twist, b.twist),
    lean: n(a.lean, b.lean),
    side: n(a.side, b.side),
    yaw: n(a.yaw, b.yaw),
    pitch: n(a.pitch, b.pitch),
    roll: n(a.roll, b.roll),
    gloveL: v(a.gloveL, b.gloveL),
    gloveR: v(a.gloveR, b.gloveR),
    elbowL: v(a.elbowL, b.elbowL),
    elbowR: v(a.elbowR, b.elbowR),
    fall: n(a.fall, b.fall),
  };
}

const pose = (changes: Partial<BoxerPose>): BoxerPose => ({ ...GUARD, ...changes });

// NOTE: The punches differ by the shape of the arm, not only by where the glove ends up (the gloves are the wrists,
// in the chest, whose left shoulder is at [SHOULDER_X, SHOULDER_Y, 0], with an arm of UPPER_ARM + FOREARM = 0.59 m):
// the jab is straight, the hook bent at a right angle with the elbow out at the height of the shoulder and the
// forearm level across the face, and the uppercut bent sharper with the elbow down and the forearm upright.

// NOTE: The left hook: load on the left, then the torso whips to the right and the arm, bent at a right angle
// (the wrist 0.45 m from the shoulder), the elbow out and up level with the shoulder, swings the glove across
// at head height.
const HOOK_LOAD = pose({ twist: 0.55, crouch: 0.1, gloveL: [0.34, 0.5, 0.12], elbowL: [1, -0.2, -0.4], lean: 0.15 });
const HOOK_HIT = pose({
  twist: -0.8, stepZ: 0.22, gloveL: [0.0, 0.52, 0.38], elbowL: [1, 0.35, -0.1], gloveR: [-0.12, 0.55, 0.2], yaw: -0.35, lean: 0.2,
});
// NOTE: The left uppercut: dip and load low, the glove at the hip, then drive up from the legs, the arm bent
// sharply (the wrist 0.35 m from the shoulder), the elbow down and the forearm upright, the glove rising
// under the chin of the other, the palm to the puncher.
const UPPER_LOAD = pose({ crouch: 0.2, twist: 0.4, side: -0.12, gloveL: [0.22, 0.12, 0.16], elbowL: [0.4, -1, -0.5], lean: 0.25 });
const UPPER_HIT = pose({
  crouch: 0.0, twist: -0.45, stepZ: 0.16, side: 0.1, lean: 0.05, pitch: -0.05, gloveL: [0.1, 0.58, 0.3], elbowL: [0.2, -1, 0.15],
  gloveR: [-0.12, 0.55, 0.2],
});

// NOTE: The left jab: a short twist to the right, and the left arm shoots out straight at head height, the
// elbow in, the right glove at the chin.
const JAB_LOAD = pose({ twist: 0.2, crouch: 0.08, gloveL: [0.12, 0.54, 0.26], elbowL: [0.5, -1, -0.2] });
const JAB_HIT = pose({
  twist: -0.35, stepZ: 0.14, lean: 0.18, yaw: -0.2, gloveL: [0.05, 0.58, 0.66], elbowL: [0.4, -0.7, 0.1], gloveR: [-0.1, 0.55, 0.2],
});

interface Key {
  at: number;
  pose: BoxerPose;
}

export interface Move {
  keys: Key[];
  /** When the blow lands, in seconds from the start. */
  impact?: number;
  /** Stay in the last pose (the raised hand). */
  hold?: boolean;
  /** A feint: it stops short and lands nothing, so the two need not close in. */
  feint?: boolean;
}

function moveOf(keys: [number, BoxerPose][], impact?: number, hold = false): Move {
  return { keys: keys.map(([at, p]) => ({ at, pose: p })), impact, hold };
}

// NOTE: The touch of the gloves before the fight: the gloves side by side, half way to the other (the two stand the
// striking gap apart), the arms nearly straight, the elbows down.
const TOUCH = pose({ stepZ: 0.08, crouch: 0.04, twist: 0, lean: 0.08, yaw: 0, pitch: 0.05, gloveL: [0.07, 0.5, 0.5], gloveR: [-0.07, 0.5, 0.5], elbowL: [0.5, -1, 0], elbowR: [-0.5, -1, 0] });

// NOTE: The end of a fight: both stand upright, the hands down by the sides; the referee raises a hand of the winner,
// the arm up straight over the shoulder, a little in, towards the referee between them.
const STAND = pose({ crouch: 0, twist: 0, lean: 0, side: 0, yaw: 0, pitch: -0.05, gloveL: [0.27, 0.02, 0.1], gloveR: [-0.27, 0.02, 0.1], elbowL: [0.5, 0, -1], elbowR: [-0.5, 0, -1] });
const RAISED = { ...STAND, pitch: -0.15, side: -0.05, gloveL: [0.5, 0.84, 0.1] as Vec, elbowL: [1, 0.2, 0] as Vec };

// NOTE: A feint: a quick jab that stops halfway, and the boxer draws back at once.
const FEINT_REACH = blend(JAB_LOAD, JAB_HIT, 0.65);
const FEINT_BACK = pose({ stepZ: -0.12, lean: -0.05, crouch: 0.1, gloveL: [0.1, 0.62, 0.2], gloveR: [-0.1, 0.6, 0.2] });
const feint = (keys: [number, BoxerPose][]): Move => ({ ...moveOf(keys), feint: true });

export const MOVES = {
  feint_left: feint([[0, GUARD], [0.05, JAB_LOAD], [0.11, FEINT_REACH], [0.15, FEINT_REACH], [0.3, FEINT_BACK], [0.5, GUARD]]),
  feint_right: feint([[0, GUARD], [0.05, mirror(JAB_LOAD)], [0.11, mirror(FEINT_REACH)], [0.15, mirror(FEINT_REACH)], [0.3, mirror(FEINT_BACK)], [0.5, GUARD]]),
  hook_left: moveOf([[0, GUARD], [0.14, HOOK_LOAD], [0.25, HOOK_HIT], [0.38, HOOK_HIT], [0.7, GUARD]], 0.25),
  hook_right: moveOf([[0, GUARD], [0.14, mirror(HOOK_LOAD)], [0.25, mirror(HOOK_HIT)], [0.38, mirror(HOOK_HIT)], [0.7, GUARD]], 0.25),
  uppercut_left: moveOf([[0, GUARD], [0.16, UPPER_LOAD], [0.28, UPPER_HIT], [0.42, UPPER_HIT], [0.75, GUARD]], 0.28),
  uppercut_right: moveOf(
    [[0, GUARD], [0.16, mirror(UPPER_LOAD)], [0.28, mirror(UPPER_HIT)], [0.42, mirror(UPPER_HIT)], [0.75, GUARD]],
    0.28,
  ),
  straight_left: moveOf([[0, GUARD], [0.08, JAB_LOAD], [0.17, JAB_HIT], [0.27, JAB_HIT], [0.5, GUARD]], 0.17),
  straight_right: moveOf([[0, GUARD], [0.08, mirror(JAB_LOAD)], [0.17, mirror(JAB_HIT)], [0.27, mirror(JAB_HIT)], [0.5, GUARD]], 0.17),
  /** Hit on the right side of the face (by a left hook of the other), the head snaps to the left. */
  hit_hook_right: moveOf([
    [0, GUARD],
    [0.06, pose({ yaw: 0.9, roll: -0.35, twist: 0.45, side: -0.2, stepZ: -0.12, gloveL: [0.3, 0.35, 0.2], gloveR: [-0.25, 0.42, 0.15] })],
    [0.3, pose({ yaw: 0.5, roll: -0.2, twist: 0.25, stepZ: -0.2, side: -0.1 })],
    [0.65, GUARD],
  ]),
  hit_hook_left: moveOf([
    [0, GUARD],
    [0.06, mirror(pose({ yaw: 0.9, roll: -0.35, twist: 0.45, side: -0.2, stepZ: -0.12, gloveL: [0.3, 0.35, 0.2], gloveR: [-0.25, 0.42, 0.15] }))],
    [0.3, mirror(pose({ yaw: 0.5, roll: -0.2, twist: 0.25, stepZ: -0.2, side: -0.1 }))],
    [0.65, GUARD],
  ]),
  /** Hit under the chin: the head snaps back and up. */
  hit_uppercut: moveOf([
    [0, GUARD],
    [0.07, pose({ pitch: -0.9, lean: -0.35, stepZ: -0.18, crouch: -0.02, gloveL: [0.32, 0.4, 0.15], gloveR: [-0.32, 0.4, 0.15] })],
    [0.35, pose({ pitch: -0.4, lean: -0.15, stepZ: -0.25 })],
    [0.7, GUARD],
  ]),
  /** Hit straight in the face: the head snaps back. */
  hit_straight: moveOf([
    [0, GUARD],
    [0.06, pose({ pitch: -0.55, lean: -0.25, stepZ: -0.16, gloveL: [0.3, 0.42, 0.18], gloveR: [-0.3, 0.42, 0.18] })],
    [0.3, pose({ pitch: -0.2, lean: -0.1, stepZ: -0.2 })],
    [0.6, GUARD],
  ]),
  /** Before the fight, as a greeting: a step in, and both gloves forward to touch those of the other, in the middle. */
  touch: moveOf([[0, GUARD], [0.4, TOUCH], [0.65, TOUCH], [1.05, GUARD]], 0.4),
  /** At the end of the fight, side by side before the referee: upright, the hands down, the head up. */
  stand: moveOf([[0, GUARD], [0.5, STAND]], undefined, true),
  /** The winner: the referee raises their left hand (the one by the referee, the winner standing on the left). */
  raised_left: moveOf([[0, STAND], [0.7, RAISED]], undefined, true),
  raised_right: moveOf([[0, STAND], [0.7, mirror(RAISED)]], undefined, true),
  /** The miss of a punch: the glove meets the guard of the other. */
  blocked: moveOf([
    [0, GUARD],
    [0.08, pose({ gloveL: [0.08, 0.62, 0.25], gloveR: [-0.08, 0.62, 0.25], pitch: 0.35, stepZ: -0.08, crouch: 0.12 })],
    [0.4, GUARD],
  ]),
} satisfies Record<string, Move>;

export type MoveName = keyof typeof MOVES;

const smooth = (x: number) => x * x * (3 - 2 * x);

/** Solve the elbow (or the knee) of a two-bone limb from its root to its end. */
function solveJoint(root: THREE.Vector3, end: THREE.Vector3, a: number, b: number, pole: THREE.Vector3, out: THREE.Vector3): THREE.Vector3 {
  const toEnd = new THREE.Vector3().subVectors(end, root);
  let d = toEnd.length();
  d = Math.min(Math.max(d, Math.abs(a - b) + 1e-3), a + b - 1e-3);
  const dir = toEnd.normalize();
  const x = (a * a - b * b + d * d) / (2 * d);
  const h = Math.sqrt(Math.max(0, a * a - x * x));
  const bend = pole.clone().sub(dir.clone().multiplyScalar(pole.dot(dir)));
  if (bend.lengthSq() < 1e-8) {
    bend.set(0, -1, 0);
  }
  bend.normalize();
  return out.copy(root).addScaledVector(dir, x).addScaledVector(bend, h);
}

const UP = new THREE.Vector3(0, 1, 0);

/** Put a limb mesh (a capsule along y, of unit length) between two points. */
function placeBetween(mesh: THREE.Object3D, from: THREE.Vector3, to: THREE.Vector3): void {
  const delta = new THREE.Vector3().subVectors(to, from);
  const length = delta.length();
  mesh.position.copy(from).addScaledVector(delta, 0.5);
  mesh.quaternion.setFromUnitVectors(UP, delta.normalize());
  mesh.scale.set(1, length, 1);
}

interface Ring {
  y: number;
  /** Half the width. */
  w: number;
  /** How far it reaches to the front (+z) and to the back. */
  front: number;
  back: number;
  /** 1 for an ellipse; below 1, squarer. */
  round: number;
  /** Shift of the center along z. */
  dz: number;
}

const ring = (y: number, w: number, front: number, back: number, round = 1, dz = 0): Ring => ({ y, w, front, back, round, dz });

/**
 * A faceted solid lofted through rings stacked along y, each with `sides`
 * corners; closed at both ends unless `capped` is false.
 */
function loft(stack: readonly Ring[], sides: number, capped = true): THREE.BufferGeometry {
  // NOTE: From the bottom up, so that the faces turn outwards.
  const rings = stack[0].y > stack[stack.length - 1].y ? [...stack].reverse() : stack;
  const positions: number[] = [];
  const indices: number[] = [];
  const signedPow = (v: number, p: number) => Math.sign(v) * Math.abs(v) ** p;
  for (const r of rings) {
    for (let i = 0; i < sides; i++) {
      // NOTE: Start half a step off the axis, so that the front is a plane and not an edge.
      const a = ((i + 0.5) / sides) * Math.PI * 2;
      const s = signedPow(Math.sin(a), r.round);
      const c = signedPow(Math.cos(a), r.round);
      positions.push(r.w * s, r.y, r.dz + (c >= 0 ? r.front : r.back) * c);
    }
  }
  for (let k = 0; k + 1 < rings.length; k++) {
    for (let i = 0; i < sides; i++) {
      const a = k * sides + i;
      const b = k * sides + ((i + 1) % sides);
      const c = a + sides;
      const d = b + sides;
      indices.push(a, b, c, b, d, c);
    }
  }
  if (capped) {
    const close = (k: number, flip: boolean) => {
      const r = rings[k];
      const center = positions.length / 3;
      positions.push(0, r.y, r.dz);
      for (let i = 0; i < sides; i++) {
        const a = k * sides + i;
        const b = k * sides + ((i + 1) % sides);
        indices.push(...(flip ? [center, a, b] : [center, b, a]));
      }
    };
    close(0, false);
    close(rings.length - 1, true);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

function shadowedMesh(geometry: THREE.BufferGeometry, material: THREE.Material): THREE.Mesh {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

export class Boxer {
  readonly root = new THREE.Group();
  readonly body = new THREE.Group();
  readonly pelvis = new THREE.Group();
  readonly chest = new THREE.Group();
  readonly head = new THREE.Group();
  readonly gloves: [THREE.Object3D, THREE.Object3D];

  private readonly upperArms: THREE.Mesh[] = [];
  private readonly forearms: THREE.Mesh[] = [];
  private readonly thighs: THREE.Mesh[] = [];
  private readonly shins: THREE.Mesh[] = [];
  private readonly boots: THREE.Object3D[] = [];
  /** The tops of the boots, around the bottom of the shins: they follow the shins, not the feet. */
  private readonly bootTops: THREE.Mesh[] = [];
  private readonly bootBands: THREE.Mesh[] = [];
  private readonly flashMaterials: { emissive: THREE.Color }[] = [];

  private current: BoxerPose = GUARD;
  private move: Move | null = null;
  private moveTime = 0;
  private impactDone = false;
  private onImpact: (() => void) | null = null;
  private onDone: (() => void) | null = null;
  private flash = 0;
  /** The rigged figure, once the models are loaded; else the boxer is drawn of the parts built here. */
  private readonly figure: BoxerModel | null = null;
  private clock = Math.random() * 10;
  /** Where the feet stand in the world (they stay there while the body moves, until they step), and how high each is lifted. */
  private feet: { at: THREE.Vector3; lift: number }[] = [];
  /** The foot stepping, from where, and how far along (0 to 1). */
  /** The steps under way, one per foot at most: from where, to where (in the world), how far through (0-1). */
  private swings: ({ from: THREE.Vector3; to: THREE.Vector3; t: number } | null)[] = [null, null];
  /** Where the feet belonged under the body in the last frame, to know how fast the body moves. */
  private lastHomes: THREE.Vector3[] = [];
  /** Breathing and bouncing on the toes, 0 for none. */
  liveliness = 1;

  constructor(readonly looks: Looks) {
    // NOTE: Faceted, as the polygon fighters of the old 3D sports games: flat
    // shading shows every plane of the jaw and the muscles; only the gloves are
    // smooth and glossy.
    const material = (color: number, roughness = 0.6, metalness = 0, flatShading = true) => {
      const m = new THREE.MeshStandardMaterial({ color, roughness, metalness, flatShading });
      this.flashMaterials.push(m);
      return m;
    };
    const b = looks.bulk;
    const skin = material(looks.skin, 0.62);
    // NOTE: The body smooth: faceted, the limbs read as planks and the muscles as boxes stuck on.
    const bodySkin = material(looks.skin, 0.62, 0, false);
    const trunks = material(looks.trunks, 0.35, 0.1);
    const trim = material(looks.trim, 0.3, 0.2);
    const gloveMaterial = new THREE.MeshPhysicalMaterial({
      color: looks.gloves,
      roughness: 0.4,
      clearcoat: 0.4,
      clearcoatRoughness: 0.3,
      // NOTE: Faceted, as the figures.
      flatShading: true,
    });
    this.flashMaterials.push(gloveMaterial);
    const boots = material(looks.boots, 0.45);
    const hair = material(looks.hair, 0.75);
    const dark = new THREE.MeshStandardMaterial({ color: 0x140c0a, roughness: 0.4, flatShading: true });
    const white = new THREE.MeshStandardMaterial({ color: 0xf2f2f2, roughness: 0.35, flatShading: true });

    const shadowed = <T extends THREE.Mesh>(m: T): T => {
      m.castShadow = true;
      m.receiveShadow = true;
      return m;
    };
    const add = (parent: THREE.Object3D, geometry: THREE.BufferGeometry, mat: THREE.Material, at: Vec = [0, 0, 0], rotation: Vec = [0, 0, 0]) => {
      const mesh = shadowed(new THREE.Mesh(geometry, mat));
      mesh.position.set(...at);
      mesh.rotation.set(...rotation);
      parent.add(mesh);
      return mesh;
    };

    this.root.add(this.body);
    this.body.add(this.pelvis);
    this.pelvis.add(this.chest);

    // The trunks, flared over the thighs, with the waistband and the stripes.
    add(this.pelvis, loft([ring(0.13, 0.165 * b, 0.12 * b, 0.12 * b), ring(0.0, 0.19 * b, 0.13 * b, 0.14 * b), ring(-0.14, 0.225 * b, 0.15 * b, 0.155 * b), ring(-0.27, 0.235 * b, 0.155 * b, 0.155 * b)], 12), trunks);
    add(this.pelvis, loft([ring(0.06, 0.183 * b, 0.128 * b, 0.135 * b), ring(0.16, 0.172 * b, 0.124 * b, 0.126 * b)], 12, false), trim);
    for (const sx of [1, -1]) {
      add(this.pelvis, new THREE.BoxGeometry(0.025, 0.31, 0.07), trim, [sx * 0.222 * b, -0.12, 0], [0, 0, sx * 0.1]);
    }

    // The torso: one smooth V from the narrow waist to the broad chest and the shoulders sloping to the neck; the
    // chest is in its outline (wide and flat in front), not stuck on.
    this.chest.position.y = 0.12;
    add(
      this.chest,
      loft(
        [
          ring(-0.02, 0.15 * b, 0.1 * b, 0.095 * b, 0.8),
          ring(0.1, 0.155 * b, 0.105 * b, 0.1 * b, 0.75),
          ring(0.22, 0.185 * b, 0.115 * b, 0.105 * b, 0.7),
          ring(0.33, 0.215 * b, 0.125 * b, 0.11 * b, 0.65),
          ring(0.41, 0.225 * b, 0.12 * b, 0.11 * b, 0.65),
          ring(0.47, 0.205 * b, 0.1 * b, 0.1 * b, 0.7),
          ring(0.52, 0.14 * b, 0.075 * b, 0.08 * b, 0.8),
          ring(0.57, 0.075, 0.055, 0.055, 1),
        ],
        16,
      ),
      bodySkin,
    );
    for (const sx of [1, -1]) {
      // The shoulders: round caps of muscle.
      const deltoid = add(this.chest, new THREE.SphereGeometry(0.078 * b, 16, 12), bodySkin, [sx * SHOULDER_X * b, SHOULDER_Y + 0.005, 0]);
      deltoid.scale.set(1, 0.95, 0.95);
    }
    add(this.chest, new THREE.CylinderGeometry(0.056, 0.068, 0.14, 14), bodySkin, [0, 0.6, 0]);

    // The head: faceted, with the brow ridge, the cheekbones, the jaw and the chin in its outline (the rings at the
    // eyes sit back under the brow).
    this.head.position.y = 0.67;
    // NOTE: A little large, as in the fighting games, so that the face reads from afar.
    this.head.scale.setScalar(1.15);
    this.chest.add(this.head);
    add(
      this.head,
      loft(
        [
          ring(-0.135, 0.032, 0.098, 0.0, 0.7),
          ring(-0.115, 0.06, 0.11, 0.03, 0.55),
          ring(-0.085, 0.08, 0.106, 0.06, 0.55),
          ring(-0.045, 0.09, 0.104, 0.085, 0.6),
          ring(-0.005, 0.097, 0.11, 0.1, 0.62),
          ring(0.03, 0.1, 0.104, 0.106, 0.68),
          ring(0.056, 0.102, 0.116, 0.108, 0.7),
          ring(0.1, 0.096, 0.106, 0.108, 0.75),
          ring(0.14, 0.072, 0.074, 0.088, 0.85),
          ring(0.165, 0.03, 0.03, 0.04, 1),
        ],
        14,
      ),
      skin,
    );
    // The nose: from the bridge between the eyes down to the tip and the nostrils.
    add(
      this.head,
      loft(
        [
          ring(0.04, 0.009, 0.008, 0.008, 0.8, 0.104),
          ring(0.005, 0.012, 0.016, 0.01, 0.7, 0.108),
          ring(-0.018, 0.018, 0.028, 0.012, 0.7, 0.108),
          ring(-0.03, 0.016, 0.018, 0.012, 0.8, 0.106),
          ring(-0.034, 0.008, 0.008, 0.006, 1, 0.106),
        ],
        6,
      ),
      skin,
    );
    // The mouth: the lips, a little darker and redder than the skin.
    const lips = material(new THREE.Color(looks.skin).lerp(new THREE.Color(0x9a3b32), 0.45).getHex(), 0.5);
    add(this.head, new THREE.SphereGeometry(0.028, 10, 6), lips, [0, -0.062, 0.1]).scale.set(1, 0.2, 0.32);
    const iris = new THREE.MeshStandardMaterial({ color: 0x2b1d14, roughness: 0.3 });
    const brows = material(looks.hair, 0.8);
    for (const sx of [1, -1]) {
      // The eyes: set under the brow, an iris on the white; the brows slant down to the nose, fierce.
      add(this.head, new THREE.SphereGeometry(0.016, 12, 8), white, [sx * 0.04, 0.03, 0.096]).scale.set(1.3, 0.7, 0.6);
      add(this.head, new THREE.SphereGeometry(0.0075, 10, 8), iris, [sx * 0.039, 0.03, 0.104]).scale.set(1, 1, 0.5);
      add(this.head, new THREE.BoxGeometry(0.046, 0.009, 0.014), brows, [sx * 0.042, 0.054, 0.112], [0.15, sx * 0.25, sx * -0.14]);
      const ear = add(this.head, new THREE.IcosahedronGeometry(0.03, 0), skin, [sx * 0.1, 0.0, -0.005]);
      ear.scale.set(0.45, 1, 0.75);
    }
    this.addHair(looks, hair, white);
    if (looks.band !== null) {
      add(this.head, loft([ring(0.055, 0.106, 0.124, 0.112, 0.6), ring(0.085, 0.1, 0.11, 0.111, 0.65)], 10, false), material(looks.band, 0.4));
    }

    // The limbs: faceted, with the bulge of the muscle, of unit length, stretched between the joints every frame.
    const limb = (profile: [number, number][], mat: THREE.Material, sides = 8) => {
      const mesh = shadowed(new THREE.Mesh(loft(profile.map(([y, r]) => ring(y, r, r, r, 0.7)), sides), mat));
      this.body.add(mesh);
      return mesh;
    };
    for (let i = 0; i < 2; i++) {
      this.upperArms.push(limb([[-0.58, 0.04 * b], [-0.45, 0.068 * b], [-0.1, 0.078 * b], [0.25, 0.064 * b], [0.5, 0.05 * b], [0.6, 0.03 * b]], bodySkin, 14));
      this.forearms.push(limb([[-0.58, 0.035 * b], [-0.45, 0.055 * b], [-0.2, 0.064 * b], [0.25, 0.05 * b], [0.55, 0.042 * b], [0.6, 0.03 * b]], bodySkin, 14));
      this.thighs.push(limb([[-0.55, 0.055], [-0.4, 0.085], [-0.05, 0.088], [0.35, 0.068], [0.52, 0.058], [0.58, 0.04]], bodySkin, 14));
      this.shins.push(limb([[-0.55, 0.045], [-0.42, 0.064], [-0.2, 0.072], [0.25, 0.048], [0.5, 0.043], [0.55, 0.03]], bodySkin, 14));
      // The boots: a rounded shoe on a rounded sole, lofted from the heel to the toe and turned to point forward
      // (the "front" of each ring is then its depth under the middle, the "back" its height over it).
      const boot = new THREE.Group();
      const sole = add(
        boot,
        loft([ring(-0.088, 0.04, 0.012, 0.012, 0.9), ring(-0.06, 0.062, 0.012, 0.012, 0.9), ring(0.06, 0.066, 0.012, 0.012, 0.9), ring(0.15, 0.05, 0.012, 0.012, 0.9), ring(0.178, 0.022, 0.012, 0.012, 0.9)], 12),
        dark,
        [0, 0.012, 0],
        [Math.PI / 2, 0, 0],
      );
      sole.receiveShadow = true;
      add(
        boot,
        loft([ring(-0.08, 0.035, 0.02, 0.05, 0.8), ring(-0.055, 0.056, 0.025, 0.075, 0.8), ring(0.03, 0.058, 0.025, 0.06, 0.8), ring(0.11, 0.05, 0.025, 0.04, 0.8), ring(0.165, 0.025, 0.02, 0.022, 0.8)], 12),
        boots,
        [0, 0.045, 0],
        [Math.PI / 2, 0, 0],
      );
      this.body.add(boot);
      this.boots.push(boot);
      // NOTE: Stretched each frame from the ankle up the shin, so that they sit around it at any angle.
      this.bootTops.push(limb([[-0.5, 0.064], [0.4, 0.06], [0.5, 0.057]], boots, 14));
      this.bootBands.push(limb([[-0.5, 0.064], [0.5, 0.062]], white, 14));
    }
    const glove = () => {
      const g = new THREE.Group();
      const fist = shadowed(new THREE.Mesh(new THREE.SphereGeometry(0.092, 9, 6), gloveMaterial));
      fist.scale.set(1.0, 0.95, 1.2);
      g.add(fist);
      const thumb = shadowed(new THREE.Mesh(new THREE.SphereGeometry(0.036, 6, 4), gloveMaterial));
      thumb.scale.set(1, 1, 1.5);
      thumb.position.set(0, 0.062, 0.02);
      thumb.rotation.x = -0.4;
      g.add(thumb);
      const cuff = shadowed(new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.068, 0.1, 7), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.5, flatShading: true })));
      cuff.rotation.x = Math.PI / 2;
      cuff.position.z = -0.115;
      g.add(cuff);
      this.body.add(g);
      return g;
    };
    this.gloves = [glove(), glove()];

    if (boxerModelsReady()) {
      this.figure = new BoxerModel({ body: looks.body ?? "male", skin: looks.skin, trunks: looks.trunks, hair: looks.hair, hairStyle: looks.hairStyle });
      this.body.add(this.figure.root);
      this.flashMaterials.push(...this.figure.materials);
      // NOTE: Of the parts built here, only the gloves and the boots stay: the figure is the rest.
      this.pelvis.visible = false;
      for (const part of [...this.upperArms, ...this.forearms, ...this.thighs, ...this.shins]) {
        part.visible = false;
      }
    }

    this.root.scale.setScalar(looks.size);
    this.apply(GUARD);
  }

  private addHair(looks: Looks, hair: THREE.Material, white: THREE.Material): void {
    // NOTE: Every boxer's hair is tousled its own way, but the same every time it is built.
    let seed = [...looks.name].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);
    const random = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    /** Push every corner of the geometry in or out a little, so that the hair is not a smooth shell. */
    const tousle = (geometry: THREE.BufferGeometry, amount: number) => {
      const position = geometry.getAttribute("position") as THREE.BufferAttribute;
      const moved = new Map<string, number>();
      for (let i = 0; i < position.count; i++) {
        // NOTE: The same corner in every face it belongs to, so that no gaps open.
        const key = `${position.getX(i).toFixed(4)},${position.getY(i).toFixed(4)},${position.getZ(i).toFixed(4)}`;
        if (!moved.has(key)) {
          moved.set(key, 1 + (random() - 0.5) * 2 * amount);
        }
        const k = moved.get(key)!;
        position.setXYZ(i, position.getX(i) * k, position.getY(i) * k, position.getZ(i) * k);
      }
      geometry.computeVertexNormals();
      return geometry;
    };
    const add = (geometry: THREE.BufferGeometry, material: THREE.Material, at: Vec, rotation: Vec = [0, 0, 0], scale: Vec = [1, 1, 1]) => {
      const mesh = shadowedMesh(geometry, material);
      mesh.position.set(...at);
      mesh.rotation.set(...rotation);
      mesh.scale.set(...scale);
      this.head.add(mesh);
      return mesh;
    };
    /**
     * The hair over the skull: a dome a little larger than the head, tilted back, so that it starts high on the
     * forehead and comes down over the back of the head to the nape; `cover` is how far down it reaches.
     */
    const cap = (material: THREE.Material, cover = 1.6, puff = 1, tilt = -0.3) =>
      add(tousle(new THREE.SphereGeometry(1, 14, 9, 0, Math.PI * 2, 0, cover), 0.05), material, [0, 0.045, -0.008], [tilt, 0, 0], [0.112 * puff, 0.128 * puff, 0.124 * puff]);
    /**
     * A tuft: a short faceted cone, its base in the hair at `theta` from the top of the skull and `phi` round it
     * (0 the front), swept up and back as hair is, never forward out of the forehead.
     */
    const tuft = (material: THREE.Material, theta: number, phi: number, size: number) => {
      const out = new THREE.Vector3(Math.sin(theta) * Math.sin(phi), Math.cos(theta), Math.sin(theta) * Math.cos(phi));
      const mesh = add(
        tousle(new THREE.ConeGeometry(0.028 * size, 0.08 * size, 4), 0.1),
        material,
        [out.x * 0.1, 0.05 + out.y * 0.118, -0.008 + out.z * 0.112],
      );
      mesh.quaternion.setFromUnitVectors(UP, out.add(new THREE.Vector3(0, 0.5, -0.45)).normalize());
      return mesh;
    };
    const sideburns = (material: THREE.Material) => {
      for (const sx of [1, -1]) {
        add(new THREE.BoxGeometry(0.014, 0.05, 0.026), material, [sx * 0.097, 0.012, 0.03], [0, 0, sx * -0.06]);
      }
    };
    switch (looks.hairStyle) {
      case "short":
        cap(hair);
        sideburns(hair);
        break;
      case "spiky": {
        cap(hair, 1.55);
        sideburns(hair);
        // NOTE: Tufts over the crown and the back, none in front of the hairline, each a little different.
        for (let i = 0; i < 12; i++) {
          tuft(hair, 0.25 + random() * 0.75, (0.3 + random() * 1.4) * Math.PI, 0.9 + random() * 0.5);
        }
        break;
      }
      case "mohawk": {
        // NOTE: The sides shaved to a shadow of stubble, and a crest from the forehead to the back of the head.
        const stubble = new THREE.MeshStandardMaterial({
          color: new THREE.Color(looks.skin).lerp((hair as THREE.MeshStandardMaterial).color, 0.45),
          roughness: 0.9,
          flatShading: true,
        });
        cap(stubble, 1.6, 0.97);
        add(tousle(new THREE.SphereGeometry(1, 10, 8), 0.08), hair, [0, 0.155, -0.035], [0.3, 0, 0], [0.026, 0.045, 0.1]);
        for (let i = 0; i < 6; i++) {
          tuft(hair, 0.15 + i * 0.25, Math.PI, 1.1 + random() * 0.4);
        }
        break;
      }
      case "topknot": {
        // NOTE: Pulled back tight (a flatter cap), and tied in a knot at the back of the crown with a band.
        cap(hair, 1.55, 0.98);
        sideburns(hair);
        add(tousle(new THREE.IcosahedronGeometry(0.045, 1), 0.1), hair, [0, 0.165, -0.065]);
        add(new THREE.CylinderGeometry(0.022, 0.026, 0.014, 10), white, [0, 0.14, -0.06], [-0.6, 0, 0]);
        break;
      }
      default:
        break;
    }
  }


  /** Start a move; `onImpact` runs when the blow lands, `onDone` when it ends. */
  play(name: MoveName, onImpact?: () => void, onDone?: () => void): void {
    const move = MOVES[name];
    this.move = { keys: [{ at: 0, pose: this.current }, ...move.keys.slice(1)], impact: move.impact, hold: move.hold, feint: move.feint };
    this.moveTime = 0;
    this.impactDone = false;
    this.onImpact = onImpact ?? null;
    this.onDone = onDone ?? null;
  }

  /** Back to the guard, at once (e.g., a new fight). */
  resetPose(): void {
    this.move = null;
    this.current = GUARD;
    this.feet = [];
    this.swings = [null, null];
    this.lastHomes = [];
    this.apply(GUARD);
  }

  /** Whether it throws or takes a blow (not a feint, not the hold of the end). */
  get busy(): boolean {
    return this.move !== null && !this.move.hold && !this.move.feint;
  }

  /** Whether it stands in the guard, doing nothing. */
  get idle(): boolean {
    return this.move === null;
  }

  /** Whether it holds the end of a move (standing before the referee). */
  get holding(): boolean {
    return this.move !== null && this.move.hold === true;
  }

  /** Glow white for a moment (hit). */
  hitFlash(): void {
    this.flash = 1;
  }

  update(dt: number): void {
    this.clock += dt;
    let target = GUARD;
    if (this.move !== null) {
      this.moveTime += dt;
      const keys = this.move.keys;
      const end = keys[keys.length - 1].at;
      if (this.move.impact !== undefined && !this.impactDone && this.moveTime >= this.move.impact) {
        this.impactDone = true;
        this.onImpact?.();
      }
      if (this.moveTime >= end) {
        target = keys[keys.length - 1].pose;
        if (!this.move.hold) {
          const done = this.onDone;
          this.move = null;
          done?.();
        }
      } else {
        let i = 0;
        while (i < keys.length - 2 && keys[i + 1].at <= this.moveTime) {
          i++;
        }
        const a = keys[i];
        const b = keys[i + 1];
        target = blend(a.pose, b.pose, smooth((this.moveTime - a.at) / Math.max(1e-6, b.at - a.at)));
      }
      this.current = target;
    } else {
      this.current = GUARD;
    }

    // NOTE: Alive: bounce on the toes, breathe, and keep the hands moving a little.
    const live = this.move?.hold ? 0 : this.liveliness;
    const t = this.clock;
    // NOTE: In the guard (not in a blow), the gloves circle and pump and the trunk weaves, as boxers keep moving.
    const guard = this.move === null ? live : live * 0.3;
    // NOTE: A smooth bob of the hips, 5 cm at 1.1 Hz, as the boxers of the motion capture.
    const bounce = (0.5 - 0.5 * Math.cos(t * 2 * Math.PI * 1.1)) * 0.05 * live;
    const sway = Math.sin(t * 2.1) * 0.025 * live;
    const glove = (g: Vec, phase: number): Vec => [
      g[0] + Math.cos(t * 3.1 + phase) * 0.025 * guard,
      g[1] + Math.sin(t * 4.2 + phase) * 0.035 * guard,
      g[2] + Math.sin(t * 3.1 + phase) * 0.04 * guard,
    ];
    const p: BoxerPose = {
      ...this.current,
      crouch: this.current.crouch + bounce,
      stepX: this.current.stepX + sway,
      side: this.current.side + Math.sin(t * 1.3) * 0.08 * guard,
      yaw: this.current.yaw + Math.sin(t * 1.1 + 0.5) * 0.08 * guard,
      twist: this.current.twist + Math.sin(t * 1.7) * 0.08 * guard,
      gloveL: glove(this.current.gloveL, 1),
      gloveR: glove(this.current.gloveR, 2.3),
    };
    this.stepFeet(dt, p);
    this.apply(p);

    if (this.flash > 0) {
      this.flash = Math.max(0, this.flash - dt * 5);
      for (const m of this.flashMaterials) {
        m.emissive.setRGB(this.flash, this.flash * 0.8, this.flash * 0.6);
      }
    }
  }

  /**
   * The feet stay where they stand while the body moves (the arena moves the boxers about the ring); when the body
   * has moved too far from one, it steps to where the body is going, lifted on the way, and the other follows in
   * a pair, keeping the stance: after it going forward or back, with it going to the side.
   */
  private stepFeet(dt: number, p: BoxerPose): void {
    this.root.updateMatrixWorld(true);
    // NOTE: Where the feet belong under the body; the body itself stands at stepX, stepZ in the root.
    const homes = FEET.map((f) => this.root.localToWorld(new THREE.Vector3(f[0] + p.stepX * 0.7, 0, f[2] + p.stepZ * 0.6)));
    if (this.feet.length === 0 || this.move?.hold || this.lastHomes.length === 0) {
      this.feet = homes.map((at) => ({ at, lift: 0 }));
      this.swings = [null, null];
      this.lastHomes = homes.map((h) => h.clone());
      return;
    }
    // NOTE: How fast the body moves (smoothed by the frames), to step to where it will be.
    const velocity = homes[0].clone().sub(this.lastHomes[0]).divideScalar(Math.max(dt, 1e-3));
    if (velocity.length() > 3) {
      velocity.setLength(3);
    }
    this.lastHomes = homes.map((h) => h.clone());
    const ahead = (i: number) => homes[i].clone().addScaledVector(velocity, STEP_AHEAD);
    const size = this.looks.size;

    for (let i = 0; i < 2; i++) {
      const s = this.swings[i];
      if (s === null) {
        continue;
      }
      s.t = Math.min(1, s.t + dt / STEP_TIME);
      const foot = this.feet[i];
      foot.at.lerpVectors(s.from, s.to, smooth(s.t));
      foot.lift = Math.sin(Math.PI * s.t) * STEP_LIFT * size;
      if (s.t >= 1) {
        foot.lift = 0;
        this.swings[i] = null;
      }
    }

    const far = homes.map((home, i) => home.distanceTo(this.feet[i].at));
    const moving = this.swings.map((s) => s !== null);
    if (!moving[0] && !moving[1]) {
      // A new pair: the foot farther from its place leads.
      const i = far[0] >= far[1] ? 0 : 1;
      if (far[i] > STEP_AT * size) {
        this.swings[i] = { from: this.feet[i].at.clone(), to: ahead(i), t: 0 };
      }
      return;
    }
    // The other foot follows the one stepping: sooner when the pair goes to the side.
    const leader = moving[0] ? 0 : 1;
    const other = 1 - leader;
    const s = this.swings[leader]!;
    if (!moving[other] && far[other] > FOLLOW_AT * size) {
      const way = s.to.clone().sub(s.from);
      const side = new THREE.Vector3(1, 0, 0).applyQuaternion(this.root.getWorldQuaternion(new THREE.Quaternion()));
      const sideways = Math.abs(way.dot(side)) > 0.7 * way.length();
      if (s.t >= (sideways ? FOLLOW_AFTER_SIDEWAYS : FOLLOW_AFTER)) {
        this.swings[other] = { from: this.feet[other].at.clone(), to: ahead(other), t: 0 };
      }
    }
  }

  /** Pose the rigged figure, and put the gloves on its wrists and the boots on its feet. */
  private applyFigure(p: BoxerPose, figure: BoxerModel): void {
    this.body.rotation.x = -p.fall;
    this.body.position.set(p.stepX, 0, p.stepZ);
    this.body.updateMatrixWorld(true);
    const hips = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, p.twist * 0.35, 0));
    const chest = hips.clone().multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(p.lean, p.twist * 0.65, -p.side, "YXZ")));
    const head = chest.clone().multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(p.pitch, p.yaw, p.roll, "YXZ")));
    // NOTE: The gloves of the poses are in the space of a chest whose shoulders are SHOULDER_Y over it: put that
    // chest under the shoulders of the figure.
    const inChest = (v: Vec) => new THREE.Vector3(...v).applyQuaternion(chest);
    // NOTE: The reach of each hand from its shoulder, for an arm of the poses: the figure scales it to its own
    // arms, so that they bend as in the poses (a hook bent, a jab straight), whatever its proportions.
    const reach = (glove: Vec, sx: number) => inChest([glove[0] - sx * SHOULDER_X, glove[1] - SHOULDER_Y, glove[2]]).divideScalar(UPPER_ARM + FOREARM);
    const ankles = [0, 1].map((i) => {
      const planted = this.feet[i];
      if (planted === undefined || p.fall !== 0) {
        const f = FEET[i];
        return new THREE.Vector3(f[0] + p.stepX * 0.7, figure.ankleHeight, f[2] + p.stepZ * 0.6).sub(new THREE.Vector3(p.stepX, 0, p.stepZ));
      }
      return this.body.worldToLocal(planted.at.clone()).setY(figure.ankleHeight + planted.lift / this.looks.size);
    }) as [THREE.Vector3, THREE.Vector3];
    const done = figure.pose({
      hips,
      chest,
      head,
      crouch: p.crouch,
      reaches: [reach(p.gloveL, 1), reach(p.gloveR, -1)],
      elbows: [inChest(p.elbowL), inChest(p.elbowR)],
      ankles,
    });
    done.wrists.forEach((wrist, i) => {
      const glove = this.gloves[i];
      glove.position.copy(wrist).addScaledVector(done.forearms[i], 0.075);
      glove.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), done.forearms[i]);
    });
    done.ankles.forEach((ankle, i) => {
      const up = done.shins[i];
      placeBetween(this.bootTops[i], ankle.clone().addScaledVector(up, -0.02), ankle.clone().addScaledVector(up, 0.16));
      placeBetween(this.bootBands[i], ankle.clone().addScaledVector(up, 0.13), ankle.clone().addScaledVector(up, 0.17));
      this.boots[i].position.set(ankle.x, ankle.y - figure.ankleHeight, ankle.z - 0.02);
      this.boots[i].rotation.y = (i === 0 ? 1 : -1) * 0.12;
    });
  }

  private apply(p: BoxerPose): void {
    if (this.figure !== null) {
      this.applyFigure(p, this.figure);
      return;
    }
    const bulk = this.looks.bulk;
    // NOTE: Falling backwards turns the whole body about the heels.
    this.body.rotation.x = -p.fall;
    this.body.position.set(p.stepX, 0, p.stepZ);
    this.pelvis.position.set(0, HIP_HEIGHT - p.crouch, 0);
    this.pelvis.rotation.set(0, p.twist * 0.35, 0);
    this.chest.rotation.set(p.lean, p.twist * 0.65, -p.side, "YXZ");
    this.head.rotation.set(p.pitch, p.yaw, p.roll, "YXZ");
    this.body.updateMatrixWorld(true);

    const toBody = new THREE.Matrix4().copy(this.body.matrixWorld).invert();
    const inBody = (object: THREE.Object3D, local: THREE.Vector3) => local.applyMatrix4(object.matrixWorld).applyMatrix4(toBody);
    const chestDirection = (v: Vec) =>
      new THREE.Vector3(...v).applyQuaternion(this.chest.getWorldQuaternion(new THREE.Quaternion())).applyQuaternion(
        this.body.getWorldQuaternion(new THREE.Quaternion()).invert(),
      );

    // The arms.
    const sides: [Vec, Vec, number][] = [
      [p.gloveL, p.elbowL, 1],
      [p.gloveR, p.elbowR, -1],
    ];
    sides.forEach(([gloveAt, elbowPole, sx], i) => {
      const shoulder = inBody(this.chest, new THREE.Vector3(sx * SHOULDER_X * bulk, SHOULDER_Y, 0));
      const wristTarget = inBody(this.chest, new THREE.Vector3(...gloveAt));
      const elbow = solveJoint(shoulder, wristTarget, UPPER_ARM * bulk, FOREARM * bulk, chestDirection(elbowPole), new THREE.Vector3());
      // NOTE: The glove sits on the end of the forearm, even if the target is out of reach.
      const wrist = elbow.clone().add(wristTarget.clone().sub(elbow).normalize().multiplyScalar(FOREARM * bulk));
      placeBetween(this.upperArms[i], shoulder, elbow);
      placeBetween(this.forearms[i], elbow, wrist);
      const glove = this.gloves[i];
      const along = wrist.clone().sub(elbow).normalize();
      glove.position.copy(wrist).addScaledVector(along, 0.075);
      glove.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), along);
    });

    // The legs: the feet stay planted, the knees bend forward and a little out.
    FEET.forEach((foot, i) => {
      const sx = i === 0 ? 1 : -1;
      const hip = inBody(this.pelvis, new THREE.Vector3(sx * 0.1, -0.06, 0));
      const planted = this.feet[i];
      const ankle =
        planted !== undefined && p.fall === 0
          ? this.body.worldToLocal(planted.at.clone()).setY(0.09 + planted.lift / this.looks.size)
          : new THREE.Vector3(foot[0] - p.stepX * 0.3, 0.09, foot[2] - p.stepZ * 0.4);
      const knee = solveJoint(hip, ankle, THIGH, SHIN, new THREE.Vector3(sx * 0.3, 0, 1), new THREE.Vector3());
      placeBetween(this.thighs[i], hip, knee);
      placeBetween(this.shins[i], knee, ankle);
      const up = knee.clone().sub(ankle).normalize();
      placeBetween(this.bootTops[i], ankle.clone().addScaledVector(up, -0.02), ankle.clone().addScaledVector(up, 0.16));
      placeBetween(this.bootBands[i], ankle.clone().addScaledVector(up, 0.13), ankle.clone().addScaledVector(up, 0.17));
      this.boots[i].position.set(ankle.x, ankle.y - 0.09, ankle.z - 0.02);
      this.boots[i].rotation.y = sx * 0.25;
    });
  }

  /** Where the head is, in the world (for the sparks). */
  headWorld(): THREE.Vector3 {
    return this.figure?.headWorld() ?? this.head.getWorldPosition(new THREE.Vector3());
  }
}
