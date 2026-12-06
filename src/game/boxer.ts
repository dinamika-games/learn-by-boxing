// A boxer, built of faceted polygons and moved by poses: the torso twists and
// leans, the head snaps, and the arms and legs follow their gloves and feet by
// two-bone inverse kinematics. The poses are a handful of numbers, so the
// moves are keyframes which blend smoothly into each other.
//
// Locally, the boxer faces +z, with their left side at +x and y up (meters).

import * as THREE from "three";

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

// NOTE: The left hook: load on the left, then the torso whips to the right and
// the bent arm, elbow high, swings the glove across at head height.
const HOOK_LOAD = pose({ twist: 0.55, crouch: 0.1, gloveL: [0.34, 0.5, 0.12], elbowL: [1, -0.2, -0.4], lean: 0.15 });
const HOOK_HIT = pose({
  twist: -0.75, stepZ: 0.18, gloveL: [0.02, 0.56, 0.5], elbowL: [1, 0.35, -0.2], gloveR: [-0.12, 0.55, 0.2], yaw: -0.4, lean: 0.2,
});
// NOTE: The left uppercut: dip and load low, then drive up from the legs, the
// glove rising under the chin of the other.
const UPPER_LOAD = pose({ crouch: 0.2, twist: 0.4, side: -0.12, gloveL: [0.2, 0.2, 0.2], elbowL: [0.4, -1, -0.5], lean: 0.25 });
const UPPER_HIT = pose({
  crouch: 0.0, twist: -0.45, stepZ: 0.16, side: 0.1, lean: 0.0, pitch: -0.05, gloveL: [0.04, 0.64, 0.44], elbowL: [0.3, -1, 0.1],
  gloveR: [-0.12, 0.55, 0.2],
});

// NOTE: The left jab: a short twist to the right, and the left glove shoots
// straight ahead at head height, the elbow in, the right glove at the chin.
const JAB_LOAD = pose({ twist: 0.2, crouch: 0.08, gloveL: [0.12, 0.54, 0.26], elbowL: [0.5, -1, -0.2] });
const JAB_HIT = pose({
  twist: -0.35, stepZ: 0.14, lean: 0.18, yaw: -0.2, gloveL: [0.05, 0.6, 0.6], elbowL: [0.4, -0.7, 0.1], gloveR: [-0.1, 0.55, 0.2],
});

interface Key {
  at: number;
  pose: BoxerPose;
}

export interface Move {
  keys: Key[];
  /** When the blow lands, in seconds from the start. */
  impact?: number;
  /** Stay in the last pose (the victory). */
  hold?: boolean;
}

function moveOf(keys: [number, BoxerPose][], impact?: number, hold = false): Move {
  return { keys: keys.map(([at, p]) => ({ at, pose: p })), impact, hold };
}

export const MOVES = {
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
  victory: moveOf(
    [
      [0, GUARD],
      [0.3, pose({ crouch: 0.0, lean: -0.1, pitch: -0.3, gloveL: [0.32, 1.05, 0.05], gloveR: [-0.32, 1.05, 0.05], elbowL: [1, 0, 0], elbowR: [-1, 0, 0], twist: 0, yaw: 0 })],
      [0.6, pose({ crouch: 0.05, lean: -0.1, pitch: -0.25, gloveL: [0.3, 1.02, 0.1], gloveR: [-0.3, 1.02, 0.1], elbowL: [1, 0, 0], elbowR: [-1, 0, 0], twist: 0, yaw: 0 })],
    ],
    undefined,
    true,
  ),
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
  private readonly flashMaterials: THREE.MeshStandardMaterial[] = [];

  private current: BoxerPose = GUARD;
  private move: Move | null = null;
  private moveTime = 0;
  private impactDone = false;
  private onImpact: (() => void) | null = null;
  private onDone: (() => void) | null = null;
  private flash = 0;
  private clock = Math.random() * 10;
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
    const shade = material(new THREE.Color(looks.skin).multiplyScalar(0.78).getHex(), 0.7);
    const trunks = material(looks.trunks, 0.35, 0.1);
    const trim = material(looks.trim, 0.3, 0.2);
    const gloveMaterial = new THREE.MeshPhysicalMaterial({ color: looks.gloves, roughness: 0.28, clearcoat: 1, clearcoatRoughness: 0.12 });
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

    // The torso: a V from the narrow waist to the broad chest, with the planes of the pecs and the abs.
    this.chest.position.y = 0.12;
    add(
      this.chest,
      loft(
        [
          ring(-0.02, 0.15 * b, 0.1 * b, 0.095 * b),
          ring(0.12, 0.16 * b, 0.105 * b, 0.1 * b),
          ring(0.25, 0.195 * b, 0.115 * b, 0.105 * b),
          ring(0.37, 0.225 * b, 0.12 * b, 0.11 * b),
          ring(0.46, 0.215 * b, 0.1 * b, 0.1 * b),
          ring(0.52, 0.12 * b, 0.07 * b, 0.075 * b),
          ring(0.58, 0.06, 0.05, 0.05),
        ],
        10,
      ),
      skin,
    );
    for (const sx of [1, -1]) {
      // The pecs: slabs tilted down and out.
      add(this.chest, new THREE.BoxGeometry(0.17 * b, 0.12, 0.06), skin, [sx * 0.088 * b, 0.36, 0.1 * b], [0.22, sx * 0.22, sx * 0.06]);
      // The abs: three pairs of blocks.
      for (let row = 0; row < 3; row++) {
        add(this.chest, new THREE.BoxGeometry(0.068 * b, 0.065, 0.04), row === 2 ? shade : skin, [sx * 0.04 * b, 0.22 - row * 0.075, 0.088 * b], [0.05 * row, sx * 0.12, 0]);
      }
      // The shoulders: faceted balls of muscle.
      const deltoid = add(this.chest, new THREE.IcosahedronGeometry(0.08 * b, 1), skin, [sx * SHOULDER_X * b, SHOULDER_Y + 0.01, 0]);
      deltoid.scale.set(1, 0.95, 0.95);
      // The trapezius, sloping to the neck.
      add(this.chest, new THREE.BoxGeometry(0.12 * b, 0.05, 0.1), skin, [sx * 0.1 * b, 0.53, -0.015], [0, 0, sx * -0.45]);
    }
    add(this.chest, new THREE.CylinderGeometry(0.058, 0.072, 0.14, 7), skin, [0, 0.6, 0]);

    // The head: a chiselled block with a square jaw and a jutting chin.
    this.head.position.y = 0.67;
    // NOTE: A little large, as in the fighting games, so that the face reads from afar.
    this.head.scale.setScalar(1.15);
    this.chest.add(this.head);
    add(
      this.head,
      loft(
        [
          ring(-0.13, 0.04, 0.115, -0.02, 0.6),
          ring(-0.1, 0.082, 0.11, 0.035, 0.45),
          ring(-0.055, 0.092, 0.11, 0.075, 0.5),
          ring(0.0, 0.1, 0.112, 0.1, 0.6),
          ring(0.05, 0.103, 0.12, 0.108, 0.6),
          ring(0.1, 0.094, 0.1, 0.106, 0.7),
          ring(0.14, 0.065, 0.065, 0.085, 0.8),
          ring(0.16, 0.025, 0.02, 0.04, 1),
        ],
        10,
      ),
      skin,
    );
    // The brow, the nose and the cheekbones: planes which catch the light.
    add(this.head, new THREE.BoxGeometry(0.2, 0.03, 0.045), shade, [0, 0.048, 0.1], [-0.35, 0, 0]);
    const nose = add(this.head, new THREE.ConeGeometry(0.026, 0.085, 3), skin, [0, 0.0, 0.122], [0.35, 0, Math.PI]);
    nose.scale.set(1, 1, 1.2);
    for (const sx of [1, -1]) {
      add(this.head, new THREE.BoxGeometry(0.045, 0.035, 0.03), skin, [sx * 0.068, -0.012, 0.096], [0.2, sx * 0.55, 0]);
      // The eyes: narrow and fierce, under the brow.
      add(this.head, new THREE.BoxGeometry(0.036, 0.013, 0.01), white, [sx * 0.042, 0.022, 0.116], [0, sx * 0.18, sx * -0.18]);
      add(this.head, new THREE.BoxGeometry(0.013, 0.013, 0.01), dark, [sx * 0.038, 0.022, 0.121], [0, sx * 0.18, 0]);
      const ear = add(this.head, new THREE.IcosahedronGeometry(0.03, 0), skin, [sx * 0.1, 0.0, -0.005]);
      ear.scale.set(0.45, 1, 0.75);
    }
    add(this.head, new THREE.BoxGeometry(0.06, 0.009, 0.012), dark, [0, -0.068, 0.11]);
    this.addHair(looks, hair, white);
    if (looks.band !== null) {
      add(this.head, loft([ring(0.055, 0.106, 0.124, 0.112, 0.6), ring(0.085, 0.1, 0.11, 0.111, 0.65)], 10, false), material(looks.band, 0.4));
    }

    // The limbs: faceted, with the bulge of the muscle, of unit length, stretched between the joints every frame.
    const limb = (profile: [number, number][], mat: THREE.Material) => {
      const mesh = shadowed(new THREE.Mesh(loft(profile.map(([y, r]) => ring(y, r, r, r, 0.7)), 8), mat));
      this.body.add(mesh);
      return mesh;
    };
    for (let i = 0; i < 2; i++) {
      this.upperArms.push(limb([[-0.58, 0.04 * b], [-0.45, 0.068 * b], [-0.1, 0.078 * b], [0.25, 0.064 * b], [0.5, 0.05 * b], [0.6, 0.03 * b]], skin));
      this.forearms.push(limb([[-0.58, 0.035 * b], [-0.45, 0.055 * b], [-0.2, 0.064 * b], [0.25, 0.05 * b], [0.55, 0.042 * b], [0.6, 0.03 * b]], skin));
      this.thighs.push(limb([[-0.55, 0.055], [-0.4, 0.085], [-0.05, 0.088], [0.35, 0.068], [0.52, 0.058], [0.58, 0.04]], skin));
      this.shins.push(limb([[-0.55, 0.045], [-0.42, 0.064], [-0.2, 0.072], [0.25, 0.048], [0.5, 0.043], [0.55, 0.03]], skin));
      // The boots: high tops on a sole.
      const boot = new THREE.Group();
      add(boot, new THREE.BoxGeometry(0.12, 0.03, 0.27), dark, [0, 0.015, 0.045]);
      const foot = add(boot, loft([ring(0.03, 0.06, 0.18, 0.08, 0.6), ring(0.1, 0.055, 0.1, 0.075, 0.6)], 8), boots);
      foot.position.z = 0.02;
      add(boot, loft([ring(0.06, 0.066, 0.07, 0.07, 0.7), ring(0.24, 0.062, 0.062, 0.062, 0.7)], 8), boots);
      add(boot, loft([ring(0.22, 0.066, 0.066, 0.066, 0.7), ring(0.27, 0.064, 0.064, 0.064, 0.7)], 8, false), white);
      this.body.add(boot);
      this.boots.push(boot);
    }
    const glove = () => {
      const g = new THREE.Group();
      const fist = shadowed(new THREE.Mesh(new THREE.SphereGeometry(0.092, 28, 20), gloveMaterial));
      fist.scale.set(1.0, 0.95, 1.2);
      g.add(fist);
      const thumb = shadowed(new THREE.Mesh(new THREE.SphereGeometry(0.036, 16, 12), gloveMaterial));
      thumb.scale.set(1, 1, 1.5);
      thumb.position.set(0, 0.062, 0.02);
      thumb.rotation.x = -0.4;
      g.add(thumb);
      const cuff = shadowed(new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.068, 0.1, 16), new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.35, clearcoat: 0.6 })));
      cuff.rotation.x = Math.PI / 2;
      cuff.position.z = -0.115;
      g.add(cuff);
      this.body.add(g);
      return g;
    };
    this.gloves = [glove(), glove()];

    this.root.scale.setScalar(looks.size);
    this.apply(GUARD);
  }

  private addHair(looks: Looks, hair: THREE.Material, white: THREE.Material): void {
    void white;
    // NOTE: The hair follows the skull, a little larger, from the brow up.
    const cap = (front: number, top: number) =>
      this.head.add(
        shadowedMesh(
          loft(
            [
              ring(0.035, 0.108, 0.07 * front, 0.113, 0.6, -0.01),
              ring(0.075, 0.106, 0.118 * front, 0.118, 0.6),
              ring(0.12, 0.095, 0.1, 0.11, 0.75),
              ring(0.15 + top, 0.06, 0.06, 0.08, 0.85),
              ring(0.17 + top, 0.02, 0.02, 0.03, 1),
            ],
            10,
          ),
          hair,
        ),
      );
    switch (looks.hairStyle) {
      case "short":
        cap(1, 0);
        break;
      case "mohawk": {
        for (let i = 0; i < 6; i++) {
          const spike = shadowedMesh(new THREE.ConeGeometry(0.028, 0.12, 4), hair);
          const a = -0.9 + i * 0.4;
          spike.position.set(0, 0.12 * Math.cos(a) + 0.03, -0.11 * Math.sin(a));
          spike.rotation.x = -a;
          this.head.add(spike);
        }
        break;
      }
      case "topknot": {
        cap(1, -0.01);
        const knot = shadowedMesh(new THREE.IcosahedronGeometry(0.045, 0), hair);
        knot.position.set(0, 0.17, -0.05);
        this.head.add(knot);
        break;
      }
      case "spiky": {
        cap(1, 0.01);
        for (let i = 0; i < 9; i++) {
          const spike = shadowedMesh(new THREE.ConeGeometry(0.036, 0.11, 4), hair);
          const a = (i / 9) * Math.PI * 2;
          spike.position.set(Math.cos(a) * 0.075, 0.13, Math.sin(a) * 0.065 - 0.02);
          spike.rotation.set(Math.sin(a) * 0.7, 0, -Math.cos(a) * 0.7);
          this.head.add(spike);
        }
        break;
      }
      default:
        break;
    }
  }

  /** Start a move; `onImpact` runs when the blow lands, `onDone` when it ends. */
  play(name: MoveName, onImpact?: () => void, onDone?: () => void): void {
    const move = MOVES[name];
    this.move = { keys: [{ at: 0, pose: this.current }, ...move.keys.slice(1)], impact: move.impact, hold: move.hold };
    this.moveTime = 0;
    this.impactDone = false;
    this.onImpact = onImpact ?? null;
    this.onDone = onDone ?? null;
  }

  /** Back to the guard, at once (e.g., a new fight). */
  resetPose(): void {
    this.move = null;
    this.current = GUARD;
    this.apply(GUARD);
  }

  get busy(): boolean {
    return this.move !== null && !this.move.hold;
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
    const bounce = Math.abs(Math.sin(t * 4.2)) * 0.03 * live;
    const sway = Math.sin(t * 2.1) * 0.025 * live;
    const p: BoxerPose = {
      ...this.current,
      crouch: this.current.crouch + bounce,
      stepX: this.current.stepX + sway,
      twist: this.current.twist + Math.sin(t * 1.7) * 0.05 * live,
      gloveL: [this.current.gloveL[0], this.current.gloveL[1] + Math.sin(t * 4.2 + 1) * 0.015 * live, this.current.gloveL[2]],
      gloveR: [this.current.gloveR[0], this.current.gloveR[1] + Math.sin(t * 4.2 + 2.3) * 0.015 * live, this.current.gloveR[2]],
    };
    this.apply(p);

    if (this.flash > 0) {
      this.flash = Math.max(0, this.flash - dt * 5);
      for (const m of this.flashMaterials) {
        m.emissive.setRGB(this.flash, this.flash * 0.8, this.flash * 0.6);
      }
    }
  }

  private apply(p: BoxerPose): void {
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
    const feet: Vec[] = [
      [0.17, 0, 0.14],
      [-0.17, 0, -0.14],
    ];
    feet.forEach((foot, i) => {
      const sx = i === 0 ? 1 : -1;
      const hip = inBody(this.pelvis, new THREE.Vector3(sx * 0.1, -0.06, 0));
      const ankle = new THREE.Vector3(foot[0] - p.stepX * 0.3, 0.09, foot[2] - p.stepZ * 0.4);
      const knee = solveJoint(hip, ankle, THIGH, SHIN, new THREE.Vector3(sx * 0.3, 0, 1), new THREE.Vector3());
      placeBetween(this.thighs[i], hip, knee);
      placeBetween(this.shins[i], knee, ankle);
      this.boots[i].position.set(ankle.x, 0, ankle.z - 0.02);
      this.boots[i].rotation.y = sx * 0.25;
    });
  }

  /** Where the head is, in the world (for the sparks). */
  headWorld(): THREE.Vector3 {
    return this.head.getWorldPosition(new THREE.Vector3());
  }
}
