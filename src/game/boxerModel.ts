// The figures of the boxers: Quaternius' "Universal Base Characters" (CC0, public/models/boxers/, made by
// dev/models/prepare.py), rigged, and moved by the poses of boxer.ts: the trunk turns and leans, the head
// turns, and the arms and the legs reach for the gloves and the feet by two-bone inverse kinematics.

import * as THREE from "three";
import { GLTFLoader, type GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";
import { clone as cloneSkinned } from "three/examples/jsm/utils/SkeletonUtils.js";

export type Body = "male" | "female";

/** What a figure is dressed as: the colors and the hair of the Looks of boxer.ts. */
export interface Dress {
  body: Body;
  skin: number;
  trunks: number;
  hair: number;
  hairStyle: string;
  /**
   * Clothes painted over the body (the referee's): a shirt with short sleeves, and trousers and shoes. Without them,
   * the figure is a boxer's: in trunks, its hands in gloves and its feet in boots.
   */
  clothes?: { shirt: number; trousers: number };
}

/** Where the clothes end, in the figure at rest (a T, facing +z, m): the waist, the collar round the neck, the sleeves. */
const WAIST = 0.99;
const COLLAR = 1.49;
const NECK = 0.11;
const SLEEVE = 0.44;

const HAIRS: Record<Body, Record<string, string | null>> = {
  male: { short: "hair_simpleparted", spiky: "hair_simpleparted", mohawk: "hair_buzzed", topknot: "hair_buns", bald: null },
  female: { short: "hair_long", spiky: "hair_long", mohawk: "hair_buzzedfemale", topknot: "hair_buns", bald: "hair_buzzedfemale" },
};

interface Templates {
  bodies: Record<Body, GLTF>;
  hairs: Record<string, THREE.Object3D>;
  lightSkins: Record<Body, THREE.Texture>;
}

let templates: Templates | null = null;

/** Load the figures once; until they are loaded (or if they fail), the boxers are drawn by boxer.ts itself. */
export async function loadBoxerModels(base: string): Promise<void> {
  const loader = new GLTFLoader();
  const textures = new THREE.TextureLoader();
  const light = async (file: string) => {
    const texture = await textures.loadAsync(`${base}${file}`);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.flipY = false;
    texture.magFilter = THREE.NearestFilter;
    texture.minFilter = THREE.NearestMipmapLinearFilter;
    return texture;
  };
  const hairNames = [...new Set(Object.values(HAIRS).flatMap((h) => Object.values(h)).filter((h): h is string => h !== null))];
  const [male, female, maleLight, femaleLight, ...hairs] = await Promise.all([
    loader.loadAsync(`${base}male.gltf`),
    loader.loadAsync(`${base}female.gltf`),
    light("superhero_male_ligh.webp"),
    light("superhero_female_light_basecolor.webp"),
    ...hairNames.map((h) => loader.loadAsync(`${base}${h}.gltf`)),
  ]);
  templates = {
    bodies: { male, female },
    hairs: Object.fromEntries(hairNames.map((h, i) => [h, hairs[i].scene])),
    lightSkins: { male: maleLight, female: femaleLight },
  };
}

/** Shade a material by its facets, with its texture drawn in sharp pixels. */
function pixelate(material: THREE.MeshStandardMaterial): void {
  material.flatShading = true;
  if (material.map !== null) {
    material.map.magFilter = THREE.NearestFilter;
    material.map.minFilter = THREE.NearestMipmapLinearFilter;
    material.map.needsUpdate = true;
  }
  material.needsUpdate = true;
}

export function boxerModelsReady(): boolean {
  return templates !== null;
}

/** The pose of a figure, in the space of the body of the boxer (+z forward, +x the boxer's left, y up, m). */
export interface FigurePose {
  /** The turn of the hips and of the chest. */
  hips: THREE.Quaternion;
  chest: THREE.Quaternion;
  head: THREE.Quaternion;
  /** How far the hips drop (m). */
  crouch: number;
  /** Where the wrists reach from the shoulders, in lengths of the arm (1: straight), and where the elbows point to. */
  reaches: [THREE.Vector3, THREE.Vector3];
  elbows: [THREE.Vector3, THREE.Vector3];
  /** Where the ankles stand. */
  ankles: [THREE.Vector3, THREE.Vector3];
}

interface Rest {
  bone: THREE.Bone;
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  /** The orientation and the place of the bone in the figure at rest. */
  world: THREE.Quaternion;
  at: THREE.Vector3;
}

const SIDES = ["l", "r"] as const;

export class BoxerModel {
  readonly root: THREE.Object3D;
  /** The materials which glow when the boxer is hit. */
  readonly materials: THREE.MeshStandardMaterial[] = [];
  private readonly rest = new Map<string, Rest>();
  /** The height of the ankles over the canvas, and of the shoulders, at rest. */
  readonly ankleHeight: number;
  readonly shoulderHeight: number;
  /** The lengths of the arms and the legs. */
  private readonly upperArm: number;
  private readonly foreArm: number;
  private readonly thigh: number;
  private readonly shin: number;
  /** The length of an arm, and where the shoulders and the ankles are at rest (in the figure). */
  readonly arm: number;
  readonly restShoulders: [THREE.Vector3, THREE.Vector3];
  readonly restAnkles: [THREE.Vector3, THREE.Vector3];

  constructor(dress: Dress) {
    const t = templates!;
    this.root = cloneSkinned(t.bodies[dress.body].scene);
    this.root.updateMatrixWorld(true);
    this.root.traverse((o) => {
      if (o instanceof THREE.Bone) {
        this.rest.set(o.name, {
          bone: o,
          position: o.position.clone(),
          quaternion: o.quaternion.clone(),
          world: o.getWorldQuaternion(new THREE.Quaternion()),
          at: o.getWorldPosition(new THREE.Vector3()),
        });
      }
      if (o instanceof THREE.Mesh) {
        o.castShadow = true;
        o.receiveShadow = true;
        // NOTE: The bones move far from the bind pose (a guard rather than a T); the box of the bind pose would cull them.
        o.frustumCulled = false;
        o.material = (o.material as THREE.MeshStandardMaterial).clone();
        if (dress.clothes !== undefined && (o.material as THREE.MeshStandardMaterial).name.startsWith("MI_Superhero")) {
          o.geometry = clothe(o.geometry);
        }
        this.dressMaterial(o.material as THREE.MeshStandardMaterial, dress, t);
      }
    });
    const head = this.bone("Head");
    const hair = HAIRS[dress.body][dress.hairStyle] ?? null;
    if (hair !== null) {
      // NOTE: The hair of the pack sits on the head of the figure at rest: carry it over into the space of the head bone.
      const piece = t.hairs[hair].clone(true);
      piece.applyMatrix4(new THREE.Matrix4().copy(head.matrixWorld).invert());
      piece.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          o.castShadow = true;
          o.material = (o.material as THREE.MeshStandardMaterial).clone();
          (o.material as THREE.MeshStandardMaterial).color.set(dress.hair);
          pixelate(o.material as THREE.MeshStandardMaterial);
          this.materials.push(o.material as THREE.MeshStandardMaterial);
        }
      });
      head.add(piece);
    }
    const at = (name: string) => this.rest.get(name)!.at;
    this.ankleHeight = at("foot_l").y;
    this.shoulderHeight = (at("upperarm_l").y + at("upperarm_r").y) / 2;
    this.upperArm = at("upperarm_l").distanceTo(at("lowerarm_l"));
    this.foreArm = at("lowerarm_l").distanceTo(at("hand_l"));
    this.thigh = at("thigh_l").distanceTo(at("calf_l"));
    this.shin = at("calf_l").distanceTo(at("foot_l"));
    this.arm = this.upperArm + this.foreArm;
    this.restShoulders = [at("upperarm_l").clone(), at("upperarm_r").clone()];
    this.restAnkles = [at("foot_l").clone(), at("foot_r").clone()];
    if (dress.clothes !== undefined) {
      return;
    }
    // NOTE: The hands are inside the gloves: shrink them away, so that no finger pokes through.
    for (const side of SIDES) {
      this.rest.get(`hand_${side}`)!.bone.scale.setScalar(0.05);
      // NOTE: And the feet are in the boots, which are smaller than the bare feet of the figure.
      this.rest.get(`foot_${side}`)!.bone.scale.setScalar(0.55);
    }
  }

  private dressMaterial(material: THREE.MeshStandardMaterial, dress: Dress, t: Templates): void {
    this.materials.push(material);
    // NOTE: Low-poly and pixelated, the 3D counterpart of pixel art: the facets show, and the texels are sharp squares.
    pixelate(material);
    if (material.name.startsWith("MI_Hair")) {
      // NOTE: The eyebrows: the color of the hair.
      material.color.set(dress.hair);
    } else if (material.name.startsWith("MI_Superhero")) {
      const skin = new THREE.Color(dress.skin);
      if (skin.getHSL({ h: 0, s: 0, l: 0 }).l > 0.6) {
        material.map = t.lightSkins[dress.body];
      }
      // NOTE: Tint the skin a little towards the boxer's own, keeping the painted shading of the texture.
      material.color.copy(new THREE.Color(1, 1, 1).lerp(skin.clone().multiplyScalar(1.25), 0.35));
      // NOTE: The trunks (and the top) are painted near black in the texture: give them the boxer's color.
      const trunks = new THREE.Color(dress.trunks);
      const clothes = dress.clothes;
      material.onBeforeCompile = (shader) => {
        shader.uniforms.trunksColor = { value: trunks };
        if (clothes !== undefined) {
          // NOTE: The clothes: the cloth of each vertex (see clothe()), the shading of the texture kept on them.
          shader.uniforms.shirtColor = { value: new THREE.Color(clothes.shirt) };
          shader.uniforms.trousersColor = { value: new THREE.Color(clothes.trousers) };
          shader.vertexShader = shader.vertexShader
            .replace("void main() {", "attribute vec2 cloth;\nvarying vec2 vCloth;\nvoid main() {\n  vCloth = cloth;");
          shader.fragmentShader = shader.fragmentShader
            .replace("void main() {", "uniform vec3 shirtColor;\nuniform vec3 trousersColor;\nvarying vec2 vCloth;\nvoid main() {")
            .replace(
              "#include <map_fragment>",
              `#include <map_fragment>
              {
                float shade = clamp(0.55 + dot(diffuseColor.rgb, vec3(0.3, 0.59, 0.11)) * 0.9, 0.6, 1.05);
                diffuseColor.rgb = mix(diffuseColor.rgb, shirtColor * shade, step(0.5, vCloth.x));
                diffuseColor.rgb = mix(diffuseColor.rgb, trousersColor * shade, step(0.5, vCloth.y));
              }`,
            );
        }
        shader.fragmentShader = shader.fragmentShader
          .replace("void main() {", "uniform vec3 trunksColor;\nvoid main() {")
          .replace(
            "#include <map_fragment>",
            `#include <map_fragment>
            {
              float hi = max(max(diffuseColor.r, diffuseColor.g), diffuseColor.b);
              float lo = min(min(diffuseColor.r, diffuseColor.g), diffuseColor.b);
              float cloth = (1.0 - smoothstep(0.03, 0.06, hi)) * (1.0 - smoothstep(0.012, 0.03, hi - lo));
              diffuseColor.rgb = mix(diffuseColor.rgb, trunksColor * (0.45 + hi * 9.0), cloth);
            }`,
          );
      };
      material.customProgramCacheKey = () => `trunks-${dress.trunks}-${clothes === undefined ? "" : `${clothes.shirt}-${clothes.trousers}`}`;
    }
  }

  /** Carry a part with the chest, placed where `at` is in the figure at rest (a bow tie, at the collar). */
  attachToChest(part: THREE.Object3D, at: THREE.Vector3): void {
    const chest = this.bone("spine_03");
    const r = this.rest.get("spine_03")!;
    // NOTE: As the hair onto the head: from the figure at rest into the space of the bone.
    const restChest = new THREE.Matrix4().compose(r.at, r.world, chest.getWorldScale(new THREE.Vector3()).divide(this.root.getWorldScale(new THREE.Vector3())));
    part.position.copy(at);
    part.applyMatrix4(restChest.invert());
    chest.add(part);
  }

  /** Where the head is, in the world (for the sparks). */
  headWorld(): THREE.Vector3 {
    return this.bone("Head").localToWorld(new THREE.Vector3(0, 0.1, 0.02));
  }

  private bone(name: string): THREE.Bone {
    return this.rest.get(name)!.bone;
  }

  /** Turn a bone so that its orientation in the figure is `turn` applied to its orientation at rest. */
  private turn(name: string, turn: THREE.Quaternion): void {
    const r = this.rest.get(name)!;
    const parent = r.bone.parent!;
    const parentWorld = parent.getWorldQuaternion(new THREE.Quaternion());
    const want = this.figureToWorld().multiply(turn).multiply(r.world);
    r.bone.quaternion.copy(parentWorld.invert().multiply(want));
    r.bone.updateMatrixWorld(true);
  }

  /** The orientation of the figure (its root) in the world. */
  private figureToWorld(): THREE.Quaternion {
    return this.root.getWorldQuaternion(new THREE.Quaternion());
  }

  /** Where a bone is now, in the figure. */
  private at(name: string): THREE.Vector3 {
    return this.root.worldToLocal(this.bone(name).getWorldPosition(new THREE.Vector3()));
  }

  /**
   * A turn which takes the bone's direction at rest (to its child) to `along`, with the hinge of the joint
   * (the elbow, the knee) bending towards `bend`: `restBend` is where it bends at rest.
   */
  private aim(name: string, child: string, along: THREE.Vector3, bend: THREE.Vector3, restBend: THREE.Vector3): THREE.Quaternion {
    const r = this.rest.get(name)!;
    const restAlong = this.rest.get(child)!.at.clone().sub(r.at).normalize();
    const frame = (x: THREE.Vector3, y: THREE.Vector3) => {
      const yy = y.clone().sub(x.clone().multiplyScalar(y.dot(x)));
      if (yy.lengthSq() < 1e-8) {
        yy.set(0, 0, 1).sub(x.clone().multiplyScalar(x.z));
      }
      yy.normalize();
      return new THREE.Matrix4().makeBasis(x, yy, new THREE.Vector3().crossVectors(x, yy));
    };
    const to = frame(along.clone().normalize(), bend);
    const from = frame(restAlong, restBend);
    return new THREE.Quaternion().setFromRotationMatrix(to.multiply(from.transpose()));
  }

  /** Pose the figure; it returns where the wrists, the forearms, the ankles and the shins ended up. */
  pose(p: FigurePose): { wrists: THREE.Vector3[]; forearms: THREE.Vector3[]; ankles: THREE.Vector3[]; shins: THREE.Vector3[] } {
    // Back to rest, then the trunk: the hips drop and turn, the spine bends the chest, the neck turns the head.
    for (const r of this.rest.values()) {
      r.bone.position.copy(r.position);
      r.bone.quaternion.copy(r.quaternion);
    }
    const pelvis = this.rest.get("pelvis")!;
    const drop = new THREE.Vector3(0, -p.crouch, 0).applyQuaternion(
      pelvis.bone.parent!.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(this.figureToWorld()),
    );
    pelvis.bone.position.add(drop.divideScalar(pelvis.bone.parent!.getWorldScale(new THREE.Vector3()).x || 1));
    this.root.updateMatrixWorld(true);
    this.turn("pelvis", p.hips);
    this.turn("spine_01", p.hips.clone().slerp(p.chest, 0.35));
    this.turn("spine_02", p.hips.clone().slerp(p.chest, 0.7));
    this.turn("spine_03", p.chest);
    for (const side of SIDES) {
      this.turn(`clavicle_${side}`, p.chest);
    }
    this.turn("neck_01", p.chest.clone().slerp(p.head, 0.4));
    this.turn("Head", p.head);

    // The arms: the elbow by the two lengths and the direction it points to, then each bone aimed with the
    // elbow folding the right way (at rest, in the T, the forearms fold forward).
    const wrists: THREE.Vector3[] = [];
    const forearms: THREE.Vector3[] = [];
    SIDES.forEach((side, i) => {
      const shoulder = this.at(`upperarm_${side}`);
      const target = shoulder.clone().addScaledVector(p.reaches[i], this.upperArm + this.foreArm);
      const elbow = solveJoint(shoulder, target, this.upperArm, this.foreArm, p.elbows[i]);
      const wrist = elbow.clone().add(target.clone().sub(elbow).normalize().multiplyScalar(this.foreArm));
      const upper = elbow.clone().sub(shoulder);
      const lower = wrist.clone().sub(elbow);
      // NOTE: The hinge of the elbow: across the upper arm and the forearm (or across the upper arm and the pole, if straight).
      let hinge = new THREE.Vector3().crossVectors(upper, lower);
      if (hinge.lengthSq() < 1e-8) {
        hinge = new THREE.Vector3().crossVectors(upper, p.elbows[i]);
      }
      hinge.normalize();
      const forward = new THREE.Vector3(0, 0, 1);
      this.turn(`upperarm_${side}`, this.aim(`upperarm_${side}`, `lowerarm_${side}`, upper, new THREE.Vector3().crossVectors(hinge, upper), forward));
      this.turn(`lowerarm_${side}`, this.aim(`lowerarm_${side}`, `hand_${side}`, lower, new THREE.Vector3().crossVectors(hinge, lower), forward));
      this.turn(`hand_${side}`, this.aim(`lowerarm_${side}`, `hand_${side}`, lower, new THREE.Vector3().crossVectors(hinge, lower), forward));
      wrists.push(this.at(`hand_${side}`));
      forearms.push(lower.normalize());
    });

    // The legs: the knees bend forward (and a little out) over the planted feet, which stay flat.
    const ankles: THREE.Vector3[] = [];
    const shins: THREE.Vector3[] = [];
    SIDES.forEach((side, i) => {
      const sx = i === 0 ? 1 : -1;
      const hip = this.at(`thigh_${side}`);
      const knee = solveJoint(hip, p.ankles[i], this.thigh, this.shin, new THREE.Vector3(sx * 0.3, 0, 1));
      const ankle = knee.clone().add(p.ankles[i].clone().sub(knee).normalize().multiplyScalar(this.shin));
      const upper = knee.clone().sub(hip);
      const lower = ankle.clone().sub(knee);
      let hinge = new THREE.Vector3().crossVectors(upper, lower);
      if (hinge.lengthSq() < 1e-8) {
        hinge = new THREE.Vector3(1, 0, 0);
      }
      hinge.normalize();
      const back = new THREE.Vector3(0, 0, -1);
      this.turn(`thigh_${side}`, this.aim(`thigh_${side}`, `calf_${side}`, upper, new THREE.Vector3().crossVectors(hinge, upper), back));
      this.turn(`calf_${side}`, this.aim(`calf_${side}`, `foot_${side}`, lower, new THREE.Vector3().crossVectors(hinge, lower), back));
      this.turn(`foot_${side}`, new THREE.Quaternion());
      ankles.push(this.at(`foot_${side}`));
      shins.push(knee.sub(ankle).normalize());
    });
    return { wrists, forearms, ankles, shins };
  }
}

/**
 * A copy of the geometry of the body, each vertex marked by the cloth over it: (1, 0) the shirt, (0, 1) the
 * trousers and the shoes, (0, 0) the bare skin (the head, the neck, the forearms and the hands).
 */
function clothe(geometry: THREE.BufferGeometry): THREE.BufferGeometry {
  const copy = geometry.clone();
  const position = copy.getAttribute("position");
  const cloth = new Float32Array(position.count * 2);
  for (let i = 0; i < position.count; i++) {
    const x = Math.abs(position.getX(i));
    const y = position.getY(i);
    if (y < WAIST) {
      cloth[i * 2 + 1] = 1;
    } else if (x < SLEEVE && (x < NECK ? y < COLLAR : y < COLLAR + 0.12)) {
      cloth[i * 2] = 1;
    }
  }
  copy.setAttribute("cloth", new THREE.BufferAttribute(cloth, 2));
  return copy;
}

/** The middle joint of a limb of two bones `a` and `b` from `root` to `end`, bending towards `pole`. */
function solveJoint(root: THREE.Vector3, end: THREE.Vector3, a: number, b: number, pole: THREE.Vector3): THREE.Vector3 {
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
  return root.clone().addScaledVector(dir, x).addScaledVector(bend, h);
}
