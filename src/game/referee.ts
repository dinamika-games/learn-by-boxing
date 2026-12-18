// The referee, who comes in at the end of a fight and raises the hand of the
// winner (rather than the winner celebrating over the loser). The same rigged
// figure as the boxers (boxerModel.ts), with its face, dressed in a white shirt
// with a black bow tie, black trousers and shoes. Until the figures are
// loaded, it is drawn of plain parts, as the boxers are. The arms are bent by
// inverse kinematics to reach where they are told.

import * as THREE from "three";
import { BoxerModel, boxerModelsReady } from "./boxerModel";

const UPPER_ARM = 0.34;
const FOREARM = 0.33;
const SHOULDER = new THREE.Vector3(0.22, 1.43, 0);

const material = (color: number, roughness = 0.65) => new THREE.MeshStandardMaterial({ color, roughness, flatShading: true });

/** A segment along -y of its group, from 0 to -length (the arm, the leg). */
function segment(radiusTop: number, radiusBottom: number, length: number, color: number): THREE.Group {
  const group = new THREE.Group();
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radiusTop, radiusBottom, length, 7), material(color));
  mesh.position.y = -length / 2;
  group.add(mesh);
  return group;
}

export class Referee {
  readonly root = new THREE.Group();
  private readonly head = new THREE.Group();
  /** Per arm (0 on the referee's right, at -x; 1 on the left, at +x): the upper arm and the forearm. */
  private readonly arms: { upper: THREE.Group; fore: THREE.Group }[] = [];
  /** Where each hand reaches, in the world (null: down by the side), and how far there (0 to 1). */
  private readonly reach: { target: THREE.Vector3 | null; k: number }[] = [
    { target: null, k: 0 },
    { target: null, k: 0 },
  ];
  private lookAt = 0;
  private clock = 0;
  /** The rigged figure, if the figures are loaded (else the plain parts). */
  private readonly figure: BoxerModel | null = null;

  constructor() {
    const shirt = 0xf2f2f2;
    const black = 0x16161a;
    const skin = 0xc68a62;
    if (boxerModelsReady()) {
      this.figure = new BoxerModel({ body: "male", skin, trunks: black, hair: 0x2a1d16, hairStyle: "short", clothes: { shirt, trousers: black } });
      this.root.add(this.figure.root);
      bowTie(this.figure, black);
      this.update(0);
      return;
    }
    for (const side of [-1, 1]) {
      const leg = segment(0.085, 0.07, 0.86, black);
      leg.position.set(side * 0.1, 0.92, 0);
      const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.08, 0.26), material(black, 0.3));
      shoe.position.set(side * 0.1, 0.04, 0.04);
      this.root.add(leg, shoe);
    }
    const belt = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, 0.06, 9), material(black, 0.4));
    belt.position.y = 0.94;
    const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.175, 0.56, 9), material(shirt));
    torso.position.y = 1.22;
    const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.1, 0.06, 8), material(shirt));
    collar.position.y = 1.52;
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.06, 0.1, 7), material(skin));
    neck.position.y = 1.56;
    // NOTE: The bow tie: two little wedges, point to point, under the chin.
    for (const side of [-1, 1]) {
      const wing = new THREE.Mesh(new THREE.ConeGeometry(0.035, 0.07, 4), material(black, 0.3));
      wing.rotation.z = (side * Math.PI) / 2;
      wing.position.set(side * 0.033, 1.5, 0.15);
      this.root.add(wing);
    }
    this.root.add(belt, torso, collar, neck);

    const face = new THREE.Mesh(new THREE.IcosahedronGeometry(0.115, 1), material(skin, 0.6));
    face.scale.set(0.92, 1.08, 0.98);
    const hair = new THREE.Mesh(new THREE.SphereGeometry(0.12, 8, 5, 0, Math.PI * 2, 0, Math.PI / 2.2), material(0x2a1d16, 0.8));
    hair.position.set(0, 0.03, -0.012);
    this.head.add(face, hair);
    this.head.position.y = 1.7;
    this.root.add(this.head);

    for (const side of [-1, 1]) {
      const upper = segment(0.06, 0.05, UPPER_ARM, shirt);
      const fore = segment(0.045, 0.04, FOREARM, skin);
      const hand = new THREE.Mesh(new THREE.IcosahedronGeometry(0.048, 0), material(skin, 0.6));
      hand.position.y = -FOREARM - 0.03;
      fore.add(hand);
      upper.position.set(side * SHOULDER.x, SHOULDER.y, SHOULDER.z);
      this.root.add(upper, fore);
      this.arms.push({ upper, fore });
    }
    this.update(0);
  }

  /** Reach with a hand (0 the right, at -x; 1 the left) for a point of the world, or (null) let it hang. */
  reachFor(hand: number, target: THREE.Vector3 | null): void {
    this.reach[hand].target = target;
  }

  /** Turn the head towards a side (-1 to 1, as x). */
  look(side: number): void {
    this.lookAt = side;
  }

  update(dt: number): void {
    this.clock += dt;
    this.root.updateMatrixWorld();
    this.head.rotation.y += (this.lookAt * 0.6 - this.head.rotation.y) * Math.min(1, dt * 4);
    if (this.figure !== null) {
      this.updateFigure(dt, this.figure);
      return;
    }
    // NOTE: Breathing, a little.
    this.head.position.y = 1.7 + Math.sin(this.clock * 2.1) * 0.004;
    this.arms.forEach((arm, i) => {
      const side = i === 0 ? -1 : 1;
      const reach = this.reach[i];
      reach.k = reach.target === null ? Math.max(0, reach.k - dt * 2) : Math.min(1, reach.k + dt * 1.6);
      const shoulder = new THREE.Vector3(side * SHOULDER.x, SHOULDER.y, SHOULDER.z);
      // NOTE: At rest, the hands hang by the sides, a little out and forward.
      const rest = shoulder.clone().add(new THREE.Vector3(side * 0.07, -0.6, 0.06));
      let target = rest;
      if (reach.target !== null || reach.k > 0) {
        const goal = reach.target === null ? rest : this.root.worldToLocal(reach.target.clone());
        const k = reach.k * reach.k * (3 - 2 * reach.k);
        target = rest.clone().lerp(goal, k);
      }
      this.pose(arm, shoulder, target, side);
    });
  }

  /** Pose the figure: it stands, turns its head, and its hands hang or reach (as near as they can). */
  private updateFigure(dt: number, figure: BoxerModel): void {
    const turn = (yaw: number, pitch = 0) => new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch, yaw, 0, "YXZ"));
    // NOTE: The figure's own left (its index 0, at +x) is the referee's hand 1.
    const reaches = [1, 0].map((i) => {
      const side = i === 0 ? -1 : 1;
      const shoulder = figure.restShoulders[i === 0 ? 1 : 0];
      const reach = this.reach[i];
      reach.k = reach.target === null ? Math.max(0, reach.k - dt * 2) : Math.min(1, reach.k + dt * 1.6);
      // NOTE: At rest, the hands hang by the sides, a little out and forward, the elbows a little bent.
      const rest = new THREE.Vector3(side * 0.12, -0.96, 0.12).normalize().multiplyScalar(0.97);
      if (reach.target === null && reach.k === 0) {
        return rest;
      }
      const goal = reach.target === null ? rest : this.root.worldToLocal(reach.target.clone()).sub(shoulder).divideScalar(figure.arm);
      const k = reach.k * reach.k * (3 - 2 * reach.k);
      return rest.clone().lerp(goal, k);
    }) as [THREE.Vector3, THREE.Vector3];
    figure.pose({
      hips: new THREE.Quaternion(),
      chest: turn(this.head.rotation.y * 0.15),
      // NOTE: Breathing, a little: the head nods with it.
      head: turn(this.head.rotation.y, Math.sin(this.clock * 2.1) * 0.02),
      crouch: 0,
      reaches,
      elbows: [new THREE.Vector3(1, -0.6, -0.3), new THREE.Vector3(-1, -0.6, -0.3)],
      ankles: [figure.restAnkles[0].clone().setX(0.12), figure.restAnkles[1].clone().setX(-0.12)],
    });
  }

  /** Bend an arm from the shoulder so that the wrist reaches the target (as near as it can), the elbow out and down. */
  private pose(arm: { upper: THREE.Group; fore: THREE.Group }, shoulder: THREE.Vector3, target: THREE.Vector3, side: number): void {
    const toTarget = target.clone().sub(shoulder);
    const distance = THREE.MathUtils.clamp(toTarget.length(), 0.15, (UPPER_ARM + FOREARM) * 0.999);
    const direction = toTarget.normalize();
    // NOTE: The angle at the shoulder, by the law of cosines; the elbow bends towards the pole (out and down).
    const cos = (UPPER_ARM * UPPER_ARM + distance * distance - FOREARM * FOREARM) / (2 * UPPER_ARM * distance);
    const angle = Math.acos(THREE.MathUtils.clamp(cos, -1, 1));
    const pole = new THREE.Vector3(side, -0.6, -0.3);
    let axis = new THREE.Vector3().crossVectors(direction, pole);
    if (axis.lengthSq() < 1e-6) {
      axis = new THREE.Vector3(0, 0, 1);
    }
    axis.normalize();
    const upperDirection = direction.clone().applyAxisAngle(axis, angle);
    const elbow = shoulder.clone().addScaledVector(upperDirection, UPPER_ARM);
    const wrist = shoulder.clone().addScaledVector(direction, distance);
    const down = new THREE.Vector3(0, -1, 0);
    arm.upper.position.copy(shoulder);
    arm.upper.quaternion.setFromUnitVectors(down, upperDirection);
    arm.fore.position.copy(elbow);
    arm.fore.quaternion.setFromUnitVectors(down, wrist.sub(elbow).normalize());
  }
}

/** The bow tie: two little wedges, point to point, at the collar of the shirt, carried by the chest. */
function bowTie(figure: BoxerModel, color: number): void {
  const tie = new THREE.Group();
  for (const side of [-1, 1]) {
    const wing = new THREE.Mesh(new THREE.ConeGeometry(0.026, 0.05, 4), material(color, 0.3));
    wing.rotation.z = (side * Math.PI) / 2;
    wing.position.x = side * 0.024;
    tie.add(wing);
  }
  const knot = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.018, 0.016), material(color, 0.3));
  tie.add(knot);
  figure.attachToChest(tie, new THREE.Vector3(0, 1.475, 0.075));
}
