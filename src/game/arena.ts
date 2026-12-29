// The arena: a raised ring with its canvas, posts, turnbuckles and three
// ropes in the dark under a spotlight, and the broadcast camera which follows
// the fight, shakes on the blows and, at the end, faces the referee who raises
// the hand of the winner. Nothing around the ring: the pose models need the
// computer more than a crowd does.

import * as THREE from "three";
import { Boxer, type Looks } from "./boxer";
import { Referee } from "./referee";

const RING = 6.2;
const PLATFORM = 0.9;
/** How far apart the two stand when a blow lands: the moves of the boxers reach that far. */
const STRIKING_GAP = 1.1;
/** How far the two drift from the middle of the ring (across it, and to the front and back), circle each other (radians) and step out. */
const DRIFT_X = 0.4;
const DRIFT_Z = 0.5;
const CIRCLING = 0.45;
const STEP_OUT = 0.4;
/** A boxer with their guard up: about how far they reach around where they stand, and how high. */
const FIGURE_RADIUS = 0.4;
const FIGURE_HEIGHT = 1.9;
/** How far from the referee each boxer stands at the end of a fight. */
const CEREMONY_GAP = 0.62;
const CEREMONY_Z = -0.9;

function canvasTexture(width: number, height: number, draw: (g: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  draw(canvas.getContext("2d")!);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

interface Spark {
  points: THREE.Points;
  velocities: Float32Array;
  life: number;
}

interface Showcase {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  boxes: (HTMLElement | null)[];
  clip: HTMLElement;
  /** The boxer shown in each box, and the boxer of the ring it shows. */
  models: (Boxer | null)[];
  from: (Boxer | null)[];
  /** How far each is turned (radians), and until when it was turned by hand (then it stays a while). */
  angles: number[];
  heldUntil: number[];
}

interface Ring {
  mesh: THREE.Mesh;
  life: number;
}

export class Arena {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);
  player: Boxer;
  opponent: Boxer;

  private sparks: Spark[] = [];
  private rings: Ring[] = [];
  private shake = 0;
  private time = 0;
  /** How excited the crowd is, 0 to 1; decays. */
  excitement = 0.2;
  /** The camera: "fight" follows the two; "ceremony" faces the two and the referee; "intro" sweeps in. */
  cameraMode: "fight" | "ceremony" | "intro" | "menu" | "coach" = "menu";
  private cameraTime = 0;
  private focus = new THREE.Vector3(0, PLATFORM + 1.3, 0);
  private zoom = 0;
  /** The end of a fight: the referee between the two, who raises the hand of the winner (see ceremony()). */
  private ceremonyOf: { referee: Referee; winner: Boxer; time: number; raised: boolean } | null = null;
  /** The footwork, whatever the player does: 0 standing on their marks, 1 moving about the ring. */
  private footwork = 1;
  /** 1 while a blow is thrown or taken: the two close in to the striking gap. */
  private engaged = 0;
  /** When the opponent feints next (s): a quick jab that stops short, and it draws back. */
  private nextFeint = 1.5;
  /** The middle between the two, which the camera follows. */
  private middle = new THREE.Vector3();
  /** While the boxers are picked: each boxer alone, in a box of the page, instead of the ring (see showcase()). */
  private shown: Showcase | null = null;

  constructor(container: HTMLElement, playerLooks: Looks, opponentLooks: Looks) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    // NOTE: The pose models need the computer as much as the picture does: keep the pixels few.
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.25));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.95;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);

    this.scene.background = new THREE.Color(0x05060c);
    this.scene.fog = new THREE.FogExp2(0x070812, 0.035);

    this.buildLights();
    this.buildRing();

    this.player = new Boxer(playerLooks);
    this.opponent = new Boxer(opponentLooks);
    this.placeBoxers();

    window.addEventListener("resize", () => this.resize());
    this.resize();
  }

  /** Build the two boxers again (e.g., once the rigged figures are loaded), where they stand. */
  rebuildBoxers(): void {
    this.scene.remove(this.player.root);
    this.player = new Boxer(this.player.looks);
    this.setOpponent(this.opponent.looks);
  }

  /** Swap the player's boxer (another session, or the figure they pick), unless it looks the same already. */
  setPlayer(looks: Looks): void {
    const now = this.player.looks;
    const same = (["size", "bulk", "skin", "hair", "hairStyle", "trunks", "trim", "gloves", "boots", "band"] as const).every((k) => now[k] === looks[k]);
    if (same && (now.body ?? "male") === (looks.body ?? "male")) {
      return;
    }
    this.scene.remove(this.player.root);
    this.player = new Boxer(looks);
    this.placeBoxers();
  }

  /** Swap the opponent (a new level). */
  setOpponent(looks: Looks): void {
    this.scene.remove(this.opponent.root);
    this.opponent = new Boxer(looks);
    this.placeBoxers();
  }

  private placeBoxers(): void {
    const p = this.player.root;
    const o = this.opponent.root;
    p.position.set(-STRIKING_GAP / 2, PLATFORM, 0);
    p.rotation.y = Math.PI / 2;
    o.position.set(STRIKING_GAP / 2, PLATFORM, 0);
    o.rotation.y = -Math.PI / 2;
    this.scene.add(p);
    this.scene.add(o);
  }

  private resize(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    // NOTE: On a narrow (portrait) screen, widen the view so that both boxers fit.
    this.camera.fov = w / h < 1 ? 58 : 38;
    this.camera.updateProjectionMatrix();
  }

  private buildLights(): void {
    this.scene.add(new THREE.HemisphereLight(0x8899ff, 0x221111, 0.35));
    const key = new THREE.SpotLight(0xfff2dd, 110, 30, 0.42, 0.45, 1.6);
    key.position.set(0, 11, 2.5);
    key.target.position.set(0, PLATFORM, 0);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.bias = -0.0002;
    // NOTE: The smooth skin of the figures stripes itself with its own shadow without a bias along the normals.
    key.shadow.normalBias = 0.03;
    key.shadow.camera.near = 4;
    key.shadow.camera.far = 20;
    this.scene.add(key, key.target);

    // NOTE: Colored rims from two sides, as directional lights: far cheaper than spotlights.
    const blue = new THREE.DirectionalLight(0x6fa8ff, 1.4);
    blue.position.set(-6, 8, -4);
    const red = new THREE.DirectionalLight(0xff5a7a, 1.4);
    red.position.set(6, 8, 4);
    this.scene.add(blue, red);
  }

  private buildRing(): void {
    // The platform with its skirt.
    const skirt = canvasTexture(2048, 256, (g) => {
      const gradient = g.createLinearGradient(0, 0, 0, 256);
      gradient.addColorStop(0, "#13163a");
      gradient.addColorStop(1, "#05060f");
      g.fillStyle = gradient;
      g.fillRect(0, 0, 2048, 256);
      g.font = "900 120px 'Arial Black', Impact, sans-serif";
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillStyle = "#ffd23f";
      g.fillText("LEARN BY BOXING", 760, 132);
      g.fillStyle = "#ff3355";
      g.fillText("A · B · C", 1700, 132);
    });
    const platform = new THREE.Mesh(
      new THREE.BoxGeometry(RING + 0.8, PLATFORM, RING + 0.8),
      new THREE.MeshStandardMaterial({ map: skirt, roughness: 0.7 }),
    );
    platform.position.y = PLATFORM / 2;
    platform.receiveShadow = true;
    this.scene.add(platform);

    const canvas = canvasTexture(1024, 1024, (g) => {
      g.fillStyle = "#2a64c9";
      g.fillRect(0, 0, 1024, 1024);
      // The weave of the canvas.
      g.globalAlpha = 0.06;
      for (let i = 0; i < 1024; i += 4) {
        g.fillStyle = i % 8 === 0 ? "#ffffff" : "#000000";
        g.fillRect(i, 0, 2, 1024);
        g.fillRect(0, i, 1024, 2);
      }
      g.globalAlpha = 1;
      g.strokeStyle = "rgba(255,255,255,0.85)";
      g.lineWidth = 18;
      g.strokeRect(40, 40, 944, 944);
      g.beginPath();
      g.arc(512, 512, 190, 0, Math.PI * 2);
      g.fillStyle = "rgba(255,255,255,0.12)";
      g.fill();
      g.lineWidth = 10;
      g.stroke();
      g.font = "900 230px 'Arial Black', Impact, sans-serif";
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillStyle = "rgba(255,255,255,0.9)";
      g.fillText("?!", 512, 520);
      g.font = "900 64px 'Arial Black', Impact, sans-serif";
      g.fillStyle = "rgba(255,210,63,0.95)";
      g.fillText("LEARN BY BOXING", 512, 200);
      g.fillText("CHAMPIONSHIP", 512, 840);
      // Blood-red corners for the red boxer, blue for the blue one.
      g.fillStyle = "rgba(220,30,50,0.6)";
      g.beginPath();
      g.moveTo(40, 40);
      g.lineTo(200, 40);
      g.lineTo(40, 200);
      g.fill();
      g.fillStyle = "rgba(40,80,255,0.6)";
      g.beginPath();
      g.moveTo(984, 984);
      g.lineTo(824, 984);
      g.lineTo(984, 824);
      g.fill();
    });
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(RING + 0.8, RING + 0.8),
      new THREE.MeshStandardMaterial({ map: canvas, roughness: 0.85 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = PLATFORM + 0.001;
    floor.receiveShadow = true;
    this.scene.add(floor);

    // The posts, the turnbuckles and the ropes.
    const half = RING / 2;
    const corners: [number, number, number][] = [
      [-half, -half, 0xd81e32],
      [half, -half, 0xf2f2f2],
      [half, half, 0x2850ff],
      [-half, half, 0xf2f2f2],
    ];
    const post = new THREE.MeshStandardMaterial({ color: 0xbfc4cc, metalness: 0.9, roughness: 0.25 });
    for (const [x, z, color] of corners) {
      const p = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 1.55, 16), post);
      p.position.set(x, PLATFORM + 0.775, z);
      p.castShadow = true;
      this.scene.add(p);
      const pad = new THREE.Mesh(
        new THREE.BoxGeometry(0.22, 1.2, 0.22),
        new THREE.MeshStandardMaterial({ color, roughness: 0.5 }),
      );
      pad.position.set(x, PLATFORM + 0.8, z);
      pad.rotation.y = Math.PI / 4;
      pad.castShadow = true;
      this.scene.add(pad);
    }
    const ropeColors = [0xd81e32, 0xf4f4f4, 0x2850ff];
    ropeColors.forEach((color, level) => {
      const material = new THREE.MeshStandardMaterial({ color, roughness: 0.35, emissive: color, emissiveIntensity: 0.12 });
      for (let i = 0; i < 4; i++) {
        const [ax, az] = corners[i];
        const [bx, bz] = corners[(i + 1) % 4];
        const from = new THREE.Vector3(ax, PLATFORM + 0.42 + level * 0.36, az);
        const to = new THREE.Vector3(bx, from.y, bz);
        const rope = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, from.distanceTo(to), 10), material);
        rope.position.copy(from).lerp(to, 0.5);
        rope.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), to.clone().sub(from).normalize());
        rope.castShadow = true;
        this.scene.add(rope);
      }
    });

    // The arena floor.
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), new THREE.MeshStandardMaterial({ color: 0x0b0b10, roughness: 0.9 }));
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    this.scene.add(ground);
  }

  /** Burst sparks (and a shock ring) where a blow lands. */
  impact(at: THREE.Vector3, color = 0xffd23f, strength = 1): void {
    const count = Math.round(40 * strength);
    const positions = new Float32Array(count * 3);
    const velocities = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      positions.set([at.x, at.y, at.z], i * 3);
      const v = new THREE.Vector3(Math.random() - 0.5, Math.random() - 0.3, Math.random() - 0.5).normalize();
      v.multiplyScalar((2 + Math.random() * 4) * strength);
      velocities.set([v.x, v.y, v.z], i * 3);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    const points = new THREE.Points(
      geometry,
      new THREE.PointsMaterial({
        color,
        size: 0.09,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        map: glowTexture(),
      }),
    );
    this.scene.add(points);
    this.sparks.push({ points, velocities, life: 1 });

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.05, 0.1, 32),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, depthWrite: false }),
    );
    ring.position.copy(at);
    ring.lookAt(this.camera.position);
    this.scene.add(ring);
    this.rings.push({ mesh: ring, life: 1 });
    this.shake = Math.max(this.shake, 0.6 * strength);
    this.zoom = Math.min(1, this.zoom + 0.5 * strength);
    this.excitement = Math.min(1, this.excitement + 0.35 * strength);
  }

  /**
   * The end of a fight: the two stand side by side, facing the camera, the referee between them, who takes the hand
   * of the winner and raises it. No one celebrates over the other: they boxed, and one won.
   */
  ceremony(winner: Boxer): void {
    this.endCeremony();
    const referee = new Referee();
    // NOTE: Back from the ropes in front, so that the camera stands in the ring and sees them over no rope.
    referee.root.position.set(0, PLATFORM, CEREMONY_Z - 0.12);
    this.scene.add(referee.root);
    this.player.root.position.set(-CEREMONY_GAP, PLATFORM, CEREMONY_Z);
    this.opponent.root.position.set(CEREMONY_GAP, PLATFORM, CEREMONY_Z);
    for (const boxer of [this.player, this.opponent]) {
      boxer.root.rotation.y = 0;
      boxer.resetPose();
      boxer.play("stand");
    }
    this.middle.set(0, PLATFORM, CEREMONY_Z);
    this.ceremonyOf = { referee, winner, time: 0, raised: false };
    this.cameraMode = "ceremony";
    this.cameraTime = 0;
  }

  /** Back to the fight: the referee leaves, the two face each other again. */
  private endCeremony(): void {
    if (this.ceremonyOf === null) {
      return;
    }
    this.scene.remove(this.ceremonyOf.referee.root);
    this.ceremonyOf = null;
    this.placeBoxers();
    this.player.resetPose();
    this.opponent.resetPose();
  }

  private updateCeremony(dt: number): void {
    const c = this.ceremonyOf!;
    c.time += dt;
    const left = c.winner === this.player;
    // NOTE: The hand of the winner by the referee: the left of the one on the left (they face the camera), else the right.
    const glove = c.winner.gloves[left ? 0 : 1];
    if (c.time > 0.4) {
      c.referee.look(left ? -1 : 1);
      c.referee.reachFor(left ? 0 : 1, glove.getWorldPosition(new THREE.Vector3()).add(new THREE.Vector3(0, -0.06, 0)));
    }
    if (c.time > 0.9 && !c.raised) {
      c.raised = true;
      c.winner.play(left ? "raised_left" : "raised_right");
    }
    c.referee.update(dt);
  }
  /**
   * Where the two boxers are on the screen during a fight (or "How to box"), in CSS pixels: the box around all the
   * places they step to, with their blows. It depends only on the size of the screen, not on the moment, so that what
   * is laid out around it stays where it is while they and the camera move.
   */
  figuresInFight(mode: "fight" | "coach"): { left: number; top: number; right: number; bottom: number } {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const camera = this.camera.clone();
    const box = { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity };
    const corner = new THREE.Vector3();
    const moving = mode === "fight" ? 1 : 0;
    // NOTE: The ends of what updateFootwork() does with them: across the ring, to the front and back, and round each other.
    for (const x of [-DRIFT_X * moving, DRIFT_X * moving]) {
      for (const z of [-DRIFT_Z * moving, DRIFT_Z * moving]) {
        const middle = new THREE.Vector3(x, PLATFORM, z);
        this.viewOf(mode, middle, 0, 0, camera.position, corner);
        camera.lookAt(corner);
        camera.updateMatrixWorld();
        for (const angle of [-CIRCLING * moving, 0, CIRCLING * moving]) {
          for (const side of [-1, 1]) {
            const reach = (side * (STRIKING_GAP + moving * STEP_OUT)) / 2;
            for (const dx of [-FIGURE_RADIUS, FIGURE_RADIUS]) {
              for (const y of [0, FIGURE_HEIGHT]) {
                corner.set(x + Math.cos(angle) * reach + dx, PLATFORM + y, z + Math.sin(angle) * reach).project(camera);
                box.left = Math.min(box.left, ((corner.x + 1) / 2) * w);
                box.right = Math.max(box.right, ((corner.x + 1) / 2) * w);
                box.top = Math.min(box.top, ((1 - corner.y) / 2) * h);
                box.bottom = Math.max(box.bottom, ((1 - corner.y) / 2) * h);
              }
            }
          }
        }
      }
    }
    return box;
  }

  /** Where the camera stands (into `eye`) and looks (into `look`) in a fight and in "How to box", around the middle of the two. */
  private viewOf(mode: "fight" | "coach", middle: THREE.Vector3, breathe: number, zoom: number, eye: THREE.Vector3, look: THREE.Vector3): void {
    const portrait = this.camera.aspect < 1;
    if (mode === "fight") {
      // NOTE: The broadcast angle: from the side, a little in front of the player,
      // with the boxers low in the picture, under the prompt and its answers.
      const distance = (portrait ? 6.2 : 5.2) - zoom * 0.5;
      // NOTE: It follows the two as they move about, a little behind, as a camera operator would.
      eye.set(-0.7 + breathe + middle.x * 0.8, PLATFORM + 1.8 - zoom * 0.1, distance + middle.z * 0.6);
      look.set(0.05 + middle.x * 0.8, PLATFORM + 1.42, middle.z * 0.6);
    } else {
      // NOTE: Over the shoulder of the player's boxer, from behind and a little to its left: its left hand is the
      // player's left, as in a mirror, and the hooks, the uppercuts and the jabs each show their path.
      eye.set(-3.4 + breathe, PLATFORM + 2.2, portrait ? 2.8 : 2.1);
      look.set(-0.15, PLATFORM + 1.75, 0);
    }
  }

  setCamera(mode: "fight" | "intro" | "menu" | "coach"): void {
    this.endCeremony();
    this.cameraMode = mode;
    this.cameraTime = 0;
  }

  update(dt: number): void {
    this.time += dt;
    this.cameraTime += dt;
    this.updateFootwork(dt);
    if (this.ceremonyOf !== null) {
      this.updateCeremony(dt);
    }
    this.player.update(dt);
    this.opponent.update(dt);
    this.excitement = Math.max(0.15, this.excitement - dt * 0.15);

    for (const spark of [...this.sparks]) {
      spark.life -= dt * 1.6;
      const attribute = spark.points.geometry.getAttribute("position") as THREE.BufferAttribute;
      for (let i = 0; i < attribute.count; i++) {
        spark.velocities[i * 3 + 1] -= 9 * dt;
        attribute.setXYZ(
          i,
          attribute.getX(i) + spark.velocities[i * 3] * dt,
          attribute.getY(i) + spark.velocities[i * 3 + 1] * dt,
          attribute.getZ(i) + spark.velocities[i * 3 + 2] * dt,
        );
      }
      attribute.needsUpdate = true;
      (spark.points.material as THREE.PointsMaterial).opacity = Math.max(0, spark.life);
      if (spark.life <= 0) {
        this.scene.remove(spark.points);
        spark.points.geometry.dispose();
        this.sparks.splice(this.sparks.indexOf(spark), 1);
      }
    }
    for (const ring of [...this.rings]) {
      ring.life -= dt * 3;
      ring.mesh.scale.setScalar(1 + (1 - ring.life) * 9);
      (ring.mesh.material as THREE.MeshBasicMaterial).opacity = Math.max(0, ring.life);
      if (ring.life <= 0) {
        this.scene.remove(ring.mesh);
        this.rings.splice(this.rings.indexOf(ring), 1);
      }
    }

    if (this.shown !== null) {
      this.renderShowcase(dt);
      return;
    }
    this.updateCamera(dt);
    this.renderer.render(this.scene, this.camera);
  }

  /**
   * Instead of the ring, show each boxer alone in a box of the page (the player in the first, the opponent in the
   * second; null for none), within the box `clip` (which scrolls, say), until endShowcase(). The boxers follow
   * setPlayer() and setOpponent() at once.
   */
  showcase(boxes: (HTMLElement | null)[], clip: HTMLElement): void {
    if (this.shown === null) {
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x10142c);
      scene.add(new THREE.HemisphereLight(0xc8d4ff, 0x302020, 1.1));
      const key = new THREE.DirectionalLight(0xfff2dd, 2.2);
      key.position.set(1.5, 4, 5);
      const blue = new THREE.DirectionalLight(0x6fa8ff, 1.2);
      blue.position.set(-5, 3, -3);
      const red = new THREE.DirectionalLight(0xff5a7a, 1.2);
      red.position.set(5, 3, -3);
      scene.add(key, blue, red);
      this.shown = { scene, camera: new THREE.PerspectiveCamera(28, 1, 0.1, 50), boxes, clip, models: [null, null], from: [null, null], angles: [0.45, -0.45], heldUntil: [0, 0] };
    } else {
      this.shown.boxes = boxes;
      this.shown.clip = clip;
    }
  }

  /** Turn a boxer of the showcase by hand (by radians); it goes on turning by itself a little later. */
  turnShowcase(index: number, radians: number): void {
    if (this.shown !== null) {
      this.shown.angles[index] += radians;
      this.shown.heldUntil[index] = this.time + 2;
    }
  }

  endShowcase(): void {
    this.shown = null;
  }

  private renderShowcase(dt: number): void {
    const shown = this.shown!;
    const r = this.renderer;
    const size = r.getSize(new THREE.Vector2());
    r.setScissorTest(false);
    r.setViewport(0, 0, size.x, size.y);
    r.setClearColor(0x05060c, 1);
    r.clear();
    const canvas = r.domElement.getBoundingClientRect();
    const clip = shown.clip.getBoundingClientRect();
    [this.player, this.opponent].forEach((source, i) => {
      const box = shown.boxes[i];
      if (!box) {
        return;
      }
      // NOTE: A boxer of its own (one figure can not stand in two scenes), built again when the source changes.
      if (shown.from[i] !== source) {
        if (shown.models[i] !== null) {
          shown.scene.remove(shown.models[i]!.root);
        }
        const model = new Boxer(source.looks);
        shown.scene.add(model.root);
        shown.models[i] = model;
        shown.from[i] = source;
      }
      const model = shown.models[i]!;
      // NOTE: Slowly round and round, to show the boxer from every side (and it stays a while where a hand turned it).
      if (this.time > shown.heldUntil[i]) {
        shown.angles[i] += dt * 0.5 * (i === 0 ? 1 : -1);
      }
      model.root.rotation.y = shown.angles[i];
      model.update(dt);
      const b = box.getBoundingClientRect();
      const left = Math.max(b.left, clip.left);
      const right = Math.min(b.right, clip.right);
      const top = Math.max(b.top, clip.top);
      const bottom = Math.min(b.bottom, clip.bottom);
      if (b.width < 2 || b.height < 2 || right <= left || bottom <= top) {
        return;
      }
      // NOTE: The whole figure, from the gloves to the shoes, as big as the box allows.
      const camera = shown.camera;
      camera.aspect = b.width / b.height;
      const half = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      const distance = Math.max(1.15 / half, 0.75 / (half * camera.aspect));
      camera.position.set(0, 1.05, distance);
      camera.lookAt(0, 0.95, 0);
      camera.updateProjectionMatrix();
      r.setViewport(b.left - canvas.left, size.y - (b.bottom - canvas.top), b.width, b.height);
      r.setScissor(left - canvas.left, size.y - (bottom - canvas.top), right - left, bottom - top);
      r.setScissorTest(true);
      // NOTE: Both stand in the one scene: each box shows only its own.
      shown.models.forEach((m, j) => m !== null && (m.root.visible = j === i));
      r.render(shown.scene, camera);
      r.setScissorTest(false);
    });
    r.setViewport(0, 0, size.x, size.y);
  }

  /**
   * Keep the two moving, to be more fun to watch: they circle each other, drift about the ring and step in and
   * out, whatever the player does. Where they should be follows waves of their own; their bodies drift there all
   * the time and their feet step after them (see Boxer.stepFeet), as the boxers of motion capture. A blow closes them in to the
   * striking gap at once, so that it lands; they stand on their marks for "How to box", and stay where they are
   * at the end, before the referee.
   */
  private updateFootwork(dt: number): void {
    if (this.ceremonyOf !== null || this.player.holding || this.opponent.holding) {
      return;
    }
    const wanted = this.cameraMode === "coach" ? 0 : 1;
    this.footwork = wanted > this.footwork ? Math.min(wanted, this.footwork + dt * 0.5) : Math.max(wanted, this.footwork - dt * 2);
    // NOTE: The opponent keeps testing the player with quick feints, between the blows that count.
    this.nextFeint -= dt;
    if (this.nextFeint <= 0) {
      if ((this.cameraMode === "fight" || this.cameraMode === "menu") && this.player.idle && this.opponent.idle) {
        this.opponent.play(Math.random() < 0.6 ? "feint_left" : "feint_right");
      }
      this.nextFeint = 0.8 + Math.random() * 1.8;
    }
    const busy = this.player.busy || this.opponent.busy;
    // NOTE: A jab lands 0.17 s after it starts: close in at once, ease off slowly.
    this.engaged = busy ? 1 : Math.max(0, this.engaged - dt * 1.5);

    const t = this.time;
    // NOTE: Two sines of unrelated periods each: smooth, and it never quite repeats.
    const wave = (f1: number, f2: number, phase: number) => Math.sin(t * f1 + phase) * 0.6 + Math.sin(t * f2 + phase * 1.7) * 0.4;
    const k = this.footwork;
    const angle = k * CIRCLING * wave(0.55, 0.9, 0.4);
    this.middle.set(k * DRIFT_X * wave(0.48, 0.8, 1.3), PLATFORM, k * DRIFT_Z * wave(0.55, 0.88, 2.6));
    const gap = STRIKING_GAP + k * (1 - this.engaged) * STEP_OUT * (0.5 + 0.5 * wave(1.1, 1.73, 4.1));
    const dx = Math.cos(angle);
    const dz = Math.sin(angle);

    const sides: [Boxer, number][] = [
      [this.player, -1],
      [this.opponent, 1],
    ];
    for (const [boxer, side] of sides) {
      const goal = new THREE.Vector3(this.middle.x + (side * dx * gap) / 2, PLATFORM, this.middle.z + (side * dz * gap) / 2);
      // NOTE: A blow (or standing still) moves them at once; else the body drifts, and the feet step after it.
      const rate = busy ? 30 : this.engaged > 0 || wanted === 0 ? 14 : 5;
      boxer.root.position.lerp(goal, 1 - Math.exp(-rate * dt));
    }
    // NOTE: They turn to face each other all the time, as boxers pivot on their feet.
    const p = this.player.root.position;
    const o = this.opponent.root.position;
    const facing = Math.atan2(o.x - p.x, o.z - p.z);
    this.player.root.rotation.y = facing;
    this.opponent.root.rotation.y = facing + Math.PI;
  }

  private updateCamera(dt: number): void {
    const t = this.cameraTime;
    const eye = new THREE.Vector3();
    const look = new THREE.Vector3();
    const portrait = this.camera.aspect < 1;
    switch (this.cameraMode) {
      case "menu": {
        const a = this.time * 0.08;
        eye.set(Math.sin(a) * 7.5, PLATFORM + 2.6, Math.cos(a) * 7.5);
        look.set(this.middle.x * 0.5, PLATFORM + 1.0, this.middle.z * 0.5);
        break;
      }
      case "intro": {
        const k = Math.min(1, t / 2.2);
        const e = 1 - Math.pow(1 - k, 3);
        const a = (1 - e) * 1.6;
        // NOTE: It ends exactly where the fight camera starts.
        const r = 7.5 - (7.5 - (portrait ? 6.2 : 5.2)) * e;
        eye.set(Math.sin(a) * r - 0.7 * e, PLATFORM + 2.4 - 0.6 * e, Math.cos(a) * r);
        look.set(0.05 * e, PLATFORM + 1.25 + 0.17 * e, 0);
        break;
      }
      case "fight":
        this.viewOf("fight", this.middle, Math.sin(this.time * 0.4) * 0.15, this.zoom, eye, look);
        break;
      case "coach":
        this.viewOf("coach", this.middle, Math.sin(this.time * 0.3) * 0.1, this.zoom, eye, look);
        break;
      case "ceremony": {
        // NOTE: From the front, the three in the middle, the raised hand within the picture.
        // NOTE: In the ring; on a narrow screen it needs more room, from outside and above the ropes.
        const breathe = Math.sin(this.time * 0.3) * 0.08;
        if (portrait) {
          eye.set(breathe, PLATFORM + 2.4, 5.1);
          look.set(0, PLATFORM + 1.0, CEREMONY_Z);
        } else {
          eye.set(breathe, PLATFORM + 1.4, 2.6);
          look.set(0, PLATFORM + 1.15, CEREMONY_Z);
        }
        break;
      }
    }
    this.zoom = Math.max(0, this.zoom - dt * 1.5);
    if (this.shake > 0) {
      this.shake = Math.max(0, this.shake - dt * 2.5);
      const k = this.shake * this.shake * 0.08;
      eye.add(new THREE.Vector3((Math.random() - 0.5) * k, (Math.random() - 0.5) * k, (Math.random() - 0.5) * k));
    }
    const follow = this.cameraMode === "fight" ? 1 - Math.pow(0.02, dt) : 1 - Math.pow(0.1, dt);
    if (this.camera.position.lengthSq() === 0) {
      this.camera.position.copy(eye);
    }
    this.camera.position.lerp(eye, this.cameraMode === "intro" ? 1 : follow);
    this.focus.lerp(look, this.cameraMode === "intro" ? 1 : follow);
    this.camera.lookAt(this.focus);
  }
}

let glow: THREE.Texture | null = null;

function glowTexture(): THREE.Texture {
  if (glow === null) {
    glow = canvasTexture(64, 64, (g) => {
      const gradient = g.createRadialGradient(32, 32, 0, 32, 32, 32);
      gradient.addColorStop(0, "rgba(255,255,255,1)");
      gradient.addColorStop(0.3, "rgba(255,255,255,0.6)");
      gradient.addColorStop(1, "rgba(255,255,255,0)");
      g.fillStyle = gradient;
      g.fillRect(0, 0, 64, 64);
    });
  }
  return glow;
}
