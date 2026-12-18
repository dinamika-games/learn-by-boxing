// Find the moves of the player from their poses, with the XGBoost model
// trained on labelled recordings.
//
// The classes form groups: the strikes of one side (straight, hook, uppercut,
// kick of the left, say) are one group, every other move a group of its own. A
// group triggers when the probability of one of its classes rises over
// onThreshold. A strike then decides within decisionTime (or as soon as all its
// classes fell under offThreshold) on the class of the most probability over
// the movement: a hook starts like a straight, so the straight would else fire
// first. A group triggers again only after it fell quiet and the refractory
// time passed.
//
// The game uses only the punches, not the kicks, the ducks, the jumps and the
// cover which the model also knows: setAllowed narrows the moves to those of
// the level. A strike of a side then triggers on the sum of the probabilities
// of all its classes (a punch which the model holds half for a kick still
// counts), and decides only among the allowed; the other groups stay silent.

import { GradientBoostedTrees } from "./gbt";
import { type FeatureSpec, MoveFeatures } from "./moveFeatures";

export interface MoveDescription {
  classes: string[];
  offsets: number[];
  /** The features (see moveFeatures.ts); without, the positions at the offsets, as the first models. */
  features?: FeatureSpec;
  format: string;
  model: string;
}

export interface ClassifiedMove {
  time: number;
  /** The class, e.g., "hook_left" (the player's own left hand). */
  name: string;
  probability: number;
}

const NONE = "none";
const COVER = "cover";
const STRIKES = ["straight", "hook", "uppercut", "kick"];

const enum Phase {
  Idle,
  Deciding,
  Waiting,
}

interface Group {
  members: number[];
  decides: boolean;
  phase: Phase;
  triggeredAt: number;
  firedAt: number;
  sums: Float64Array;
  peaks: Float64Array;
  /** Whether each member may fire (see setAllowed). */
  allowed: boolean[];
}

export class MoveClassifier {
  onThreshold = 0.5;
  offThreshold = 0.3;
  refractory = 0.3;
  decisionTime = 0.2;

  readonly features: MoveFeatures;
  readonly probabilities: Float32Array;
  covering = false;

  private readonly featureValues: Float32Array;
  private readonly groups: Group[];
  private readonly cover: number;

  constructor(
    readonly classes: readonly string[],
    private readonly spec: FeatureSpec | readonly number[],
    private readonly model: GradientBoostedTrees,
  ) {
    if (model.classCount !== classes.length) {
      throw new Error(`The model gives ${model.classCount} classes, but the description lists ${classes.length}.`);
    }
    this.features = new MoveFeatures(spec);
    if (model.featureCount !== this.features.count) {
      throw new Error(`The model reads ${model.featureCount} features, but the game computes ${this.features.count}.`);
    }
    this.featureValues = new Float32Array(this.features.count);
    this.probabilities = new Float32Array(classes.length);
    this.cover = classes.indexOf(COVER);

    const byKey = new Map<string, number[]>();
    classes.forEach((name, c) => {
      if (name === NONE || name === COVER) {
        return;
      }
      let key = name;
      for (const strike of STRIKES) {
        for (const side of ["left", "right"]) {
          if (name === `${strike}_${side}`) {
            key = `strike_${side}`;
          }
        }
      }
      const members = byKey.get(key) ?? [];
      members.push(c);
      byKey.set(key, members);
    });
    this.groups = [...byKey.values()].map((members) => ({
      members,
      decides: members.length > 1,
      phase: Phase.Idle,
      triggeredAt: 0,
      firedAt: Number.NEGATIVE_INFINITY,
      sums: new Float64Array(members.length),
      peaks: new Float64Array(members.length),
      allowed: members.map(() => true),
    }));
  }

  static fromDescription(description: MoveDescription, modelJson: string | object): MoveClassifier {
    if (description.format !== "xgboost") {
      throw new Error(`Only the XGBoost move models run in the browser, but got: ${description.format}`);
    }
    return new MoveClassifier(description.classes, description.features ?? description.offsets, GradientBoostedTrees.fromJson(modelJson as string));
  }

  /** A classifier of the same model with a state of its own, for a second player (the trees are shared). */
  twin(): MoveClassifier {
    return new MoveClassifier(this.classes, this.spec, this.model);
  }

  /** Let only these moves fire (e.g., the punches of the level), or all of them again with null. */
  setAllowed(names: readonly string[] | null): void {
    this.narrowed = names !== null;
    for (const group of this.groups) {
      group.allowed = group.members.map((c) => names === null || names.includes(this.classes[c]));
    }
  }

  private narrowed = false;

  reset(): void {
    this.features.reset();
    for (const group of this.groups) {
      group.phase = Phase.Idle;
      group.firedAt = Number.NEGATIVE_INFINITY;
    }
    this.probabilities.fill(0);
    this.covering = false;
  }

  /** Observe the pose (17 key points as x, y, score, in pixels) at the time t; give the moves which fire now. */
  observe(t: number, pose: ArrayLike<number>): ClassifiedMove[] {
    const fired: ClassifiedMove[] = [];
    this.features.observe(t, pose);
    if (!this.features.compute(this.featureValues)) {
      return fired;
    }
    this.model.predict(this.featureValues, this.probabilities);
    this.decide(t, this.probabilities, fired);
    return fired;
  }

  decide(t: number, probabilities: ArrayLike<number>, fired: ClassifiedMove[]): void {
    for (const group of this.groups) {
      if (this.narrowed && !group.allowed.includes(true)) {
        continue;
      }
      let highest = 0;
      for (const c of group.members) {
        // NOTE: Narrowed, a strike triggers on the probability of all the strikes of its side together.
        highest = this.narrowed && group.decides ? highest + probabilities[c] : Math.max(highest, probabilities[c]);
      }
      const quiet = highest < this.offThreshold;
      switch (group.phase) {
        case Phase.Idle:
          if (highest >= this.onThreshold && t - group.firedAt >= this.refractory) {
            group.phase = Phase.Deciding;
            group.triggeredAt = t;
            group.sums.fill(0);
            group.peaks.fill(0);
            accumulate(group, probabilities);
            if (!group.decides) {
              this.fire(group, t, fired);
            }
          }
          break;
        case Phase.Deciding:
          if (!quiet) {
            accumulate(group, probabilities);
          }
          if (quiet || t - group.triggeredAt >= this.decisionTime) {
            this.fire(group, t, fired);
          }
          break;
        case Phase.Waiting:
          break;
      }
      if (group.phase === Phase.Waiting && quiet) {
        group.phase = Phase.Idle;
      }
    }
    if (this.cover >= 0) {
      const p = probabilities[this.cover];
      this.covering = this.covering ? p >= this.offThreshold : p >= this.onThreshold;
    }
  }

  private fire(group: Group, t: number, fired: ClassifiedMove[]): void {
    let best = -1;
    for (let i = 0; i < group.members.length; i++) {
      if (group.allowed[i] && (best < 0 || group.sums[i] > group.sums[best])) {
        best = i;
      }
    }
    fired.push({ time: t, name: this.classes[group.members[best]], probability: group.peaks[best] });
    group.firedAt = t;
    group.phase = Phase.Waiting;
  }
}

function accumulate(group: Group, probabilities: ArrayLike<number>): void {
  for (let i = 0; i < group.members.length; i++) {
    const p = probabilities[group.members[i]];
    group.sums[i] += p;
    group.peaks[i] = Math.max(group.peaks[i], p);
  }
}
