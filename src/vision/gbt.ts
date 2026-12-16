// Evaluate a multi-class XGBoost model (multi:softprob) as XGBoost saves it as
// JSON, without XGBoost: each tree adds its leaf to the
// margin of its class; a node goes left if the feature is less than its split
// condition, and to its default side if the feature is missing (NaN). The
// probabilities are the softmax of the margins. The trees are flattened into
// typed arrays, so a prediction allocates nothing.

interface XgbTree {
  left_children: number[];
  right_children: number[];
  split_indices: number[];
  split_conditions: number[];
  default_left: number[];
}

interface XgbJson {
  learner: {
    learner_model_param: { num_class: string; num_feature: string; base_score: string };
    gradient_booster: { model: { tree_info: number[]; trees: XgbTree[] } };
  };
}

export class GradientBoostedTrees {
  readonly classCount: number;
  readonly featureCount: number;

  private readonly baseScores: Float32Array;
  private readonly left: Int32Array;
  private readonly right: Int32Array;
  private readonly feature: Int32Array;
  private readonly value: Float32Array;
  private readonly defaultLeft: Uint8Array;
  private readonly roots: Int32Array;
  private readonly treeClass: Int32Array;
  private readonly margins: Float64Array;

  private constructor(
    classCount: number,
    featureCount: number,
    baseScores: Float32Array,
    nodes: { left: Int32Array; right: Int32Array; feature: Int32Array; value: Float32Array; defaultLeft: Uint8Array },
    roots: Int32Array,
    treeClass: Int32Array,
  ) {
    this.classCount = classCount;
    this.featureCount = featureCount;
    this.baseScores = baseScores;
    this.left = nodes.left;
    this.right = nodes.right;
    this.feature = nodes.feature;
    this.value = nodes.value;
    this.defaultLeft = nodes.defaultLeft;
    this.roots = roots;
    this.treeClass = treeClass;
    this.margins = new Float64Array(classCount);
  }

  static fromJson(json: string | XgbJson): GradientBoostedTrees {
    const document: XgbJson = typeof json === "string" ? JSON.parse(json) : json;
    const parameters = document.learner.learner_model_param;
    const classes = parseInt(parameters.num_class, 10);
    const features = parseInt(parameters.num_feature, 10);
    if (!(classes >= 2)) {
      throw new Error(`Expected a multi-class model, but got ${classes} class(es).`);
    }
    const baseScores = parseBaseScores(parameters.base_score, classes);
    const model = document.learner.gradient_booster.model;

    let total = 0;
    for (const tree of model.trees) {
      total += tree.left_children.length;
    }
    const left = new Int32Array(total);
    const right = new Int32Array(total);
    const feature = new Int32Array(total);
    const value = new Float32Array(total);
    const defaultLeft = new Uint8Array(total);
    const roots = new Int32Array(model.trees.length);

    let offset = 0;
    model.trees.forEach((tree, t) => {
      roots[t] = offset;
      const count = tree.left_children.length;
      for (let i = 0; i < count; i++) {
        const l = tree.left_children[i];
        const r = tree.right_children[i];
        left[offset + i] = l < 0 ? -1 : offset + l;
        right[offset + i] = r < 0 ? -1 : offset + r;
        feature[offset + i] = tree.split_indices[i];
        value[offset + i] = tree.split_conditions[i];
        defaultLeft[offset + i] = tree.default_left[i] !== 0 ? 1 : 0;
      }
      offset += count;
    });

    if (roots.length !== model.tree_info.length) {
      throw new Error(`Expected as many tree infos as trees, but got ${model.tree_info.length} and ${roots.length}.`);
    }
    return new GradientBoostedTrees(
      classes,
      features,
      baseScores,
      { left, right, feature, value, defaultLeft },
      roots,
      Int32Array.from(model.tree_info),
    );
  }

  /** Predict the probability of each class into `probabilities`. */
  predict(features: Float32Array, probabilities: Float32Array): void {
    if (features.length < this.featureCount) {
      throw new Error(`Expected ${this.featureCount} features, but got ${features.length}.`);
    }
    const m = this.margins;
    for (let c = 0; c < this.classCount; c++) {
      m[c] = this.baseScores[c];
    }
    const { left, right, feature, value, defaultLeft, roots, treeClass } = this;
    for (let tree = 0; tree < roots.length; tree++) {
      let node = roots[tree];
      while (left[node] >= 0) {
        const x = features[feature[node]];
        const goLeft = Number.isNaN(x) ? defaultLeft[node] === 1 : x < value[node];
        node = goLeft ? left[node] : right[node];
      }
      m[treeClass[tree]] += value[node];
    }
    let max = Number.NEGATIVE_INFINITY;
    for (let c = 0; c < this.classCount; c++) {
      max = Math.max(max, m[c]);
    }
    let sum = 0;
    for (let c = 0; c < this.classCount; c++) {
      m[c] = Math.exp(m[c] - max);
      sum += m[c];
    }
    for (let c = 0; c < this.classCount; c++) {
      probabilities[c] = m[c] / sum;
    }
  }
}

function parseBaseScores(text: string, classes: number): Float32Array {
  const scores = new Float32Array(classes);
  const trimmed = text.trim();
  if (trimmed.startsWith("[")) {
    const parts = trimmed.replace(/^\[|\]$/g, "").split(",");
    if (parts.length !== classes) {
      throw new Error(`Expected ${classes} base scores, but got ${parts.length}: ${text}`);
    }
    parts.forEach((part, i) => (scores[i] = parseFloat(part)));
  } else {
    scores.fill(parseFloat(trimmed));
  }
  return scores;
}
