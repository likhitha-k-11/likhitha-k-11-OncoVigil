import fs from 'node:fs';
import path from 'node:path';

interface FeatureMeta {
  name: string;
  label: string;
  group: 'mean' | 'se' | 'worst';
  unit: string;
  description: string;
  min_valid: number;
  max_valid: number;
}

const FEATURE_SPECS: FeatureMeta[] = [
  { name: 'radius_mean', label: 'Radius (Mean)', group: 'mean', unit: 'µm', description: 'Mean distance from center to points on the nuclear perimeter.', min_valid: 0.1, max_valid: 100.0 },
  { name: 'texture_mean', label: 'Texture (Mean)', group: 'mean', unit: 'gray-scale SD', description: 'Standard deviation of gray-scale intensity values inside the nucleus.', min_valid: 0.1, max_valid: 100.0 },
  { name: 'perimeter_mean', label: 'Perimeter (Mean)', group: 'mean', unit: 'µm', description: 'Mean nuclear boundary perimeter length across sampled cells.', min_valid: 1.0, max_valid: 500.0 },
  { name: 'area_mean', label: 'Area (Mean)', group: 'mean', unit: 'µm²', description: 'Mean cross-sectional area of cell nuclei in the fine-needle aspirate.', min_valid: 10.0, max_valid: 6000.0 },
  { name: 'smoothness_mean', label: 'Smoothness (Mean)', group: 'mean', unit: 'ratio', description: 'Mean local variation in radial lengths along the nuclear contour.', min_valid: 0.001, max_valid: 1.0 },
  { name: 'compactness_mean', label: 'Compactness (Mean)', group: 'mean', unit: 'ratio', description: 'Mean (perimeter² / area − 1.0) measuring nuclear shape irregularity.', min_valid: 0.001, max_valid: 2.0 },
  { name: 'concavity_mean', label: 'Concavity (Mean)', group: 'mean', unit: 'ratio', description: 'Mean severity of concave portions of the nuclear contour.', min_valid: 0.0, max_valid: 2.0 },
  { name: 'concave_points_mean', label: 'Concave Points (Mean)', group: 'mean', unit: 'ratio', description: 'Mean number of concave indentations on the nuclear contour.', min_valid: 0.0, max_valid: 1.0 },
  { name: 'symmetry_mean', label: 'Symmetry (Mean)', group: 'mean', unit: 'ratio', description: 'Mean bilateral symmetry of the cell nucleus.', min_valid: 0.01, max_valid: 1.0 },
  { name: 'fractal_dimension_mean', label: 'Fractal Dimension (Mean)', group: 'mean', unit: 'index', description: 'Mean coastline approximation − 1 measuring boundary complexity.', min_valid: 0.01, max_valid: 1.0 },

  { name: 'radius_se', label: 'Radius (SE)', group: 'se', unit: 'µm', description: 'Standard error of radial distances across sampled nuclei.', min_valid: 0.001, max_valid: 20.0 },
  { name: 'texture_se', label: 'Texture (SE)', group: 'se', unit: 'gray-scale SD', description: 'Standard error of gray-scale texture across sampled nuclei.', min_valid: 0.001, max_valid: 20.0 },
  { name: 'perimeter_se', label: 'Perimeter (SE)', group: 'se', unit: 'µm', description: 'Standard error of nuclear perimeter measurements.', min_valid: 0.01, max_valid: 100.0 },
  { name: 'area_se', label: 'Area (SE)', group: 'se', unit: 'µm²', description: 'Standard error of nuclear cross-sectional area.', min_valid: 0.1, max_valid: 1500.0 },
  { name: 'smoothness_se', label: 'Smoothness (SE)', group: 'se', unit: 'ratio', description: 'Standard error of local radial smoothness variations.', min_valid: 0.0001, max_valid: 0.5 },
  { name: 'compactness_se', label: 'Compactness (SE)', group: 'se', unit: 'ratio', description: 'Standard error of nuclear compactness index.', min_valid: 0.0001, max_valid: 1.0 },
  { name: 'concavity_se', label: 'Concavity (SE)', group: 'se', unit: 'ratio', description: 'Standard error of nuclear contour concavity.', min_valid: 0.0, max_valid: 1.0 },
  { name: 'concave_points_se', label: 'Concave Points (SE)', group: 'se', unit: 'ratio', description: 'Standard error of concave contour point count.', min_valid: 0.0, max_valid: 0.5 },
  { name: 'symmetry_se', label: 'Symmetry (SE)', group: 'se', unit: 'ratio', description: 'Standard error of nuclear symmetry measurements.', min_valid: 0.0001, max_valid: 0.5 },
  { name: 'fractal_dimension_se', label: 'Fractal Dimension (SE)', group: 'se', unit: 'index', description: 'Standard error of boundary fractal dimension.', min_valid: 0.0001, max_valid: 0.5 },

  { name: 'radius_worst', label: 'Radius (Worst)', group: 'worst', unit: 'µm', description: 'Mean of the three largest nuclear radius measurements.', min_valid: 0.1, max_valid: 150.0 },
  { name: 'texture_worst', label: 'Texture (Worst)', group: 'worst', unit: 'gray-scale SD', description: 'Mean of the three largest nuclear gray-scale texture values.', min_valid: 0.1, max_valid: 150.0 },
  { name: 'perimeter_worst', label: 'Perimeter (Worst)', group: 'worst', unit: 'µm', description: 'Mean of the three largest nuclear perimeter measurements.', min_valid: 1.0, max_valid: 800.0 },
  { name: 'area_worst', label: 'Area (Worst)', group: 'worst', unit: 'µm²', description: 'Mean of the three largest nuclear area measurements.', min_valid: 10.0, max_valid: 10000.0 },
  { name: 'smoothness_worst', label: 'Smoothness (Worst)', group: 'worst', unit: 'ratio', description: 'Mean of the three largest smoothness variation values.', min_valid: 0.001, max_valid: 1.0 },
  { name: 'compactness_worst', label: 'Compactness (Worst)', group: 'worst', unit: 'ratio', description: 'Mean of the three largest nuclear compactness values.', min_valid: 0.001, max_valid: 3.0 },
  { name: 'concavity_worst', label: 'Concavity (Worst)', group: 'worst', unit: 'ratio', description: 'Mean of the three largest nuclear concavity values.', min_valid: 0.0, max_valid: 3.0 },
  { name: 'concave_points_worst', label: 'Concave Points (Worst)', group: 'worst', unit: 'ratio', description: 'Mean of the three largest concave contour point counts.', min_valid: 0.0, max_valid: 1.0 },
  { name: 'symmetry_worst', label: 'Symmetry (Worst)', group: 'worst', unit: 'ratio', description: 'Mean of the three largest nuclear symmetry values.', min_valid: 0.01, max_valid: 1.5 },
  { name: 'fractal_dimension_worst', label: 'Fractal Dimension (Worst)', group: 'worst', unit: 'index', description: 'Mean of the three largest boundary fractal dimension values.', min_valid: 0.01, max_valid: 1.0 },
];

const FEATURE_SPEC_MAP = new Map<string, FeatureMeta>(FEATURE_SPECS.map((f) => [f.name, f]));

interface XgbTree {
  left_children: number[];
  right_children: number[];
  split_indices: number[];
  split_conditions: number[];
  base_weights: number[];
  sum_hessian: number[];
}

interface XgbBoosterJson {
  learner: {
    learner_model_param: {
      base_score: string;
    };
    gradient_booster: {
      model: {
        trees: XgbTree[];
      };
    };
  };
}

interface RuntimeBundle {
  model_version: string;
  trained_at: string;
  random_seed: number;
  recall_target: number;
  canonical_features: string[];
  selected_features: string[];
  selected_indices: number[];
  calibrator: {
    scores_benign: number[];
    scores_malignant: number[];
    alpha_benign: number;
    alpha_malignant: number;
    threshold: number;
  };
  leaf_index: {
    ref_leaves: number[][];
    ref_ids: string[];
    ref_labels: number[];
    ref_probs: number[];
    ref_X_selected: number[][];
    selected_features: string[];
  };
}

interface PathElem {
  featureIndex: number;
  zeroFraction: number;
  oneFraction: number;
  pweight: number;
}

function sigmoid(z: number): number {
  const clipped = Math.min(30, Math.max(-30, z));
  return 1 / (1 + Math.exp(-clipped));
}

function parseBaseMargin(baseScoreRaw: string): number {
  const cleaned = baseScoreRaw.replace(/[\[\]]/g, '').trim();
  const val = Number(cleaned);
  return Number.isFinite(val) ? val : 0.5;
}

function extendPath(
  pathArr: PathElem[],
  uniqueDepth: number,
  zeroFraction: number,
  oneFraction: number,
  featureIndex: number,
): PathElem[] {
  const next: PathElem[] = pathArr.map((p) => ({ ...p }));
  next[uniqueDepth] = {
    featureIndex,
    zeroFraction,
    oneFraction,
    pweight: uniqueDepth === 0 ? 1 : 0,
  };
  for (let i = uniqueDepth - 1; i >= 0; i -= 1) {
    next[i + 1].pweight += (oneFraction * next[i].pweight * (i + 1)) / (uniqueDepth + 1);
    next[i].pweight = (zeroFraction * next[i].pweight * (uniqueDepth - i)) / (uniqueDepth + 1);
  }
  return next;
}

function unwindPath(pathArr: PathElem[], uniqueDepth: number, pathIndex: number): PathElem[] {
  const next: PathElem[] = pathArr.map((p) => ({ ...p }));
  const oneFraction = next[pathIndex].oneFraction;
  const zeroFraction = next[pathIndex].zeroFraction;
  let nextOnePortion = next[uniqueDepth].pweight;

  for (let i = uniqueDepth - 1; i >= 0; i -= 1) {
    if (oneFraction !== 0) {
      const tmp = next[i].pweight;
      next[i].pweight = (nextOnePortion * (uniqueDepth + 1)) / ((i + 1) * oneFraction);
      nextOnePortion = tmp - (next[i].pweight * zeroFraction * (uniqueDepth - i)) / (uniqueDepth + 1);
    } else {
      next[i].pweight = (next[i].pweight * (uniqueDepth + 1)) / (zeroFraction * (uniqueDepth - i));
    }
  }

  for (let i = pathIndex; i < uniqueDepth; i += 1) {
    next[i].featureIndex = next[i + 1].featureIndex;
    next[i].zeroFraction = next[i + 1].zeroFraction;
    next[i].oneFraction = next[i + 1].oneFraction;
  }
  return next;
}

function unwoundPathSum(pathArr: PathElem[], uniqueDepth: number, pathIndex: number): number {
  const oneFraction = pathArr[pathIndex].oneFraction;
  const zeroFraction = pathArr[pathIndex].zeroFraction;
  let nextOnePortion = pathArr[uniqueDepth].pweight;
  let total = 0;

  for (let i = uniqueDepth - 1; i >= 0; i -= 1) {
    if (oneFraction !== 0) {
      const tmp = (nextOnePortion * (uniqueDepth + 1)) / ((i + 1) * oneFraction);
      total += tmp;
      nextOnePortion = pathArr[i].pweight - (tmp * zeroFraction * (uniqueDepth - i)) / (uniqueDepth + 1);
    } else {
      total += (pathArr[i].pweight / zeroFraction) / ((uniqueDepth - i) / (uniqueDepth + 1));
    }
  }
  return total;
}

function treeShapOneTree(
  tree: XgbTree,
  x: number[],
  phi: number[],
): number {
  const maxDepth = 32;
  const initPath: PathElem[] = Array.from({ length: maxDepth }, () => ({
    featureIndex: -1,
    zeroFraction: 0,
    oneFraction: 0,
    pweight: 0,
  }));

  function recurse(
    nodeIdx: number,
    uniqueDepth: number,
    parentUniquePath: PathElem[],
    parentZeroFraction: number,
    parentOneFraction: number,
    parentFeatureIndex: number,
  ): void {
    const uniquePath = extendPath(
      parentUniquePath,
      uniqueDepth,
      parentZeroFraction,
      parentOneFraction,
      parentFeatureIndex,
    );

    const leftIdx = tree.left_children[nodeIdx];
    const rightIdx = tree.right_children[nodeIdx];

    if (leftIdx === -1 || rightIdx === -1) {
      const leafVal = tree.base_weights[nodeIdx];
      for (let i = 1; i <= uniqueDepth; i += 1) {
        const w = unwoundPathSum(uniquePath, uniqueDepth, i);
        const elem = uniquePath[i];
        phi[elem.featureIndex] += w * (elem.oneFraction - elem.zeroFraction) * leafVal;
      }
      return;
    }

    const splitFeat = tree.split_indices[nodeIdx];
    const threshold = tree.split_conditions[nodeIdx];
    // XGBoost numeric split: left if x < threshold, right if x >= threshold
    const hotChild = x[splitFeat] < threshold ? leftIdx : rightIdx;
    const coldChild = hotChild === leftIdx ? rightIdx : leftIdx;

    const totalCover = Math.max(tree.sum_hessian[nodeIdx] || 0, 1e-12);
    const hotCover = Math.max(tree.sum_hessian[hotChild] || 0, 0);
    const coldCover = Math.max(tree.sum_hessian[coldChild] || 0, 0);
    const hotZeroFraction = hotCover / totalCover;
    const coldZeroFraction = coldCover / totalCover;

    let incomingZeroFraction = 1;
    let incomingOneFraction = 1;
    let pathIndex = 0;
    let newDepth = uniqueDepth;

    for (let i = 1; i <= uniqueDepth; i += 1) {
      if (uniquePath[i].featureIndex === splitFeat) {
        pathIndex = i;
        break;
      }
    }

    let cleanPath = uniquePath;
    if (pathIndex > 0) {
      incomingZeroFraction = uniquePath[pathIndex].zeroFraction;
      incomingOneFraction = uniquePath[pathIndex].oneFraction;
      cleanPath = unwindPath(uniquePath, uniqueDepth, pathIndex);
      newDepth -= 1;
    }

    recurse(
      hotChild,
      newDepth + 1,
      cleanPath,
      hotZeroFraction * incomingZeroFraction,
      incomingOneFraction,
      splitFeat,
    );
    recurse(
      coldChild,
      newDepth + 1,
      cleanPath,
      coldZeroFraction * incomingZeroFraction,
      0,
      splitFeat,
    );
  }

  recurse(0, 0, initPath, 1, 1, -1);

  // Expected tree value from cover-weighted leaf averages
  function expectedValue(nodeIdx: number): number {
    const leftIdx = tree.left_children[nodeIdx];
    const rightIdx = tree.right_children[nodeIdx];
    if (leftIdx === -1 || rightIdx === -1) {
      return tree.base_weights[nodeIdx];
    }
    const total = Math.max((tree.sum_hessian[leftIdx] || 0) + (tree.sum_hessian[rightIdx] || 0), 1e-12);
    return (
      ((tree.sum_hessian[leftIdx] || 0) / total) * expectedValue(leftIdx) +
      ((tree.sum_hessian[rightIdx] || 0) / total) * expectedValue(rightIdx)
    );
  }

  return expectedValue(0);
}

class OncoVigilNodeRuntime {
  private loaded = false;
  private loadError: string | null = null;
  private booster: XgbBoosterJson | null = null;
  private bundle: RuntimeBundle | null = null;
  private metricsReport: Record<string, unknown> | null = null;
  private datasetInsights: Record<string, unknown> | null = null;
  private explainability: Record<string, unknown> | null = null;

  constructor() {
    this.reload();
  }

  reload(): void {
    const artifactsDir = path.resolve(process.cwd(), 'artifacts');
    const required = [
      'race_xgb_booster.json',
      'runtime_bundle.json',
      'metrics_report.json',
      'dataset_insights.json',
      'explainability.json',
    ];
    const missing = required.filter((name) => !fs.existsSync(path.join(artifactsDir, name)));
    if (missing.length > 0) {
      this.loaded = false;
      this.loadError = `Missing trained model artifacts: ${missing.join(', ')}. Run 'npm run train' to generate artifacts.`;
      return;
    }

    try {
      this.booster = JSON.parse(
        fs.readFileSync(path.join(artifactsDir, 'race_xgb_booster.json'), 'utf-8'),
      ) as XgbBoosterJson;
      this.bundle = JSON.parse(
        fs.readFileSync(path.join(artifactsDir, 'runtime_bundle.json'), 'utf-8'),
      ) as RuntimeBundle;
      this.metricsReport = JSON.parse(
        fs.readFileSync(path.join(artifactsDir, 'metrics_report.json'), 'utf-8'),
      ) as Record<string, unknown>;
      this.datasetInsights = JSON.parse(
        fs.readFileSync(path.join(artifactsDir, 'dataset_insights.json'), 'utf-8'),
      ) as Record<string, unknown>;
      this.explainability = JSON.parse(
        fs.readFileSync(path.join(artifactsDir, 'explainability.json'), 'utf-8'),
      ) as Record<string, unknown>;
      this.loaded = true;
      this.loadError = null;
    } catch (err) {
      this.loaded = false;
      this.loadError = err instanceof Error ? err.message : 'Failed to load artifact files';
    }
  }

  private validatePayload(body: unknown): { ok: true; features: Record<string, number> } | { ok: false; detail: string } {
    if (!body || typeof body !== 'object') {
      return { ok: false, detail: 'Request body must be a JSON object.' };
    }
    const rawObj = body as Record<string, unknown>;
    const merged: Record<string, unknown> = {};
    if (rawObj.features && typeof rawObj.features === 'object') {
      Object.assign(merged, rawObj.features as Record<string, unknown>);
    }
    for (const spec of FEATURE_SPECS) {
      if (rawObj[spec.name] !== undefined && rawObj[spec.name] !== null) {
        merged[spec.name] = rawObj[spec.name];
      }
    }

    const errors: string[] = [];
    const validated: Record<string, number> = {};
    for (const spec of FEATURE_SPECS) {
      const val = merged[spec.name];
      if (val === undefined || val === null || val === '') {
        errors.push(`Missing required feature '${spec.name}'.`);
        continue;
      }
      const num = Number(val);
      if (!Number.isFinite(num)) {
        errors.push(`Feature '${spec.name}' must be a finite number.`);
        continue;
      }
      if (num < spec.min_valid || num > spec.max_valid) {
        errors.push(
          `Feature '${spec.name}'=${num} is outside valid physiological bounds [${spec.min_valid}, ${spec.max_valid}] ${spec.unit}.`,
        );
        continue;
      }
      validated[spec.name] = num;
    }

    if (errors.length > 0) {
      return { ok: false, detail: errors.slice(0, 6).join(' | ') };
    }
    return { ok: true, features: validated };
  }

  private runInference(featureMap: Record<string, number>) {
    if (!this.loaded || !this.booster || !this.bundle) {
      throw new Error(this.loadError ?? 'Model artifacts not loaded');
    }

    const fullVec = FEATURE_SPECS.map((s) => featureMap[s.name]);
    const xSel = this.bundle.selected_indices.map((idx) => fullVec[idx]);
    const trees = this.booster.learner.gradient_booster.model.trees;
    const baseOffset = parseBaseMargin(this.booster.learner.learner_model_param.base_score);

    let rawMargin = baseOffset;
    const qLeaves: number[] = [];
    const phi = new Array<number>(xSel.length).fill(0);
    let expectedSum = baseOffset;

    for (const tree of trees) {
      let nodeIdx = 0;
      while (tree.left_children[nodeIdx] !== -1 && tree.right_children[nodeIdx] !== -1) {
        const featIdx = tree.split_indices[nodeIdx];
        const cond = tree.split_conditions[nodeIdx];
        nodeIdx = xSel[featIdx] < cond ? tree.left_children[nodeIdx] : tree.right_children[nodeIdx];
      }
      rawMargin += tree.base_weights[nodeIdx];
      qLeaves.push(nodeIdx);
      expectedSum += treeShapOneTree(tree, xSel, phi);
    }

    const pMal = sigmoid(rawMargin);
    const cal = this.bundle.calibrator;
    const n0 = cal.scores_benign.length;
    const n1 = cal.scores_malignant.length;
    const cnt0 = cal.scores_benign.filter((s) => s >= pMal).length;
    const cnt1 = cal.scores_malignant.filter((s) => s >= 1 - pMal).length;
    const pValBenign = (cnt0 + 1) / (n0 + 1);
    const pValMalignant = (cnt1 + 1) / (n1 + 1);

    const conformalSet: string[] = [];
    if (pValBenign > cal.alpha_benign) conformalSet.push('Benign');
    if (pValMalignant > cal.alpha_malignant) conformalSet.push('Malignant');

    let decision = 'UNCERTAIN — REFER FOR REVIEW';
    let abstained = true;
    let reason =
      'Both Benign and Malignant remain plausible at the calibrated conformal significance level; abstaining for specialist review.';
    if (conformalSet.length === 1 && conformalSet[0] === 'Benign') {
      decision = 'BENIGN';
      abstained = false;
      reason = 'Singleton Benign conformal set within Mondrian significance bound.';
    } else if (conformalSet.length === 1 && conformalSet[0] === 'Malignant') {
      decision = 'MALIGNANT';
      abstained = false;
      reason = 'Singleton Malignant conformal set within Mondrian significance bound.';
    } else if (conformalSet.length === 0) {
      reason =
        'Empty conformal prediction set (borderline / out-of-distribution nonconformity profile); abstaining for specialist review.';
    }

    // Leaf-proximity top 5
    const li = this.bundle.leaf_index;
    const proximities = li.ref_leaves.map((row, idx) => {
      let matches = 0;
      for (let t = 0; t < qLeaves.length; t += 1) {
        if (row[t] === qLeaves[t]) matches += 1;
      }
      return { idx, sim: matches / qLeaves.length };
    });
    proximities.sort((a, b) => b.sim - a.sim);
    const similarCases = proximities.slice(0, 5).map(({ idx, sim }) => {
      const refX = li.ref_X_selected[idx];
      const diffs = refX
        .map((v, fi) => ({
          fi,
          diff: Math.abs(v - xSel[fi]) / (Math.abs(v) + 1e-6),
        }))
        .sort((a, b) => a.diff - b.diff)
        .slice(0, 3);
      return {
        case_id: li.ref_ids[idx],
        true_label: li.ref_labels[idx] === 1 ? 'Malignant' : 'Benign',
        leaf_similarity: sim,
        model_probability: li.ref_probs[idx],
        matching_features: diffs.map(({ fi }) => ({
          feature: li.selected_features[fi],
          query_value: xSel[fi],
          case_value: refX[fi],
        })),
      };
    });

    const baseProb = sigmoid(expectedSum);
    const totalPhi = phi.reduce((acc, v) => acc + v, 0);
    const deltaProb = pMal - baseProb;
    const contributions = this.bundle.selected_features
      .map((feat, i) => {
        const sMargin = phi[i];
        const sProb = Math.abs(totalPhi) > 1e-9 ? deltaProb * (sMargin / totalPhi) : 0;
        return {
          feature: feat,
          feature_value: xSel[i],
          shap_margin: sMargin,
          shap_probability: sProb,
          direction: sMargin >= 0 ? 'malignant' : 'benign',
          abs_shap: Math.abs(sMargin),
        };
      })
      .sort((a, b) => b.abs_shap - a.abs_shap);

    return {
      predicted_class: decision,
      malignant_probability: pMal,
      benign_probability: 1 - pMal,
      threshold: cal.threshold,
      conformal_set: conformalSet,
      abstained,
      abstention_reason: reason,
      p_value_benign: pValBenign,
      p_value_malignant: pValMalignant,
      alpha_benign: cal.alpha_benign,
      alpha_malignant: cal.alpha_malignant,
      model_version: this.bundle.model_version,
      trained_at: this.bundle.trained_at,
      selected_features: this.bundle.selected_features,
      similar_cases: similarCases,
      shap: {
        base_margin: expectedSum,
        raw_margin: rawMargin,
        base_probability: baseProb,
        predicted_probability: pMal,
        contributions,
        pushing_malignant: contributions.filter((c) => c.shap_margin > 0),
        pushing_benign: contributions.filter((c) => c.shap_margin < 0),
      },
      disclaimer:
        'Experimental research tool only. Not a medical diagnostic device. Results must not be used for clinical decisions.',
    };
  }

  handleRequest(method: string, routePath: string, body: unknown): { status: number; data: unknown } {
    const cleanPath = routePath.split('?')[0];

    if (method === 'GET' && cleanPath === '/health') {
      return {
        status: 200,
        data: {
          status: this.loaded ? 'ok' : 'model_not_ready',
          model_ready: this.loaded,
          model_version: this.bundle?.model_version ?? null,
          trained_at: this.bundle?.trained_at ?? null,
          selected_feature_count: this.bundle?.selected_features.length ?? 0,
          total_feature_count: FEATURE_SPECS.length,
          error: this.loadError,
          training_command: this.loaded ? null : "npm run train  # or: .venv/bin/python -m backend.train",
          disclaimer:
            'Experimental research tool only. This application is not a medical diagnostic device. Results must not be used for clinical decisions.',
        },
      };
    }

    if (method === 'GET' && cleanPath === '/features') {
      const statsMap = new Map<string, unknown>();
      const selectedSet = new Set<string>(
        (this.datasetInsights?.selected_features as string[] | undefined) ?? [],
      );
      const featStats = (this.datasetInsights?.feature_stats as Array<Record<string, unknown>> | undefined) ?? [];
      for (const st of featStats) {
        statsMap.set(String(st.name), st.overall);
      }

      return {
        status: 200,
        data: {
          count: FEATURE_SPECS.length,
          order: FEATURE_SPECS.map((s) => s.name),
          selected_features: Array.from(selectedSet),
          features: FEATURE_SPECS.map((spec, index) => ({
            index,
            ...spec,
            selected_by_race_xgb: selectedSet.has(spec.name),
            dataset_stats: statsMap.get(spec.name) ?? null,
          })),
        },
      };
    }

    if (!this.loaded || !this.metricsReport || !this.datasetInsights || !this.explainability || !this.bundle) {
      return {
        status: 503,
        data: {
          detail: {
            error: 'Model artifacts not loaded',
            message: this.loadError ?? 'Model not ready.',
            training_command: 'npm run train',
          },
        },
      };
    }

    if (method === 'GET' && cleanPath === '/metrics') {
      const m = this.metricsReport;
      return {
        status: 200,
        data: {
          model_version: m.model_version,
          trained_at: m.trained_at,
          evaluation_protocol: m.evaluation_protocol,
          recall_target: m.recall_target,
          alpha_benign: m.alpha_benign,
          alpha_malignant: m.alpha_malignant,
          random_seed: m.random_seed,
          final_pos_weight: m.final_pos_weight,
          best_hyperparameters: m.best_hyperparameters,
          conformal_quantiles: m.conformal_quantiles,
          race_xgb_summary: m.race_xgb_summary,
          race_xgb_selective: m.race_xgb_selective,
          selected_features: m.selected_features,
        },
      };
    }

    if (method === 'GET' && cleanPath === '/model/comparison') {
      return {
        status: 200,
        data: {
          evaluation_protocol: this.metricsReport.evaluation_protocol,
          models: this.metricsReport.comparison,
        },
      };
    }

    if (method === 'GET' && cleanPath === '/model/training-history') {
      return {
        status: 200,
        data: {
          model_version: this.metricsReport.model_version,
          recall_target: this.metricsReport.recall_target,
          final_pos_weight: this.metricsReport.final_pos_weight,
          history: this.metricsReport.training_history,
        },
      };
    }

    if (method === 'GET' && cleanPath === '/model/roc') {
      return {
        status: 200,
        data: {
          roc_curves: this.metricsReport.roc_curves,
          calibration_curves: this.metricsReport.calibration_curves,
          coverage_abstention_sweep: this.metricsReport.coverage_abstention_sweep,
        },
      };
    }

    if (method === 'GET' && cleanPath === '/model/confusion-matrix') {
      const summary = this.metricsReport.race_xgb_summary as Record<string, unknown>;
      const comparison = this.metricsReport.comparison as Array<Record<string, unknown>>;
      return {
        status: 200,
        data: {
          race_xgb_binary: summary.confusion_matrix,
          race_xgb_3way: this.metricsReport.race_xgb_3way_confusion,
          models: comparison.map((m) => ({
            model: m.model,
            confusion_matrix: m.confusion_matrix,
          })),
        },
      };
    }

    if (method === 'GET' && cleanPath === '/dataset') {
      const ds = this.datasetInsights;
      return {
        status: 200,
        data: {
          summary: ds.summary,
          feature_stats: ds.feature_stats,
          selected_features: ds.selected_features,
          feature_selection_report: ds.feature_selection_report,
          sample_cases: ds.sample_cases,
        },
      };
    }

    if (method === 'GET' && cleanPath === '/dataset/distributions') {
      const ds = this.datasetInsights;
      return {
        status: 200,
        data: {
          distributions: ds.distributions,
          selected_features: ds.selected_features,
          feature_selection_report: ds.feature_selection_report,
        },
      };
    }

    if (method === 'GET' && cleanPath === '/dataset/correlation') {
      return { status: 200, data: this.datasetInsights.correlation };
    }

    if (method === 'GET' && cleanPath === '/explain/global') {
      return { status: 200, data: this.explainability };
    }

    if (method === 'POST' && (cleanPath === '/predict' || cleanPath === '/explain')) {
      const check = this.validatePayload(body);
      if (check.ok === false) {
        return { status: 422, data: { detail: check.detail } };
      }
      const res = this.runInference(check.features);
      return { status: 200, data: res };
    }

    return { status: 404, data: { detail: `Unknown endpoint: ${cleanPath}` } };
  }
}

export const nodeRuntime = new OncoVigilNodeRuntime();
