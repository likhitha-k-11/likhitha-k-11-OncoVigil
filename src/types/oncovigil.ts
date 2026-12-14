export type PageId = 'landing' | 'prediction' | 'explain' | 'performance' | 'dataset';

export type FeatureGroup = 'mean' | 'se' | 'worst';

export interface HealthResponse {
  status: 'ok' | 'model_not_ready';
  model_ready: boolean;
  model_version: string | null;
  trained_at: string | null;
  selected_feature_count: number;
  total_feature_count: number;
  error: string | null;
  training_command: string | null;
  disclaimer: string;
}

export interface FeatureDatasetStats {
  mean: number;
  std: number;
  median: number;
  min: number;
  max: number;
  p05: number;
  p95: number;
}

export interface FeatureSpec {
  index: number;
  name: string;
  label: string;
  group: FeatureGroup;
  unit: string;
  description: string;
  min_valid: number;
  max_valid: number;
  selected_by_race_xgb: boolean;
  dataset_stats: FeatureDatasetStats | null;
}

export interface FeaturesResponse {
  count: number;
  order: string[];
  selected_features: string[];
  features: FeatureSpec[];
}

export interface ShapContribution {
  feature: string;
  feature_value: number;
  shap_margin: number;
  shap_probability: number;
  direction: 'malignant' | 'benign';
  abs_shap: number;
}

export interface ShapExplanation {
  base_margin: number;
  raw_margin: number;
  base_probability: number;
  predicted_probability: number;
  contributions: ShapContribution[];
  pushing_malignant: ShapContribution[];
  pushing_benign: ShapContribution[];
}

export interface SimilarCase {
  case_id: string;
  true_label: 'Benign' | 'Malignant';
  leaf_similarity: number;
  model_probability: number;
  matching_features: Array<{
    feature: string;
    query_value: number;
    case_value: number;
  }>;
}

export type PredictionClass = 'BENIGN' | 'MALIGNANT' | 'UNCERTAIN — REFER FOR REVIEW';

export interface PredictionResponse {
  predicted_class: PredictionClass;
  malignant_probability: number;
  benign_probability: number;
  threshold: number;
  conformal_set: string[];
  abstained: boolean;
  abstention_reason: string;
  p_value_benign: number;
  p_value_malignant: number;
  alpha_benign: number;
  alpha_malignant: number;
  model_version: string;
  trained_at: string;
  selected_features: string[];
  similar_cases: SimilarCase[];
  shap: ShapExplanation;
  disclaimer: string;
}

export interface MetricSummary {
  mean: number;
  std: number;
  ci95_half: number;
  ci95_low: number;
  ci95_high: number;
}

export interface ModelEvaluationEntry {
  model: string;
  status: string;
  evaluation_protocol: string;
  metrics: {
    accuracy: MetricSummary;
    precision: MetricSummary;
    recall: MetricSummary;
    specificity: MetricSummary;
    f1_score: MetricSummary;
    f2_score: MetricSummary;
    roc_auc: MetricSummary;
    brier_score: MetricSummary;
    abstention_rate: MetricSummary;
  };
  confusion_matrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
}

export interface MetricsResponse {
  model_version: string;
  trained_at: string;
  evaluation_protocol: string;
  recall_target: number;
  alpha_benign: number;
  alpha_malignant: number;
  random_seed: number;
  final_pos_weight: number;
  best_hyperparameters: Record<string, number>;
  conformal_quantiles: {
    q_benign: number;
    q_malignant: number;
    threshold: number;
    calibration_size: number;
  };
  race_xgb_summary: ModelEvaluationEntry;
  race_xgb_selective: {
    accepted_samples: number;
    total_eval_samples: number;
    abstention_rate: number;
    accepted_accuracy: number;
    accepted_recall: number;
    accepted_specificity: number;
  };
  selected_features: string[];
}

export interface ComparisonResponse {
  evaluation_protocol: string;
  models: ModelEvaluationEntry[];
}

export interface TrainingHistoryPoint {
  round: number;
  train_loss: number;
  val_loss: number;
  val_recall: number;
  val_specificity: number;
  pos_weight: number;
  dual_lambda: number;
}

export interface TrainingHistoryResponse {
  model_version: string;
  recall_target: number;
  final_pos_weight: number;
  history: TrainingHistoryPoint[];
}

export interface RocResponse {
  roc_curves: Record<string, Array<{ fpr: number; tpr: number; threshold: number }>>;
  calibration_curves: Record<
    string,
    Array<{ mean_predicted_prob: number; fraction_of_positives: number; bin_count: number }>
  >;
  coverage_abstention_sweep: Array<{
    alpha: number;
    target_coverage: number;
    empirical_coverage: number;
    abstention_rate: number;
    accepted_accuracy: number;
  }>;
}

export interface ConfusionMatrixResponse {
  race_xgb_binary: { tn: number; fp: number; fn: number; tp: number };
  race_xgb_3way: {
    true_benign: { benign: number; malignant: number; uncertain: number };
    true_malignant: { benign: number; malignant: number; uncertain: number };
  };
  models: Array<{
    model: string;
    confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  }>;
}

export interface StabilityReportItem {
  feature: string;
  rank: number;
  selected: boolean;
  mean_importance: number;
  std_importance: number;
  mean_rank: number;
  std_rank: number;
  selection_frequency: number;
  stability_score: number;
  bootstrap_importances: number[];
}

export interface SampleCase {
  case_id: string;
  true_label: 'Benign' | 'Malignant';
  predicted_class: PredictionClass;
  malignant_probability: number;
  features: Record<string, number>;
}

export interface FeatureStatItem {
  name: string;
  label: string;
  group: FeatureGroup;
  unit: string;
  description: string;
  min_valid: number;
  max_valid: number;
  overall: FeatureDatasetStats;
  benign: { mean: number; std: number; median: number; min: number; max: number };
  malignant: { mean: number; std: number; median: number; min: number; max: number };
}

export interface DatasetResponse {
  summary: {
    dataset_name: string;
    total_samples: number;
    num_features: number;
    benign_samples: number;
    malignant_samples: number;
    benign_ratio: number;
    malignant_ratio: number;
    missing_values: number;
  };
  feature_stats: FeatureStatItem[];
  selected_features: string[];
  feature_selection_report: StabilityReportItem[];
  sample_cases: SampleCase[];
}

export interface DistributionBin {
  bin_start: number;
  bin_end: number;
  bin_center: number;
  benign_count: number;
  malignant_count: number;
}

export interface DatasetDistributionsResponse {
  distributions: Record<string, DistributionBin[]>;
  selected_features: string[];
  feature_selection_report: StabilityReportItem[];
}

export interface CorrelationResponse {
  features: string[];
  matrix: number[][];
}

export interface SampleExplanationEntry {
  case_id: string;
  true_label: 'Benign' | 'Malignant';
  predicted_class: PredictionClass;
  abstained: boolean;
  conformal_set: string[];
  malignant_probability: number;
  threshold: number;
  shap: ShapExplanation;
  similar_cases: SimilarCase[];
}

export interface GlobalExplainResponse {
  model_version: string;
  trained_at: string;
  selected_features: string[];
  stability_report: StabilityReportItem[];
  global_importance: Array<{
    feature: string;
    mean_abs_shap: number;
    mean_shap: number;
    stability_score: number;
    selection_frequency: number;
    mean_rank: number;
    std_importance: number;
  }>;
  beeswarm_points: Array<{
    feature: string;
    case_id: string;
    true_label: 'Benign' | 'Malignant';
    shap_value: number;
    feature_value: number;
    normalized_value: number;
  }>;
  sample_explanations: SampleExplanationEntry[];
}
