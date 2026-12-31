export type JobStatus =
  | "PENDING"
  | "RUNNING"
  | "PAUSED_FOR_APPROVAL"
  | "COMPLETED"
  | "REJECTED_BY_USER"
  | "FAILED";

export interface ColumnSchemaInfo {
  name: string;
  dtype: string;
  null_count: number;
}

export interface DatasetProfileSummary {
  dataset_id: string;
  filename: string;
  storage_path: string;
  row_count: number;
  column_count: number;
  memory_usage_mb: number;
  columns: ColumnSchemaInfo[];
  preview_rows: Record<string, unknown>[];
}

export interface DataQualityMetrics {
  duplicate_row_count: number;
  missing_counts: Record<string, number>;
  missing_percentages: Record<string, number>;
  constant_columns: string[];
  high_cardinality_id_columns: string[];
}

export interface EDAReport {
  row_count: number;
  column_count: number;
  numeric_columns: Array<Record<string, unknown>>;
  categorical_columns: Array<Record<string, unknown>>;
  datetime_columns: Array<Record<string, unknown>>;
  data_quality: DataQualityMetrics;
}

export interface DatasetUploadResponse {
  dataset_id: string;
  profile: DatasetProfileSummary;
  eda_report: EDAReport;
}

export interface JobStartResponse {
  job_id: string;
  status: JobStatus;
}

export interface ApprovalContext {
  reason: string;
  dataset_filename: string;
  row_count: number;
  column_count: number;
  task_type: string;
  target_column?: string | null;
  feature_columns: string[];
  key_findings: string[];
  completed_steps: string[];
  queued_steps: string[];
}

export interface JobApprovalResponse {
  job_id: string;
  status: JobStatus;
  current_step: string;
  completed_nodes?: string[];
}

export interface QueuedTask {
  local_id: string;
  prompt: string;
  status: "ACTIVE" | "QUEUED" | "COMPLETED" | "FAILED" | "REJECTED";
  job_id?: string;
}

export interface PlotlyChartArtifact {
  chart_id: string;
  title: string;
  chart_type?: string;
  caption?: string;
  plotly_figure: {
    data: Array<Record<string, unknown>>;
    layout: Record<string, unknown>;
  };
}

export interface MLResults {
  task_type: string;
  model_name: string;
  target_column: string;
  metrics: Record<string, number>;
  feature_importances?: Array<{ feature: string; importance: number }>;
  next_period_forecast?: number | null;
}

export interface JobResultsResponse {
  job_id: string;
  dataset_id: string;
  status: JobStatus;
  user_prompt: string;
  execution_plan?: Record<string, unknown> | null;
  analysis_results?: {
    key_metrics?: Record<string, unknown>;
    grouped_tables?: Record<string, unknown>;
    anomalies_detected?: string[];
  } | null;
  ml_results?: MLResults | null;
  charts: PlotlyChartArtifact[];
  final_report_md?: string | null;
  cleaned_dataset_path?: string | null;
  validation_errors: string[];
}

export interface AgentTelemetryEntry {
  agent_name: string;
  token_count: number;
  estimated_cost_usd: number;
  latency_ms: number;
  status: string;
  error_message?: string | null;
}

export interface JobTelemetryResponse {
  job_id: string;
  total_tokens: number;
  total_cost_usd: number;
  total_latency_ms: number;
  logs: AgentTelemetryEntry[];
}
