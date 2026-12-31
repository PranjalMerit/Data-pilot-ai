import type {
  DatasetUploadResponse,
  JobApprovalResponse,
  JobResultsResponse,
  JobStartResponse,
  JobTelemetryResponse,
} from "../types/datapilot";

const API_BASE = "/api/v1";

async function parseErrorDetail(resp: Response): Promise<string> {
  try {
    const body = await resp.json();
    if (typeof body?.detail === "string") {
      return body.detail;
    }
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed with status ${resp.status}`;
}

export async function uploadDataset(file: File): Promise<DatasetUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const resp = await fetch(`${API_BASE}/datasets/upload`, {
    method: "POST",
    body: formData,
  });
  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }
  return resp.json();
}

export async function startAnalysisJob(
  datasetId: string,
  userPrompt: string
): Promise<JobStartResponse> {
  const resp = await fetch(`${API_BASE}/jobs/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset_id: datasetId, user_prompt: userPrompt }),
  });
  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }
  return resp.json();
}

export async function submitJobApproval(
  jobId: string,
  approved: boolean,
  feedback?: string
): Promise<JobApprovalResponse> {
  const resp = await fetch(`${API_BASE}/jobs/${jobId}/approve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ approved, feedback }),
  });
  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }
  return resp.json();
}

export async function fetchJobResults(jobId: string): Promise<JobResultsResponse> {
  const resp = await fetch(`${API_BASE}/jobs/${jobId}/results`);
  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }
  return resp.json();
}

export async function fetchJobTelemetry(jobId: string): Promise<JobTelemetryResponse> {
  const resp = await fetch(`${API_BASE}/jobs/${jobId}/telemetry`);
  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }
  return resp.json();
}

export function getPdfReportUrl(jobId: string): string {
  return `${API_BASE}/jobs/${jobId}/report/pdf`;
}

export function getCleanedDatasetUrl(jobId: string, format: "csv" | "parquet" = "csv"): string {
  return `${API_BASE}/jobs/${jobId}/dataset/cleaned?format=${format}`;
}

export function getJobStreamUrl(jobId: string): string {
  return `${API_BASE}/jobs/${jobId}/stream`;
}
