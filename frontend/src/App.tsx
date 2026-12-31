import React, { useCallback, useState } from "react";
import { Bot } from "lucide-react";
import { fetchJobResults, startAnalysisJob, submitJobApproval } from "./api/client";
import { AgentProgressTracker } from "./components/AgentProgressTracker";
import { AnalyticsDashboard } from "./components/AnalyticsDashboard";
import { ApprovalModal } from "./components/ApprovalModal";
import { DatasetUploader } from "./components/DatasetUploader";
import { PromptConsole } from "./components/PromptConsole";
import type { DatasetUploadResponse, JobResultsResponse, JobStatus } from "./types/datapilot";

export const App: React.FC = () => {
  const [uploadedDataset, setUploadedDataset] = useState<DatasetUploadResponse | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [jobError, setJobError] = useState<string | null>(null);
  const [streamRefresh, setStreamRefresh] = useState(0);

  const [approvalModalOpen, setApprovalModalOpen] = useState(false);
  const [pausedNodes, setPausedNodes] = useState<string[]>([]);
  const [isSubmittingApproval, setIsSubmittingApproval] = useState(false);
  const [jobStatusOverride, setJobStatusOverride] = useState<JobStatus | null>(null);
  const [jobResults, setJobResults] = useState<JobResultsResponse | null>(null);

  const handleStartJob = async (prompt: string) => {
    if (!uploadedDataset) return;
    setIsStarting(true);
    setJobError(null);
    setJobResults(null);
    setJobStatusOverride(null);
    try {
      const resp = await startAnalysisJob(uploadedDataset.dataset_id, prompt);
      setActiveJobId(resp.job_id);
      setStreamRefresh((prev) => prev + 1);
    } catch (err) {
      setJobError(err instanceof Error ? err.message : "Failed to start analysis job.");
    } finally {
      setIsStarting(false);
    }
  };

  const handleStatusChange = useCallback(
    async (status: JobStatus, nextNode?: string[], errorMessage?: string) => {
      if (status === "FAILED") {
        setJobError(errorMessage ?? "Analysis job failed.");
        return;
      }
      if (status === "PAUSED_FOR_APPROVAL") {
        setPausedNodes(nextNode ?? ["ml_engineer"]);
        setApprovalModalOpen(true);
        return;
      }
      if (status === "COMPLETED" && activeJobId) {
        try {
          const results = await fetchJobResults(activeJobId);
          setJobResults(results);
        } catch (err) {
          setJobError(err instanceof Error ? err.message : "Failed to fetch job results.");
        }
      }
    },
    [activeJobId]
  );

  const handleApprovalDecision = async (approved: boolean, feedback?: string) => {
    if (!activeJobId) return;
    setIsSubmittingApproval(true);
    setJobError(null);
    try {
      const resp = await submitJobApproval(activeJobId, approved, feedback);
      setJobStatusOverride(resp.status);
      if (resp.status === "COMPLETED") {
        const results = await fetchJobResults(activeJobId);
        setJobResults(results);
      } else if (resp.status === "FAILED") {
        setJobError(resp.current_step || "Analysis job failed after approval.");
      } else if (resp.status === "REJECTED_BY_USER") {
        setJobError("Execution was rejected by user. You can submit a new analysis prompt above.");
      }
    } catch (err) {
      setJobStatusOverride("FAILED");
      setJobError(err instanceof Error ? err.message : "Approval submission failed.");
    } finally {
      setApprovalModalOpen(false);
      setIsSubmittingApproval(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b border-slate-200 bg-slate-900 text-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <Bot className="h-7 w-7 text-blue-400" />
            <div>
              <h1 className="text-xl font-bold tracking-tight">DataPilot AI</h1>
              <p className="text-xs text-slate-300">Autonomous Multi-Agent Data Analyst</p>
            </div>
          </div>
          {activeJobId && (
            <span className="rounded-md bg-slate-800 px-3 py-1 font-mono text-xs text-blue-300">
              Active Job: {activeJobId}
            </span>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-6 py-8">
        <DatasetUploader
          uploadedDataset={uploadedDataset}
          onUploaded={(data) => {
            setUploadedDataset(data);
            setActiveJobId(null);
            setJobResults(null);
          }}
        />

        <PromptConsole
          disabled={!uploadedDataset}
          isSubmitting={isStarting}
          onSubmitPrompt={handleStartJob}
        />

        {jobError && (
          <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            {jobError}
          </div>
        )}

        {activeJobId && (
          <AgentProgressTracker
            jobId={activeJobId}
            refreshTrigger={streamRefresh}
            statusOverride={jobStatusOverride}
            onStatusChange={handleStatusChange}
          />
        )}

        {jobResults && <AnalyticsDashboard results={jobResults} />}
      </main>

      <ApprovalModal
        isOpen={approvalModalOpen}
        nextNodes={pausedNodes}
        isSubmitting={isSubmittingApproval}
        onDecision={handleApprovalDecision}
      />
    </div>
  );
};

export default App;
