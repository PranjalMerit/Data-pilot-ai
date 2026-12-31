import React, { useCallback, useEffect, useState } from "react";
import { AlertCircle, Bot, CheckCircle2, ChevronDown, ChevronUp, Clock, ListOrdered, Loader2, XCircle } from "lucide-react";
import { fetchJobResults, startAnalysisJob, submitJobApproval } from "./api/client";
import { AgentProgressTracker } from "./components/AgentProgressTracker";
import { AnalyticsDashboard } from "./components/AnalyticsDashboard";
import { ApprovalModal } from "./components/ApprovalModal";
import { DatasetUploader } from "./components/DatasetUploader";
import { PromptConsole } from "./components/PromptConsole";
import type {
  ApprovalContext,
  DatasetUploadResponse,
  JobResultsResponse,
  JobStatus,
  QueuedTask,
} from "./types/datapilot";

function formatFriendlyError(rawError: string): { summary: string; technical: string } {
  const lower = rawError.toLowerCase();
  if (lower.includes("400") || lower.includes("provider returned error")) {
    return {
      summary:
        "The AI model provider rejected a formatting request, so that step could not finish. Please try running the analysis again or simplify your prompt.",
      technical: rawError,
    };
  }
  if (lower.includes("datetime")) {
    return {
      summary:
        "Time-series forecasting needs a date column, and none was detected in this dataset. Try a general prediction or trend summary instead.",
      technical: rawError,
    };
  }
  if (lower.includes("rejected")) {
    return {
      summary: "You stopped the model training step. Submit a new prompt above whenever you're ready.",
      technical: rawError,
    };
  }
  return {
    summary:
      "Something went wrong while running this analysis step. You can review the details below or try again.",
    technical: rawError,
  };
}

export const App: React.FC = () => {
  const [uploadedDataset, setUploadedDataset] = useState<DatasetUploadResponse | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeTaskLocalId, setActiveTaskLocalId] = useState<string | null>(null);
  const [isJobActive, setIsJobActive] = useState(false);
  const [isStarting, setIsStarting] = useState(false);
  const [jobError, setJobError] = useState<string | null>(null);
  const [showTechError, setShowTechError] = useState(false);
  const [streamRefresh, setStreamRefresh] = useState(0);

  const [approvalModalOpen, setApprovalModalOpen] = useState(false);
  const [pausedNodes, setPausedNodes] = useState<string[]>([]);
  const [approvalContext, setApprovalContext] = useState<ApprovalContext | null>(null);
  const [isSubmittingApproval, setIsSubmittingApproval] = useState(false);
  const [jobStatusOverride, setJobStatusOverride] = useState<JobStatus | null>(null);
  const [extraCompletedNodes, setExtraCompletedNodes] = useState<string[]>([]);
  const [jobResults, setJobResults] = useState<JobResultsResponse | null>(null);
  const [taskQueue, setTaskQueue] = useState<QueuedTask[]>([]);

  const launchTask = useCallback(
    async (localId: string, prompt: string) => {
      if (!uploadedDataset) return;
      setIsStarting(true);
      setIsJobActive(true);
      setActiveTaskLocalId(localId);
      setJobError(null);
      setShowTechError(false);
      setJobResults(null);
      setJobStatusOverride(null);
      setExtraCompletedNodes([]);
      setApprovalContext(null);
      try {
        const resp = await startAnalysisJob(uploadedDataset.dataset_id, prompt);
        setActiveJobId(resp.job_id);
        setStreamRefresh((prev) => prev + 1);
        setTaskQueue((prev) =>
          prev.map((t) =>
            t.local_id === localId ? { ...t, status: "ACTIVE", job_id: resp.job_id } : t
          )
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Failed to start analysis job.";
        setJobError(msg);
        setIsJobActive(false);
        setTaskQueue((prev) =>
          prev.map((t) => (t.local_id === localId ? { ...t, status: "FAILED" } : t))
        );
      } finally {
        setIsStarting(false);
      }
    },
    [uploadedDataset]
  );

  // Automatically start the next queued task when the active job finishes
  useEffect(() => {
    if (isJobActive || isStarting || !uploadedDataset) return;
    const nextQueued = taskQueue.find((t) => t.status === "QUEUED");
    if (nextQueued) {
      launchTask(nextQueued.local_id, nextQueued.prompt);
    }
  }, [isJobActive, isStarting, uploadedDataset, taskQueue, launchTask]);

  const handleSubmitPrompt = async (prompt: string) => {
    if (!uploadedDataset) return;
    const localId = `task-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    if (isJobActive || isStarting) {
      setTaskQueue((prev) => [...prev, { local_id: localId, prompt, status: "QUEUED" }]);
      return;
    }
    setTaskQueue((prev) => [...prev, { local_id: localId, prompt, status: "ACTIVE" }]);
    await launchTask(localId, prompt);
  };

  const finalizeActiveTaskInQueue = useCallback(
    (finalQueueStatus: QueuedTask["status"]) => {
      setIsJobActive(false);
      if (!activeTaskLocalId) return;
      setTaskQueue((prev) =>
        prev.map((t) => (t.local_id === activeTaskLocalId ? { ...t, status: finalQueueStatus } : t))
      );
    },
    [activeTaskLocalId]
  );

  const handleStatusChange = useCallback(
    async (
      status: JobStatus,
      nextNode?: string[],
      errorMessage?: string,
      context?: ApprovalContext | null
    ) => {
      if (status === "FAILED") {
        setJobError(errorMessage ?? "Analysis job failed.");
        finalizeActiveTaskInQueue("FAILED");
        return;
      }
      if (status === "REJECTED_BY_USER") {
        finalizeActiveTaskInQueue("REJECTED");
        return;
      }
      if (status === "PAUSED_FOR_APPROVAL") {
        setPausedNodes(nextNode ?? ["ml_engineer"]);
        setApprovalContext(context ?? null);
        setApprovalModalOpen(true);
        return;
      }
      if (status === "COMPLETED" && activeJobId) {
        finalizeActiveTaskInQueue("COMPLETED");
        try {
          const results = await fetchJobResults(activeJobId);
          setJobResults(results);
        } catch (err) {
          setJobError(err instanceof Error ? err.message : "Failed to fetch job results.");
        }
      }
    },
    [activeJobId, finalizeActiveTaskInQueue]
  );

  const handleApprovalDecision = async (approved: boolean, feedback?: string) => {
    if (!activeJobId) return;
    setIsSubmittingApproval(true);
    setJobError(null);
    try {
      const resp = await submitJobApproval(activeJobId, approved, feedback);
      if (resp.completed_nodes && resp.completed_nodes.length > 0) {
        setExtraCompletedNodes(resp.completed_nodes);
      }
      setJobStatusOverride(resp.status);
      if (resp.status === "COMPLETED") {
        finalizeActiveTaskInQueue("COMPLETED");
        const results = await fetchJobResults(activeJobId);
        setJobResults(results);
      } else if (resp.status === "FAILED") {
        finalizeActiveTaskInQueue("FAILED");
        setJobError(resp.current_step || "Analysis job failed after approval.");
      } else if (resp.status === "REJECTED_BY_USER") {
        finalizeActiveTaskInQueue("REJECTED");
        setJobError("Execution was rejected by user.");
      }
    } catch (err) {
      setJobStatusOverride("FAILED");
      finalizeActiveTaskInQueue("FAILED");
      setJobError(err instanceof Error ? err.message : "Approval submission failed.");
    } finally {
      setApprovalModalOpen(false);
      setIsSubmittingApproval(false);
    }
  };

  const friendlyError = jobError ? formatFriendlyError(jobError) : null;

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
              Active Job: {activeJobId.slice(0, 8)}...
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
            setActiveTaskLocalId(null);
            setIsJobActive(false);
            setJobResults(null);
            setJobError(null);
            setTaskQueue([]);
          }}
        />

        <PromptConsole
          disabled={!uploadedDataset}
          isSubmitting={isStarting}
          isJobRunning={isJobActive}
          onSubmitPrompt={handleSubmitPrompt}
        />

        {taskQueue.length > 0 && (
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex items-center gap-2">
              <ListOrdered className="h-4 w-4 text-blue-600" />
              <h2 className="text-sm font-semibold text-slate-900">Task Execution Queue</h2>
            </div>
            <ul className="space-y-2">
              {taskQueue.map((task, idx) => (
                <li
                  key={task.local_id}
                  className="flex items-center justify-between gap-3 rounded-lg border border-slate-100 bg-slate-50 px-3.5 py-2 text-xs"
                >
                  <div className="flex items-center gap-2 truncate">
                    <span className="font-mono text-slate-400">#{idx + 1}</span>
                    <span className="truncate font-medium text-slate-700">{task.prompt}</span>
                  </div>
                  {task.status === "ACTIVE" && (
                    <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-blue-100 px-2.5 py-0.5 font-medium text-blue-700">
                      <Loader2 className="h-3 w-3 animate-spin" /> Running
                    </span>
                  )}
                  {task.status === "QUEUED" && (
                    <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-slate-200 px-2.5 py-0.5 font-medium text-slate-700">
                      <Clock className="h-3 w-3" /> In Queue
                    </span>
                  )}
                  {task.status === "COMPLETED" && (
                    <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 font-medium text-emerald-800">
                      <CheckCircle2 className="h-3 w-3" /> Completed
                    </span>
                  )}
                  {(task.status === "FAILED" || task.status === "REJECTED") && (
                    <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-red-100 px-2.5 py-0.5 font-medium text-red-700">
                      <XCircle className="h-3 w-3" /> {task.status === "REJECTED" ? "Stopped" : "Failed"}
                    </span>
                  )}
                </li>
              ))}
            </ul>
          </section>
        )}

        {friendlyError && (
          <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
            <div className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
              <div className="flex-1">
                <p className="font-medium">{friendlyError.summary}</p>
                <button
                  type="button"
                  onClick={() => setShowTechError((prev) => !prev)}
                  className="mt-1.5 inline-flex items-center gap-1 text-xs font-medium text-red-700 underline hover:text-red-900"
                >
                  {showTechError ? (
                    <>
                      Hide technical details <ChevronUp className="h-3 w-3" />
                    </>
                  ) : (
                    <>
                      Show technical details <ChevronDown className="h-3 w-3" />
                    </>
                  )}
                </button>
                {showTechError && (
                  <pre className="mt-2 whitespace-pre-wrap rounded bg-red-100/70 p-2 font-mono text-xs text-red-900">
                    {friendlyError.technical}
                  </pre>
                )}
              </div>
            </div>
          </div>
        )}

        {activeJobId && (
          <AgentProgressTracker
            jobId={activeJobId}
            refreshTrigger={streamRefresh}
            statusOverride={jobStatusOverride}
            extraCompletedNodes={extraCompletedNodes}
            onStatusChange={handleStatusChange}
          />
        )}

        {jobResults && <AnalyticsDashboard results={jobResults} />}
      </main>

      <ApprovalModal
        isOpen={approvalModalOpen}
        nextNodes={pausedNodes}
        approvalContext={approvalContext}
        isSubmitting={isSubmittingApproval}
        onDecision={handleApprovalDecision}
      />
    </div>
  );
};

export default App;
