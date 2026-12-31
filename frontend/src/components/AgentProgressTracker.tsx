import React, { useEffect, useState } from "react";
import { CheckCircle2, Clock, Loader2, PauseCircle, XCircle } from "lucide-react";
import { getJobStreamUrl } from "../api/client";
import type { ApprovalContext, JobStatus } from "../types/datapilot";

interface AgentProgressTrackerProps {
  jobId: string;
  refreshTrigger: number;
  statusOverride?: JobStatus | null;
  extraCompletedNodes?: string[];
  onStatusChange: (
    status: JobStatus,
    nextNode?: string[],
    errorMessage?: string,
    approvalContext?: ApprovalContext | null
  ) => void;
}

interface AgentStage {
  id: string;
  stepNumber: number;
  label: string;
  description: string;
  nodes: string[];
}

const STAGES: AgentStage[] = [
  {
    id: "manager",
    stepNumber: 1,
    label: "Manager Agent",
    description: "Understands your goal and plans the steps",
    nodes: ["manager_plan", "manager_finalize"],
  },
  {
    id: "analyst",
    stepNumber: 2,
    label: "Data Analyst Agent",
    description: "Cleans data and computes summary metrics",
    nodes: ["data_analyst", "validate_analyst"],
  },
  {
    id: "ml",
    stepNumber: 3,
    label: "ML Agent",
    description: "Trains predictive model (asks approval first)",
    nodes: ["ml_engineer", "validate_ml"],
  },
  {
    id: "viz",
    stepNumber: 4,
    label: "Visualization Agent",
    description: "Generates interactive charts from findings",
    nodes: ["visualizer", "validate_viz"],
  },
  {
    id: "report",
    stepNumber: 5,
    label: "Report Agent",
    description: "Writes the executive summary & PDF report",
    nodes: ["reporter", "validate_report"],
  },
];

export const AgentProgressTracker: React.FC<AgentProgressTrackerProps> = ({
  jobId,
  refreshTrigger,
  statusOverride,
  extraCompletedNodes = [],
  onStatusChange,
}) => {
  const [completedNodes, setCompletedNodes] = useState<string[]>([]);
  const [activeStatus, setActiveStatus] = useState<JobStatus>("RUNNING");
  const [pausedNode, setPausedNode] = useState<string | null>(null);

  useEffect(() => {
    if (extraCompletedNodes.length > 0) {
      setCompletedNodes((prev) => Array.from(new Set([...prev, ...extraCompletedNodes])));
    }
  }, [extraCompletedNodes]);

  useEffect(() => {
    if (statusOverride) {
      setActiveStatus(statusOverride);
      if (statusOverride === "COMPLETED") {
        setCompletedNodes((prev) =>
          Array.from(
            new Set([...prev, "visualizer", "reporter", "manager_finalize"])
          )
        );
      }
      if (statusOverride !== "PAUSED_FOR_APPROVAL") {
        setPausedNode(null);
      }
    }
  }, [statusOverride]);

  useEffect(() => {
    setCompletedNodes([]);
    setActiveStatus("RUNNING");
    setPausedNode(null);
    const source = new EventSource(getJobStreamUrl(jobId));

    source.addEventListener("agent_update", (event) => {
      const payload = JSON.parse((event as MessageEvent).data) as { node: string };
      setCompletedNodes((prev) => (prev.includes(payload.node) ? prev : [...prev, payload.node]));
    });

    source.addEventListener("approval_required", (event) => {
      const payload = JSON.parse((event as MessageEvent).data) as {
        next_node?: string[];
        approval_context?: ApprovalContext | null;
      };
      setActiveStatus("PAUSED_FOR_APPROVAL");
      setPausedNode(payload.next_node?.[0] ?? null);
      onStatusChange(
        "PAUSED_FOR_APPROVAL",
        payload.next_node,
        undefined,
        payload.approval_context ?? null
      );
      source.close();
    });

    source.addEventListener("completed", (event) => {
      const payload = JSON.parse((event as MessageEvent).data) as { status?: JobStatus };
      const finalStatus = payload.status ?? "COMPLETED";
      setActiveStatus(finalStatus);
      onStatusChange(finalStatus);
      source.close();
    });

    source.addEventListener("rejected", () => {
      setActiveStatus("REJECTED_BY_USER");
      onStatusChange("REJECTED_BY_USER");
      source.close();
    });

    source.addEventListener("job_error", (event) => {
      const payload = JSON.parse((event as MessageEvent).data) as { error?: string };
      setActiveStatus("FAILED");
      onStatusChange("FAILED", undefined, payload.error ?? "Analysis job failed.");
      source.close();
    });

    source.addEventListener("error", () => {
      if (source.readyState === EventSource.CLOSED) {
        return;
      }
      source.close();
    });

    return () => {
      source.close();
    };
  }, [jobId, refreshTrigger, onStatusChange]);

  // Determine the first incomplete stage index so we can distinguish "Running Now" vs "Queued"
  const firstIncompleteIdx = STAGES.findIndex(
    (s) => !s.nodes.some((n) => completedNodes.includes(n))
  );

  const getStageBadge = (stage: AgentStage, idx: number) => {
    const isDone = stage.nodes.some((n) => completedNodes.includes(n));
    const isPausedHere =
      activeStatus === "PAUSED_FOR_APPROVAL" && pausedNode && stage.nodes.includes(pausedNode);

    if (isPausedHere) {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-800">
          <PauseCircle className="h-3.5 w-3.5" /> Awaiting Approval
        </span>
      );
    }
    if (isDone) {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-medium text-emerald-800">
          <CheckCircle2 className="h-3.5 w-3.5" /> Completed
        </span>
      );
    }
    if (activeStatus === "FAILED" || activeStatus === "REJECTED_BY_USER") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
          <XCircle className="h-3.5 w-3.5" /> Stopped
        </span>
      );
    }
    if (activeStatus === "COMPLETED") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
          <Clock className="h-3.5 w-3.5" /> Not Needed
        </span>
      );
    }
    if (activeStatus === "RUNNING" && idx === firstIncompleteIdx) {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-blue-100 px-2.5 py-0.5 text-xs font-medium text-blue-700">
          <Loader2 className="h-3.5 w-3.5 animate-spin" /> Running Now
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
        <Clock className="h-3.5 w-3.5" /> Queued
      </span>
    );
  };

  const statusLabel: Record<JobStatus, string> = {
    PENDING: "Starting",
    RUNNING: "Running",
    PAUSED_FOR_APPROVAL: "Waiting for Your Approval",
    COMPLETED: "Completed",
    REJECTED_BY_USER: "Stopped by User",
    FAILED: "Needs Attention",
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">3. Step-by-Step Execution</h2>
          <p className="text-xs text-slate-500">
            Track each stage in real time from planning through your final report.
          </p>
        </div>
        <span className="rounded-md bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-700">
          Status: {statusLabel[activeStatus] ?? activeStatus}
        </span>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {STAGES.map((stage, idx) => (
          <div
            key={stage.id}
            className="flex flex-col justify-between rounded-lg border border-slate-200 bg-slate-50 p-3.5"
          >
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                Step {stage.stepNumber}
              </div>
              <div className="mt-0.5 text-sm font-semibold text-slate-800">{stage.label}</div>
              <p className="mt-1 mb-3 text-xs leading-snug text-slate-500">{stage.description}</p>
            </div>
            <div>{getStageBadge(stage, idx)}</div>
          </div>
        ))}
      </div>
    </section>
  );
};
