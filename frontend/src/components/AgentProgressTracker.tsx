import React, { useEffect, useState } from "react";
import { CheckCircle2, Clock, Loader2, PauseCircle, XCircle } from "lucide-react";
import { getJobStreamUrl } from "../api/client";
import type { JobStatus } from "../types/datapilot";

interface AgentProgressTrackerProps {
  jobId: string;
  refreshTrigger: number;
  statusOverride?: JobStatus | null;
  onStatusChange: (status: JobStatus, nextNode?: string[], errorMessage?: string) => void;
}

interface AgentStage {
  id: string;
  label: string;
  nodes: string[];
}

const STAGES: AgentStage[] = [
  { id: "manager", label: "Manager Agent", nodes: ["manager_plan", "manager_finalize"] },
  { id: "analyst", label: "Data Analyst Agent", nodes: ["data_analyst", "validate_analyst"] },
  { id: "ml", label: "ML Agent", nodes: ["ml_engineer", "validate_ml"] },
  { id: "viz", label: "Visualization Agent", nodes: ["visualizer", "validate_viz"] },
  { id: "report", label: "Report Agent", nodes: ["reporter", "validate_report"] },
];

export const AgentProgressTracker: React.FC<AgentProgressTrackerProps> = ({
  jobId,
  refreshTrigger,
  statusOverride,
  onStatusChange,
}) => {
  const [completedNodes, setCompletedNodes] = useState<string[]>([]);
  const [activeStatus, setActiveStatus] = useState<JobStatus>("RUNNING");
  const [pausedNode, setPausedNode] = useState<string | null>(null);

  useEffect(() => {
    if (statusOverride) {
      setActiveStatus(statusOverride);
      if (statusOverride === "COMPLETED") {
        setCompletedNodes((prev) =>
          Array.from(
            new Set([
              ...prev,
              "ml_engineer",
              "visualizer",
              "reporter",
              "manager_finalize",
            ])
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
      const payload = JSON.parse((event as MessageEvent).data) as { next_node?: string[] };
      setActiveStatus("PAUSED_FOR_APPROVAL");
      setPausedNode(payload.next_node?.[0] ?? null);
      onStatusChange("PAUSED_FOR_APPROVAL", payload.next_node);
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
      // Close cleanly on SSE stream termination or error
      if (source.readyState === EventSource.CLOSED) {
        return;
      }
      source.close();
    });

    return () => {
      source.close();
    };
  }, [jobId, refreshTrigger, onStatusChange]);

  const getStageBadge = (stage: AgentStage) => {
    const isDone = stage.nodes.some((n) => completedNodes.includes(n));
    const isPausedHere = activeStatus === "PAUSED_FOR_APPROVAL" && pausedNode && stage.nodes.includes(pausedNode);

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
          <XCircle className="h-3.5 w-3.5" /> Skipped
        </span>
      );
    }
    if (activeStatus === "COMPLETED") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
          <Clock className="h-3.5 w-3.5" /> Bypassed
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-blue-100 px-2.5 py-0.5 text-xs font-medium text-blue-700">
        <Loader2 className="h-3.5 w-3.5 animate-spin" /> Pending / Running
      </span>
    );
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="text-lg font-semibold text-slate-900">3. Multi-Agent Execution Pipeline</h2>
        <span className="rounded-md bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-700">
          Status: {activeStatus}
        </span>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {STAGES.map((stage) => (
          <div
            key={stage.id}
            className="flex flex-col justify-between rounded-lg border border-slate-200 bg-slate-50 p-3.5"
          >
            <div className="mb-2 text-sm font-semibold text-slate-800">{stage.label}</div>
            <div>{getStageBadge(stage)}</div>
          </div>
        ))}
      </div>
    </section>
  );
};
