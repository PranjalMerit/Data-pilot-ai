import React, { useState } from "react";
import { ShieldAlert, Check, X, Database, Target, CheckCircle2, Clock, PauseCircle } from "lucide-react";
import type { ApprovalContext } from "../types/datapilot";

interface ApprovalModalProps {
  isOpen: boolean;
  nextNodes: string[];
  approvalContext?: ApprovalContext | null;
  isSubmitting: boolean;
  onDecision: (approved: boolean, feedback?: string) => void;
}

export const ApprovalModal: React.FC<ApprovalModalProps> = ({
  isOpen,
  nextNodes,
  approvalContext,
  isSubmitting,
  onDecision,
}) => {
  const [feedback, setFeedback] = useState("");

  if (!isOpen) return null;

  const taskLabel = approvalContext?.task_type
    ? approvalContext.task_type.charAt(0).toUpperCase() + approvalContext.task_type.slice(1)
    : "Machine Learning";

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 p-4">
      <div className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-xl bg-white p-6 shadow-xl">
        <div className="mb-3 flex items-center gap-2.5 text-amber-700">
          <ShieldAlert className="h-6 w-6 shrink-0" />
          <div>
            <h3 className="text-lg font-bold text-slate-900">
              Your Confirmation Is Needed Before Training the Model
            </h3>
            <p className="text-xs text-slate-500">
              Human-in-the-Loop Checkpoint ({nextNodes.join(", ") || "Train ML Model"})
            </p>
          </div>
        </div>

        <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-3.5 text-sm leading-relaxed text-slate-700">
          {approvalContext?.reason ||
            "DataPilot AI has finished analyzing your dataset and is ready to train a predictive machine learning model. Review the inputs below and approve to continue, or reject to stop."}
        </div>

        {approvalContext && (
          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            {/* Dataset & Model Inputs */}
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600">
                <Database className="h-3.5 w-3.5 text-blue-600" /> Data & Model Inputs
              </div>
              <dl className="space-y-1.5 text-xs text-slate-700">
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-500">Dataset:</dt>
                  <dd className="font-medium text-slate-900 truncate">{approvalContext.dataset_filename}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-500">Size:</dt>
                  <dd className="font-medium text-slate-900">
                    {approvalContext.row_count.toLocaleString()} rows × {approvalContext.column_count} cols
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-500">Prediction Type:</dt>
                  <dd className="font-semibold text-blue-700">{taskLabel}</dd>
                </div>
                {approvalContext.target_column && (
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Predicting Column:</dt>
                    <dd className="font-mono font-semibold text-slate-900">
                      {approvalContext.target_column}
                    </dd>
                  </div>
                )}
                {approvalContext.feature_columns.length > 0 && (
                  <div>
                    <dt className="text-slate-500">Input Columns Used:</dt>
                    <dd className="mt-1 flex flex-wrap gap-1">
                      {approvalContext.feature_columns.slice(0, 6).map((col) => (
                        <span
                          key={col}
                          className="rounded bg-white px-1.5 py-0.5 font-mono text-[11px] text-slate-700 ring-1 ring-slate-200"
                        >
                          {col}
                        </span>
                      ))}
                    </dd>
                  </div>
                )}
              </dl>
            </div>

            {/* Execution Roadmap & Key Findings */}
            <div className="space-y-3">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600">
                  <Target className="h-3.5 w-3.5 text-emerald-600" /> Execution Steps
                </div>
                <ul className="space-y-1.5 text-xs">
                  {approvalContext.completed_steps.map((step) => (
                    <li key={step} className="flex items-center gap-1.5 text-emerald-700">
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                      <span>{step}</span>
                    </li>
                  ))}
                  {approvalContext.queued_steps.map((step, idx) => (
                    <li
                      key={step}
                      className={`flex items-center gap-1.5 ${
                        idx === 0 ? "font-semibold text-amber-700" : "text-slate-500"
                      }`}
                    >
                      {idx === 0 ? (
                        <PauseCircle className="h-3.5 w-3.5 shrink-0" />
                      ) : (
                        <Clock className="h-3.5 w-3.5 shrink-0" />
                      )}
                      <span>
                        {step} {idx === 0 ? "(Waiting for you)" : "(Queued)"}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>

              {approvalContext.key_findings.length > 0 && (
                <div className="rounded-lg border border-slate-200 bg-white p-3">
                  <div className="mb-1 text-xs font-semibold text-slate-600">
                    Initial Findings from Your Data
                  </div>
                  <ul className="list-disc space-y-0.5 pl-4 text-xs text-slate-600">
                    {approvalContext.key_findings.map((finding, idx) => (
                      <li key={idx}>{finding}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        )}

        <div className="mt-4">
          <label htmlFor="hitl-feedback" className="mb-1 block text-xs font-medium text-slate-600">
            Optional Instructions for the Model (you can leave this blank)
          </label>
          <input
            id="hitl-feedback"
            name="hitl-feedback"
            type="text"
            value={feedback}
            onChange={(e) => setFeedback(e.target.value)}
            placeholder="e.g., Focus on monthly revenue trends"
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
          />
        </div>

        <div className="mt-6 flex justify-end gap-3">
          <button
            type="button"
            disabled={isSubmitting}
            onClick={() => {
              const trimmed = feedback.trim() || undefined;
              setFeedback("");
              onDecision(false, trimmed);
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-red-300 bg-red-50 px-4 py-2 text-sm font-semibold text-red-700 hover:bg-red-100 disabled:opacity-50"
          >
            <X className="h-4 w-4" /> Reject & Stop
          </button>
          <button
            type="button"
            disabled={isSubmitting}
            onClick={() => {
              const trimmed = feedback.trim() || undefined;
              setFeedback("");
              onDecision(true, trimmed);
            }}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
          >
            <Check className="h-4 w-4" /> {isSubmitting ? "Training Model..." : "Approve & Continue"}
          </button>
        </div>
      </div>
    </div>
  );
};
