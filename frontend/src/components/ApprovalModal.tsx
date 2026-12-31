import React, { useState } from "react";
import { ShieldAlert, Check, X } from "lucide-react";

interface ApprovalModalProps {
  isOpen: boolean;
  nextNodes: string[];
  isSubmitting: boolean;
  onDecision: (approved: boolean, feedback?: string) => void;
}

export const ApprovalModal: React.FC<ApprovalModalProps> = ({
  isOpen,
  nextNodes,
  isSubmitting,
  onDecision,
}) => {
  const [feedback, setFeedback] = useState("");

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 p-4">
      <div className="w-full max-w-lg rounded-xl bg-white p-6 shadow-xl">
        <div className="mb-3 flex items-center gap-2.5 text-amber-700">
          <ShieldAlert className="h-6 w-6" />
          <h3 className="text-lg font-bold text-slate-900">Human-in-the-Loop Approval Required</h3>
        </div>
        <p className="text-sm text-slate-600">
          DataPilot AI has paused before executing consequential step(s):{" "}
          <span className="font-mono font-semibold text-slate-900">
            {nextNodes.join(", ") || "ml_engineer"}
          </span>
          . Review the plan and approve to continue or reject to halt.
        </p>

        <div className="mt-4">
          <label htmlFor="hitl-feedback" className="mb-1 block text-xs font-medium text-slate-600">
            Optional Feedback / Instructions
          </label>
          <input
            id="hitl-feedback"
            name="hitl-feedback"
            type="text"
            value={feedback}
            onChange={(e) => setFeedback(e.target.value)}
            placeholder="e.g., Proceed with Ridge forecasting"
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
            <X className="h-4 w-4" /> Reject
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
            <Check className="h-4 w-4" /> {isSubmitting ? "Resuming..." : "Approve & Continue"}
          </button>
        </div>
      </div>
    </div>
  );
};
