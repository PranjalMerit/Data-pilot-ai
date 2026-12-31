import React, { useState } from "react";
import { Play, Sparkles } from "lucide-react";

interface PromptConsoleProps {
  disabled: boolean;
  isSubmitting: boolean;
  isJobRunning?: boolean;
  onSubmitPrompt: (prompt: string) => void;
}

const STARTER_PROMPTS = [
  "Analyze our sales data, identify the top 5 best-performing products, and summarize monthly trends.",
  "Analyze sales trends and predict next month's revenue.",
  "Inspect data quality, clean missing values, and provide a statistical executive summary.",
];

export const PromptConsole: React.FC<PromptConsoleProps> = ({
  disabled,
  isSubmitting,
  isJobRunning = false,
  onSubmitPrompt,
}) => {
  const [prompt, setPrompt] = useState(STARTER_PROMPTS[0]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim() || disabled || isSubmitting) return;
    onSubmitPrompt(prompt.trim());
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-3 flex items-center gap-2">
        <Sparkles className="h-5 w-5 text-blue-600" />
        <h2 className="text-lg font-semibold text-slate-900">2. Analysis Instructions</h2>
      </div>

      <form onSubmit={handleSubmit} className="space-y-4">
        <textarea
          id="analysis-prompt"
          name="analysis-prompt"
          rows={3}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          disabled={disabled || isSubmitting}
          placeholder="Describe what you want DataPilot AI to analyze, model, or visualize..."
          className="w-full rounded-lg border border-slate-300 p-3 text-sm text-slate-800 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-100 disabled:bg-slate-100"
        />

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500">Suggested prompts:</span>
          {STARTER_PROMPTS.map((sample, idx) => (
            <button
              key={idx}
              type="button"
              disabled={disabled || isSubmitting}
              onClick={() => setPrompt(sample)}
              className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs text-slate-600 hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700 disabled:opacity-50"
            >
              {sample.slice(0, 48)}...
            </button>
          ))}
        </div>

        <div className="flex items-center justify-between gap-3">
          <p className="text-xs text-slate-500">
            {isJobRunning
              ? "An analysis is currently running — submitting now will add this request to your queue."
              : "Ask in plain English; DataPilot AI will plan and run the steps automatically."}
          </p>
          <button
            type="submit"
            disabled={disabled || isSubmitting || !prompt.trim()}
            className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            <Play className="h-4 w-4" />
            {isSubmitting
              ? "Starting..."
              : isJobRunning
              ? "Add to Queue"
              : "Run Analysis"}
          </button>
        </div>
      </form>
    </section>
  );
};
