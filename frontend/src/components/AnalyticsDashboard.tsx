import React from "react";
import Plotly from "plotly.js-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";
import { Download, FileText, BarChart3, Cpu } from "lucide-react";
import { getCleanedDatasetUrl, getPdfReportUrl } from "../api/client";
import type { JobResultsResponse } from "../types/datapilot";

const Plot = createPlotlyComponent(Plotly);

interface AnalyticsDashboardProps {
  results: JobResultsResponse;
}

export const AnalyticsDashboard: React.FC<AnalyticsDashboardProps> = ({ results }) => {
  const keyMetrics = Object.entries(results.analysis_results?.key_metrics ?? {});
  const mlResults = results.ml_results;

  return (
    <section className="space-y-6">
      {/* Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">4. Analytics Dashboard & Exports</h2>
          <p className="text-xs text-slate-500">
            Interactive charts, model evaluation metrics, and downloadable artifacts.
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          {results.cleaned_dataset_path && (
            <a
              href={getCleanedDatasetUrl(results.job_id, "csv")}
              download
              className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-50"
            >
              <Download className="h-4 w-4" /> Download Cleaned CSV
            </a>
          )}
          <a
            href={getPdfReportUrl(results.job_id)}
            download
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
          >
            <FileText className="h-4 w-4" /> Download PDF Report
          </a>
        </div>
      </div>

      {/* KPI Metric Cards */}
      {keyMetrics.length > 0 && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {keyMetrics.map(([key, val]) => (
            <div key={key} className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
                {key.replace(/_/g, " ")}
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {typeof val === "number" ? val.toLocaleString() : String(val)}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* ML Evaluation Card */}
      {mlResults && (
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="mb-3 flex items-center gap-2">
            <Cpu className="h-5 w-5 text-blue-600" />
            <h3 className="text-base font-semibold text-slate-900">
              Machine Learning Evaluation ({mlResults.model_name} · {mlResults.task_type})
            </h3>
          </div>
          <div className="grid gap-3 sm:grid-cols-4">
            {Object.entries(mlResults.metrics).map(([metric, val]) => (
              <div key={metric} className="rounded-lg bg-slate-50 p-3">
                <div className="text-xs font-medium uppercase text-slate-500">{metric}</div>
                <div className="text-lg font-bold text-slate-900">{val}</div>
              </div>
            ))}
            {mlResults.next_period_forecast !== undefined &&
              mlResults.next_period_forecast !== null && (
                <div className="rounded-lg bg-blue-50 p-3">
                  <div className="text-xs font-medium uppercase text-blue-700">
                    Next Period Forecast
                  </div>
                  <div className="text-lg font-bold text-blue-900">
                    {mlResults.next_period_forecast.toLocaleString()}
                  </div>
                </div>
              )}
          </div>
        </div>
      )}

      {/* Interactive Plotly Charts */}
      {results.charts.length > 0 && (
        <div className="grid gap-6 lg:grid-cols-2">
          {results.charts.map((chart) => (
            <div
              key={chart.chart_id}
              className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
            >
              <div className="mb-2 flex items-center gap-2">
                <BarChart3 className="h-4 w-4 text-blue-600" />
                <h3 className="text-sm font-semibold text-slate-900">{chart.title}</h3>
              </div>
              <div className="w-full overflow-hidden">
                <Plot
                  data={chart.plotly_figure.data}
                  layout={{
                    ...chart.plotly_figure.layout,
                    autosize: true,
                    margin: { t: 40, r: 20, b: 45, l: 55 },
                  }}
                  config={{ responsive: true, displaylogo: false }}
                  useResizeHandler
                  style={{ width: "100%", height: "340px" }}
                />
              </div>
              {chart.caption && (
                <p className="mt-2 text-xs italic text-slate-500">{chart.caption}</p>
              )}
            </div>
          ))}
        </div>
      )}

      {/* Executive Summary Markdown */}
      {results.final_report_md && (
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <h3 className="mb-3 text-base font-semibold text-slate-900">Executive Report</h3>
          <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-slate-700">
            {results.final_report_md}
          </pre>
        </div>
      )}
    </section>
  );
};
