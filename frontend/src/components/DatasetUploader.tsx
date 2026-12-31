import React, { useRef, useState } from "react";
import { UploadCloud, FileSpreadsheet, AlertCircle, CheckCircle2 } from "lucide-react";
import { uploadDataset } from "../api/client";
import type { DatasetUploadResponse } from "../types/datapilot";

interface DatasetUploaderProps {
  onUploaded: (data: DatasetUploadResponse) => void;
  uploadedDataset: DatasetUploadResponse | null;
}

export const DatasetUploader: React.FC<DatasetUploaderProps> = ({
  onUploaded,
  uploadedDataset,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    setErrorMsg(null);
    setIsUploading(true);
    try {
      const response = await uploadDataset(file);
      onUploaded(response);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to upload dataset.");
    } finally {
      setIsUploading(false);
    }
  };

  const onDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleFile(file);
    }
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">1. Upload Dataset</h2>
          <p className="text-sm text-slate-500">
            Supports Comma-Separated Values (.csv) and Microsoft Excel (.xlsx, .xls) up to 50 MB.
          </p>
        </div>
        {uploadedDataset && (
          <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700">
            <CheckCircle2 className="h-3.5 w-3.5" />
            {uploadedDataset.profile.filename} ({uploadedDataset.profile.row_count.toLocaleString()} rows)
          </span>
        )}
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-8 text-center transition ${
          isDragging
            ? "border-blue-500 bg-blue-50"
            : "border-slate-300 bg-slate-50 hover:border-blue-400 hover:bg-slate-100"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".csv,.xlsx,.xls"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void handleFile(file);
          }}
        />
        <UploadCloud className="mb-3 h-10 w-10 text-blue-600" />
        <p className="text-sm font-medium text-slate-800">
          {isUploading ? "Uploading and profiling dataset..." : "Drag & drop your dataset here, or click to browse"}
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Automatic Exploratory Data Analysis (EDA) runs immediately upon upload.
        </p>
      </div>

      {errorMsg && (
        <div className="mt-4 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      {uploadedDataset && (
        <div className="mt-6 space-y-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-800">
            <FileSpreadsheet className="h-4 w-4 text-blue-600" />
            <span>
              Schema & Preview ({uploadedDataset.profile.column_count} columns,{" "}
              {uploadedDataset.eda_report.data_quality.duplicate_row_count} duplicates detected)
            </span>
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-100 text-slate-700">
                <tr>
                  {uploadedDataset.profile.columns.map((col) => (
                    <th key={col.name} className="px-3 py-2 font-semibold">
                      <div>{col.name}</div>
                      <div className="font-normal text-slate-500">
                        {col.dtype} · {col.null_count} nulls
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {uploadedDataset.profile.preview_rows.map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-50">
                    {uploadedDataset.profile.columns.map((col) => (
                      <td key={col.name} className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {row[col.name] === null || row[col.name] === undefined
                          ? "—"
                          : String(row[col.name])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
};
