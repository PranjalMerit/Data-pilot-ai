declare module "plotly.js-dist-min";
declare module "react-plotly.js/factory" {
  import type React from "react";
  export default function createPlotlyComponent(plotly: unknown): React.ComponentType<{
    data: Array<Record<string, unknown>>;
    layout?: Record<string, unknown>;
    config?: Record<string, unknown>;
    style?: React.CSSProperties;
    useResizeHandler?: boolean;
    className?: string;
  }>;
}
