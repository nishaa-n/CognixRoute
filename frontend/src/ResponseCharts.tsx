import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export type ResponseChartPoint = {
  name: string;
  value: number;
  percent?: number;
};

export type ResponseChart = {
  type: "bar" | "horizontal_bar" | "line" | "pie";
  title: string;
  x_label?: string;
  y_label?: string;
  data: ResponseChartPoint[];
  truncated?: boolean;
};

const COLORS = ["#3b82f6", "#35cbd9", "#9382ef", "#f59e0b", "#ef4444", "#22c55e", "#e879f9", "#64748b"];

const number = new Intl.NumberFormat(undefined, { maximumFractionDigits: 4 });

function formatValue(value: unknown): string {
  const n = Number(value);
  return Number.isFinite(n) ? number.format(n) : String(value ?? "—");
}

const tooltipStyle = { background: "var(--panel)", border: "1px solid var(--border)" } as const;

function ChartBody({ chart }: { chart: ResponseChart }) {
  const data = chart.data || [];
  const valueLabel = chart.y_label || "Value";
  const categoryLabel = chart.x_label || "Category";

  if (chart.type === "pie") {
    return (
      <ResponsiveContainer width="100%" height="100%">
        <PieChart>
          <Pie
            data={data}
            dataKey="value"
            nameKey="name"
            cx="50%"
            cy="50%"
            outerRadius="78%"
            label={(entry: any) => `${entry.name} ${formatValue(entry.percent ?? entry.value)}${entry.percent != null ? "%" : ""}`}
          >
            {data.map((_, index) => (
              <Cell key={index} fill={COLORS[index % COLORS.length]} />
            ))}
          </Pie>
          <Tooltip
            contentStyle={tooltipStyle}
            formatter={(value: any, _name: any, item: any) => [
              item?.payload?.percent != null ? `${formatValue(value)} (${formatValue(item.payload.percent)}%)` : formatValue(value),
              valueLabel,
            ]}
          />
        </PieChart>
      </ResponsiveContainer>
    );
  }

  if (chart.type === "line") {
    return (
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 18, bottom: 6, left: 6 }}>
          <CartesianGrid stroke="#243147" strokeDasharray="3 5" vertical={false} />
          <XAxis dataKey="name" tick={{ fontSize: 11 }} interval="preserveStartEnd" />
          <YAxis width={72} tick={{ fontSize: 11 }} tickFormatter={formatValue} />
          <Tooltip
            contentStyle={tooltipStyle}
            formatter={(value: any) => [formatValue(value), valueLabel]}
            labelFormatter={(label: any) => `${categoryLabel}: ${label}`}
          />
          <Line type="monotone" dataKey="value" name={valueLabel} stroke="#3b82f6" dot={{ r: 3 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    );
  }

  if (chart.type === "horizontal_bar") {
    return (
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 24, bottom: 4, left: 8 }}>
          <CartesianGrid stroke="#243147" strokeDasharray="3 5" horizontal={false} />
          <XAxis type="number" tick={{ fontSize: 11 }} tickFormatter={formatValue} />
          <YAxis type="category" dataKey="name" width={130} tick={{ fontSize: 11 }} />
          <Tooltip
            contentStyle={tooltipStyle}
            formatter={(value: any) => [formatValue(value), valueLabel]}
            labelFormatter={(label: any) => `${categoryLabel}: ${label}`}
          />
          <Bar dataKey="value" name={valueLabel} fill="#3b82f6" radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {data.map((_, index) => (
              <Cell key={index} fill={COLORS[index % COLORS.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    );
  }

  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} margin={{ top: 8, right: 18, bottom: 34, left: 6 }}>
        <CartesianGrid stroke="#243147" strokeDasharray="3 5" vertical={false} />
        <XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} angle={-18} textAnchor="end" height={48} />
        <YAxis width={72} tick={{ fontSize: 11 }} tickFormatter={formatValue} />
        <Tooltip
          contentStyle={tooltipStyle}
          formatter={(value: any) => [formatValue(value), valueLabel]}
          labelFormatter={(label: any) => `${categoryLabel}: ${label}`}
        />
        <Bar dataKey="value" name={valueLabel} radius={[4, 4, 0, 0]} isAnimationActive={false}>
          {data.map((_, index) => (
            <Cell key={index} fill={COLORS[index % COLORS.length]} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function ResponseCharts({ charts }: { charts?: ResponseChart[] }) {
  if (!charts || charts.length === 0) return null;
  return (
    <section className="response-charts" aria-label="Result charts">
      {charts.map((chart, index) => (
        <figure className="response-chart" key={`${chart.title}-${index}`}>
          <figcaption>{chart.title}</figcaption>
          <div className="response-chart-canvas" role="img" aria-label={chart.title}>
            <ChartBody chart={chart} />
          </div>
          {chart.truncated && <small>Showing the highest-ranked categories; remaining categories are omitted from the chart.</small>}
        </figure>
      ))}
    </section>
  );
}
