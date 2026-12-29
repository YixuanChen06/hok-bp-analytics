import {
  useRef,
  useEffect,
  createContext,
  useContext,
  type CSSProperties,
} from "react";
import * as ec from "echarts/core";
import { BarChart, LineChart, ScatterChart, CustomChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  MarkLineComponent,
  MarkPointComponent,
  MarkAreaComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import {
  Swords,
  Flame,
  Orbit,
  Crosshair,
  ShieldPlus,
  Search,
} from "lucide-react";
import type { Data, Role, Side, Hero } from "./types/schema";
ec.use([
  BarChart,
  LineChart,
  ScatterChart,
  CustomChart,
  GridComponent,
  TooltipComponent,
  MarkLineComponent,
  MarkPointComponent,
  MarkAreaComponent,
  CanvasRenderer,
]);
export const ctx = createContext(
  null as unknown as { data: Data; by: Record<string, Hero>; light: boolean },
);
export const useData = () => useContext(ctx);
export const roles = {
  top: "对抗路",
  jungle: "打野",
  mid: "中路",
  adc: "发育路",
  support: "游走",
};
export const lanes = Object.keys(roles) as Role[];
export const sides: Side[] = ["blue", "red"];
export const team = { blue: "蓝方", red: "红方" };
export const roleIcon = {
  top: Swords,
  jungle: Flame,
  mid: Orbit,
  adc: Crosshair,
  support: ShieldPlus,
};
export const pct = (v: number, d = 1) => (v * 100).toFixed(d) + "%";
export const signed = (v: number, d = 2) => (v > 0 ? "+" : "") + v.toFixed(d);
export function HeroBadge({ id, size = 38 }: { id: string; size?: number }) {
  const h = useData().by[id];
  return (
    <span
      aria-hidden
      className={"badge " + h.primary_role}
      style={{ "--size": size + "px" } as CSSProperties}
    >
      {h.short_name.slice(0, 1)}
    </span>
  );
}
export function SearchBar({
  value,
  set,
}: {
  value: string;
  set: (v: string) => void;
}) {
  return (
    <label className="search">
      <Search size={16} />
      <input
        placeholder="搜索英雄"
        value={value}
        onChange={(e) => set(e.target.value)}
      />
    </label>
  );
}
export function RoleSelect({
  value,
  set,
  all = true,
}: {
  value: string;
  set: (v: Role | "") => void;
  all?: boolean;
}) {
  return (
    <select
      aria-label="分路"
      value={value}
      onChange={(e) => set(e.target.value as Role | "")}
    >
      {all && <option value="">全部分路</option>}
      {lanes.map((k) => (
        <option key={k} value={k}>
          {roles[k]}
        </option>
      ))}
    </select>
  );
}
export function Chart({
  option,
  height = 290,
}: {
  option: ec.EChartsCoreOption;
  height?: number;
}) {
  const ref = useRef<HTMLDivElement>(null),
    chart = useRef<ec.ECharts | null>(null);
  const { light } = useData();
  useEffect(() => {
    const c = ec.init(ref.current!);
    chart.current = c;
    const observer = new ResizeObserver(() => c.resize());
    observer.observe(ref.current!);
    return () => {
      observer.disconnect();
      c.dispose();
    };
  }, []);
  useEffect(() => {
    const c = chart.current!;
    c.setOption(
      {
        animationDuration: 320,
        textStyle: {
          fontFamily: "inherit",
          color: light ? "#455975" : "#91a3bf",
        },
        ...option,
      },
      true,
    );
  }, [option, light]);
  return <div ref={ref} style={{ height, width: "100%", minWidth: 0 }} />;
}
export const axis = {
  axisLine: { show: false },
  axisTick: { show: false },
  splitLine: { lineStyle: { color: "#8499b324", type: "dashed" } },
};
export const tip = {
  confine: true,
  backgroundColor: "#111b2c",
  borderColor: "#384966",
  textStyle: { color: "#e4ebff", fontSize: 13 },
  extraCssText: "border-radius:9px;box-shadow:0 6px 24px #0003;",
};
export const escapeText = (s: string) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
