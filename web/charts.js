const NS = "http://www.w3.org/2000/svg";
const tooltip = document.getElementById("tooltip");

function el(parent, name, attrs = {}, text) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return parent.appendChild(node);
}

function ticks(min, max, count = 5) {
  const raw = (max - min) / count;
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].find((m) => m * base >= raw) * base;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max; v += step) out.push(v);
  return out;
}

function extent(values) {
  const min = Math.min(...values), max = Math.max(...values);
  const pad = (max - min || max * 0.01 || 1) * 0.06;
  return [min - pad, max + pad];
}

function frame(host, label, { values, height, plotBottom, right, count, format }) {
  const width = Math.max(host.clientWidth, 280);
  host.replaceChildren();
  tooltip.hidden = true; // al cambiar el gráfico bajo el cursor no llega "pointerleave"
  const svg = el(host, "svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", "aria-label": label });
  const [min, max] = extent(values);
  const x0 = 4, x1 = width - right, y0 = 8;
  const slot = (x1 - x0) / count;
  const x = (i) => x0 + slot * (i + 0.5);
  const y = (v) => plotBottom - ((v - min) / (max - min)) * (plotBottom - y0);
  for (const t of ticks(min, max)) {
    el(svg, "line", { x1: x0, x2: x1, y1: y(t), y2: y(t), stroke: "var(--grid)" });
    el(svg, "text", { x: x1 + 8, y: y(t) + 4, class: "tick" }, format.number(t));
  }
  return { svg, x, y, x0, x1, slot, width };
}

function dateAxis(svg, times, x, x1, y, format) {
  const step = Math.ceil(times.length / Math.max(2, Math.floor(x1 / 110)));
  for (let i = Math.floor(step / 2); i < times.length; i += step) {
    if (x(i) > 30 && x(i) < x1 - 30) el(svg, "text", { x: x(i), y, "text-anchor": "middle" }, format.date(times[i]));
  }
}

function hover({ svg, x, x0, slot, width }, count, top, bottom, rows) {
  const line = el(svg, "line", { y1: top, y2: bottom, stroke: "var(--ink-2)", visibility: "hidden" });
  const hide = () => { tooltip.hidden = true; line.setAttribute("visibility", "hidden"); };
  svg.addEventListener("pointermove", (e) => {
    const box = svg.getBoundingClientRect();
    const i = Math.max(0, Math.min(count - 1, Math.floor(((e.clientX - box.left) * width / box.width - x0) / slot)));
    line.setAttribute("x1", x(i)); line.setAttribute("x2", x(i)); line.setAttribute("visibility", "visible");
    tooltip.replaceChildren(...rows(i).map(([label, value]) => {
      const row = document.createElement("div"), b = document.createElement("b");
      b.textContent = value;
      row.append(label, b);
      return row;
    }));
    tooltip.hidden = false;
    const w = tooltip.offsetWidth;
    tooltip.style.left = `${e.clientX + 16 + w > innerWidth ? Math.max(4, e.clientX - w - 16) : e.clientX + 16}px`;
    tooltip.style.top = `${Math.min(e.clientY + 12, innerHeight - tooltip.offsetHeight - 8)}px`;
  });
  svg.addEventListener("pointerleave", hide);
}

export function candleChart(host, data, format) {
  const candles = data.candles.slice(-60);
  const { range, range_95: r95 } = data;
  const count = candles.length + 2; // hueco para la vela prevista
  const f = frame(host, `Últimas ${candles.length} velas de ${data.ticker}. Próximo cierre: entre ${format.number(range[0])} y ${format.number(range[1])} con un 77,5 % de probabilidad. Dirección más probable: ${data.prob_up > 0.5 ? "sube" : "baja"}`, {
    values: [...candles.flatMap((c) => [c.h, c.l]), ...r95],
    height: 430, plotBottom: 320, right: 76, count, format,
  });
  const { svg, x, y, x0, x1, slot } = f;
  const body = Math.max(2, Math.min(14, slot - 3));
  const maxVolume = Math.max(...candles.map((c) => c.v)) || 1;

  candles.forEach((c, i) => {
    const up = c.c >= c.o, color = up ? "var(--up)" : "var(--down)";
    const top = y(Math.max(c.o, c.c)), bottom = y(Math.min(c.o, c.c));
    el(svg, "line", { x1: x(i), x2: x(i), y1: y(c.h), y2: y(c.l), stroke: color });
    // Alcista hueca y bajista rellena: se distinguen sin depender del color.
    el(svg, "rect", { x: x(i) - body / 2, y: top, width: body, height: Math.max(1, bottom - top), stroke: color, fill: up ? "var(--surface)" : color });
    const h = (c.v / maxVolume) * 60;
    el(svg, "rect", { x: x(i) - body / 2, y: 400 - h, width: body, height: h, fill: "var(--axis)" });
  });

  const px = x(count - 1.5);
  el(svg, "rect", { x: x0, y: y(range[1]), width: x1 - x0, height: y(range[0]) - y(range[1]), fill: "var(--blue)", "fill-opacity": 0.12 });
  el(svg, "line", { x1: px, x2: px, y1: y(r95[0]), y2: y(r95[1]), stroke: "var(--blue)", "stroke-width": 2 });
  el(svg, "line", { x1: px, x2: px, y1: y(range[0]), y2: y(range[1]), stroke: "var(--blue)", "stroke-width": 6 });
  const rises = data.prob_up > 0.5;
  el(svg, "text", { x: px, y: rises ? y(r95[1]) - 6 : y(r95[0]) + 16, "text-anchor": "middle", class: "arrow", style: `fill: var(--${rises ? "up" : "down"})` }, rises ? "▲" : "▼");
  // Los límites del rango sustituyen a los números del eje que taparían, y se separan si el rango es muy estrecho.
  const middle = (y(range[0]) + y(range[1])) / 2, apart = Math.max(8, (y(range[0]) - y(range[1])) / 2);
  svg.querySelectorAll(".tick").forEach((t) => { if (Math.abs(Math.abs(t.getAttribute("y") - 4 - middle) - apart) < 15) t.remove(); });
  el(svg, "text", { x: x1 + 8, y: middle - apart + 4, class: "strong" }, format.number(range[1]));
  el(svg, "text", { x: x1 + 8, y: middle + apart + 4, class: "strong" }, format.number(range[0]));
  el(svg, "text", { x: x0, y: 336 }, "Volumen");
  dateAxis(svg, candles.map((c) => c.t), x, x1, 420, format);

  hover(f, candles.length, 8, 400, (i) => {
    const c = candles[i];
    return [["", format.date(c.t, true)], ["Apertura", format.number(c.o)], ["Máximo", format.number(c.h)],
      ["Mínimo", format.number(c.l)], ["Cierre", format.number(c.c)], ["Volumen", format.compact(c.v)]];
  });
}

export function lineChart(host, series, format) {
  const f = frame(host, "Cierre real frente al rango previsto por el modelo", {
    values: series.flatMap((s) => [s.actual, s.low, s.high]),
    height: 320, plotBottom: 285, right: 76, count: series.length, format,
  });
  const { svg, x, y, x1 } = f;
  const path = (key) => series.map((s, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(s[key]).toFixed(1)}`).join("");
  const lower = series.map((s, i) => `L${x(i).toFixed(1)},${y(s.low).toFixed(1)}`).reverse().join("");
  el(svg, "path", { d: `${path("high")}${lower}Z`, fill: "var(--orange)", "fill-opacity": 0.3 });
  el(svg, "path", { d: path("actual"), fill: "none", stroke: "var(--blue)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
  series.forEach((s, i) => {
    if (s.actual < s.low || s.actual > s.high) el(svg, "circle", { cx: x(i), cy: y(s.actual), r: 4, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 1.5 });
  });
  dateAxis(svg, series.map((s) => s.t), x, x1, 308, format);
  hover(f, series.length, 8, 285, (i) => {
    const s = series[i];
    return [["", format.date(s.t, true)], ["Cierre anterior", format.number(s.prev)],
      ["Rango del 77,5 %", `${format.number(s.low)} – ${format.number(s.high)}`],
      ["Cierre real", format.number(s.actual)], ["Resultado", format.outcome(s)]];
  });
}

export function equityChart(host, points, start, format, currency) {
  const f = frame(host, `Valor de la cuenta demo, de ${format.number(start)} a ${format.number(points.at(-1).equity)} ${currency}`, {
    values: [start, ...points.map((p) => p.equity)], height: 220, plotBottom: 185, right: 84, count: points.length, format,
  });
  const { svg, x, y, x0, x1 } = f;
  el(svg, "line", { x1: x0, x2: x1, y1: y(start), y2: y(start), stroke: "var(--ink-2)", "stroke-dasharray": "4 4" });
  el(svg, "path", { d: points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.equity).toFixed(1)}`).join(""), fill: "none", stroke: "var(--blue)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
  dateAxis(svg, points.map((p) => p.t), x, x1, 208, format);
  hover(f, points.length, 8, 185, (i) => [["", format.date(points[i].t)], ["Valor de la cuenta", `${format.number(points[i].equity)} ${currency}`], ["Saldo inicial", format.number(start)]]);
}
