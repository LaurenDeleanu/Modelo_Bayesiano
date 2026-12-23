import { candleChart, equityChart, lineChart } from "./charts.js";

const $ = (id) => document.getElementById(id);
const PERIODS = {
  "1d": [[180, "6 meses"], [365, "1 año"], [730, "2 años"], [1825, "5 años"]],
  "1h": [[30, "30 días"], [90, "90 días"], [365, "1 año"]],
  "15m": [[10, "10 días"], [30, "30 días"], [59, "59 días"]],
};
// Con más velas, el rango previsto se vuelve más fino que la línea del precio y no se ve.
const WINDOW = 120;
const DEFAULT_PERIOD = { "1d": 365, "1h": 90, "15m": 30 };

const view = { ticker: "KO", interval: "1d", names: {}, prediction: null, backtest: null };
let predictRequest, backtestRequest, recordRequest;

const number = (v) => {
  const digits = Math.abs(v) >= 10 || v === 0 ? 2 : 4;
  return v.toLocaleString("es-ES", { minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: "always" });
};
const plain = (v) => v.toLocaleString("es-ES", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const signed = (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${number(Math.abs(v))}`;
const percent = (v) => v === null ? "–" : `${(v * 100).toLocaleString("es-ES", { maximumFractionDigits: 1 })}\u00a0%`;
const compact = (v) => v.toLocaleString("es-ES", { notation: "compact", maximumFractionDigits: 1 });

// Las velas diarias se rotulan con la fecha de su mercado, sin convertirla a la hora local.
function date(iso, full = false) {
  if (view.interval === "1d") {
    return new Date(`${iso.slice(0, 10)}T12:00:00`).toLocaleDateString("es-ES", { day: "numeric", month: "short", year: full ? "numeric" : "2-digit" });
  }
  return new Date(iso).toLocaleString("es-ES", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}
// Mitad del ancho del rango, en porcentaje del precio de partida.
const spread = (s) => (s.high - s.low) / 2 / s.prev * 100;
const outcome = (s) => s.actual > s.high ? `Por encima, ${signed(s.actual - s.high)}` : s.actual < s.low ? `Por debajo, ${signed(s.actual - s.low)}` : "Dentro";
const format = { number, date, compact, outcome };
const side = (probUp) => probUp > 0.5 ? "▲ Sube" : "▼ Baja";
const odds = (probUp) => Math.max(probUp, 1 - probUp);
const went = (from, to) => to > from ? "▲ Subió" : to < from ? "▼ Bajó" : "Igual";
const hit = (s) => s.actual === s.prev ? "–" : (s.prob_up > 0.5) === (s.actual > s.prev) ? "✓ Acertó" : "✗ Falló";

async function getJSON(url, signal) {
  let response;
  try {
    response = await fetch(url, { signal });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error("No hay conexión con el servidor. Comprueba que la aplicación sigue en marcha.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "El servidor no pudo completar el análisis.");
  return body;
}

function showError(id, message) {
  $(id).textContent = message;
  $(id).hidden = !message;
}

function renderPrediction(d) {
  const [down, up] = d.range.map((v) => (v / d.current_price - 1) * 100);
  const move = (v) => `${v < 0 ? "−" : "+"}${plain(Math.abs(v))} %`;
  $("range").textContent = d.range.map(number).join(" – ");
  $("range-main").textContent = `Con un ${percent(d.range_level)} de probabilidad: de ${move(down)} a ${move(up)}`;
  $("range-95").textContent = `Con un 95 %: de ${number(d.range_95[0])} a ${number(d.range_95[1])}`;
  $("direction").textContent = side(d.prob_up);
  $("direction").className = d.prob_up > 0.5 ? "up" : "down";
  const edge = odds(d.prob_up) - 0.5;
  $("direction-odds").textContent = `Probabilidad: ${percent(odds(d.prob_up))}. ${edge < 0.02 ? "Casi a cara o cruz." : edge < 0.05 ? "Ventaja muy pequeña." : "Ventaja pequeña."}`;
  // Fuera del rango acierta lo mismo que dentro, así que la dirección se reparte igual en ambos casos.
  const out = 1 - d.range_level, p = d.prob_up;
  const parts = [
    ["down-out", `Baja más de un ${plain(Math.abs(down))} %`, out * (1 - p)], ["down-in", "Baja, dentro del rango", d.range_level * (1 - p)],
    ["up-in", "Sube, dentro del rango", d.range_level * p], ["up-out", `Sube más de un ${plain(up)} %`, out * p]];
  $("outcomes").replaceChildren(...parts.map(([kind, , share]) => {
    const part = document.createElement("div");
    part.className = kind;
    part.style.flexGrow = share;
    return part;
  }));
  $("outcomes").setAttribute("aria-label", parts.map(([, label, share]) => `${label}: ${percent(share)}`).join(". "));
  $("outcome-list").replaceChildren(...parts.map(([kind, label, share]) => {
    const li = document.createElement("li"), value = document.createElement("b");
    li.className = kind;
    value.textContent = percent(share);
    li.append(value, label);
    return li;
  }));
  $("last-label").textContent = d.last_candle_open ? "Precio actual" : "Último cierre";
  $("current").textContent = number(d.current_price);
  $("sentiment").textContent = d.news.length ? `${d.sentiment_label}, ${plain(d.sentiment_score)} de 5` : "Neutral";
  $("sentiment-note").textContent = !d.sentiment_available ? "modelo de sentimiento no disponible"
    : !d.news.length ? "sin noticias recientes" : d.sentiment_label === "Neutral" ? "no apunta a ningún lado"
    : (d.sentiment_label === "Alcista") === (d.prob_up > 0.5) ? "coincide con la dirección prevista" : "apunta al lado contrario de lo previsto";
  $("volume").textContent = `${plain(d.relative_volume)}×`;
  $("open-note").hidden = !d.last_candle_open;
  $("updated").textContent = `${d.ticker}, actualizado a las ${new Date(d.timestamp).toLocaleTimeString("es-ES", { hour: "2-digit", minute: "2-digit" })}`;
  candleChart($("candles"), d, format);

  $("news").replaceChildren(...d.news.map((n) => {
    const li = document.createElement("li"), text = document.createElement("div");
    const title = document.createElement(n.link.startsWith("https://") ? "a" : "span");
    title.textContent = n.title;
    if (title.tagName === "A") Object.assign(title, { href: n.link, target: "_blank", rel: "noopener noreferrer" });
    const meta = document.createElement("small");
    meta.textContent = `${n.source}, ${new Date(n.published).toLocaleString("es-ES", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}`;
    const score = document.createElement("b");
    score.textContent = n.score > 3.5 ? "Positiva" : n.score < 2.5 ? "Negativa" : "Neutral";
    text.append(title, meta);
    li.append(text, score);
    return li;
  }));
  if (!d.news.length) $("news").textContent = "No hay noticias recientes de este activo.";
}

function fillTable(id, rows) {
  $(id).tBodies[0].replaceChildren(...rows.map((cells) => {
    const tr = document.createElement("tr");
    for (const cell of cells) tr.insertCell().textContent = cell;
    return tr;
  }));
}

function renderBacktest(d) {
  const m = d.metrics, goal = d.range_level, always = m.up_rate >= 0.5 ? "sube" : "baja", alwaysHit = Math.max(m.up_rate, 1 - m.up_rate);
  // Solo se señala un desajuste mayor que el que daría el azar con esas velas.
  const excess = m.coverage - goal, tolerance = Math.max(0.025, 2 * Math.sqrt(goal * (1 - goal) / m.candles));
  const fit = Math.abs(excess) <= tolerance ? "lo esperado" : excess > 0 ? "fue algo más ancho de lo necesario" : "se quedó corto";
  const spreads = d.series.map(spread).sort((a, b) => a - b), at = (p) => plain(spreads[Math.round(p * (spreads.length - 1))]);
  $("verdict").textContent = m.up_rate === null ? "El precio no se movió en este periodo."
    : `En ${m.candles} velas, el ${percent(m.coverage)} de los cierres cayó dentro del rango previsto del ${percent(goal)}: ${fit}. La dirección acertó el ${percent(m.directional_accuracy)} de las veces; decir siempre «${always}» habría acertado el ${percent(alwaysHit)}.`;
  $("direction-record").textContent = m.up_rate === null ? "" : `En ${$("days").selectedOptions[0].text} acertó el ${percent(m.directional_accuracy)} de las velas; decir siempre «${always}», el ${percent(alwaysHit)}.`;
  fillTable("metrics", [
    ["Cierres dentro del rango del 77,5 %", percent(m.coverage), percent(goal)],
    ["Cierres dentro del rango del 95 %", percent(m.coverage_95), "95 %"],
    ["Movimiento previsto habitual (77,5 %)", `±${at(0.5)} %`, `entre ±${at(0.05)} % y ±${at(0.95)} % según el momento`],
    ["Acierto de dirección", percent(m.directional_accuracy), m.up_rate === null ? "–" : `${percent(alwaysHit)} diciendo siempre «${always}»`],
    ["AUC de dirección", m.auc === null ? "–" : plain(m.auc), "0,50 al azar"],
  ]);
  const rows = d.series.toReversed();
  fillTable("rows", rows.map((s) => [date(s.t, true), number(s.prev), `±${plain(spread(s))} %`, `${number(s.low)} – ${number(s.high)}`, number(s.actual), outcome(s), `${side(s.prob_up)}: ${hit(s)}`]));
  rows.forEach((s, i) => $("rows").tBodies[0].rows[i].classList.toggle("outside", s.actual < s.low || s.actual > s.high));
  const last = Math.max(0, d.series.length - WINDOW);
  $("window").hidden = last === 0;
  $("position").max = last;
  $("position").value = last;
  drawWindow();
}

function drawWindow() {
  const { series } = view.backtest, start = Number($("position").value);
  const shown = series.slice(start, start + WINDOW);
  lineChart($("lines"), shown, format);
  $("window-dates").textContent = `${date(shown[0].t, true)} – ${date(shown.at(-1).t, true)}`;
  $("position").setAttribute("aria-valuetext", $("window-dates").textContent);
}

function renderNewsEffect({ study, live }) {
  if (!study) return;
  const { clear_same_day: same, clear_next_session: next } = study.tests;
  const effect = (e) => `${e.effect < 0 ? "−" : "+"}${plain(Math.abs(e.effect))} σ (de ${plain(e.low)} a ${plain(e.high)})`;
  const fresh = (c) => c.effect ? effect(c.effect) : `${c.observations} de ${live.minimum} casos necesarios`;
  $("effect-verdict").textContent = next.confirmed
    ? "En el histórico, las noticias anticipan parte del movimiento de la sesión siguiente."
    : "En el histórico, una noticia clara mueve el precio el mismo día, pero en la sesión siguiente ya no queda efecto. Por eso el modelo no las usa para predecir.";
  fillTable("effect", [
    ["El mismo día de la noticia", effect(same.verify), fresh(live.same_day)],
    ["En la sesión siguiente", effect(next.verify), fresh(live.next_session)],
  ]);
  $("effect-note").textContent = `σ es el movimiento típico diario del activo; entre paréntesis, el margen de error del 95 %. Histórico: ${study.headlines.toLocaleString("es-ES")} titulares de ${study.tickers.length} acciones estables, ${study.from.slice(0, 4)}-${study.to.slice(0, 4)} (cifras del periodo de verificación, desde ${study.split.slice(0, 4)}). Fuente: FNSPID, uso no comercial.`;
  $("journal-note").textContent = live.since
    ? `Comprobación con noticias propias desde el ${new Date(live.since).toLocaleDateString("es-ES")}: ${live.news.toLocaleString("es-ES")} noticias y ${live.predictions} velas diarias, ${live.resolved} ya cerradas.`
    : "El registro propio aún está vacío: se llena mientras la aplicación está abierta.";
  $("news-effect").hidden = false;
}

function renderRecord(d) {
  const all = d.all, mine = d.ticker, enough = all.candles >= 100 && all.days >= 5;
  const beats = all.hit - all.margin > 0.5 && all.hit > Math.max(all.up_rate, 1 - all.up_rate);
  $("record-verdict").textContent = !d.since
    ? "Todavía no hay predicciones guardadas en esta temporalidad. Se guardan solas mientras la aplicación está abierta."
    : !enough ? `Aún no se puede juzgar: hay ${all.candles} predicciones comprobadas en ${all.days ?? 0} ${all.days === 1 ? "día" : "días"} y hacen falta al menos 100 en 5 días. Con una ventaja tan pequeña, una conclusión firme necesita miles.`
    : `La dirección ha acertado el ${percent(all.hit)} de ${all.candles.toLocaleString("es-ES")} velas (margen: ±${percent(all.margin)}). ${beats ? "Es mejor que el azar." : "No se distingue del azar."}`;
  const score = (s) => s.candles ? `${percent(s.hit)} (${s.candles} ${s.candles === 1 ? "vela" : "velas"})` : "–";
  const row = (label, value) => [label, value(mine), value(all)];
  $("record-ticker").textContent = view.ticker;
  fillTable("record-summary", [
    row("Aciertos de dirección", score),
    row("Aciertos que prometía el modelo", (s) => s.candles ? percent(s.promised) : "–"),
    row("Aciertos diciendo siempre «sube»", (s) => s.candles ? percent(s.up_rate) : "–"),
    ...(view.interval === "1d" ? [row("Aciertos siguiendo el sentimiento de las noticias", (s) => score(s.news))] : []),
    row("Cierres dentro del rango del 77,5 %", (s) => s.resolved ? percent(s.coverage) : "–"),
    row("Pendientes de que cierre la vela", (s) => String(s.pending)),
  ]);
  fillTable("record-rows", d.rows.map((s) => {
    const done = s.actual !== null, inside = s.actual >= s.low && s.actual <= s.high;
    return [done ? date(s.t, true) : `Siguiente a ${date(s.base, true)}`, `${side(s.prob_up)} (${percent(odds(s.prob_up))})`, `${number(s.low)} – ${number(s.high)}`,
      done ? number(s.actual) : "Pendiente", done ? went(s.prev, s.actual) : "–", done ? hit(s) : "–", done ? (inside ? "✓ Dentro" : "✗ Fuera") : "–"];
  }));
  $("record-rows").closest("details").hidden = !d.rows.length;
}

async function loadRecord() {
  recordRequest?.abort();
  const { signal } = recordRequest = new AbortController();
  $("record").classList.add("loading");
  try {
    renderRecord(await getJSON(`/api/record/${encodeURIComponent(view.ticker)}?interval=${view.interval}`, signal));
    $("record").classList.remove("loading");
  } catch (e) {
    if (e.name === "AbortError") return;
    $("record-verdict").textContent = e.message;
  }
}

function renderRobot(d) {
  $("robot").hidden = !d.started;
  if (!d.started) return;
  const { all, currency, expected } = d, when = (iso) => new Date(iso).toLocaleString("es-ES", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  const money = (v) => `${v < 0 ? "−" : v > 0 ? "+" : ""}${plain(Math.abs(v))} ${currency}`, points = (v) => v === null ? "–" : plain(v);
  const change = d.start_balance ? (d.equity / d.start_balance - 1) * 100 : 0;
  const week = expected?.account_week.map((v) => `${v < 0 ? "−" : "+"}${plain(Math.abs(v))}\u00a0%`);
  const usual = week && `En la simulación con costes, una semana normal acaba en ${week[1]} (entre ${week[0]} y ${week[2]}).`;
  $("robot-verdict").textContent = `Desde el ${when(d.since)}: ${all.candles} velas comprobadas con los precios del bróker. ${all.candles < 100 ? "Aún son pocas para sacar conclusiones." : `El ${percent(all.coverage)} cerró dentro del rango (objetivo: 77,5 %) y la dirección acertó el ${percent(all.direction)}.`} ${usual ?? ""}`;
  $("robot-net").textContent = d.equity === null ? "–" : money(d.equity - d.start_balance);
  $("robot-net").className = change < 0 ? "down" : change > 0 ? "up" : "";
  $("robot-percent").textContent = d.equity === null ? "" : `${change < 0 ? "−" : "+"}${plain(Math.abs(change))} % de la cuenta`;
  $("robot-trades").textContent = all.trades;
  $("robot-winners").textContent = all.trades ? `${percent(all.winners)} con ganancia` : "";
  const silent = d.last_seen === null || Date.now() - new Date(d.last_seen) > 15 * 60e3;
  $("robot-seen").textContent = d.last_seen ? when(d.last_seen) : "–";
  $("robot-note").textContent = d.note || (silent ? "sin noticias del robot: comprueba que sigue en marcha" : "en marcha");
  const row = (name, s) => [name, s.candles, percent(s.coverage), percent(s.direction), points(s.spread), points(s.slippage), s.trades, money(s.costs), money(s.net)];
  fillTable("robot-symbols", [...Object.entries(d.symbols).map(([name, s]) => row(name, s)), row("Todos", all)]);
  fillTable("robot-rows", d.trades.map((t) => [when(t.closed_at), t.symbol, t.side === "buy" ? "▲ Compra" : "▼ Venta", number(t.entry), number(t.close), money(t.net)]));
  $("robot-curve").hidden = d.curve.length < 2;
  if (d.curve.length > 1) equityChart($("robot-curve"), d.curve, d.start_balance, { number, date: when }, currency);
}

function loadRobot() {
  getJSON("/api/robot").then(renderRobot).catch((e) => console.error(e));
}

async function loadPrediction() {
  predictRequest?.abort();
  const { signal } = predictRequest = new AbortController();
  showError("error", "");
  $("prediction").classList.add("loading");
  try {
    view.prediction = await getJSON(`/api/predict/${encodeURIComponent(view.ticker)}?interval=${view.interval}`, signal);
    renderPrediction(view.prediction);
    $("prediction").classList.remove("loading");
    $("prediction").hidden = false;
  } catch (e) {
    if (e.name === "AbortError") return;
    // Se oculta el resultado anterior para no atribuirlo a otro activo.
    view.prediction = null;
    $("prediction").hidden = true;
    $("updated").textContent = "";
    $("news").textContent = "";
    showError("error", e.message);
  }
}

async function loadBacktest() {
  backtestRequest?.abort();
  const { signal } = backtestRequest = new AbortController();
  showError("backtest-error", "");
  $("backtest-body").classList.add("loading");
  $("verdict").textContent = "Evaluando…";
  $("direction-record").textContent = "";
  try {
    view.backtest = await getJSON(`/api/backtest/${encodeURIComponent(view.ticker)}?interval=${view.interval}&days=${$("days").value}`, signal);
    $("backtest-body").hidden = false;
    renderBacktest(view.backtest);
    $("backtest-body").classList.remove("loading");
  } catch (e) {
    if (e.name === "AbortError") return;
    view.backtest = null;
    $("verdict").textContent = "";
    $("backtest-body").hidden = true;
    showError("backtest-error", e.message);
  }
}

function setPeriods() {
  $("days").replaceChildren(...PERIODS[view.interval].map(([days, label]) => new Option(label, days, false, days === DEFAULT_PERIOD[view.interval])));
}

function select(ticker) {
  view.ticker = ticker;
  $("name").textContent = view.names[ticker] ?? ticker;
  document.title = `${ticker} · Predictor Bayesiano`;
  document.querySelectorAll("nav button").forEach((b) => b.toggleAttribute("aria-current", b.dataset.ticker === ticker));
  loadPrediction();
  loadBacktest();
  loadRecord();
}

$("search").addEventListener("submit", (e) => {
  e.preventDefault();
  const ticker = $("ticker").value.trim().toUpperCase();
  if (ticker) select(ticker);
});
$("intervals").addEventListener("change", (e) => {
  view.interval = e.target.value;
  setPeriods();
  select(view.ticker);
});
$("days").addEventListener("change", loadBacktest);
$("position").addEventListener("input", () => view.backtest && drawWindow());

let resizeTimer;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (view.prediction) candleChart($("candles"), view.prediction, format);
    if (view.backtest) drawWindow();
  }, 100);
});

try {
  const groups = Map.groupBy(await getJSON("/api/assets"), (a) => a.group);
  for (const [group, assets] of groups) {
    const heading = document.createElement("p");
    heading.className = "group";
    heading.textContent = group;
    $("assets").append(heading);
    for (const a of assets) {
      view.names[a.ticker] = a.name;
      const button = document.createElement("button"), code = document.createElement("small");
      button.dataset.ticker = a.ticker;
      code.textContent = a.ticker;
      button.append(a.name, code);
      button.addEventListener("click", () => { $("ticker").value = ""; select(a.ticker); });
      $("assets").append(button);
    }
  }
} catch (e) {
  showError("error", e.message);
}
loadRobot();
setInterval(loadRobot, 60e3);
getJSON("/api/news-effect").then(renderNewsEffect).catch((e) => console.error(e));
document.querySelector("[name=interval][value='1d']").checked = true;
setPeriods();
select(view.ticker);
