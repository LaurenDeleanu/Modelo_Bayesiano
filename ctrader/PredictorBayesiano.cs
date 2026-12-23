// Robot de prueba para cTrader. SOLO CUENTAS DEMO: en una cuenta real se detiene sin hacer nada.
// En cada vela de 1 hora envía las velas a la aplicación (http://127.0.0.1:8000), que decide, y ejecuta la respuesta.
// Guía de instalación: docs/robot_ctrader.md
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using cAlgo.API;
using cAlgo.API.Internals;

namespace cAlgo.Robots
{
    [Robot(AccessRights = AccessRights.None, TimeZone = TimeZones.UTC)]
    public class PredictorBayesiano : Robot
    {
        private const string Mark = "PredictorBayesiano";
        private const int Candles = 3000;       // velas que se envían: con ellas aprende el modelo
        private const int LatestMinutes = 5;    // pasado este tiempo desde que abrió la vela ya no se entra

        [Parameter("Símbolos, separados por comas", DefaultValue = "XAUUSD,XAGUSD,XTIUSD,US500,BTCUSD")]
        public string SymbolList { get; set; }

        [Parameter("Dirección de la aplicación", DefaultValue = "http://127.0.0.1:8000")]
        public string AppUrl { get; set; }

        [Parameter("Probabilidad mínima", DefaultValue = 0.52, MinValue = 0.5, MaxValue = 0.6, Step = 0.01)]
        public double Threshold { get; set; }

        [Parameter("Riesgo por operación (% de la cuenta)", DefaultValue = 0.1, MinValue = 0.01, MaxValue = 0.5, Step = 0.01)]
        public double Risk { get; set; }

        [Parameter("Pérdida máxima en un día (%)", DefaultValue = 1.5, MinValue = 0.1, MaxValue = 5, Step = 0.1)]
        public double DailyLimit { get; set; }

        [Parameter("Pérdida máxima en toda la prueba (%)", DefaultValue = 5, MinValue = 0.5, MaxValue = 20, Step = 0.5)]
        public double TotalLimit { get; set; }

        private readonly Dictionary<string, Bars> _bars = new Dictionary<string, Bars>();
        private readonly HashSet<string> _pending = new HashSet<string>();
        private bool _allowed;
        private double _startBalance, _dayEquity;
        private DateTime _day, _lastReport;
        private string _note = "";

        protected override void OnStart()
        {
            if (Account.IsLive)
            {
                Print("Esta es una cuenta REAL. El robot solo funciona en cuentas demo y se detiene.");
                Stop();
                return;
            }
            _allowed = true;
            _startBalance = Saved("start", Account.Balance);
            StartDay();

            // Dos peticiones seguidas: alguna versión de cTrader fallaba a partir de la segunda.
            if (Call("GET", "/api/assets", null) == null || Call("GET", "/api/assets", null) == null)
                Print("La aplicación no responde en {0}. Ábrela con run_system.bat; el robot seguirá intentándolo.", AppUrl);

            foreach (var name in SymbolList.Split(',').Select(s => s.Trim()).Where(s => s.Length > 0).Distinct())
            {
                if (Symbols.Exists(name))
                {
                    MarketData.GetBarsAsync(TimeFrame.Hour, name, bars => Loaded(name, bars, 0));
                    continue;
                }
                var similar = Symbols.Where(s => Alike(s, name)).Take(15).ToArray();
                Print("{0} no existe en este bróker: se omite. {1}", name, similar.Length == 0
                    ? "Copia su nombre exacto de la lista de símbolos." : "Nombres parecidos: " + string.Join(", ", similar));
            }
            Positions.Closed += args => { if (args.Position.Label == Mark) Report(); };
            Timer.Start(20);
            Report();
        }

        // Pide el histórico por partes y sin esperar parado: cTrader corta al robot si pasa un minuto bloqueado.
        private void Loaded(string name, Bars bars, int before)
        {
            if (bars.Count <= Candles && bars.Count > before)
            {
                var count = bars.Count;
                bars.LoadMoreHistoryAsync(args => Loaded(name, bars, count));
            }
            if (_bars.ContainsKey(name))
                return;
            _bars[name] = bars;
            bars.BarOpened += args => { _pending.Add(name); Decide(name); };
            Print("{0}: preparado, decidirá al abrirse la próxima vela.", name);
        }

        private static bool Alike(string symbol, string name)
        {
            return name.Length >= 3 && (symbol.IndexOf(name.Substring(0, 3), StringComparison.OrdinalIgnoreCase) >= 0
                || !name.EndsWith("USD") && symbol.IndexOf(name.Substring(name.Length - 3), StringComparison.OrdinalIgnoreCase) >= 0);
        }

        protected override void OnTimer()
        {
            if (!_allowed)
                return;
            if (Today() != _day)
                StartDay();
            CheckLimits();
            foreach (var name in _pending.ToList())
                Decide(name);
            // Nada queda abierto durante un cierre de mercado
            foreach (var position in Positions.FindAll(Mark))
            {
                var hours = position.Symbol.MarketHours;
                if (hours.IsOpened() && hours.TimeTillClose() < TimeSpan.FromMinutes(2))
                    Close(position);
            }
            if (Time - _lastReport > TimeSpan.FromMinutes(5))
                Report();
        }

        protected override void OnStop()
        {
            if (!_allowed)
                return;
            foreach (var position in Positions.FindAll(Mark))
                Close(position);
            _note = "robot detenido";
            Report();
        }

        private void Decide(string name)
        {
            var bars = _bars[name];
            var symbol = Symbols.GetSymbol(name);
            var position = Positions.Find(Mark, name);
            var late = Time - bars.LastBar.OpenTime > TimeSpan.FromMinutes(LatestMinutes);
            if (late || _note != "")
            {
                _pending.Remove(name);
                if (position != null)
                    Close(position);
                return;
            }

            var answer = Call("POST", "/api/robot/signal", new
            {
                symbol = name,
                bars = Enumerable.Range(Math.Max(0, bars.Count - 1 - Candles), Math.Min(Candles, bars.Count - 1))
                    .Select(i => bars[i])  // la última, aún abierta, no se envía
                    .Select(b => new[] { Seconds(b.OpenTime), b.Open, b.High, b.Low, b.Close, b.TickVolume }).ToArray(),
                bid = symbol.Bid,
                ask = symbol.Ask,
                threshold = Threshold,
                backtest = RunningMode != RunningMode.RealTime,
            });
            if (answer == null)
                return;  // se reintenta en el próximo aviso del temporizador
            _pending.Remove(name);

            var signal = answer.Value;
            var action = signal.GetProperty("action").GetString();
            var stop = Math.Round(signal.GetProperty("stop").GetDouble(), symbol.Digits);
            var target = Math.Round(signal.GetProperty("target").GetDouble(), symbol.Digits);
            Print("{0}: {1} ({2}). Probabilidad de subir: {3:P1}.", name, action, signal.GetProperty("reason").GetString(), signal.GetProperty("prob_up").GetDouble());

            if (position != null && (action == "wait" || (position.TradeType == TradeType.Buy) != (action == "buy")))
            {
                if (!Close(position))
                    return;
                position = null;
            }
            if (action == "wait")
                return;
            if (position != null)
            {
                Check(position.ModifyStopLossPrice(stop), name);
                Check(position.ModifyTakeProfitPrice(target), name);
                return;
            }
            Open(symbol, action == "buy" ? TradeType.Buy : TradeType.Sell, stop, target);
        }

        private void Open(Symbol symbol, TradeType side, double stop, double target)
        {
            if (Account.IsLive || symbol.MarketHours.TimeTillClose() < TimeSpan.FromMinutes(10))
                return;
            var price = side == TradeType.Buy ? symbol.Ask : symbol.Bid;
            var direction = side == TradeType.Buy ? 1 : -1;
            var stopPips = Math.Round(direction * (price - stop) / symbol.PipSize, 1);
            var targetPips = Math.Round(direction * (target - price) / symbol.PipSize, 1);
            if (stopPips <= 0 || targetPips <= 0)
                return;
            var volume = symbol.VolumeForProportionalRisk(ProportionalAmountType.Balance, Risk, stopPips, RoundingMode.Down);
            if (volume < symbol.VolumeInUnitsMin)
            {
                Print("{0}: el tamaño mínimo del bróker supera el riesgo permitido; no se opera. Hace falta más saldo demo.", symbol.Name);
                return;
            }
            volume = Math.Min(volume, symbol.VolumeInUnitsMax);
            if (symbol.GetEstimatedMargin(side, volume) > Account.FreeMargin / 4)
            {
                Print("{0}: la operación ocuparía demasiado margen; no se opera.", symbol.Name);
                return;
            }
            // El comentario guarda el precio que se veía, para medir después el deslizamiento.
            Check(ExecuteMarketOrder(side, symbol.Name, volume, Mark, stopPips, targetPips, price.ToString("R", CultureInfo.InvariantCulture)), symbol.Name);
        }

        private bool Close(Position position)
        {
            return Check(ClosePosition(position), position.SymbolName);
        }

        private bool Check(TradeResult result, string name)
        {
            if (!result.IsSuccessful)
                Print("{0}: cTrader rechazó la operación ({1}).", name, result.Error);
            return result.IsSuccessful;
        }

        private void CheckLimits()
        {
            if (_note != "")
                return;
            if (Account.Equity < _startBalance * (1 - TotalLimit / 100))
                _note = "límite de pérdida de la prueba alcanzado";
            else if (Account.Equity < _dayEquity * (1 - DailyLimit / 100))
                _note = "límite de pérdida del día alcanzado; vuelve mañana";
            if (_note == "")
                return;
            Print(_note);
            foreach (var position in Positions.FindAll(Mark))
                Close(position);
            Report();
        }

        private void StartDay()
        {
            _day = Today();
            var key = "day" + _day.ToString("yyyyMMdd", CultureInfo.InvariantCulture);
            _dayEquity = Saved(key, Account.Equity);
            _note = "";
            CheckLimits();
        }

        private DateTime Today()
        {
            return Time.Date;
        }

        // Recuerda un valor aunque se reinicie el robot, para que los límites no vuelvan a empezar.
        private double Saved(string key, double value)
        {
            if (RunningMode != RunningMode.RealTime)
                return value;
            key = "Predictor" + Account.Number + key;
            var text = LocalStorage.GetString(key, LocalStorageScope.Type);
            if (text != null)
                return double.Parse(text, CultureInfo.InvariantCulture);
            LocalStorage.SetString(key, value.ToString("R", CultureInfo.InvariantCulture), LocalStorageScope.Type);
            LocalStorage.Flush(LocalStorageScope.Type);
            return value;
        }

        // Envía el estado y las últimas operaciones cerradas; repetirlas no las duplica.
        private void Report()
        {
            _lastReport = Time;
            if (RunningMode != RunningMode.RealTime)
                return;
            Call("POST", "/api/robot/status", new
            {
                balance = Account.Balance,
                equity = Account.Equity,
                currency = Account.Asset.Name,
                note = _note,
                trades = History.Where(t => t.Label == Mark).OrderByDescending(t => t.ClosingTime).Take(300).Select(t => new
                {
                    position_id = t.PositionId,
                    symbol = t.SymbolName,
                    side = t.TradeType == TradeType.Buy ? "buy" : "sell",
                    opened_at = Iso(t.EntryTime),
                    closed_at = Iso(t.ClosingTime),
                    entry = t.EntryPrice,
                    close = t.ClosingPrice,
                    expected = Number(t.Comment),
                    gross = t.GrossProfit,
                    costs = t.NetProfit - t.GrossProfit,
                    net = t.NetProfit,
                }).ToArray(),
            });
        }

        private JsonElement? Call(string method, string path, object body)
        {
            var request = new HttpRequest(new Uri(AppUrl.TrimEnd('/') + path)) { Timeout = TimeSpan.FromSeconds(20) };
            if (method == "POST")
            {
                request.Method = HttpMethod.Post;
                request.Body = JsonSerializer.Serialize(body);
                request.Headers.Add("Content-Type", "application/json");
            }
            var response = Http.Send(request);
            if (response.IsSuccessful)
                return JsonDocument.Parse(response.Body).RootElement;
            Print("La aplicación no ha contestado bien a {0} ({1}): {2}", path, response.StatusCode, response.Body);
            return null;
        }

        private static double Seconds(DateTime time)
        {
            return (time - new DateTime(1970, 1, 1)).TotalSeconds;
        }

        private static string Iso(DateTime time)
        {
            return time.ToString("yyyy-MM-ddTHH:mm:ss", CultureInfo.InvariantCulture) + "+00:00";
        }

        private static double? Number(string text)
        {
            double value;
            return double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out value) ? value : (double?)null;
        }
    }
}
