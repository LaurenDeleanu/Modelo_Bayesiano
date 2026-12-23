import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
import threading
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Import Logic
from src.live_data import LiveDataProvider
from src.sentiment_model import SentimentModel
from src.bayesian_engine import BayesianEngine

# Configuración de la aplicación
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class ModernBayesianApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Configuración de la ventana
        self.title("Predictor Bayesiano de Acciones Pro 🚀")
        self.geometry("1300x850")
        
        # Datos y Modelo
        self.sm = SentimentModel()
        self.model_loaded = False
        self.load_model_weights()
        
        self.current_ticker = "KO"
        # ACTUALIZADO: Se agregaron materias primas e índices
        self.default_assets = ["KO", "JNJ", "PEP", "NVDA", "SPY", "GC=F", "SI=F", "CL=F", "BTC-USD"]
        
        # Diseño de cuadrícula (Barra lateral vs Principal)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        self.create_sidebar()
        self.create_main_area()
        
        # Marcador de posición inicial para el gráfico
        self.plot_placeholder()

    def load_model_weights(self):
        # Permitir ejecución sin modelo (caer en neutral)
        try:
            if self.sm.load_model("data/rf_model_kaggle.pkl", "data/tfidf_kaggle.pkl"):
                self.model_status = "Modelo: Kaggle (Optimizado)"
                self.model_loaded = True
            elif self.sm.load_model("data/rf_model.pkl", "data/tfidf.pkl"):
                self.model_status = "Modelo: Predeterminado (VADER)"
                self.model_loaded = True
            else:
                self.model_status = "Modelo: Ninguno (Solo Acción del Precio)"
        except Exception as e:
             print(f"Advertencia de carga del modelo: {e}")
             self.model_status = "Modelo: Error (Solo Acción del Precio)"

    def create_sidebar(self):
        self.sidebar_frame = ctk.CTkFrame(self, width=220, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        
        # Título
        title_label = ctk.CTkLabel(self.sidebar_frame, text="Observatorio", font=ctk.CTkFont(size=20, weight="bold"))
        title_label.grid(row=0, column=0, padx=20, pady=20)
        
        # --- Selector de Temporalidad (ACTUALIZADO) ---
        self.interval_var = ctk.StringVar(value="1d")
        
        lbl_tf = ctk.CTkLabel(self.sidebar_frame, text="Temporalidad:", font=ctk.CTkFont(size=12, weight="bold"))
        lbl_tf.grid(row=1, column=0, sticky="w", padx=20, pady=(0, 5))
        
        tf_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        tf_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 15))
        
        r1 = ctk.CTkRadioButton(tf_frame, text="Diario (1D)", variable=self.interval_var, value="1d")
        r1.pack(anchor="w", pady=2)
        r2 = ctk.CTkRadioButton(tf_frame, text="Horario (1H)", variable=self.interval_var, value="1h")
        r2.pack(anchor="w", pady=2)
        r3 = ctk.CTkRadioButton(tf_frame, text="Minutos (15m)", variable=self.interval_var, value="15m")
        r3.pack(anchor="w", pady=2)

        # --- Lista de Activos ---
        self.scroll_frame = ctk.CTkScrollableFrame(self.sidebar_frame, label_text="Activos")
        self.scroll_frame.grid(row=3, column=0, padx=20, pady=10, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(3, weight=1)
        
        for ticker in self.default_assets:
            # Nombres descriptivos
            name = ticker
            if ticker == "GC=F": name = "Oro (" + ticker + ")"
            if ticker == "SI=F": name = "Plata (" + ticker + ")"
            if ticker == "CL=F": name = "Petróleo (" + ticker + ")"
            
            btn = ctk.CTkButton(self.scroll_frame, text=name, command=lambda t=ticker: self.select_asset(t), 
                                fg_color="transparent", border_width=1, text_color=("gray10", "#DCE4EE"), anchor="w")
            btn.pack(pady=5, padx=5, fill="x")
            
        # Entrada Manual
        input_label = ctk.CTkLabel(self.sidebar_frame, text="Ticker personalizado:")
        input_label.grid(row=4, column=0, padx=20, pady=(10, 0), sticky="w")
        
        self.ticker_entry = ctk.CTkEntry(self.sidebar_frame, placeholder_text="ej. MSFT")
        self.ticker_entry.grid(row=5, column=0, padx=20, pady=5)
        
        search_btn = ctk.CTkButton(self.sidebar_frame, text="Analizar Predicción", command=self.on_manual_search, fg_color="#2CC985", text_color="black")
        search_btn.grid(row=6, column=0, padx=20, pady=20)
        
        # Pie de página
        footer_label = ctk.CTkLabel(self.sidebar_frame, text=self.model_status, font=ctk.CTkFont(size=10), text_color="gray")
        footer_label.grid(row=7, column=0, padx=20, pady=10)

    def create_main_area(self):
        self.main_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew")
        self.main_frame.grid_rowconfigure(0, weight=3) # Área del gráfico
        self.main_frame.grid_rowconfigure(1, weight=1) # Área de información
        self.main_frame.grid_columnconfigure(0, weight=1)
        
        # Marco del Gráfico
        self.chart_frame = ctk.CTkFrame(self.main_frame)
        self.chart_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
        
        # Marco de Información
        self.info_frame = ctk.CTkFrame(self.main_frame)
        self.info_frame.grid(row=1, column=0, padx=20, pady=(0, 20), sticky="nsew")
        
        # Widgets de Información (Métricas)
        self.create_info_widgets()

    def create_info_widgets(self):
        self.info_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)
        self.card_pred = self.create_metric_card(0, "Predicción (Sig. Vela)")
        self.card_sent = self.create_metric_card(1, "Sentimiento de Noticias")
        self.card_vol = self.create_metric_card(2, "Impulso de Volumen")
        self.card_conf = self.create_metric_card(3, "Confianza Bayesiana")

    def create_metric_card(self, col, title):
        frame = ctk.CTkFrame(self.info_frame, fg_color=("gray85", "gray17"))
        frame.grid(row=0, column=col, padx=10, pady=10, sticky="nsew")
        
        lbl_title = ctk.CTkLabel(frame, text=title, font=ctk.CTkFont(size=12, weight="bold"))
        lbl_title.pack(pady=(15, 5))
        
        lbl_value = ctk.CTkLabel(frame, text="---", font=ctk.CTkFont(size=22))
        lbl_value.pack(pady=5)
        
        lbl_sub = ctk.CTkLabel(frame, text="", font=ctk.CTkFont(size=12))
        lbl_sub.pack(pady=(0, 15))
        
        return {"value": lbl_value, "sub": lbl_sub}

    def plot_placeholder(self):
        fig, ax = plt.subplots(figsize=(5, 4), facecolor='#2b2b2b')
        ax.set_facecolor('#2b2b2b')
        ax.text(0.5, 0.5, "Listo para Analizar", color='gray', ha='center', fontsize=14)
        ax.axis('off')
        
        self.canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def select_asset(self, ticker):
        self.ticker_entry.delete(0, tk.END)
        self.ticker_entry.insert(0, ticker)
        self.on_manual_search()

    def on_manual_search(self):
        ticker = self.ticker_entry.get().strip().upper()
        if not ticker: return
        self.set_loading(True, ticker)
        threading.Thread(target=self.run_analysis, args=(ticker,), daemon=True).start()

    def set_loading(self, is_loading, ticker=""):
        if is_loading:
            self.title(f"Analizando {ticker}...")
            self.card_pred['value'].configure(text="Cargando...")
        else:
            self.title("Predictor Bayesiano de Acciones Pro 🚀")

    def run_analysis(self, ticker):
        try:
            # Obtener Intervalo
            interval = self.interval_var.get()
            
            # 1. Obtener Datos
            provider = LiveDataProvider(ticker)
            # Obtener una cantidad razonable de velas
            days = 100 if interval == '1d' else 5
            
            df = provider.get_market_data(lookback_days=days, interval=interval)
            
            # Obtener Noticias
            news = provider.get_latest_news()
            
            # 2. Lógica (Sentimiento + Bayesiano)
            # Usar 3.0 por defecto (neutral) si no hay texto
            score = 3.0
            sentiment_label = "Neutral"
            
            if not news.empty and self.model_loaded:
                titles = news['clean_title'].str.slice(0, 200).tolist() # Limitar cadenas
                if titles:
                    raw_scores = self.sm.predict_sentiment(titles)
                    score = float(np.mean(raw_scores))
            
            # 3. Calentamiento del Motor Bayesiano
            initial_price = df.iloc[0]['Close']
            engine = BayesianEngine(initial_price=initial_price)
            
            for i in range(len(df) - 1):
                engine.update(df.iloc[i]['Close'], relative_volume=df.iloc[i]['RelativeVol'])
                engine.predict_next()
            
            # Estado más reciente
            last_close = df.iloc[-1]['Close']
            last_rel_vol = df.iloc[-1]['RelativeVol']
            engine.update(last_close, relative_volume=last_rel_vol)
            
            # Pronóstico
            pred_mu, pred_sigma_sq = engine.predict_next(
                sentiment_score=score,
                prev_sentiment_score=3,
                relative_volume=last_rel_vol
            )
            sigma = np.sqrt(pred_sigma_sq)
            
            result = {
                "ticker": ticker,
                "df": df,
                "current": last_close,
                "predicted": pred_mu,
                "sentiment": score,
                "vol_rel": last_rel_vol,
                "sigma": sigma,
                "interval": interval
            }
            
            self.after(0, self.display_results, result)
            
        except Exception as e:
            print("Error de Análisis:", e)
            self.after(0, lambda: messagebox.showerror("Error de Análisis", f" No se pudo analizar {ticker}.\n{str(e)}"))
        finally:
            self.after(0, lambda: self.set_loading(False))

    def display_results(self, data):
        current = data['current']
        pred = data['predicted']
        sigma = data['sigma']
        delta = pred - current
        pct = (delta / current) * 100
        
        # 1. Predicción
        color = "#2CC985" if delta > 0 else "#FF4757" # Verde / Rojo
        sign = "+" if delta > 0 else ""
        self.card_pred['value'].configure(text=f"{current:.2f} ➔ {pred:.2f}", text_color=color)
        self.card_pred['sub'].configure(text=f"{sign}{delta:.2f} ({sign}{pct:.2f}%) objetivo", text_color=color)
        
        # 2. Sentimiento
        score = data['sentiment']
        sent_color = "gray"
        if score > 3.5: sent_color = "#2CC985"
        elif score < 2.5: sent_color = "#FF4757"
        
        self.card_sent['value'].configure(text=f"{score:.2f}/5.0", text_color=sent_color)
        self.card_sent['sub'].configure(text="Sesgo de Noticias")
        
        # 3. Volumen
        vol = data['vol_rel']
        vol_txt = "Normal"
        if vol > 1.5: vol_txt = "Pico (Alta Convicción)"
        elif vol < 0.8: vol_txt = "Baja Liquidez"
        
        self.card_vol['value'].configure(text=f"{vol:.2f}x", text_color="white")
        self.card_vol['sub'].configure(text=vol_txt)
        
        # 4. Confianza
        self.card_conf['value'].configure(text=f"± {sigma:.2f}", text_color="#0984e3")
        self.card_conf['sub'].configure(text="Rango Estadístico (1σ)")
        
        # Gráfico
        self.render_chart(data['df'], data['ticker'], pred, sigma, data['interval'])

    def render_chart(self, df, ticker, predicted_price, sigma, interval):
        # Limpiar Marco del Gráfico
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
            
        # Tema
        mc = mpf.make_marketcolors(up='#2CC985', down='#FF4757', edge='inherit', wick='inherit', volume='in', ohlc='inherit')
        s = mpf.make_mpf_style(marketcolors=mc, base_mpf_style='nightclouds', gridstyle='dotted')
        
        # Gráfico
        title = f"{ticker} | {interval.upper()} | Último: {df.iloc[-1]['Close']:.2f}"
        
        # Solución alternativa para graficar la predicción
        fig, axlist = mpf.plot(
            df.tail(60), # Mostrar las últimas 60 velas
            type='candle',
            style=s,
            volume=True,
            returnfig=True,
            title=title,
            figsize=(10, 5),
            tight_layout=True,
            hlines=dict(hlines=[predicted_price], colors=['cyan'], linestyle='-.', linewidths=[1.5], alpha=0.8),
        )
        
        # Agregar anotación de texto para la predicción
        ax = axlist[0]
        ax.text(0, predicted_price, f" OBJETIVO: {predicted_price:.2f}", color='cyan', fontsize=9, transform=ax.get_yaxis_transform(), va='center')
        
        # Incrustar en Tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

if __name__ == "__main__":
    try:
        app = ModernBayesianApp()
        app.mainloop()
    except Exception as e:
        messagebox.showerror("Error Fatal", f"La aplicación se cerró inesperadamente: {e}")

