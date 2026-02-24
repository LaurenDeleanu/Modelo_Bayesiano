import numpy as np

class BayesianEngine:
    """
    Implementa una actualización Bayesiana simple similar a un Filtro de Kalman 1D para la predicción de precios.
    Asume que el Precio ~ N(mu, sigma^2).
    """
    def __init__(self, initial_price, process_variance=1e-4, measurement_variance=1e-3, sentiment_factor=0.001, sentiment_delta_factor=0.005, volume_impact_factor=1.0):
        """
        :param volume_impact_factor: Multiplicador para el efecto del volumen en el sesgo.
        """
        self.mu = initial_price 
        self.sigma_sq = measurement_variance 
        
        self.process_variance = process_variance
        self.base_measurement_variance = measurement_variance # Almacenar varianza base
        self.measurement_variance = measurement_variance
        
        self.sentiment_factor = sentiment_factor
        self.sentiment_delta_factor = sentiment_delta_factor
        self.volume_impact_factor = volume_impact_factor
        
        self.history = [self.mu]

    def predict_next(self, sentiment_score=3, prev_sentiment_score=3, relative_volume=1.0):
        """
        Predice el siguiente estado (a priori) usando Momentum de Sentimiento + Ponderación por Volumen.
        :param relative_volume: Relación de Vol. Actual / Vol. Promedio (ej. 1.5 = 50% mayor a lo normal)
        """
        # 1. Extrapolación del Estado
        self.sigma_sq += self.process_variance
        
        # 2. Aplicar Sesgo de Sentimiento (Factor Dual)
        delta = sentiment_score - prev_sentiment_score
        raw_diff = sentiment_score - 3
        
        # El volumen actúa como un amplificador para el sesgo
        amp = max(0.5, relative_volume * self.volume_impact_factor) 
        
        momentum_bias = delta * self.sentiment_delta_factor * amp * self.mu
        raw_bias = raw_diff * self.sentiment_factor * amp * self.mu
        
        total_bias = momentum_bias + raw_bias
        
        # Desplazar la media
        self.mu += total_bias
        
        return self.mu, self.sigma_sq

    def update(self, observed_price, relative_volume=1.0):
        """
        Actualiza la creencia (posterior) tras observar el cierre real de la vela.
        :param relative_volume: Utilizado para ajustar la varianza de la medición.
        """
        # Hipótesis de Volumen:
        # Alto Volumen -> Movimiento "Verdadero" -> Menor ruido de medición (confiar más en la observación)
        # Bajo Volumen -> "Ruido" -> Mayor ruido de medición (confiar más en el prior)
        
        # Varianza Ajustada = Base / volumen_relativo
        # ej. Vol=2.0 -> Var=Base/2 (Confiar en la observación 2 veces más)
        # ej. Vol=0.5 -> Var=Base/0.5 (Confiar en la observación 2 veces menos)
        
        adj_measurement_variance = self.base_measurement_variance / max(0.1, relative_volume)
        
        # Ganancia de Kalman
        K = self.sigma_sq / (self.sigma_sq + adj_measurement_variance)
        
        # Actualizar Media (Posterior)
        residual = observed_price - self.mu
        self.mu = self.mu + K * residual
        
        # Actualizar Varianza (Posterior)
        self.sigma_sq = (1 - K) * self.sigma_sq
        
        self.history.append(self.mu)
        return self.mu, self.sigma_sq

    def get_state(self):
        return self.mu, np.sqrt(self.sigma_sq)

if __name__ == "__main__":
    # Prueba de Simulación
    engine = BayesianEngine(initial_price=100.0)
    
    print(f"Inicial: {engine.get_state()}")
    
    # Escena 1: Buenas Noticias (Puntaje 5) -> Esperamos que el precio suba
    pred_mu, pred_std = engine.predict_next(sentiment_score=5)
    print(f"Predicción tras Buenas Noticias: {pred_mu:.2f} (Sesgo aplicado)")
    
    # El precio real salta
    observed = 101.5
    post_mu, post_std = engine.update(observed)
    print(f"Observado {observed}. Posterior: {post_mu:.2f}")
    
    # Escena 2: Malas Noticias (Puntaje 1) -> Esperamos caída
    pred_mu, pred_std = engine.predict_next(sentiment_score=1)
    print(f"Predicción tras Malas Noticias: {pred_mu:.2f} (Sesgo aplicado)")
    
    # El precio real cae
    observed = 99.0
    post_mu, post_std = engine.update(observed)
    print(f"Observado {observed}. Posterior: {post_mu:.2f}")
