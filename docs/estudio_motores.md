# Modelos profesionales y torneo de motores

Objetivo: que entre el 75 % y el 80 % de los cierres caiga dentro del rango previsto.

## Conclusión

- **El objetivo se alcanza con cualquiera de los motores**, también con el bayesiano actual: basta pedirle el rango del 77,5 % en lugar del 68 %. Cuesta un rango alrededor de un 25 % más ancho.
- **Lo que distingue a un motor de otro es el ancho.** El mejor, una mezcla de cuatro, mejora la puntuación del actual entre un 1,3 % y un 1,6 %. La combinación del bayesiano con un HAR logra casi lo mismo (1,2-1,4 %) y es mucho más sencilla.
- **No hay un motor que dé el 77,5 % con el ancho de hoy.** Con ese ancho, el mejor contiene cerca del 69 % de los cierres, frente al 68 % actual.

La razón es de fondo. Incluso conociendo la volatilidad exacta de la próxima vela, y con movimientos en campana de Gauss, pasar del 68 % al 77,5 % exige un rango un 22 % más ancho (1,21 desviaciones típicas en vez de 0,99). El resto del movimiento es azar que ningún modelo ve.

## Qué usan los profesionales

Los modelos serios no predicen el precio: predicen la **volatilidad**, es decir, cuánto se moverá. El porcentaje de aciertos del rango no los diferencia, porque se elige.

| Modelo | Cómo funciona | Qué dice la investigación |
|---|---|---|
| **EWMA / RiskMetrics** | Media de los movimientos pasados al cuadrado, con más peso a los recientes. | Referencia mínima: sencilla y difícil de superar por mucho. |
| **GARCH y GJR-GARCH** | La volatilidad sube tras un movimiento grande y vuelve poco a poco a su media. GJR reacciona más a las caídas. | Entre 330 variantes, ninguna superó claramente a la básica en divisas; en acciones de IBM sí ganaron las que tratan las caídas aparte ([Hansen y Lunde, 2005](https://econpapers.repec.org/RePEc:jae:japmet:v:20:y:2005:i:7:p:873-889)). |
| **HAR** | Regresión sobre la volatilidad del último día, la última semana y el último mes. | Es la referencia actual. En 1.455 acciones, bien ajustado, ganó al aprendizaje automático usando los mismos datos ([HARd to Beat, 2024](https://arxiv.org/abs/2406.08041)). |
| **Volatilidad implícita** (VIX) | Se extrae del precio de las opciones: lo que el mercado paga hoy por protegerse. | En una revisión de 93 estudios, predijo mejor que los modelos basados en el histórico ([Poon y Granger, 2005](https://rpc.cfainstitute.org/research/financial-analysts-journal/2005/practical-issues-in-forecasting-volatility)). |
| **Aprendizaje automático** (árboles, redes) | Busca relaciones no lineales entre muchas variables. | Resultados divididos: supera a HAR en las acciones del Dow Jones, sobre todo a plazos largos ([Christensen y otros](https://arxiv.org/abs/2601.13014)), pero no en el estudio de 1.455 acciones. |
| **Modelos fundacionales** (Chronos, TimesFM, TTM) | Redes preentrenadas con millones de series, usadas sin ajustar. | Como grupo no superan a los modelos clásicos. Solo uno de nueve mejoró a HAR en todos los plazos, y por poco. Su media con HAR sí iguala al mejor ([estudio de 2026](https://arxiv.org/abs/2607.05291)). |
| **Predicción conforme** | No predice: corrige el ancho de cualquier modelo según sus aciertos recientes. | Garantiza el porcentaje de aciertos a largo plazo aunque el mercado cambie ([Gibbs y Candès, 2021](https://arxiv.org/abs/2106.00170)). |

Nuestro motor ya usa una idea parecida a la última: la corrección con las últimas 1.000 velas.

Sobre la **dirección**, la competición M6, con 100 activos y predicciones en vivo, concluyó que es muy difícil superar al mercado de forma constante ([Makridakis y otros](https://arxiv.org/abs/2310.13357)). Coincide con lo que medimos aquí.

De estos trabajos se han consultado los resúmenes, no los textos completos.

## El torneo

`scripts/engine_study.py`. Las reglas están al principio del script y el detalle, en `data/estudio_motores.json`.

- 18 activos (los 9 de la web y 9 de control), velas de 1 día, 1 hora y 15 minutos.
- Todos los motores reciben la misma corrección para acertar el 77,5 %.
- La puntuación suma el ancho del rango y una multa por lo que se sale. Menos es mejor.
- El ganador se eligió con datos antiguos. La tabla muestra los recientes: diario desde 2016, 1 hora el último año y 15 minutos el último mes.

| Motor | Aciertos | Puntuación, 9 de la web | Puntuación, 9 de control | AUC de movimientos grandes (web) |
|---|---|---|---|---|
| Bayesiano actual | 77,4 % | referencia | referencia | 0,700 |
| EWMA | 77,4 % | +0,6 % (peor) | +0,3 % (peor) | 0,693 |
| GJR-GARCH | 77,2 % | +0,2 % (igual) | +0,2 % (igual) | 0,696 |
| HAR | 77,4 % | −1,1 % | −1,4 % | 0,713 |
| HAR con VIX | 77,4 % | −1,2 % | −1,5 % | 0,715 |
| Árboles de decisión | 77,5 % | −1,3 % | −1,7 % | 0,714 |
| **Mezcla de cuatro** (elegida) | 77,4 % | −1,3 % | −1,6 % | 0,713 |
| Bayesiano + HAR con VIX | 77,4 % | −1,2 % | −1,4 % | 0,711 |

Los aciertos son los de los 9 activos de la web. La última fila se añadió después de ver los demás resultados, así que es orientativa.

La ventaja de HAR viene de una información que el motor actual no usa: el máximo y el mínimo de cada vela, no solo el cierre.

### Límites

- Los aciertos son una media. Por activo, en diario y en 1 hora quedan entre el 76 % y el 79 %; en 15 minutos, con un mes de datos, entre el 75 % y el 82 %. En periodos cortos oscilan más.
- EUR/USD diario se excluye porque sus cierres en Yahoo son erróneos.
- No se han probado modelos fundacionales ni volatilidad implícita propia de cada activo: solo el VIX, que mide la bolsa de EE. UU.

## Qué podría estrechar más el rango

De más a menos prometedor. Son hipótesis: no están probadas aquí.

1. **Calendario de eventos:** resultados de empresas, reuniones de la Fed e inflación. Son fechas conocidas en las que el precio se mueve más.
2. **Volatilidad medida dentro del día:** calcular la de cada día con velas de 1 hora en vez de con sus cuatro precios.
3. **Volatilidad implícita de cada activo:** índices como GVZ (oro) y OVX (petróleo).
4. **Modelos fundacionales** combinados con HAR.
