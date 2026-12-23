# Prueba en una cuenta demo de cTrader

El robot [`ctrader/PredictorBayesiano.cs`](../ctrader/PredictorBayesiano.cs) opera solo en una cuenta demo con las predicciones de este proyecto. **En una cuenta real se detiene sin hacer nada.**

En cada vela de 1 hora envía a la aplicación las velas de tu bróker, recibe la decisión y la ejecuta:

- Compra o vende si la dirección más probable llega al 52 %. Si no, no opera.
- El stop y el objetivo son los bordes del rango del 77,5 %.
- Si la vela siguiente apunta al mismo lado, mantiene la posición. Si no, la cierra.

## Qué esperar

**Lo normal es que pierda un poco.** La simulación con costes de `scripts/trading_study.py` (unos dos años, cinco mercados) da:

| | |
|---|---|
| Resultado por vela antes de costes | −0,14 puntos básicos: prácticamente nada |
| Coste supuesto por vela | 2,61 puntos básicos |
| Resultado neto por vela | −2,75 ± 0,55 puntos básicos |
| Semanas con ganancia | 20 % |
| Una semana en la cuenta, con el riesgo de fábrica | −1,35 % (entre −3,69 % y +0,57 % en 9 de cada 10) |

El modelo acierta el rango, pero apenas distingue la dirección, y los costes se comen el resto. Unos días sirven para medir lo que la simulación solo supone: el coste real de tu bróker, el deslizamiento, si el rango se cumple con sus precios y si todo aguanta en marcha. No bastan para saber si gana dinero, ni siquiera si acaban en positivo.

## Puesta en marcha

1. Instala cTrader para Windows desde [ctrader.com](https://ctrader.com/) o desde la web de tu bróker, inicia sesión y elige una cuenta **demo**. Con 50.000 € de saldo caben todos los mercados; con 1.000 € casi nada, porque el tamaño mínimo del bróker ya arriesga más del 0,1 %.
2. Abre `run_system.bat` y deja la ventana abierta.
3. En cTrader, entra en **Algo → cBots**, pulsa **Nuevo**, ponle el nombre `PredictorBayesiano` y elige C#.
4. Borra el código de ejemplo, pega el contenido de `ctrader/PredictorBayesiano.cs` y compila con Ctrl+B.
5. Añade una instancia **local** (icono de ordenador) en cualquier gráfico. En la nube no funciona, porque desde allí no se llega a tu ordenador.
6. Revisa los símbolos: cada bróker usa sus nombres (el petróleo puede ser `XTIUSD`, `USOIL` o `WTI`). El robot omite los que no existan y propone en su registro nombres parecidos.
7. Pulsa **Start cBot**. La sección «Prueba en cuenta demo de cTrader» aparece en la web en cuanto se conecta.

Durante la prueba deja encendidos el ordenador (sin suspensión), cTrader y la aplicación.

## Protecciones

| Situación | Qué hace |
|---|---|
| Cuenta real | Se detiene sin operar |
| Cada operación | Arriesga como mucho el 0,1 % de la cuenta en el stop, más el deslizamiento |
| Pierde un 1,5 % en un día | Cierra todo hasta el día siguiente |
| Pierde un 5 % en total | Cierra todo y no vuelve a operar, aunque lo reinicies |
| La aplicación no responde | No abre nada y a los 5 minutos cierra lo que tenga |
| El mercado va a cerrar | Cierra sus posiciones 2 minutos antes |
| Paras el robot | Cierra sus posiciones |

Si se apaga el ordenador, las posiciones abiertas quedan en el bróker con su stop y su objetivo.

El robot solo toca las posiciones que abre él. Los límites se miden sobre toda la cuenta, así que usa una cuenta demo solo para esta prueba.

## Si algo falla

El registro (**Log**) de la instancia explica cada decisión. Los casos más comunes:

- «La aplicación no responde»: abre `run_system.bat`. Si ya está abierta y solo falla a partir de la segunda petición, actualiza cTrader: la versión 5.3.49 tenía ese error.
- «El tamaño mínimo del bróker supera el riesgo permitido»: usa una cuenta demo con más saldo.

## Qué se ha comprobado

El robot compila con la librería de cTrader 5.10.37 y se ha ejecutado contra la aplicación con un bróker simulado, incluidas las protecciones de la tabla, salvo el apagado del ordenador. Dentro de cTrader arranca y conecta con la aplicación. Todavía no ha completado ninguna operación con un bróker de verdad.
