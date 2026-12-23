# ¿Hacia dónde irá la próxima vela?

## Conclusión

- **La dirección apenas se puede anticipar.** Los mejores motores aciertan cerca del 53 % de las velas diarias y del 51 % de las de 1 hora. En diario, decir siempre «sube» acierta lo mismo (52,8 %).
- **Hay una señal real, pero minúscula.** Mejora la probabilidad que se enseña un 0,1 %, no el número de aciertos.
- **El rango sí es fiable; la dirección es orientativa.** La web muestra la más probable con su probabilidad, que suele quedar entre el 50 % y el 55 %, y el registro comprueba si se cumple.

## Qué se probó

`scripts/direction_study.py`, con 18 activos y tres temporalidades. Las reglas están al principio del script y el detalle, en `data/estudio_direccion.json`. Cifras con datos recientes: diario desde 2016, 1 hora el último año y 15 minutos el último mes.

| Motor | En qué se fija | Aciertos 1 día | 1 hora | 15 min | AUC 1 día | 1 hora | 15 min |
|---|---|---|---|---|---|---|---|
| Base | nada: la frecuencia de subidas | 52,7 % | 50,2 % | 51,0 % | 0,502 | 0,505 | 0,506 |
| Bayesiano | el motor de volatilidad | 52,5 % | 49,8 % | 51,4 % | 0,509 | 0,501 | 0,515 |
| Tendencia | movimientos acumulados, hasta un año | 52,9 % | 50,2 % | 50,9 % | 0,520 | 0,514 | 0,509 |
| Rebote | excesos de las últimas velas | 52,4 % | 50,7 % | 51,6 % | 0,517 | 0,517 | 0,518 |
| Mercado | bolsa, VIX, tipos y dólar; en intradía, bolsa y bitcoin | 52,6 % | 49,8 % | 50,9 % | 0,499 | 0,507 | 0,509 |
| Todo | lo anterior, calendario y hora | 52,3 % | 50,7 % | 51,0 % | 0,518 | 0,517 | 0,514 |
| Árboles de decisión | lo mismo, sin suponer relaciones lineales | 52,5 % | 50,7 % | 51,4 % | 0,519 | 0,518 | 0,517 |
| Situaciones parecidas | qué pasó tras las 500 más parecidas | 51,8 % | 50,6 % | 50,6 % | 0,511 | 0,510 | 0,501 |
| **Mezcla** (elegida) | media de los siete anteriores | 52,7 % | 50,7 % | 51,4 % | 0,520 | 0,518 | 0,515 |
| **Sencillo** (el de la web) | tendencia y rebote | 52,8 % | 50,5 % | 51,0 % | 0,520 | 0,517 | 0,514 |

Un AUC de 0,50 es azar. La base es la frecuencia con la que cada activo ha subido hasta ese momento, sin mirar la situación actual.

- **Elegida con los datos antiguos:** la mezcla, en las tres temporalidades. Se confirma en diario y en 1 hora; en 15 minutos, no.
- **Cuando el motor está más seguro** (el 10 % de velas más claras en los datos antiguos), la mezcla acierta el 55,3 % en diario, pero la base acierta el 54,7 % en esas mismas velas. En 1 hora, 53,0 % frente a 51,8 %.
- **En las velas que se salen del rango del 77,5 %**, que son las que más importan, acierta el 52,3 % en diario (la base, el 51,8 %) y el 50,0 % en 1 hora.
- **Las noticias** no anticipan la vela siguiente (`scripts/news_study.py`).

## Qué usa la web

La versión sencilla (última fila): una regresión con los movimientos recientes del propio activo. Rinde como la mezcla y no necesita otros datos. Se añadió después de ver los resultados, así que sus cifras son orientativas.

Los coeficientes se guardan con la fecha desde la que valen (`data/modelo_direccion.json`), para que la evaluación de la web nunca use los que ya habían visto esas velas. Volver a ejecutar el estudio los actualiza.

## Cómo se verifica

El registro (`src/journal.py`) guarda la dirección y el rango de la vela que aún no ha cerrado y, cuando cierra, anota qué ocurrió. La web compara los aciertos con los que prometía el modelo, con decir siempre «sube» y con seguir el sentimiento de las noticias.

Hace falta paciencia: distinguir un 52 % de aciertos del azar exige unas 2.400 velas independientes, y las de activos que se mueven juntos no lo son.
