# Guía: una persona por cada persona real

Versión 1 · para la grabación de práctica

Esta guía explica qué hacer en una grabación del Data Engine, en qué orden y cómo saber que terminó. Léala
completa una vez antes de empezar (unos 15 minutos). La tiene siempre a mano en la pestaña **Guía** de la
herramienta. La última sección es una referencia rápida.

---

## 1. El objetivo

Una grabación es el mismo rato de un gimnasio filmado por varias cámaras a la vez (en la práctica: 5 minutos y
7 cámaras). Al terminar, en la herramienta debe haber **una persona por cada persona real** que estuvo en la
sala. Cada una debe tener **todas** las imágenes de esa persona real, de todas las cámaras y de todo el tiempo que
estuvo allí, y **ninguna imagen de otra persona**.

Los dos errores posibles no pesan lo mismo:

- **Dos personas reales bajo un mismo nombre es grave.** Una persona mezclada con otra estropea todo lo que se
  aprenda de ella. Evitarlo es lo más importante de su trabajo.
- **Una persona real partida en dos solo está incompleta.** Es un defecto menor.

Por eso, ante la duda, **no junte nada**: es mejor dejar dos partes separadas que unir a dos personas distintas.

Al final, su resultado se compara con una solución correcta conocida: dónde estuvo cada persona en la sala a lo
largo del tiempo. Usted recibe comentarios sobre qué persona, en qué momento y qué estaba mal.

---

## 2. Cómo organiza la herramienta lo que vieron las cámaras

La herramienta usa cuatro palabras. Aparecen en toda la pantalla:

| En pantalla | Qué es |
|---|---|
| **Detección** | Una imagen: el recuadro alrededor de una persona en la imagen de una cámara, en un momento. |
| **Tracklet** | Las detecciones seguidas de una misma persona en **una sola cámara**, mientras esa cámara la sigue. Cuando la cámara la pierde, el tracklet termina y empieza otro. |
| **Track** | Tracklets de varias cámaras que muestran a la misma persona durante un mismo período continuo. Solo agrupa lo que se ve; usted no trabaja con tracks. |
| **Persona** (o **Identidad**) | La persona real a lo largo de toda la grabación, con todos sus tracklets. Se muestra como «Persona 12». Las cámaras se llaman «golden-0» a «golden-6». |

Los errores siempre tienen una de estas tres formas:

- **una persona partida en varias filas** (hay que **unirlas**). Es lo más frecuente;
- **un tracklet en la persona equivocada** (hay que **sacarlo**);
- **un tracklet que cambia de persona** a mitad de camino, porque la cámara saltó de una persona a otra que pasaba
  cerca (hay que **separarlo** en el momento del cambio).

**La máquina ya hizo un primer intento, y es bastante bueno.** Casi todo está ya en su sitio. Su trabajo es
**revisar y corregir**, empezando por lo que la herramienta le señala como dudoso.

**Sus respuestas valen al instante y se pueden deshacer.** No hay que guardar nada al final. Cada respuesta
aparece a la derecha en **Respuestas recientes**, con **Deshacer**. La tecla **Z** deshace la última. La pestaña
**Historial** muestra todas sus respuestas.

**Antes de confirmar, la herramienta le muestra qué va a cambiar** (una línea de vista previa). Léala siempre.

---

## 3. Lo que va a encontrar

1. En **Grabaciones** está solo su grabación. Haga clic en su nombre.
2. Se abre **Trabajo**. La primera vez dice «Preparando la grabación…» durante unos segundos y luego aparece el
   cuadro **Cómo funciona Trabajo**. Léalo y pulse **Empezar**.

![El cuadro «Cómo funciona Trabajo» la primera vez](images/trabajo_primera_vez.png)

3. Vaya a **Personas**. Verá unas **40 filas** (pestaña **Personas (40)**) y una pestaña **Sin asignar** con
   cientos de trozos pequeños. Hay bastantes menos personas reales que filas:
   - **las primeras 13 filas** son personas grandes, con miles de detecciones, vistas por 5–7 cámaras casi todo
     el rato. Son casi completas;
   - **las otras filas** son trozos: unos cientos de detecciones, casi siempre una sola cámara y un rato corto.
     Muchos son **un pedazo de una de las personas grandes** que hay que unir;
   - algunas personas grandes tienen **imágenes de otra persona mezcladas**, y eso hay que sacarlo.

![La página Personas](images/personas.png)

Arriba a la derecha, **Imágenes** cambia el tamaño de las imágenes: use **grandes** si no distingue bien la ropa.
En cualquier imagen: **K** muestra u oculta el esqueleto, **C** muestra la imagen completa de la cámara (para ver
quién está cerca) y **L** activa una lupa.

---

## 4. Los pasos, en orden

Trabaje **persona por persona**: así conoce bien a cada una antes de decidir qué trozos son suyos.

### Paso 1. Las personas grandes: sacar lo que no es suyo

En **Personas**, con el orden **Las que más aparecen primero**, haga clic en el nombre de la primera fila
(«Persona 3»). Se abre su página. Primero mire sus imágenes de arriba hasta que la reconozca: ropa, pelo,
calzado, complexión.

Luego mire el recuadro **Qué falta para esta persona**:

![El recuadro «Qué falta para esta persona»](images/que_falta.png)

**a) Preguntas abiertas.** Si dice «N preguntas abiertas sobre esta persona», haga clic en la primera. Trabajo le
hace solo las preguntas de esta persona («Preguntas abiertas sobre Persona N: quedan 3») y luego lo trae de
vuelta a su página. Cómo responder cada tipo de pregunta: sección 5.

**b) Mira estos primero.** Encima de la lista de tracklets hay un recuadro **Mira estos primero**: los tracklets
que menos se parecen al resto de la persona. Haga clic en el primero. Se abre una barra **Sospechoso 1 de N**:

![«Mira estos primero» y la barra «Sospechoso 1 de N»](images/mira_estos_primero.png)

Para cada sospechoso, mire sus imágenes:
- si es esta persona: **✓ Está bien: es Persona N**;
- si es otra persona todo el rato: **No es esta persona** (1) y elija a dónde va (vea «¿A dónde van?» en la
  sección 5);
- si empieza siendo esta persona y luego es otra: **Separar…** (3), y siga la explicación de la pregunta b de la
  sección 5;
- si no está seguro: no haga nada y pase al siguiente con **▶**.

**c) Lo demás.** **Completa**, **Cubierta** y **Toda la grabación** casi siempre tienen ✓ en las personas grandes.
Si **Completa** dice **Podría ser Persona M**, lo verá en el paso 2.

Vuelva con **← Todas las personas** y siga con la fila siguiente, hasta terminar las 13 grandes.

**Atención:** la etiqueta verde **terminada** junto al título la pone la herramienta con sus propias
comprobaciones. Puede decir «terminada» y tener todavía preguntas abiertas o imágenes de otra persona. Revise
cada persona aunque diga terminada.

![Una persona «terminada» que todavía tiene preguntas abiertas](images/persona_terminada_con_preguntas.png)

### Paso 2. Los trozos: unirlos a su persona

Ahora las filas pequeñas, de arriba abajo. Para cada una, abra su página y mire **Qué falta para esta persona**:

- **Preguntas abiertas** «¿Cuáles de estas N son la misma persona que Persona M?»: haga clic y respóndalas
  (sección 5, pregunta a). Es la forma más rápida de unir trozos.
- **Completa: no falta nadie** con **Podría ser Persona M**: pulse **Abrir** para ver a Persona M. Si es la misma
  persona real, vuelva y pulse **Es la misma persona que…** (3), elija a Persona M, lea la vista previa y
  confirme. Si no lo es o no está seguro, no haga nada.

Un trozo que se une desaparece de la lista (sus imágenes pasan a la otra persona). Un trozo que es una persona
real distinta, que estuvo poco rato, se queda como su propia fila: está bien.

**Cómo estar seguro antes de unir:** mire varias imágenes de cada una (**Ver más de cerca ▸**). Dos personas con
camiseta negra no son la misma persona por la camiseta: busque el pelo, el calzado, el pantalón, la complexión, lo
que lleva en las manos. Si las dos aparecen **al mismo tiempo** en lugares distintos, son dos personas. Si duda,
no las una.

### Paso 3. Lo que quede en Trabajo

Vaya a **Trabajo** y responda las preguntas que queden, una a una, hasta que diga **Por ahora no queda nada que
preguntar.**

### Paso 4. Sin asignar: solo las sugerencias fuertes

En **Personas**, pestaña **Sin asignar**. Cada recuadro es un trozo que no pertenece a nadie. Debajo de algunos,
la herramienta propone a quién pertenece: **Sugerida: Persona N**, con **sugerencia fuerte**, **media** o
**débil**, y una imagen de esa persona al lado para comparar.

![Un trozo sin asignar con su sugerencia](images/sin_asignar.png)

En esta práctica, responda solo los que tienen **sugerencia fuerte**:
- si es claramente esa persona: **Es Persona N** (Y);
- si no lo es: **No es Persona N** (X);
- si no está seguro: **No estoy seguro: luego** (Q).

Los demás déjelos como están.

### Paso 5. Volver a lo que dejó apartado

Lo que respondió con «No lo sé» o saltó queda **apartado**. En **Trabajo**, arriba a la derecha, aparece
**Apartadas por ti: N**; en la página de cada persona aparece bajo **Apartadas (no lo sé o saltadas)** con
**Volver a mirar**. Ahora que conoce a la gente, responda las que pueda.

---

## 5. Cómo responder cada pregunta

Cada pregunta trae las imágenes de las que trata y los botones abajo. Siempre tiene dos salidas además de
responder: **No lo sé** (4) y **Saltar** (N).

**a) «¿Cuáles de estas N son la misma persona que Persona M?»**
Arriba está Persona M; debajo, tarjetas numeradas. En cada tarjeta: **La misma** (Y), **No es la misma** (X) o
**No lo sé** (Q). **Ver más de cerca ▸** despliega una tarjeta con muchas más imágenes: úselo siempre que dude.
**Ninguno de los demás es Persona M** (Mayús+X) marca de una vez las tarjetas sin marcar. Cuando todas tengan
respuesta, lea la vista previa y pulse **Listo** (Enter).

![Pregunta «¿Cuáles de estas 5 son la misma persona…?»](images/pregunta_compara.png)

**b) «¿Este tracklet de golden-5 cambia de persona? Mira cerca de 2:49.5.»**
El tracklet se abre como una tira de imágenes, acercada a ese momento. **Todo el carril** muestra el tracklet
entero; **🔍 N en medio** acerca la vista entre dos imágenes. Recórralo entero, no solo el momento indicado.
- Si es la misma persona todo el rato: **Sin cambios: una sola persona todo el tiempo** (Y).
- Si cambia de persona: pulse **✂ Empieza aquí** en la primera imagen de la otra persona. Abajo aparece
  **2 partes: ¿quién es cada una?**, con una persona propuesta para cada parte (marcada «sugerida»). **Revise cada
  propuesta**: pulse **¿quién?** para elegir otra persona, o **Todavía no lo sé (dejar sin asignar)** si no sabe
  quién es esa parte. Lea la vista previa y confirme.

![Pregunta «¿Este tracklet cambia de persona?» con la tira de imágenes](images/pregunta_cambia.png)

**c) «¿Es una persona? golden-6, 408 detecciones.»**
**Sí, es una persona** (Y) o **No es una persona** (2). No es una persona: un reflejo en un espejo, un cartel, una
máquina.

![Pregunta «¿Es una persona?»](images/pregunta_es_persona.png)

**d) «Algunos de estos tracklets de Persona M pueden ser otra persona.»**
Los sospechosos aparecen ya seleccionados, con imágenes del resto de Persona M para comparar. Si alguno es otra
persona: deje seleccionado solo ese y pulse **No es esta persona** (1). Si todos son Persona M: **Son todos
Persona M** (Y).

**¿A dónde van?** Cuando saca un tracklet, la herramienta pregunta a quién pertenece, con personas sugeridas. Elija
una solo si está seguro; si no, **Todavía no lo sé (dejar sin asignar)**. Lo que no responda queda sin asignar, y
eso está bien.

**Después de responder:** aparece **✓ Esta pregunta quedó resuelta.** y llega la siguiente. Si queda una parte por
responder, la pregunta se queda con una línea **Guardado: … Falta responder: …**.

---

## 6. Cómo saber que terminó

**Con cada persona**, cuando en su página:
- no quedan preguntas abiertas en **Qué falta para esta persona** (o solo las que dejó apartadas porque no lo
  sabe);
- revisó todos los sospechosos de **Mira estos primero**;
- y la etiqueta dice **terminada**, o **resuelta dentro de su tiempo** si la persona llegó tarde o se fue antes
  (eso es correcto).

**Con la grabación**, cuando:
1. hizo los pasos 1 y 2 con cada fila de **Personas**;
2. **Trabajo** dice **Por ahora no queda nada que preguntar.**;
3. respondió las sugerencias fuertes de **Sin asignar**;
4. volvió a mirar lo apartado.

La línea de arriba («… de las detecciones claras resueltas») es una estimación; no hace falta llegar al 100 %.

**Cuánto tarda:** cuente con **unas 4 a 5 horas** para la práctica la primera vez: unos 2–3 minutos por pregunta
cuando mira con cuidado, unas 40 filas que revisar y unas 50 preguntas abiertas al empezar. Vaya con calma: la
calidad importa más que la velocidad.

Cuando termine, avise en el canal de Slack del equipo.

---

## 7. Cuando no está seguro, y lo que nunca debe hacer

**Nunca adivine.** Cada respuesta suya se trata como un hecho visto por una persona.

- **No está seguro → No lo sé** (4; Q en una tarjeta). No se registra nada; la pregunta queda apartada.
- **Todavía no lo miró bien → Saltar** (N). Vuelve más adelante. Ojo: Saltar descarta las marcas de las tarjetas
  que no confirmó con **Listo**. Si tiene una separación empezada u otro cambio sin confirmar, Saltar y No lo sé
  preguntan antes: **Conservarlo y terminarlo** o **Descartarlo**.
- **¿A dónde va?** y no lo sabe → **Todavía no lo sé (dejar sin asignar)**.

**Nunca:**
- diga **La misma**, **Son todos…**, **Es Persona N** o **Está bien: es…** si no está seguro;
- una a dos personas solo porque visten parecido;
- confirme sin leer la vista previa. Si dice que cambian muchas más detecciones de las que esperaba, cancele;
- siga adelante si la vista previa dice **Esto contradice una respuesta anterior** o **Estas respuestas no pueden
  ser todas ciertas** y no sabe cuál está mal: pulse **Cancelar**, responda **No lo sé** y anote la persona y la
  hora;
- cambie las opciones de **Qué pasa con los demás** si aparecen: deje lo que viene **por defecto**.

**Si se equivocó:** **Deshacer** en **Respuestas recientes**, o **Z** para la última.

**Si la herramienta tarda:** las imágenes pueden tardar unos segundos en aparecer (se ven grises); espere. Si
abajo aparece una franja que dice **Puede estar trabado**, avise.

**Preguntas:** escríbalas en el canal de Slack del equipo, con la persona («Persona 12»), la hora y, si puede,
una captura de pantalla.

---

## 8. Referencia rápida

**Las páginas**

| Página | Para qué |
|---|---|
| **Grabaciones** | Abrir su grabación. |
| **Trabajo** | Las preguntas, una a la vez. |
| **Personas** | Todas las personas (pestaña **Personas**) y los trozos sin dueño (pestaña **Sin asignar**). |
| **Persona N** (clic en un nombre) | Una persona a fondo: **Qué falta para esta persona**, **Mira estos primero**, sus tracklets. |
| **Historial** | Todas sus respuestas, con Deshacer. |
| **Guía** | Esta guía. |
| **Ayuda** | Las cuatro palabras y el teclado. |

**Las teclas que conviene aprender primero** (**?** muestra todas las que sirven donde está)

| Tecla | Hace |
|---|---|
| **Y** | Sí: «La misma», «Son todos…», «Sin cambios…», «Sí, es una persona», «Es Persona N» |
| **X** | «No es la misma», «No es Persona N» |
| **4** (o **Q**) | No lo sé |
| **N** | Saltar |
| **1 / 2 / 3** | Con tracklets seleccionados: No es esta persona · No es una persona · Separar… |
| **3** | En la página de una persona, sin nada seleccionado: Es la misma persona que… |
| **Enter** | Confirmar, después de leer la vista previa |
| **Esc** | Cancelar, cerrar |
| **Z** | Deshacer su última respuesta |
| **K / C / L** | Esqueleto · imagen completa de la cámara · lupa |

**Los veredictos de imagen** (puntero sobre la imagen y la letra; la esquina ⚑ abre el mismo menú). Úselos solo
cuando una pregunta se los pida o cuando una imagen claramente no es una persona o mezcla a dos.

| Tecla | Veredicto | Cuándo |
|---|---|---|
| **F** | Está bien | La imagen está bien (quita un veredicto anterior). |
| **P** | No es una persona | Reflejo, cartel, máquina. |
| **M** | Dos personas en una pose | El recuadro mezcla a dos personas. |
| **B** | Pose incorrecta | La persona correcta, pero el esqueleto está mal puesto. |
| **U** | Imagen inservible | Muy borrosa, pequeña o tapada para juzgar. |
| **O** | Es otra persona… | Esta imagen es de otra persona que la del resto del tracklet. |
