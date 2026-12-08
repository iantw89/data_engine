# Guía: una persona por cada persona real

Versión 2 · para la grabación de práctica

Esta guía explica qué hacer en una grabación del Data Engine, en qué orden y cómo saber que terminó. Léala
completa una vez antes de empezar (unos 15 minutos). La tiene siempre a mano en la pestaña **Guía** de la
herramienta. La última sección es una referencia rápida.

---

## 1. El objetivo

Una grabación es el mismo rato de un gimnasio filmado por varias cámaras a la vez (en la práctica: 5 minutos y
7 cámaras). Al terminar, en la herramienta debe haber **una fila por cada persona real** que estuvo en la sala.
Cada una debe tener **todas** las imágenes de esa persona real, de todas las cámaras y de todo el tiempo que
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

- **una persona partida en varias filas** (hay que **unirlas**). Es lo más frecuente, con mucho;
- **un tracklet en la persona equivocada** (hay que **sacarlo**);
- **un tracklet que cambia de persona** a mitad de camino, porque la cámara saltó de una persona a otra que pasaba
  cerca (hay que **separarlo** en el momento del cambio).

**La máquina ya hizo un primer intento, y es bastante bueno.** Las personas grandes ya están casi bien. Su trabajo
es **revisar y corregir**, empezando por lo que la herramienta le señala como dudoso.

**Sus respuestas valen al instante y se pueden deshacer.** No hay que guardar nada al final. La pestaña
**Historial** muestra todas sus respuestas, cada una con **Deshacer**. Donde aparece la columna **Respuestas
recientes**, también tiene **Deshacer** y la tecla **Z** deshace la última.

**Antes de confirmar, la herramienta le muestra qué va a cambiar** (una línea de vista previa). Léala siempre.

**Los números no cuadran entre páginas, y no hace falta:** la lista de **Personas**, la página de cada persona y
**Trabajo** cuentan preguntas y trozos de forma distinta. No intente que coincidan.

---

## 3. Lo que va a encontrar

1. En **Grabaciones** está solo su grabación. Haga clic en su nombre.
2. Se abre **Trabajo**. La primera vez dice «Preparando la grabación…» durante unos segundos y luego aparece el
   cuadro **Cómo funciona Trabajo**. Léalo y pulse **Empezar**.

![El cuadro «Cómo funciona Trabajo» la primera vez](images/trabajo_primera_vez.png)

3. Vaya a **Personas**. Verá unas **40 filas** (pestaña **Personas (40)**) y una pestaña **Sin asignar** con
   cientos de trozos pequeños. Hay bastantes menos personas reales que filas:
   - **las primeras 13 filas** son personas grandes, con miles de detecciones, vistas por 5–7 cámaras casi todo
     el rato. Ya están casi bien;
   - **las otras filas** son trozos: unos cientos de detecciones, casi siempre una sola cámara y un rato corto.
     Muchos son **un pedazo de otra persona** (grande o pequeña) que hay que unir. **Aquí está la mayor parte de
     los errores.**

![La página Personas](images/personas.png)

Arriba a la derecha, **Imágenes** cambia el tamaño de las imágenes: use **grandes** si no distingue bien la ropa.
En cualquier imagen: **K** muestra u oculta el esqueleto, **C** muestra la imagen completa de la cámara (para ver
quién está cerca; vuelva a pulsar **C** para quitarla, porque se queda puesta en las páginas siguientes) y **L**
activa una lupa.

---

## 4. Los pasos, en orden

### Paso 1. Las filas pequeñas: unir cada una a su persona (lo más importante)

**La mayor parte del valor de su trabajo está en este paso.** Siga hasta que cada persona real sea una sola fila.

En **Personas**, elija el orden **Con preguntas abiertas primero**. Cada fila con preguntas muestra un botón
**N preguntas abiertas**. Empiece por la primera fila pequeña (pocas cámaras, un rato corto):

1. Haga clic en su nombre. En su página, el recuadro **Qué falta para esta persona** lista sus preguntas
   («N preguntas abiertas sobre esta persona»).
2. Haga clic en la pregunta **«¿Cuáles de estas N son la misma persona que Persona M?»** y respóndala con la regla
   de la sección 5a. Trabajo le hace solo las preguntas de esta persona («Preguntas abiertas sobre Persona N:
   quedan k») y al final lo devuelve a su página (**Volver a Persona N**).
3. Si **Completa** dice **Podría ser Persona M**, pulse **Abrir** para verla. Si cumple la regla de la sección 5a,
   vuelva y pulse **Es la misma persona que…** (J), elija a Persona M, lea la vista previa y confirme.
4. Vuelva con **← Todas las personas** y pase a la fila pequeña siguiente.

Una fila que se une desaparece de la lista (sus imágenes pasan a la otra persona). Una fila que es una persona real
distinta, que estuvo poco rato, se queda como su propia fila: está bien.

### Paso 2. Las personas grandes: una sola pasada, con tiempo limitado

Las 13 personas grandes ya están casi bien. Dedique a cada una **unos 5 minutos como máximo**:

1. Abra su página y mire sus imágenes de arriba hasta que la reconozca: ropa, pelo, calzado, complexión.
2. En **Mira estos primero** (encima de la lista de tracklets), haga clic en el primero. Se abre la barra
   **Sospechoso 1 de N**. Recórralos **una vez**:
   - si es esta persona: **✓ Está bien: es Persona N**;
   - si es otra persona todo el rato: **No es esta persona** (1) y elija a dónde va (vea «¿A dónde van?» en la
     sección 5);
   - si empieza siendo esta persona y luego es otra: **Separar…** (3), y siga la sección 5b;
   - si no está seguro: no haga nada y pase al siguiente con **▶**.
3. Pase a la siguiente persona grande.

![«Mira estos primero» y la barra «Sospechoso 1 de N»](images/mira_estos_primero.png)

**No persiga las preguntas que vuelven.** Después de sus respuestas la herramienta vuelve a comprobar y puede
hacer nuevas preguntas sobre personas que ya revisó, aunque digan **terminada**. Es normal. Déjelas para el final
(paso 4).

![Una persona «terminada» que todavía tiene preguntas abiertas](images/persona_terminada_con_preguntas.png)

### Paso 3. Trabajo y Sin asignar

**Trabajo:** responda las preguntas que queden, una a una, hasta que diga **Por ahora no queda nada que
preguntar.** o solo queden las que ya vio antes.

**Sin asignar** (pestaña de **Personas**): cada recuadro es un trozo que no pertenece a nadie. Debajo de algunos
aparece **Sugerida: Persona N**, con **sugerencia fuerte**, **media** o **débil**. Responda solo las de
**sugerencia fuerte**: **Es Persona N** (Y), **No es Persona N** (X) o **No estoy seguro: luego** (Q). Deje las
demás.

![Un trozo sin asignar con su sugerencia](images/sin_asignar.png)

### Paso 4. Lo apartado, y una última vuelta

Lo que respondió con «No lo sé» o saltó queda **apartado**: en **Trabajo** aparece **Apartadas por ti: N**; en la
página de cada persona, bajo **Apartadas (no lo sé o saltadas)**, con **Volver a mirar**. Ahora que conoce a la
gente, responda las que pueda. Luego responda **una vez más** las preguntas nuevas que hayan aparecido, y termine.

---

## 5. Cómo responder cada pregunta

Cada pregunta trae las imágenes de las que trata y los botones abajo. Siempre tiene dos salidas además de
responder: **No lo sé** (4) y **Saltar** (N).

### a) «¿Cuáles de estas N son la misma persona que Persona M?»

Arriba está Persona M; debajo, tarjetas numeradas. En cada tarjeta: **La misma** (Y), **No es la misma** (X) o
**No lo sé** (Q). **Ver más de cerca ▸** despliega una tarjeta con muchas más imágenes. **Ninguno de los demás es
Persona M** (Mayús+X) marca de una vez las tarjetas sin marcar. Cuando todas tengan respuesta, lea la vista previa
y pulse **Listo** (Enter). Use el botón **No lo sé** de cada tarjeta (Q), no el de abajo: el de abajo aparta toda
la pregunta.

![Pregunta «¿Cuáles de estas 5 son la misma persona…?»](images/pregunta_compara.png)

**La regla para decir «La misma».** Casi nunca se ve la cara. Diga **La misma** solo si se cumplen **las tres**:

1. **La ropa y la complexión coinciden**: camiseta, pantalón, calzado, pelo, lo que lleva en las manos.
2. **El lugar y la hora encajan**: una parte termina donde y cuando empieza la otra, o las dos muestran el mismo
   sitio o la misma máquina.
3. **Nada lo contradice**: no se ven **separadas, a la vez**, como dos personas.

Si falta una sola, responda **No lo sé**. La ropa sola no basta.

Ejemplos:

- **Sí:** una mujer con gafas y camiseta gris sentada en un banco deja de verse en una cámara; un segundo después,
  otra cámara muestra a una mujer con gafas y camiseta gris en ese mismo banco. Ropa, lugar y hora encajan, y
  nunca se ven a la vez: **La misma**.
- **No lo sé:** dos trozos con camiseta negra y pantalón corto, pero uno está en las máquinas del fondo y el otro
  en la puerta, con un minuto entre los dos. La ropa coincide, el lugar y la hora no dicen nada: **No lo sé**.
- **No es la misma:** dos trozos con la misma ropa que aparecen **al mismo tiempo** en dos sitios distintos de la
  sala: son dos personas.

**Preguntas que también llegan así:**

- **«Persona N parecía ser dos aspectos unidos por un solo enlace, así que la máquina los separó. ¿Es la misma
  persona que Persona M?»** La máquina partió una persona en dos porque una mitad se veía distinta de la otra.
  Responda con la misma regla.
- **Una fila pequeña que parece mezclada** (unas imágenes son de una persona y otras de otra): no la una a nadie.
  Abra su página, seleccione los tracklets que no son de esa persona y pulse **No es esta persona** (1).

### b) «¿Este tracklet de golden-5 cambia de persona? Mira cerca de 2:49.5.»

El tracklet se abre como una tira de imágenes, acercada a ese momento. **El momento indicado es solo una pista:**
el cambio puede estar en otro sitio. Pulse **Todo el carril** y recorra la tira entera antes de responder; **🔍 N
en medio** acerca la vista entre dos imágenes.

- Si es la misma persona todo el rato: **Sin cambios: una sola persona todo el tiempo** (Y).
- Si cambia de persona: pulse **✂ Empieza aquí** en la primera imagen de la otra persona. Abajo aparece **2 partes:
  ¿quién es cada una?**, con una persona propuesta en cada parte (marcada «sugerida»). **Nunca acepte lo propuesto
  sin más:** pulse **¿quién?** en cada parte y elija usted a la persona, o **Todavía no lo sé (dejar sin
  asignar)**. Lea la vista previa y confirme.

![Pregunta «¿Este tracklet cambia de persona?» con la tira de imágenes](images/pregunta_cambia.png)

### c) «¿Es una persona? golden-6, 408 detecciones.»

**Sí, es una persona** (Y) o **No es una persona** (2). No es una persona: un reflejo en un espejo, un cartel, una
máquina.

![Pregunta «¿Es una persona?»](images/pregunta_es_persona.png)

### d) «Algunos de estos tracklets de Persona M pueden ser otra persona.»

Los sospechosos aparecen ya seleccionados, con imágenes del resto de Persona M para comparar. Si alguno es otra
persona: deje seleccionado solo ese y pulse **No es esta persona** (1). Si todos son Persona M: **Son todos
Persona M** (Y).

### e) «No aparece de … a …: ¿a quién se vio entonces?»

En la página de una persona, un hueco en su línea de tiempo abre esta lista de trozos sin asignar vistos en ese
rato. Botones: **Es Persona N**, **No es la misma**, **Son Persona N**, **Ninguna es Persona N**. No hay «No estoy
seguro»: si duda de un trozo, no lo marque. Si una propuesta es correcta salvo el final (las últimas imágenes son
de otra persona), no la acepte entera: déjela y avise.

### Situaciones que confunden

- **El aviso «Una cámara muestra a las dos a la vez, como dos personas, en N momentos».** Aparece al unir dos
  personas. Significa que **una de las dos filas tiene dentro algo que no es esa persona**. **Nunca pulse «Es la
  misma persona de todos modos»**: la herramienta quitaría después otra parte de la persona y volvería a
  preguntar. Pulse **Cancelar** y mire las dos imágenes de ejemplo:
  - si las dos muestran **personas distintas**, no son la misma persona: no las una;
  - si una imagen **no muestra a nadie** (solo la fecha, una columna) **o muestra a otra persona**, ese tracklet
    es el problema. Sáquelo primero y luego una las dos filas:
    1. El aviso dice la cámara y la hora («Las dos se ven en golden-2 a las 1:03»). Abra la página de cada una de
       las dos filas y, en **Tracklets**, despliegue (**▸**) la fila de esa cámara.
    2. Busque el tracklet que incluye esa hora y cuyas imágenes no muestran a la persona. Haga clic en su
       casilla. Abajo aparece **1 tracklet seleccionado** con **No es esta persona** (1), **No es una persona** (2)
       y **Separar…** (3).
    3. Pulse **No es esta persona** (1). En **¿A dónde va?**, pulse **Todavía no lo sé (dejar sin asignar)**. Lea
       la vista previa («1 tracklet sale de Persona N…») y pulse **Hacerlo** (Enter).
    4. Vuelva a unir con **Es la misma persona que…** (J). A veces no hace falta: la herramienta las une sola en
       cuanto sale el tracklet, y una de las dos filas desaparece.
  - si no encuentra ese tracklet, no las una y avise a Ian en el canal de Slack.

  La misma regla vale para la pregunta **«La cámara golden-2 mostró a dos personas en los mismos momentos (…)
  así que la máquina quitó los N enlaces que las unían. ¿Es la misma persona que Persona M?»**: no responda **La
  misma** hasta haber sacado el tracklet que no es de esa persona.

![El aviso «en 22 momentos»: la primera imagen solo muestra la fecha y una columna](images/aviso_momentos.png)

![Ese tracklet de golden-2, seleccionado, con los botones para sacarlo](images/tracklet_sin_persona.png)

- **La fecha o una columna tapa a la persona:** pulse **C** y mire otra cámara en el mismo momento.

**¿A dónde van?** Cuando saca un tracklet, la herramienta pregunta a quién pertenece, con personas sugeridas. Elija
una solo si está seguro; si no, **Todavía no lo sé (dejar sin asignar)**. Lo que no responda queda sin asignar, y
eso está bien.

**Después de responder:** aparece **✓ Esta pregunta quedó resuelta.** y llega la siguiente. Si queda una parte por
responder, la pregunta se queda con una línea **Guardado: … Falta responder: …**.

---

## 6. Cómo saber que terminó

Terminó cuando:

1. **cada persona real es una sola fila** en **Personas** (paso 1);
2. recorrió **una vez** **Mira estos primero** de cada persona grande (paso 2);
3. **Trabajo** está vacío o solo quedan preguntas que apartó;
4. respondió una vez más las preguntas nuevas del final (paso 4).

Las preguntas que vuelven a aparecer son la herramienta comprobando otra vez: respóndalas una vez al final, no las
persiga. La etiqueta **terminada** y la línea «… de las detecciones claras resueltas» las pone la herramienta; no
hace falta llegar al 100 %.

**Cuánto tarda:** cuente con **unas 4 a 5 horas** para la práctica la primera vez. Vaya con calma: la calidad
importa más que la velocidad.

Cuando termine, o si se queda atascado, **avise a Ian en el canal de Slack**.

---

## 7. Cuando no está seguro, y lo que nunca debe hacer

**Nunca adivine.** Cada respuesta suya se trata como un hecho visto por una persona.

- **No está seguro → No lo sé** (4; Q en una tarjeta). No se registra nada; la pregunta queda apartada.
- **Todavía no lo miró bien → Saltar** (N). Vuelve más adelante. Saltar y No lo sé no guardan las marcas de las
  tarjetas que no confirmó con **Listo**, ni una separación sin confirmar: termine y confirme antes de pasar a otra
  cosa.
- **¿A dónde va?** y no lo sabe → **Todavía no lo sé (dejar sin asignar)**.

**Nunca:**
- diga **La misma**, **Son todos…**, **Es Persona N** o **Está bien: es…** si no está seguro;
- una a dos personas solo porque visten parecido;
- pulse **Es la misma persona de todos modos** (vea «Situaciones que confunden», sección 5);
- confirme sin leer la vista previa. Si dice que cambian muchas más detecciones de las que esperaba, cancele;
- siga adelante si la vista previa dice **Esto contradice una respuesta anterior** o **Estas respuestas no pueden
  ser todas ciertas** y no sabe cuál está mal: pulse **Cancelar**, responda **No lo sé** y anote la persona y la
  hora;
- cambie las opciones de **Qué pasa con los demás** si aparecen: deje lo que viene **por defecto**.

**Si se equivocó:** **Deshacer** en **Historial** (o en **Respuestas recientes**, o **Z** para la última).

**Si la herramienta tarda:** las imágenes pueden tardar unos segundos en aparecer (se ven grises); espere. Si
abajo aparece una franja que dice **Puede estar trabado**, avise a Ian.

**Preguntas:** escríbalas a Ian en el canal de Slack, con la persona («Persona 12»), la hora y, si puede, una
captura de pantalla.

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

**El orden:** 1. filas pequeñas, unir · 2. personas grandes, una pasada · 3. Trabajo y Sin asignar · 4. lo apartado.

**Las teclas que conviene aprender primero** (**?** muestra todas las que sirven donde está)

| Tecla | Hace |
|---|---|
| **Y** | Sí: «La misma», «Son todos…», «Sin cambios…», «Sí, es una persona», «Es Persona N» |
| **X** | «No es la misma», «No es Persona N» |
| **Mayús+X** | Ninguno de los demás es Persona M |
| **4** (o **Q** en una tarjeta) | No lo sé |
| **N** | Saltar |
| **1 / 2 / 3** | Con tracklets seleccionados: No es esta persona · No es una persona · Separar… |
| **J** | En la página de una persona: Es la misma persona que… |
| **Enter** | Confirmar, después de leer la vista previa |
| **Esc** | Cancelar, cerrar |
| **Z** | Deshacer su última respuesta (donde se ve **Respuestas recientes**) |
| **K / C / L** | Esqueleto · imagen completa de la cámara · lupa |

**Los veredictos de imagen** (puntero sobre la imagen y la letra; la esquina ⚑ abre el mismo menú). Úselos solo
cuando una pregunta se los pida o cuando una imagen claramente no es una persona o mezcla a dos.

| Tecla | Veredicto | Cuándo | Ejemplo |
|---|---|---|---|
| **F** | Está bien | La imagen está bien (quita un veredicto anterior). | Una persona tapada en parte por una columna, pero es ella: **F**, no **U**. |
| **P** | No es una persona | Reflejo, cartel, máquina. | Un recuadro vacío o un esqueleto sobre una máquina sin nadie. |
| **M** | Dos personas en una pose | El recuadro mezcla a dos personas. | Dos personas juntas en un mismo recuadro, con un solo esqueleto. |
| **B** | Pose incorrecta | La persona correcta, pero el esqueleto está mal puesto. | |
| **U** | Imagen inservible | Muy borrosa, pequeña o tapada para juzgar. | Solo se ve un brazo detrás de una columna. |
| **O** | Es otra persona… | Esta imagen es de otra persona que la del resto del tracklet. | |
