# Guía: una persona por cada persona real

Versión 4 · para la grabación de práctica

Qué hacer en una grabación, en qué orden y cómo saber que terminó. Léala entera una vez antes de empezar (unos 15
minutos); la tiene siempre en la pestaña **Guía**. Al final hay una referencia rápida.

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

Por eso una solo cuando se cumple la regla de la sección 5a; si no se cumple, no junte: es mejor dejar dos partes
separadas que unir a dos personas distintas.
Al final recibe comentarios sobre qué persona, en qué momento y qué estaba mal.

---

## 2. Cómo organiza la herramienta lo que vieron las cámaras

La herramienta usa cuatro palabras. Aparecen en toda la pantalla:

| En pantalla | Qué es |
|---|---|
| **Detección** | Una imagen: el recuadro alrededor de una persona en la imagen de una cámara, en un momento. |
| **Tracklet** | Las detecciones seguidas de una misma persona en **una sola cámara**, mientras esa cámara la sigue. Cuando la cámara la pierde, el tracklet termina y empieza otro. |
| **Track** | Tracklets de varias cámaras de un mismo rato. Usted no trabaja con tracks. |
| **Persona** (o **Identidad**) | La persona real a lo largo de toda la grabación, con todos sus tracklets. Se muestra como «Persona 12». Las cámaras se llaman «golden-0» a «golden-6». |

Los errores siempre tienen una de estas tres formas:

- **una persona partida en varias filas** (hay que **unirlas**). Es lo más frecuente, con mucho;
- **un tracklet en la persona equivocada** (hay que **sacarlo**);
- **un tracklet que cambia de persona** a mitad de camino, porque la cámara saltó de una persona a otra que pasaba
  cerca (hay que **separarlo** en el momento del cambio).

**La máquina ya hizo un primer intento, y es bastante bueno.** Las personas grandes ya están casi bien. Su trabajo
es **revisar y corregir**, empezando por lo que la herramienta le señala como dudoso.

**Sus respuestas valen al instante y se pueden deshacer** (sección 7). No hay que guardar nada al final.

**Antes de confirmar, la herramienta le muestra qué va a cambiar** (una línea de vista previa). Léala siempre.

**Los números no cuadran** entre **Personas**, la página de cada persona y **Trabajo**: no intente que coincidan.

---

## 3. Lo que va a encontrar

1. En **Grabaciones** está solo su grabación. Haga clic en su nombre.
2. Se abre **Trabajo**. La primera vez dice «Preparando la grabación…» durante unos segundos y luego aparece el
   cuadro **Cómo funciona Trabajo**. Léalo y pulse **Empezar**.

![El cuadro «Cómo funciona Trabajo» la primera vez](images/trabajo_primera_vez.png)

3. Vaya a **Personas**. Verá unas **40 filas** (pestaña **Personas (40)**) y una pestaña **Sin asignar** con
   cientos de trozos pequeños. Hay bastantes menos personas reales que filas:
   - **las primeras 13 filas** son personas grandes (miles de detecciones, 5–7 cámaras). Ya están casi bien;
   - **las otras filas** son trozos (una cámara, un rato corto). Muchos son **un pedazo de otra persona** que hay
     que unir. **Aquí está la mayor parte de los errores.**

![La página Personas](images/personas.png)

Arriba a la derecha, **Imágenes** cambia el tamaño de las imágenes: use **grandes** si no distingue bien la ropa.

**¿A quién sigue la imagen?** Cada imagen está centrada en la persona de la que trata. Si hay varias personas y
duda, **haga clic en la imagen**: se abre en grande; marque **Mostrar la pose**. El esqueleto verde queda dibujado
sobre esa persona, y desde entonces también en todas las tiras de imágenes (sigue puesto al volver a la página;
desmárquelo igual). **Cerrar** vuelve atrás. En una imagen, **C** muestra la imagen completa de la cámara (vuelva
a pulsar **C** para quitarla) y **L** activa una lupa.

![La imagen en grande con «Mostrar la pose» marcado: el esqueleto verde está sobre la persona que sigue](images/mostrar_pose.png)

---

## 4. Los pasos, en orden

### Paso 1. Las filas pequeñas: unir cada una a su persona (lo más importante)

**La mayor parte del valor de su trabajo está en este paso.** Siga hasta que cada persona real sea una sola fila.

En **Personas**, elija el orden **Con preguntas abiertas primero**. Cada fila con preguntas muestra un botón
**N preguntas abiertas**. Empiece por la primera fila pequeña (pocas cámaras, un rato corto):

1. Haga clic en su nombre. En su página, el recuadro **Qué falta para esta persona** lista sus preguntas
   («N preguntas abiertas sobre esta persona») y unos datos: **Posibles coincidencias**, **Posibles cambios
   dentro**, **Sin verse más de 30 s** y **Se ve m:ss–m:ss de 5:00**. Son ayudas: la herramienta no decide cuándo
   una persona está terminada; eso lo dice la sección 6.

![El recuadro «Qué falta para esta persona»](images/que_falta.png)

2. Haga clic en la pregunta **«¿Cuáles de estas N son la misma persona que Persona M?»** y respóndala con la regla
   de la sección 5a. Si hay varias, empiece por la primera: el orden no importa, y al responder una las demás a
   menudo desaparecen solas. Trabajo le hace solo las preguntas de esta persona («Preguntas abiertas sobre Persona N:
   quedan k») y al final lo devuelve a su página (**Volver a Persona N**).
3. Si bajo **Posibles coincidencias** dice **Podría ser Persona M**, pulse **Abrir** para verla. Si cumple la regla de la sección 5a,
   vuelva y pulse **Es la misma persona que…** (J), elija a Persona M, lea la vista previa y confirme.
4. Vuelva con **← Todas las personas** y pase a la fila pequeña siguiente.

Una fila que se une desaparece de la lista. Una persona real que estuvo poco rato se queda como su propia fila.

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
3. Pase a la siguiente persona grande. Si una no tiene **Mira estos primero**, no hay nada que revisar en ella.

![«Mira estos primero» y la barra «Sospechoso 1 de N»](images/mira_estos_primero.png)

**No persiga las preguntas que vuelven.** Después de sus respuestas la herramienta vuelve a comprobar y puede
hacer nuevas preguntas sobre personas que ya revisó. Es normal: llegan a Trabajo (paso 3).

### Paso 3. Trabajo y Sin asignar

**Trabajo: unos 30 minutos.** Responda las preguntas una a una. Trabajo casi nunca se vacía: cada respuesta hace
que la herramienta vuelva a comprobar y pregunte algo nuevo. Úselos enteros aunque varias seguidas sean difíciles
(para eso está **Mostrar la pose**), y a los 30 minutos pare, aunque queden preguntas.

**Sin asignar** (pestaña de **Personas**): cada recuadro es un trozo que no pertenece a nadie. Debajo de algunos
aparece **Sugerida: Persona N**, con **sugerencia fuerte**, **media** o **débil**. Responda solo las de
**sugerencia fuerte**: **Es Persona N** (Y) o **No es Persona N** (X). Si no está seguro, déjelo sin responder:
**No estoy seguro: luego** (Q) lo devuelve más tarde como muchas preguntas pequeñas, una por trocito.

![Un trozo sin asignar con su sugerencia](images/sin_asignar.png)

### Paso 4. Lo apartado

Lo que respondió con «No lo sé» o saltó queda **apartado**: en **Trabajo** aparece **Apartadas por ti: N**; en la
página de cada persona, bajo **Apartadas (no lo sé o saltadas)**, con **Volver a mirar**. Ahora que conoce a la
gente, responda las que pueda, en una sola pasada. Entonces ha terminado.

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

1. **El aspecto coincide.** El cuerpo y la cabeza siempre: complexión, altura, pelo, piel, tatuajes, hombre o
   mujer. La ropa (camiseta, pantalón, calzado, gorra) solo entre imágenes **cercanas en el tiempo**: el final de
   una parte y el principio de la otra, o dos partes con menos de un minuto entre ellas. Con mucho tiempo entre ellas,
   la persona pudo quitarse una sudadera, cambiarse de camiseta o ponerse una gorra: ahí una ropa distinta no lo
   contradice, y una ropa igual prueba poco.
2. **El lugar y la hora encajan**: una parte termina donde y cuando empieza la otra, o las dos muestran el mismo
   sitio o la misma máquina.
3. **Nada lo contradice**: no se ven **separadas, a la vez**, como dos personas.

Si falta una sola, responda **No lo sé**. La ropa sola nunca basta.

**La regla para decir «No es la misma».** Basta **una** de estas: se ven **separadas a la vez**; se ve que es
**otra persona** por el cuerpo o la cabeza (hombre y mujer, otro pelo, otra complexión, otro color de piel, tatuajes
que la otra no tiene), a cualquier hora; o, en dos momentos **cercanos**, la ropa es claramente distinta.

Ejemplos:

- **La misma:** una mujer con gafas y camiseta gris deja de verse en un banco en una cámara y un segundo después
  otra cámara la muestra en ese mismo banco.
- **La misma:** un hombre alto y calvo con un tatuaje en el brazo, de sudadera roja hasta 0:40 y en camiseta desde
  4:10, en la misma zona. Con más de tres minutos entre medias la ropa pudo cambiar; cuerpo, cabeza y tatuaje coinciden.
- **No lo sé:** dos trozos con camiseta negra, uno en las máquinas del fondo y otro en la puerta, un minuto después.
- **No es la misma:** un hombre al principio de la grabación y una mujer con coleta al final.

**Preguntas que también llegan así:**

- **«Persona N parecía ser dos aspectos unidos por un solo enlace, así que la máquina los separó. ¿Es la misma
  persona que Persona M?»** Una mitad se veía distinta (por ejemplo, se quitó una sudadera). Misma regla.
- **Una fila que parece mezclada:** no la una a nadie; arréglela primero (sección 7, «Una persona mezclada»).

### b) «¿Este tracklet de golden-5 cambia de persona? Mira cerca de 2:49.5.»

El tracklet se abre como una tira de imágenes, acercada a ese momento. **El momento indicado es solo una pista:**
el cambio puede estar en otro sitio. Pulse **Todo el carril** y recorra la tira entera antes de responder; **🔍 N
en medio** acerca la vista entre dos imágenes. Si hay varias personas juntas, use **Mostrar la pose** (sección 3)
para ver a cuál sigue el tracklet antes de decir **No lo sé**.

- Si es la misma persona todo el rato: **Sin cambios: una sola persona todo el tiempo** (Y).
- Si cambia de persona: pulse **✂ Empieza aquí** en la primera imagen de la otra persona. Abajo aparece **2 partes:
  ¿quién es cada una?**. Cada parte dice **¿quién? (sin decir)**, con la **Sugerencia: …** de la herramienta y su
  motivo. La sugerencia puede equivocarse: mire las imágenes de cada parte y pulse la sugerencia solo si ve que es
  así; si no, pulse **¿quién?** y elija usted. Mientras falte una parte, el botón de confirmar está apagado y dice
  «Primero di quién es cada parte». Lea la vista previa y confirme. Si hay otra persona al principio **y** al
  final, pulse **✂ Empieza aquí** en los dos cambios: salen **3 partes**.
- Si después aparece **¿A dónde va esto?**, elija solo si está seguro; si no, déjelo: esa parte queda sin asignar.

![Una separación con dos partes, cada una «¿quién? (sin decir)» con su sugerencia](images/pregunta_cambia.png)

### c) «¿Es una persona? golden-6, 408 detecciones.»

**Sí, es una persona** (Y) o **No es una persona** (2). No es una persona: un reflejo en un espejo, un cartel, una
máquina.

![Pregunta «¿Es una persona?»](images/pregunta_es_persona.png)

### d) «Algunos de estos tracklets de Persona M pueden ser otra persona.»

Los sospechosos aparecen ya seleccionados, con imágenes del resto de Persona M para comparar. Si alguno es otra
persona: deje seleccionado solo ese y pulse **No es esta persona** (1). Si todos son Persona M: **Son todos
Persona M** (Y).

### e) Los huecos: «¿Qué podría faltar?»

En la página de una persona, **¿Qué podría faltar?** abre **Hueco i de n · m:ss–m:ss**: los ratos en que no se la
ve, con los trozos sin asignar vistos entonces, cada uno con **Es Persona N** y **No es la misma**. Recorra los
huecos con **N** (▶) hasta «Este es el último hueco.»; **Mayús+N** (◀) vuelve. Si duda de un trozo, no lo marque
(aquí no hay «No estoy seguro»); si solo su final está mal, no lo acepte y avise.

### Los avisos con «Es la misma persona de todos modos»

Al unir (también al pulsar **Listo** con una tarjeta en **La misma**), la vista previa puede traer un aviso en amarillo con el botón **Es la misma persona de todos modos**.
Lo que hay que hacer depende del aviso:

- **«Se ven distintos (parecido …)»**: la máquina no reconoce a la persona por su aspecto (luz, postura, de
  espaldas). Mire otra vez las imágenes: si se cumplen las tres condiciones de «La misma» (sección 5a), puede
  pulsar el botón. Si no, **Cancelar**.
- **«Una cámara muestra a las dos a la vez, como dos personas, en N momentos»**: **nunca pulse el botón**; vea
  abajo.
- **Cualquier otro aviso** (por ejemplo «las vistas de golden-5 y golden-6 no coinciden…»): **Cancelar** y **No
  lo sé**.

**El aviso «a la vez, en N momentos»** significa que **una de las dos filas tiene dentro algo que no es esa
persona**. Si lo confirma, la herramienta quita después otra parte de la persona y vuelve a preguntar. Pulse
**Cancelar** y mire las dos imágenes de ejemplo:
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

La misma regla vale para la pregunta **«La cámara golden-2 mostró a dos personas en los mismos momentos (…) así
que la máquina quitó los N enlaces que las unían. ¿Es la misma persona que Persona M?»**: no responda **La misma**
hasta haber sacado el tracklet que no es de esa persona.

![El aviso «en 22 momentos»: la primera imagen solo muestra la fecha y una columna](images/aviso_momentos.png)

![Ese tracklet de golden-2, seleccionado, con los botones para sacarlo](images/tracklet_sin_persona.png)

**La fecha o una columna tapa a la persona:** pulse **C** y mire otra cámara en el mismo momento.

**¿A dónde van?** Cuando saca un tracklet, la herramienta pregunta a quién pertenece, con personas sugeridas. Elija
una solo si está seguro; si no, **Todavía no lo sé (dejar sin asignar)**: queda sin asignar, eso está bien y no
hace falta buscarle dueño. Si la lista dice «Pensando…», espere un momento. Si después aparece **Qué
pasa con los demás** (otras partes que la máquina había unido a esa persona a través de lo que saca), deje la
opción que viene por defecto.

---

## 6. Cómo saber que terminó

Terminó cuando:

1. **cada persona real es una sola fila** en **Personas** (paso 1);
2. recorrió **una vez** **Mira estos primero** de cada persona grande (paso 2);
3. dedicó sus 30 minutos a **Trabajo** y respondió las sugerencias fuertes de **Sin asignar** (paso 3);
4. pasó una vez por **Apartadas por ti** (paso 4).

Trabajo seguirá teniendo preguntas: no espere a que se vacíe. La herramienta no marca a nadie como terminado:
estos cuatro puntos son lo único que cuenta.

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
- una a dos personas solo porque visten igual;
- pulse **Es la misma persona de todos modos** ante el aviso «a la vez, en N momentos» (sección 5);
- confirme sin leer la vista previa. Si dice que cambian muchas más detecciones de las que esperaba, cancele;
- siga adelante si la vista previa dice **Esto contradice una respuesta anterior** o **Estas respuestas no pueden
  ser todas ciertas** y no sabe cuál está mal: pulse **Cancelar**, responda **No lo sé** y anote la persona y la
  hora;

**Si se equivocó:**
- **Una respuesta reciente:** **Deshacer** en **Respuestas recientes**, o **Z** para la última.
- **Una respuesta antigua:** en **Historial**, elija en **Quién** su propio correo: quedan solo sus respuestas,
  de la más reciente a la más antigua, cada una con sus imágenes (cámara y hora) y **Deshacer**. No muestran el
  número de la persona: reconózcalas por las imágenes y la hora.
- **Una persona mezclada** (por ejemplo, un hombre y una mujer en la misma fila), o un tracklet equivocado que vea
  fuera de una pregunta: no hace falta encontrar ninguna respuesta. Abra su página, despliegue las cámaras en **Tracklets**, marque la casilla de cada tracklet de la otra
  persona y pulse **No es esta persona** (1), como en la sección 5.

**Imágenes grises:** tardan unos segundos; espere. **Preguntas** o **Puede estar trabado**: escriba a Ian en el
canal de Slack, con la persona («Persona 12»), la hora y, si puede, una captura.

---

## 8. Referencia rápida

**El orden:** 1. filas pequeñas, unir · 2. personas grandes, una pasada · 3. Trabajo (30 min) y Sin asignar ·
4. lo apartado.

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
| **C / L** | Imagen completa de la cámara · lupa |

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
