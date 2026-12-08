# Guía: una persona por cada persona real

Versión 0 · para la grabación de práctica

Esta guía explica qué hacer en una grabación del Data Engine, en qué orden y cómo saber que terminó. Léala
completa una vez antes de empezar (unos 15 minutos) y téngala abierta mientras trabaja. La última página es una
referencia rápida.

---

## 1. El objetivo

Una grabación es el mismo rato de un gimnasio filmado por varias cámaras a la vez (en la práctica: unos 5 minutos
y 7 cámaras). Al terminar, en la herramienta debe haber **una persona por cada persona real** que estuvo en la
sala. Cada una de esas personas debe tener **todas** las imágenes de esa persona real, de todas las cámaras y de
todo el tiempo que estuvo allí, y **ninguna imagen de otra persona**.

Los dos errores posibles no pesan lo mismo:

- **Dos personas reales bajo un mismo nombre es grave.** Una persona mezclada con otra estropea todo lo que se
  aprenda de ella. Evitar esto es lo más importante de su trabajo.
- **Una persona real partida en dos solo está incompleta.** Es un defecto menor y se puede arreglar después.

Por eso, ante la duda, **no junte nada**: es mejor dejar dos partes separadas que unir a dos personas distintas.

Al final, su resultado se compara con una solución correcta conocida: dónde estuvo cada persona en la sala a lo
largo del tiempo. Usted recibe comentarios sobre qué persona, en qué momento y qué estaba mal.

---

## 2. Cómo organiza la herramienta lo que vieron las cámaras

La herramienta usa cuatro palabras. Aparecen en toda la pantalla; conviene aprenderlas ahora:

| En pantalla | Qué es |
|---|---|
| **Detección** | Una imagen: el recuadro alrededor de una persona en la imagen de una cámara, en un momento. Es la unidad más pequeña. |
| **Tracklet** | Las detecciones seguidas de una misma persona en **una sola cámara**, mientras esa cámara la sigue. Cuando la cámara la pierde (alguien pasa delante, sale de cuadro), el tracklet termina y empieza otro. |
| **Track** | Tracklets de cualquier cámara que muestran a la misma persona durante un mismo período continuo. Es solo una forma de agrupar lo que se ve; usted no trabaja con tracks directamente. |
| **Persona** (o **Identidad**) | La persona real a lo largo de toda la grabación, con todos sus tracklets. Se muestra como «Persona 12». |

La cadena es siempre la misma: **detección → tracklet → persona**. Los errores también tienen siempre la misma
forma:

- un tracklet que está en la persona equivocada (hay que sacarlo);
- un tracklet que **cambia de persona** a mitad de camino, porque la cámara saltó de una persona a otra que pasaba
  cerca (hay que **separarlo** en el momento del cambio);
- dos personas en la herramienta que son la misma persona real (hay que **unirlas**).

**Sin asignar** son los trozos pequeños que todavía no pertenecen a ninguna persona grande: tracklets cortos que
la máquina no supo dónde poner.

**La máquina ya hizo un primer intento.** Cuando usted abre la grabación, la herramienta ya agrupó casi todo en
personas. Su trabajo no es empezar de cero, sino **revisar y corregir** ese intento, empezando por lo que la
herramienta le señala como dudoso.

**Sus respuestas valen al instante y se pueden deshacer.** No hay que guardar nada al final. Cada respuesta
aparece a un lado en **Respuestas recientes**, cada una con **Deshacer**. La tecla **Z** deshace la última. La
pestaña **Historial** muestra todas sus respuestas, también con Deshacer.

**Antes de cada respuesta, la herramienta le muestra qué va a cambiar** (una línea de vista previa: cuántas
detecciones cambian de persona y si algo se opone). Léala siempre antes de confirmar con **Enter** o **Hacerlo**.

---

## 3. Los pasos, en orden

Las pestañas de arriba son **Trabajo**, **Personas**, **Historial** y **Ayuda**. Arriba a la derecha,
**Imágenes** cambia el tamaño de las imágenes: elija uno en el que vea bien la ropa y la cara.

Tres teclas sirven en cualquier imagen y le van a ayudar en todos los pasos: **K** muestra u oculta el esqueleto
dibujado sobre la persona, **C** muestra la imagen completa de la cámara (para ver dónde está la persona en la
sala y quién está cerca) y **L** activa una lupa.

### Paso 1. Abrir la grabación

1. Inicie sesión y vaya a **Grabaciones**. Verá solo la grabación que le asignaron. Haga clic en su nombre.
2. Se abre **Trabajo**. La primera vez aparece un cuadro **Cómo funciona Trabajo**: léalo y pulse **Empezar**.

### Paso 2. Conocer a la gente (5 minutos, sin responder nada)

1. Vaya a **Personas**. Cada fila es una persona de la herramienta, a lo largo del tiempo, con algunas imágenes;
   las que más aparecen están primero.
2. Mire las filas de arriba. Fíjese en la ropa, el pelo, el calzado, la complexión. Use **C** en alguna imagen
   para ver la sala entera.
3. Intente contar cuántas personas reales hay en la sala. Le servirá al final: debe terminar con una fila por
   cada una.

### Paso 3. Responder las preguntas de Trabajo, hasta que no quede ninguna

Vuelva a **Trabajo**. La herramienta le hace **una pregunta a la vez**, con las imágenes de las que trata y los
botones de respuesta abajo. Elige primero las preguntas que más resuelven. Usted no tiene que buscar nada: solo
responder lo que ve.

Para cada pregunta tiene siempre dos salidas además de responder: **No lo sé** (tecla 4) y **Saltar** (tecla N).
Úselas sin miedo (vea la sección 5).

Estas son las preguntas que va a ver y cómo responderlas:

**a) «¿Cuáles de estas N son la misma persona que Persona X?»** (o «¿Es la misma persona que Persona X?»)
Arriba está Persona X; debajo, hasta 8 tarjetas candidatas. En cada tarjeta marque **La misma** (Y), **No es la
misma** (X) o **No lo sé** (Q). **Ver más de cerca ▸** despliega una tarjeta con muchas más imágenes: úselo
siempre que dude. **Ninguno de los demás es Persona X** (Mayús+X) marca de una vez todas las tarjetas que dejó sin
marcar. Cuando todas tengan respuesta, lea la vista previa y pulse **Listo** (Enter).
*Diga «La misma» solo si está seguro: misma ropa, mismo cuerpo, y nunca dos lugares distintos al mismo tiempo.*

**b) «¿Este tracklet de [cámara] cambia de persona? Mira cerca de [hora].»**
El tracklet se abre como una tira de imágenes en el tiempo, acercada al momento sospechoso. Recórrala.
- Si es la misma persona todo el tiempo: **Sin cambios: una sola persona todo el tiempo** (Y).
- Si la cámara salta a otra persona: en la primera imagen de la otra persona pulse **✂ Empieza aquí**. La tira
  queda en partes. Diga quién es cada parte (pintándola: la persona actual, otra persona o una persona nueva),
  lea la vista previa y confirme.

**c) «¿Es una persona? [cámara], N detecciones.»**
**Sí, es una persona** (Y) o **No es una persona** (2). No es una persona: un reflejo en un espejo, un cartel, una
máquina, una sombra.

**d) «Algunos de estos tracklets de Persona X pueden ser otra persona.»**
Los tracklets sospechosos aparecen abiertos y ya seleccionados; debajo hay imágenes del resto de Persona X para
comparar. Mire cada sospechoso:
- Si alguno es otra persona: déjelo seleccionado (quite la selección de los demás con un clic) y pulse **No es
  esta persona** (1). La herramienta pregunta **¿A dónde van?**: elija la persona correcta entre las sugeridas,
  **Una persona nueva**, o **Todavía no lo sé (dejar sin asignar)**.
- Si todos son Persona X: **Son todos Persona X** (Y).
- Una variante dice que una cámara muestra dos tracklets de Persona X **en los mismos momentos**. Una persona no
  puede estar dos veces en la misma imagen: si ve dos personas, **No es la misma** (X); si es la misma de todos
  modos, **La misma** (Y).

**e) «¿Qué pasa con esta imagen?»**
Una sola imagen grande y sus vecinas. Responda con uno de los veredictos de imagen (vea la referencia al final).

**Después de cada respuesta:**
- Si la pregunta quedó respondida, aparece **✓ Esta pregunta quedó resuelta.** y llega la siguiente sola (o con
  **Siguiente pregunta**, Enter).
- Si queda una parte abierta, la pregunta se queda con una línea **Guardado: … Falta responder: …**. Responda lo
  que falta.
- Si su respuesta dejó suelto algún trozo, aparece **¿A dónde va esto?** con sugerencias. Elija solo si está
  seguro; lo que no responda queda sin asignar por ahora, y eso está bien.

Siga hasta que Trabajo diga **Por ahora no queda nada que preguntar.**

### Paso 4. Revisar cada persona, de la más grande a la más pequeña

Las preguntas no lo encuentran todo. Ahora revise cada persona una vez.

1. En **Personas**, haga clic en el nombre de la primera fila («Persona N»). Se abre su página.
2. Mire el recuadro **Qué falta para esta persona**. Tiene una lista de comprobaciones; las que están bien llevan
   ✓. Resuelva lo que falta en este orden:

   **a) Preguntas abiertas.** Si dice «N preguntas abiertas sobre esta persona», haga clic en una: Trabajo le hace
   solo las preguntas de esta persona y luego lo trae de vuelta.

   **b) Pura: no hay nadie más dentro.** Es la comprobación más importante. Arriba de la lista de tracklets aparece
   **Mira estos primero**: los tracklets que menos se parecen al resto de la persona. Haga clic en el primero. Se
   abre una barra **Sospechoso 1 de N**. Para cada sospechoso:
   - si es esta persona: **Está bien: es Persona N**;
   - si es otra persona: con él seleccionado, **No es esta persona** (1) y elija a dónde va;
   - si empieza siendo esta persona y luego es otra: **Separar…** (3), marque **✂ Empieza aquí** donde cambia y
     diga quién es cada parte;
   - si no está seguro: **No lo sé** (4).

   Pase con **Siguiente sospechoso** hasta terminar la lista.
   Si mientras mira ve **una sola imagen** de otra persona dentro de un tracklet, ponga el puntero encima y pulse
   **O** (**Es otra persona…**): la herramienta abre la separación de ese tracklet.

   **c) Completa: no falta nadie.** Si dice **Podría ser Persona M**, pulse **Abrir** para ver a Persona M. Si es
   la misma persona real (vea el paso 5 sobre cómo estar seguro), vuelva y use **Es la misma persona que…** (J),
   elija a Persona M, lea la vista previa y confirme. Si no es la misma, no haga nada.

   **d) Cubierta: sin huecos largos.** Un hueco es un rato en que la persona no aparece. Pulse **No aparece de
   [hora] a [hora]: ¿qué podría faltar?**. La herramienta muestra trozos sin asignar vistos en ese rato, primero los
   más probables. Para cada uno: **Es Persona N**, **No es la misma**, o **Ninguna es Persona N**. Si la persona
   salió de la sala o nadie la vio en ese rato, el hueco es real: déjelo.

   **e) Toda la grabación: se ve de principio a fin.** Si la persona llegó tarde o se fue antes del final, esta
   comprobación no se cumple, y es correcto. No hay nada que hacer.

3. Vuelva a **Personas** (**← Todas las personas**) y siga con la fila siguiente.

### Paso 5. Unir a la misma persona que aparece en dos filas

En **Personas**, busque filas que sean la misma persona real (misma ropa, mismo cuerpo), sobre todo una fila
grande y otra que aparece justo cuando la primera desaparece.

1. Marque la casilla de las dos (o más) filas.
2. Pulse **Son la misma persona** (1).
3. Lea la vista previa. Si avisa de que **se vieron separadas** o de que **una cámara muestra a las dos a la
   vez**, no son la misma persona: cancele.
4. Confirme con **Hacerlo** (Enter).

**Cómo estar seguro antes de unir:** mire varias imágenes de cada una, en varias cámaras (**Ver más de cerca**).
Dos personas con camiseta negra no son la misma persona por la camiseta: busque el pelo, el calzado, el
pantalón, la complexión, lo que lleva en las manos. Si las dos aparecen **al mismo tiempo** en lugares distintos,
son dos personas. Si duda, no las una.

### Paso 6. Sin asignar: los grupos sugeridos

En **Personas**, abra la pestaña **Sin asignar**. Cada recuadro es un trozo que no pertenece a nadie. La
herramienta junta algunos en **grupos sugeridos** y propone a quién pertenecen (**Sugerida: Persona N**, con
**sugerencia fuerte**, **media** o **débil**), mostrando al lado imágenes de esa persona para comparar.

Para cada grupo con sugerencia, de arriba abajo:
- si las imágenes son claramente esa persona: **Son Persona N** (Y);
- si no lo son: **No es Persona N** (X);
- si no está seguro: **No estoy seguro: luego** (Q);
- si no es una persona: selecciónelo y use **No es una persona**.

Con **sugerencia débil**, o con el aviso de que **aquí las personas se solapan**, mire imagen por imagen
(**Mostrar cada recuadro ▸**) y desmarque la que sea de otra persona antes de responder.

Los trozos **sin sugerencia** déjelos como están en esta práctica.

### Paso 7. Volver a lo que dejó apartado

Lo que respondió con «No lo sé» o saltó queda **apartado**. En **Trabajo**, arriba, aparece **Apartadas por ti:
N**. Haga clic: la herramienta se las vuelve a mostrar. Ahora que conoce mejor a la gente, responda las que pueda;
para las demás, **Sigo sin saberlo**.

---

## 4. Cómo saber que terminó

**Con cada persona**, cuando en su página el recuadro **Qué falta para esta persona** dice:
- **terminada**: todas las comprobaciones con ✓; o
- **resuelta dentro de su tiempo**: todo con ✓ salvo «Toda la grabación», porque la persona no estuvo todo el
  rato. Es un final correcto.

y además revisó toda la lista **Mira estos primero**. Si queda solo un hueco que usted miró y es real (la persona
no estaba o nadie la vio), esa persona también está terminada para usted.

**Con la grabación**, cuando se cumplen las cinco cosas:
1. **Trabajo** dice **Por ahora no queda nada que preguntar.**
2. En **Personas**, el orden **Con preguntas abiertas primero** dice **Nadie tiene una pregunta abierta.**
3. Revisó cada fila de **Personas** (paso 4), y cada una está terminada como se explica arriba.
4. El número de filas de **Personas** se parece al número de personas reales que contó: no quedan dos filas de
   la misma persona que usted pueda unir con seguridad.
5. Respondió los grupos con sugerencia de **Sin asignar**, y volvió a mirar lo apartado (paso 7).

El **Avance** que se ve arriba es una estimación de la herramienta; no hace falta llegar al 100 %.

Cuando termine, avise a Ian.

---

## 5. Cuando no está seguro, y lo que nunca debe hacer

**Nunca adivine.** Cada respuesta suya se trata como un hecho visto por una persona. Una respuesta adivinada es
peor que ninguna.

- **No está seguro → No lo sé** (4; Q en una tarjeta). No se registra nada como respuesta; la pregunta queda
  apartada y vuelve más tarde si algo cambia.
- **Todavía no lo miró bien → Saltar** (N). Vuelve cuando no quede nada más.
- **¿A dónde va?** y no lo sabe → **Todavía no lo sé (dejar sin asignar)**.

**Nunca:**
- diga **La misma**, **Son todos…** o **Está bien: es…** si no está seguro. Unir a dos personas distintas es el
  error grave;
- una dos personas solo porque visten parecido;
- confirme sin leer la vista previa. Si dice que cambian muchas más detecciones de las que esperaba, cancele y
  mire otra vez;
- siga adelante si la vista previa dice **Esto contradice una respuesta anterior** o **Estas respuestas no pueden
  ser todas ciertas** y usted no sabe cuál está mal: pulse **Cancelar**, responda **No lo sé** y anote la persona
  y la hora para Ian;
- cambie las opciones de **Qué pasa con los demás** cuando aparezca en una vista previa: deje lo que viene **por
  defecto**.

**Si se equivocó:** **Deshacer** en **Respuestas recientes**, o **Z** para la última. Todo lo que cambió vuelve a
como estaba.

**Si la herramienta tarda:** abajo aparece una franja que dice en qué está trabajando. Espere. Si dice **Puede
estar trabado**, avise a Ian.

**Preguntas:** escríbalas en el canal que le indicó Ian, con la persona («Persona 12»), la hora y, si puede, una
captura de pantalla.

---

## 6. Referencia rápida

**Las páginas**

| Página | Para qué |
|---|---|
| **Grabaciones** | Abrir su grabación. |
| **Trabajo** | Las preguntas guiadas, una a la vez. Pasos 3 y 7. |
| **Personas** | Todas las personas en el tiempo (pestaña **Personas**) y los trozos sin dueño (pestaña **Sin asignar**). Unir dos personas. Pasos 2, 5 y 6. |
| **Persona N** (clic en un nombre) | Una persona a fondo: **Qué falta para esta persona**, **Mira estos primero**, sus tracklets por cámara. Paso 4. |
| **Historial** | Todas sus respuestas, con Deshacer. |
| **Ayuda** | Las cuatro palabras y el teclado. |

**Las teclas que conviene aprender primero** (**?** muestra todas las que sirven donde está)

| Tecla | Hace |
|---|---|
| **Y** | Sí: «La misma», «Son todos…», «Una sola persona todo el tiempo», «Sí, es una persona» |
| **X** | «No es la misma» |
| **4** (o **Q**) | No lo sé |
| **N** | Saltar |
| **1 / 2 / 3** | Con tracklets seleccionados: No es esta persona · No es una persona · Separar… |
| **Enter** | Confirmar, después de leer la vista previa |
| **Esc** | Cancelar, cerrar |
| **Z** | Deshacer su última respuesta |
| **K / C / L** | Esqueleto · imagen completa de la cámara · lupa |
| **?** | La hoja de teclas |

**Los veredictos de imagen** (ponga el puntero sobre la imagen y pulse la letra; la esquina ⚑ de cada imagen abre
el mismo menú)

| Tecla | Veredicto | Cuándo |
|---|---|---|
| **F** | Está bien | La imagen está bien (quita un veredicto anterior). |
| **P** | No es una persona | Reflejo, cartel, máquina, sombra. |
| **M** | Dos personas en una pose | El recuadro mezcla a dos personas. |
| **B** | Pose incorrecta | Es la persona correcta, pero el esqueleto está mal puesto. |
| **U** | Imagen inservible | Muy borrosa, pequeña o tapada para juzgar. |
| **O** | Es otra persona… | Esta imagen es de otra persona que la del resto del tracklet. |

El primer día, use los veredictos cuando una pregunta se los pida o cuando una imagen claramente no es una
persona o mezcla a dos. No hace falta buscar poses incorrectas.
