# Guía: una persona por cada persona real

Versión 6

Qué hacer en una grabación, en qué orden y cómo saber que terminó. Léala entera una vez antes de empezar (unos 15
minutos); la tiene siempre en la pestaña **Guía**. Al final hay una referencia rápida.

Los nombres de cámara, los números de persona y las horas de los ejemplos y de las imágenes son solo ejemplos: los
de su grabación serán otros. Los números de persona y de tracklet además cambian mientras trabaja (al unir, sacar o
separar): reconozca a cada persona por sus imágenes, no por su número.

---

## 1. El objetivo

Una grabación es el mismo rato de un gimnasio filmado por varias cámaras a la vez. Puede durar unos minutos o
más de una hora, con cualquier número de cámaras y de personas. Con su trabajo se calcula **dónde está cada persona en la sala y quién es**, momento a momento. Lo que
importa es que esas posiciones y esas identidades sean correctas, no que cada detección tenga dueño.

Al terminar, en **Personas** debe haber:

- **una fila por cada persona real** que estuvo en la sala;
- **nadie más dentro de esa fila**: ninguna imagen de otra persona;
- **una buena línea de posición**: la persona se ve en suficientes cámaras durante el tiempo que estuvo allí.

No hace falta que cada fila tenga todas las imágenes de su persona: basta con suficientes cámaras en cada momento.

Los dos errores de identidad no pesan lo mismo:

- **Dos personas reales bajo un mismo nombre es grave.** Una persona mezclada con otra estropea todo lo que se
  aprenda de ella. Evitarlo es lo más importante de su trabajo.
- **Una persona real partida en dos solo está incompleta.** Es un defecto menor.

Por eso una solo cuando se cumple la regla de «La misma» (paso 1); si no se cumple, no junte: es mejor dejar dos
partes separadas que unir a dos personas distintas.

---

## 2. Cómo organiza la herramienta lo que vieron las cámaras

La herramienta usa cuatro palabras. Aparecen en toda la pantalla:

| En pantalla | Qué es |
|---|---|
| **Detección** | Una imagen: el recuadro alrededor de una persona en la imagen de una cámara, en un momento. |
| **Tracklet** | Las detecciones seguidas de una misma persona en **una sola cámara**, mientras esa cámara la sigue. Cuando la cámara la pierde, el tracklet termina y empieza otro. |
| **Track** | Tracklets de varias cámaras de un mismo rato. Usted no trabaja con tracks. |
| **Persona** (o **Identidad**) | La persona real a lo largo de toda la grabación, con todos sus tracklets. Se muestra como «Persona 12». Cada cámara tiene su nombre (por ejemplo «cam-0», «cam-1»…). |

**Los errores que va a encontrar, y qué hacer con cada uno:**

| El error | Qué hacer |
|---|---|
| **Una persona partida en varias filas.** Es lo más frecuente, con mucho. | **Unirlas**: **Son la misma persona** (1) en **Personas** (paso 1). |
| **Dos personas en una fila**: un tracklet entero de otra persona. | **Sacarlo**: seleccione el tracklet y pulse **No es esta persona** (1). |
| **Un tracklet que cambia de persona** a mitad de camino (la cámara saltó a otra persona que pasaba cerca). | **Separarlo** en el momento del cambio: **Separar…** (3), sección 5b. |
| **Un tracklet que no es una persona** (un reflejo, un cartel, una máquina). | Seleccione el tracklet y pulse **No es una persona** (2). |
| **Un tracklet con detecciones mezcladas**: unas imágenes de esta persona y otras de alguien más. | Un rato seguido de otra persona: **Separar…** (3). Una imagen suelta de otra persona: veredicto **O**. Un recuadro que abarca a dos personas a la vez: veredicto **M**. |
| **Una pose mala**: la persona correcta, pero el esqueleto está visiblemente mal puesto. | Veredicto **B** en esa imagen. La imagen sigue con su persona y no se usa para la posición. Una pose solo tapada o cortada no es **B**. |

Los veredictos de imagen (letras **F P M B U O**) se dan con el puntero sobre la imagen y la letra; la tabla está en
la sección 8. **No es una persona** sobre un tracklet seleccionado responde por todo el tracklet.

**La máquina ya hizo un primer intento, y es bastante bueno.** Las personas que más aparecen suelen estar casi
bien. Su trabajo es **revisar y corregir**.

**Sus respuestas valen al instante y se pueden deshacer** (sección 7). No hay que guardar nada al final.

**Antes de confirmar, la herramienta le muestra qué va a cambiar** (una línea de vista previa). Léala siempre.

**Los números no cuadran** entre **Personas**, la página de cada persona y **Sugerencias**: no intente que
coincidan.

---

## 3. Lo que va a encontrar

1. En **Grabaciones** están las grabaciones que le asignaron. Haga clic en el nombre de la que va a trabajar. La
   primera vez puede decir «Preparando la grabación…» durante un rato.
2. Se abre **Personas**. Arriba están las pestañas de la grabación: **Personas · Sugerencias · Historial · Guía ·
   Ayuda**. Casi todo su trabajo se hace en **Personas** y en la página de cada persona.
3. Encima de la lista, una frase dice cuántas personas hay, de esta forma: «… de las detecciones nítidas están en
   N personas con al menos 50 detecciones nítidas cada una». Hay dos pestañas:
   - **Personas (N)**: las filas por encima de esa línea de 50 detecciones nítidas. Suele haber menos personas
     reales que filas: las que más aparecen (muchas detecciones, varias cámaras) suelen estar casi bien; muchas de
     las demás son **un pedazo de otra persona** que hay que unir. **Aquí está la mayor parte de los errores.**
   - **Sin asignar**: los trozos pequeños, por debajo de esa línea. Son opcionales (paso 5).

![Ejemplo de la página Personas](images/personas.png)

Arriba a la derecha, **Imágenes** cambia el tamaño de las imágenes: use **grandes** si no distingue bien la ropa.

**¿A quién sigue la imagen?** Cada imagen está centrada en la persona de la que trata. Si hay varias personas y
duda, **haga clic en la imagen**: se abre en grande; marque **Mostrar la pose**. El esqueleto verde queda dibujado
sobre esa persona, y desde entonces también en todas las tiras de imágenes (sigue puesto al volver a la página;
desmárquelo igual). **Cerrar** vuelve atrás. En una imagen, **C** muestra la imagen completa de la cámara (vuelva
a pulsar **C** para quitarla) y **L** activa una lupa.

![La imagen en grande con «Mostrar la pose» marcado: el esqueleto verde está sobre la persona que sigue](images/mostrar_pose.png)

---

## 4. Los pasos, en orden

Los pasos 1 a 4 se hacen en **Personas** y en la página de cada persona.

### Paso 1. Unir en Personas a las que son claramente la misma persona

**La mayor parte del valor de su trabajo está en este paso.**

1. En **Personas**, deje el orden **Las que más aparecen primero**. Empiece por arriba y mire las imágenes de cada
   fila hasta reconocer a las personas que más aparecen: ropa, pelo, calzado, complexión.
2. Cuando vea dos o más filas que son claramente la misma persona, **marque la casilla** a la izquierda de cada una
   (la pantalla lo recuerda: «Marca dos o más personas que son la misma persona.»). Aparece una barra con
   «2 personas elegidas» y el botón **Son la misma persona** (1). **✕** (Esc) quita la selección.
3. Pulse **Son la misma persona** (1). Debajo aparece la **vista previa**: una línea que dice qué va a cambiar.
   Léala. Si es lo que espera, pulse **Hacerlo** (Enter). Las filas unidas pasan a ser una sola.
4. Si la vista previa trae un **aviso** en amarillo, vea abajo «Los avisos al unir».

Diga que son la misma persona solo con esta regla.

**La regla para decir «La misma».** Casi nunca se ve la cara. Diga **La misma** solo si se cumplen **las tres**:

1. **El aspecto coincide.** El cuerpo y la cabeza siempre: complexión, altura, pelo, piel, tatuajes, hombre o
   mujer. La ropa (camiseta, pantalón, calzado, gorra) solo entre imágenes **cercanas en el tiempo**: el final de
   una parte y el principio de la otra, o dos partes con menos de un minuto entre ellas. Con mucho tiempo entre
   ellas, la persona pudo quitarse una sudadera, cambiarse de camiseta o ponerse una gorra: ahí una ropa distinta no
   lo contradice, y una ropa igual prueba poco.
2. **El lugar y la hora encajan**: una parte termina donde y cuando empieza la otra, o las dos muestran el mismo
   sitio o la misma máquina.
3. **Nada lo contradice**: no se ven **separadas, a la vez**, como dos personas.

Si falta una sola, no las una. La ropa sola nunca basta.

**«No es la misma»** basta con **una** de estas: se ven **separadas a la vez**; se ve que es **otra persona** por
el cuerpo o la cabeza (hombre y mujer, otro pelo, otra complexión, otro color de piel, tatuajes que la otra no
tiene), a cualquier hora; o, en dos momentos **cercanos**, la ropa es claramente distinta.

Ejemplos:

- **La misma:** una mujer con gafas y camiseta gris deja de verse en un banco en una cámara y un segundo después
  otra cámara la muestra en ese mismo banco.
- **La misma:** un hombre alto y calvo con un tatuaje en el brazo, de sudadera roja hasta 0:40 y en camiseta desde
  4:10, en la misma zona. Con más de tres minutos entre medias la ropa pudo cambiar; cuerpo, cabeza y tatuaje
  coinciden.
- **No lo sé:** dos trozos con camiseta negra, uno en las máquinas del fondo y otro en la puerta, un minuto después.
- **No es la misma:** un hombre al principio de la grabación y una mujer con coleta al final.

**Los conflictos que señala la máquina.** Algunas filas muestran un botón **N preguntas abiertas**. Resuélvalas
cuando llegue a esa fila: pulse el botón y la herramienta le hace solo las preguntas de esa persona («Preguntas
abiertas sobre Persona N: quedan k»); al terminar lo devuelve a su página (**Volver a Persona N**). Cómo responder
cada pregunta está en la sección 5. En la página de una persona, el recuadro **Qué falta para esta persona** también
da datos: **Posibles coincidencias** (si dice **Podría ser Persona M**, **Abrir** la muestra; si cumple la regla,
vuelva y pulse **Es la misma persona que…** (J)), **Posibles cambios dentro**, **Sin verse más de 30 s** y **Se ve
m:ss–m:ss de …** (la duración de la grabación). Son ayudas, no un veredicto.

![El recuadro «Qué falta para esta persona»](images/que_falta.png)

#### Los avisos al unir

La vista previa puede traer un aviso en amarillo con el botón **Es la misma persona de todos modos**. Con un aviso,
**Enter** no confirma nada: ese botón hay que pulsarlo con un clic. Así también en **Sugerencias**, donde **Listo**
pasa a ser **Es la misma persona de todos modos**. Lo que hay que hacer depende del aviso:

- **«Se ven distintos (parecido …)»**: la máquina no reconoce a la persona por su aspecto (luz, postura, de
  espaldas). Mire otra vez las imágenes: si se cumplen las tres condiciones de «La misma», puede pulsar el botón.
  Si no, **Cancelar**.
- **«Una cámara muestra a las dos a la vez, como dos personas, en N momentos»**: casi siempre una de las dos filas
  tiene dentro un tracklet que no es de esa persona. Debajo hay dos imágenes (por ejemplo, «cam-2 a las 1:03: a la
  izquierda, Persona 12…; a la derecha, Persona 30…») y el tracklet que la herramienta cree equivocado («Lo más
  probable es que ese tracklet no sea de Persona 12»). Mire las dos imágenes:
  - si la imagen de ese tracklet **no muestra a esa persona** (un recuadro vacío, la fecha, una columna u otra
    persona): pulse **Quitar ese tracklet y unir** (Enter). La segunda vista previa dice «2 cambios como una sola
    respuesta…»: primero ese tracklet queda sin asignar y después se unen las dos. Léala y pulse **Hacerlo**
    (Enter). Es una sola respuesta: **Deshacer** devuelve las dos cosas;
  - pulse **Es la misma persona de todos modos** solo si está seguro de que las dos imágenes muestran a **la misma
    persona vista dos veces**;
  - si no lo ve claro, o la herramienta dice que no está claro cuál es el error: **Cancelar**, y no las una.
- **Cualquier otro aviso** (por ejemplo «las vistas de cam-5 y cam-6 no coinciden…»): **Cancelar**, y no las
  una.

**La fecha o una columna tapa a la persona:** pulse **C** y mire otra cámara en el mismo momento.

### Paso 2. Dentro de cada persona: «Mira estos primero»

Abra cada persona haciendo clic en su nombre. Si tiene **Mira estos primero** (encima de la lista de tracklets, por
ejemplo «Mira estos primero: 3 tracklets coinciden menos con el resto»), revíselos:

1. Haga clic en el primero. Se abre la barra **Sospechoso 1 de N** con ese tracklet.
2. Mírelo entero y decida:
   - si es esta persona: **✓ Está bien: es Persona N**;
   - si es otra persona todo el rato: **No es esta persona** (1) y elija a dónde va (vea «¿A dónde van?» en la
     sección 5);
   - si empieza siendo esta persona y luego es otra: **Separar…** (3), y siga la sección 5b;
   - si no es una persona: **No es una persona** (2);
   - si solo algunas imágenes están mal (otra persona, dos personas en un recuadro, una pose mala): el veredicto
     **O**, **M** o **B** en cada una de esas imágenes;
   - si no está seguro: no haga nada.
3. Pase al siguiente con **Siguiente sospechoso** (▶). **Sospechoso anterior** (◀) vuelve.

Si una persona no tiene **Mira estos primero**, no hay nada que revisar en ella.

**El filtro de tiempo** ayuda en los pasos 2 a 4. En el encabezado de la lista de tracklets de la página de una persona,
**Solo los tracklets a la hora del deslizador (…)** deja en la lista solo los tracklets del momento del deslizador
(«Tracklets a la hora del deslizador (…) · x de y»);
**Mostrar todos** quita el filtro. Un tracklet seleccionado que queda fuera dice «seleccionado, fuera de este
momento». Al abrir **Mira estos primero** se ven todos otra vez («Mostrando todos (para revisar sospechosos)»).

![«Mira estos primero» y la barra «Sospechoso 1 de N»](images/mira_estos_primero.png)

**Repita los pasos 1 y 2** hasta que cada fila de **Personas (N)** sea una persona real distinta de las demás. Las
correcciones del paso 2 a menudo dejan claro que dos filas son la misma persona, y al revés.

**Cuándo una fila es solo un trozo.** Una fila que baja de la línea de 50 detecciones nítidas sale de **Personas** y
pasa a **Sin asignar**. Si lo único que le queda por unir está en **Sin asignar**, ya identificó a todas las
personas: pase al paso 3.

### Paso 3. Dentro de cada persona: rellenar los huecos importantes

En la página de cada persona, pulse **¿Qué podría faltar?**. Se abre **Hueco i de n · m:ss–m:ss (… s)**: un rato en
que no se ve a la persona, con los trozos sin asignar vistos entonces. Los huecos van en orden de tiempo, y se abre
en el más largo.

1. Mire cada trozo. Si cumple la regla de «La misma»: **Es Persona N**. Si se ve que es otra persona: **No es la
   misma**. Si duda, no lo marque (aquí no hay «No estoy seguro»). Si solo su final está mal, no lo acepte y avise.
2. Pase al hueco siguiente con **N** (▶); **Mayús+N** (◀) vuelve. Mire la duración entre paréntesis y atienda
   primero los huecos largos.
3. Pare cuando los huecos que quedan sean de pocos segundos y los trozos que se muestran no sean esta persona. Al
   final verá «Este es el último hueco.».

### Paso 4. En las personas que más aparecen: la fila 3D

Después de los pasos 1 a 3, abra cada una de las personas que más aparecen (las de arriba con el orden **Las que
más aparecen primero**). En la línea de tiempo de arriba, entre **Tracks (clic) y
huecos** y las filas de las cámaras, está la fila **3D**: «Cuánto coinciden las cámaras en cada momento. No dice si
la persona está bien.» Si dice «Calculando la fila 3D…», espere. Trabaje **solo** en estos dos colores:

**Magenta, «una cámara no coincide».**

1. Haga clic en el tramo magenta. El deslizador va a su principio, la lista de tracklets queda filtrada a ese tramo
   y el tracklet de esa cámara queda seleccionado. Encima de la lista se lee, por ejemplo, «cam-0: el tracklet
   36 no coincide con las otras cámaras aquí. Tracklets en 0:15–0:40 · 6 de 19».
2. Mire ese tracklet: ¿es esta persona? Si lo es, déjelo. Si es otra persona todo el rato: **No es esta persona**
   (1). Si cambia de persona: **Separar…** (3). Si no es una persona: **No es una persona** (2). Si solo algunas
   imágenes están mal: el veredicto en cada una.
3. **Mostrar todos ✕** quita el filtro. En **Qué falta para esta persona**, la lista **Donde una cámara no
   coincide** (por ejemplo «cam-0, tracklet 36: 0:15–0:40») recoge estos tramos para que no se salte ninguno.

**Amarillo pálido, «solo 2 cámaras»**, y solo si el tramo es largo.

1. Haga clic en el tramo. Encima de la lista se lee «Solo 2 cámaras aquí: otra cámara tiene el lugar a la vista y
   ninguna detección de la persona.» Pulse **¿Qué podría faltar aquí?**.
2. Se abre el tramo (por ejemplo «solo 2 cámaras · 0:19–0:25 (6 s)») con los trozos sin asignar de entonces: **Es Persona N** o
   **No es la misma**, como en el paso 3.
3. Debajo, **Tracklets de otras personas vistos en el lugar de Persona N entonces**: cada tarjeta dice «ahora en
   Persona M» y tiene **Quitárselo a Persona M: es Persona N**. Estas propuestas son flojas: pueden salir varias y
   estar equivocadas. Púlselo solo si las imágenes muestran que es esta persona (la regla de «La
   misma»). Lea la vista previa («1 tracklet pasa de Persona M a Persona N…»); si trae un aviso, siga «Los avisos
   al unir». Si duda: **Cancelar**.

**Lo que no pide nada:**

- **verde**, «las cámaras coinciden». Pero el verde solo dice que las cámaras coinciden, no que la persona esté
  bien: si todas siguen juntas a la persona equivocada, también sale verde. Por eso los pasos 1 y 2 siguen siendo
  necesarios;
- en la fila de una cámara, el tenue **«visto, no se usa aquí»**: la persona está tapada o cortada en esa cámara y
  las otras bastan; la herramienta ya deja fuera esa cámara. Habrá muchos: no los persiga, y no marque **B** en
  esas poses tapadas o cortadas.

Durante todos los pasos, marque lo que vea por el camino: un tracklet que no es una persona, imágenes mezcladas,
poses visiblemente mal puestas (la tabla de la sección 2). No busque estos errores imagen por imagen.

### Paso 5. Opcional: Sugerencias y Sin asignar

Solo después del paso 3, si le queda tiempo.

**Sugerencias** reúne las preguntas de la máquina. La primera vez que la abre aparece el cuadro **Cómo funciona
Sugerencias**; léalo y pulse **Empezar**. **Las preguntas de la máquina se equivocan a menudo, sobre todo las que
preguntan si un tracklet cambia de persona**: mire usted y responda lo que ve, aunque contradiga la pregunta.
Sugerencias casi nunca se vacía: cada respuesta hace que la herramienta vuelva a comprobar y pregunte algo nuevo.
Pare cuando quiera.

Cada pregunta tiene dos salidas además de responder: **No lo sé** (4) y **Saltar** (N). Lo que respondió con «No
lo sé» o saltó queda **apartado**: en **Sugerencias** aparece **Apartadas por ti: N**, y en la página de cada
persona, bajo **Apartadas (no lo sé o saltadas)**, con **Volver a mirar**. Más tarde, cuando conozca mejor a la
gente, responda las que pueda.

**Sin asignar** (pestaña de **Personas**): cada recuadro es un trozo que no pertenece a nadie. Debajo de algunos
aparece **Sugerida: Persona N**, con **sugerencia fuerte**, **media** o **débil**. Mire solo los grupos con
sugerencia fuerte de **Sin asignar**: **Es Persona N** (Y) o **No es Persona N** (X). Si no está seguro, déjelo sin
responder: **No estoy seguro: luego** (Q) lo devuelve más tarde como muchas preguntas pequeñas, una por trocito.

![Un trozo sin asignar con su sugerencia](images/sin_asignar.png)

---

## 5. Cómo responder cada pregunta

Las preguntas llegan con el botón **N preguntas abiertas** (paso 1) y en **Sugerencias** (paso 5). Cada una trae
las imágenes de las que trata y los botones abajo.

### a) «¿Cuáles de estas N son la misma persona que Persona M?»

Arriba está Persona M; debajo, tarjetas numeradas. En cada tarjeta: **La misma** (Y), **No es la misma** (X) o
**No lo sé** (Q), con la regla del paso 1. **Ver más de cerca ▸** despliega una tarjeta con muchas más imágenes.
**Ninguno de los demás es Persona M** (Mayús+X) marca de una vez las tarjetas sin marcar. Cuando todas tengan
respuesta, lea la vista previa y pulse **Listo** (Enter); puede traer los mismos avisos que al unir (paso 1). Use
el botón **No lo sé** de cada tarjeta (Q), no el de abajo: el de abajo aparta toda la pregunta.

![Pregunta «¿Cuáles de estas 5 son la misma persona…?»](images/pregunta_compara.png)

También llega así: **«Persona N parecía ser dos aspectos unidos por un solo enlace, así que la máquina los separó.
¿Es la misma persona que Persona M?»** Una mitad se veía distinta (por ejemplo, se quitó una sudadera). Misma regla.
Si la pregunta dice que una cámara mostró a dos personas en los mismos momentos, no responda **La misma** sin haber
sacado antes el tracklet equivocado (sección 7, «Una persona mezclada»).

### b) «¿Este tracklet de cam-5 cambia de persona? Mira cerca de 2:49.5.»

El tracklet se abre como una tira de imágenes, acercada a ese momento. **El momento indicado es solo una pista:**
el cambio puede estar en otro sitio, o no haber cambio. Pulse **Todo el carril** y recorra la tira entera antes de
responder; **🔍 N en medio** acerca la vista entre dos imágenes (solo aparece donde hay 10 o más imágenes
ocultas; los tramos cortos se muestran enteros). La imagen del momento indicado lleva un borde y la etiqueta **Se
pregunta aquí**. Si hay varias personas juntas, use **Mostrar la
pose** para ver a cuál sigue el tracklet.

- Si es la misma persona todo el rato: **Sin cambios: una sola persona todo el tiempo** (Y).
- Si cambia de persona: pulse **✂ Empieza aquí** en la primera imagen de la otra persona. Abajo aparece **2 partes:
  ¿quién es cada una?**. Cada parte dice **¿quién? (sin decir)**, con la **Sugerencia: …** de la herramienta y su
  motivo. La sugerencia puede equivocarse: pulse la sugerencia solo si ve que es así; si no, pulse **¿quién?** y
  elija usted. Mientras falte una parte, el botón de confirmar está apagado y dice «Primero di quién es cada
  parte». Lea la vista previa y confirme. Si hay otra persona al principio **y** al final, pulse **✂ Empieza aquí**
  en los dos cambios: salen **3 partes**.
- Si después aparece **¿A dónde va esto?**, elija solo si está seguro; si no, déjelo: esa parte queda sin asignar.

**Separar…** (3) en la página de una persona abre la misma herramienta.

![Una separación con dos partes, cada una «¿quién? (sin decir)» con su sugerencia](images/pregunta_cambia.png)

### c) «¿Es una persona? cam-6, 408 detecciones.»

**Sí, es una persona** (Y) o **No es una persona** (2). No es una persona: un reflejo en un espejo, un cartel, una
máquina.

![Pregunta «¿Es una persona?»](images/pregunta_es_persona.png)

### d) «Algunos de estos tracklets de Persona M pueden ser otra persona.»

Los sospechosos aparecen ya seleccionados, con imágenes del resto de Persona M para comparar. Si alguno es otra
persona: deje seleccionado solo ese y pulse **No es esta persona** (1). Si todos son Persona M: **Son todos
Persona M** (Y).

### ¿A dónde van?

Cuando saca un tracklet, la herramienta pregunta a quién pertenece, con personas sugeridas. Elija una solo si está
seguro; si no, **Todavía no lo sé (dejar sin asignar)**: queda sin asignar, eso está bien y no hace falta buscarle
dueño. Si la lista dice «Pensando…», espere un momento. Si después aparece **Qué pasa con los demás** (otras partes
que la máquina había unido a esa persona a través de lo que saca), deje la opción que viene por defecto.

---

## 6. Cómo saber que terminó

Lo decide usted. La herramienta le da datos (**Qué falta para esta persona**, los huecos), pero no marca a nadie
como terminado. Terminó cuando:

1. **cada persona real es una sola fila** en **Personas**, y lo que queda por unir está en **Sin asignar** (pasos 1
   y 2);
2. revisó **Mira estos primero** de cada persona (paso 2);
3. rellenó los huecos largos de cada persona (paso 3);
4. revisó en la fila **3D** de las personas que más aparecen los tramos magenta y los amarillos largos (paso 4).

La fila **3D** es una medida, no una marca de terminado. La lista **Donde una cámara no coincide** es un dato para
mirar, no una nota.

El paso 5 es opcional: **Sugerencias** seguirá teniendo preguntas; no espere a que se vacíe.

Cuando termine, o si se queda atascado, **avise a quien le asignó la grabación** (en el canal de Slack).

---

## 7. Cuando no está seguro, y lo que nunca debe hacer

**Nunca adivine.** Cada respuesta suya se trata como un hecho visto por una persona.

- **No está seguro → No lo sé** (4; Q en una tarjeta), o no haga nada. No se registra nada.
- **Todavía no lo miró bien → Saltar** (N). Vuelve más adelante. Saltar y No lo sé no guardan las marcas de las
  tarjetas que no confirmó con **Listo**, ni una separación sin confirmar: termine y confirme antes de pasar a otra
  cosa.
- **¿A dónde va?** y no lo sabe → **Todavía no lo sé (dejar sin asignar)**.

**Nunca:**
- una filas, ni diga **La misma**, **Son todos…**, **Es Persona N** o **Está bien: es…**, si no está seguro;
- una a dos personas solo porque visten igual;
- pulse **Es la misma persona de todos modos** sin estar seguro (paso 1);
- confirme sin leer la vista previa. Si dice que cambian muchas más detecciones de las que esperaba, cancele;
- siga adelante si la vista previa dice **Esto contradice una respuesta anterior** o **Estas respuestas no pueden
  ser todas ciertas** y no sabe cuál está mal: pulse **Cancelar** y anote la persona y la hora.

**Si se equivocó:**
- **Una respuesta reciente:** **Deshacer** en **Respuestas recientes**, o **Z** para la última.
- **Una respuesta antigua:** en **Historial**, elija en **Quién** su propio correo: quedan solo sus respuestas,
  de la más reciente a la más antigua, cada una con sus imágenes (cámara y hora) y **Deshacer**. No muestran el
  número de la persona: reconózcalas por las imágenes y la hora.
- **Una persona mezclada** (por ejemplo, un hombre y una mujer en la misma fila), o un tracklet equivocado que vea
  en cualquier momento: no hace falta encontrar ninguna respuesta. Abra su página, despliegue las cámaras en
  **Tracklets**, marque la casilla de cada tracklet de la otra persona y pulse **No es esta persona** (1).

**Imágenes grises:** tardan unos segundos; espere. **Preguntas** o **Puede estar trabado**: escriba a quien le asignó la
grabación (en el canal de Slack), con la persona («Persona 12»), la hora y, si puede, una captura.

---

## 8. Referencia rápida

**El orden:** 1. unir en Personas · 2. Mira estos primero en cada persona (repita 1 y 2) · 3. huecos ·
4. la fila 3D de las que más aparecen · 5. opcional: Sugerencias y Sin asignar.

**Las teclas que conviene aprender primero** (**?** muestra todas las que sirven donde está)

| Tecla | Hace |
|---|---|
| **1** | En **Personas**, con dos o más filas marcadas: Son la misma persona |
| **1 / 2 / 3** | Con tracklets seleccionados: No es esta persona · No es una persona · Separar… |
| **J** | En la página de una persona: Es la misma persona que… |
| **Y** | Sí: «La misma», «Son todos…», «Sin cambios…», «Sí, es una persona», «Es Persona N» |
| **X** | «No es la misma», «No es Persona N» |
| **Mayús+X** | Ninguno de los demás es Persona M |
| **4** (o **Q** en una tarjeta) | No lo sé |
| **N** | Saltar; en los huecos, el hueco siguiente (**Mayús+N**, el anterior) |
| **Enter** | Confirmar, después de leer la vista previa (nunca confirma cuando hay un aviso: haga clic) |
| **Esc** | Cancelar, cerrar |
| **Z** | Deshacer su última respuesta (donde se ve **Respuestas recientes**) |
| **C / L** | Imagen completa de la cámara · lupa |

**La fila 3D** (página de una persona): **las cámaras coinciden** (verde, nada que hacer) · **solo 2 cámaras**
(amarillo pálido: si es largo, **¿Qué podría faltar aquí?**) · **una cámara no coincide** (magenta: clic y revise el
tracklet) · **las cámaras no se cruzan: sin 3D** (rojo rayado) · **una sola cámara: sin 3D** (gris). En las filas de
las cámaras: **visto, no coincide** (magenta) · **visto, no se usa aquí** (tenue: nada que hacer). Filtro: **Solo los
tracklets a la hora del deslizador (…)** · **Mostrar todos**.

**Los veredictos de imagen** (puntero sobre la imagen y la letra; la esquina ⚑ abre el mismo menú). Úselos cuando
encuentre una imagen así o una pregunta se los pida.

| Tecla | Veredicto | Cuándo | Ejemplo |
|---|---|---|---|
| **F** | Está bien | La imagen está bien (quita un veredicto anterior). | Una persona tapada en parte por una columna, pero es ella: **F**, no **U**. |
| **P** | No es una persona | Reflejo, cartel, máquina. | Un recuadro vacío o un esqueleto sobre una máquina sin nadie. |
| **M** | Dos personas en una pose | El recuadro mezcla a dos personas. | Dos personas juntas en un mismo recuadro, con un solo esqueleto. |
| **B** | Pose incorrecta | La persona correcta, pero el esqueleto está visiblemente mal puesto (no solo tapado o cortado). | Los brazos del esqueleto sobre la barra, no sobre la persona. |
| **U** | Imagen inservible | Muy borrosa, pequeña o tapada para juzgar. | Solo se ve un brazo detrás de una columna. |
| **O** | Es otra persona… | Esta imagen es de otra persona que la del resto del tracklet. | |
