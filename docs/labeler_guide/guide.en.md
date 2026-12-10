# Guide: one person for every real person

Version 6 · English copy for Ian. The Spanish `guia.md` is the master; screen text
is quoted in Spanish (as the labelers see it), with the English meaning after it.

What to do in a recording, in what order, and how to know you are finished. Read it through once before starting
(about 15 minutes); it is always in the **Guía** tab. A quick reference is at the end.

The camera names, person numbers and times in the examples and images are only examples: those in your recording
will differ. Person and tracklet numbers also change as you work (when you join, take out or split): recognise each
person by their images, not by their number.

---

## 1. The goal

A recording is the same stretch of time in a gym filmed by several cameras at once. It may last a few minutes or
more than an hour, with any number of cameras and people. Your work is used to compute **where each person is in the room and who they are**, moment by moment.
What matters is that those positions and identities are right, not that every detection has an owner.

When you finish, **Personas** must have:

- **one row for every real person** who was in the room;
- **nobody else inside that row**: no image of another person;
- **a good position line**: the person is seen in enough cameras for the time they were there.

A row need not hold every image of its person: enough cameras at each moment is enough.

The two identity mistakes do not weigh the same:

- **Two real people under one name is serious.** A person mixed with another spoils everything learned from them.
  Avoiding it is the most important part of your work.
- **One real person split in two is only incomplete.** It is a minor defect.

So join only when the «La misma» rule (step 1) holds; if it does not, do not join: two separate parts are better
than two different people joined.

---

## 2. How the tool organises what the cameras saw

The tool uses four words. They appear all over the screen:

| On screen | What it is |
|---|---|
| **Detección** (detection) | One image: the box around a person in one camera's image, at one moment. |
| **Tracklet** | The consecutive detections of one person in **a single camera**, while that camera follows them. When the camera loses them, the tracklet ends and another starts. |
| **Track** | Tracklets from several cameras over the same stretch. You do not work with tracks. |
| **Persona** (or **Identidad**; person, identity) | The real person over the whole recording, with all their tracklets. Shown as «Persona 12». Each camera has its name (for example «cam-0», «cam-1»…). |

**The mistakes you will find, and what to do with each:**

| The mistake | What to do |
|---|---|
| **One person split over several rows.** By far the most common. | **Join them**: **Son la misma persona** (they are the same person, 1) in **Personas** (step 1). |
| **Two people in one row**: a whole tracklet of someone else. | **Take it out**: select the tracklet and press **No es esta persona** (not this person, 1). |
| **A tracklet that changes person** half way (the camera jumped to another person passing close by). | **Split it** at the moment of the change: **Separar…** (split, 3), section 5b. |
| **A tracklet that is not a person** (a reflection, a poster, a machine). | Select the tracklet and press **No es una persona** (not a person, 2). |
| **A tracklet with mixed detections**: some images of this person and some of someone else. | A continuous stretch of someone else: **Separar…** (3). A single image of someone else: verdict **O**. A box that covers two people at once: verdict **M**. |
| **A bad pose**: the right person, but the skeleton is visibly wrong. | Verdict **B** on that image. The image stays with its person and is not used for the position. A pose that is only hidden or cut off is not **B**. |

Image verdicts (letters **F P M B U O**) are given with the pointer on the image and the letter; the table is in
section 8. **No es una persona** on a selected tracklet answers for the whole tracklet.

**The machine has already made a first attempt, and it is quite good.** The people who appear most are usually nearly
right. Your work is to **review and correct**.

**Your answers take effect at once and can be undone** (section 7). Nothing needs saving at the end.

**Before you confirm, the tool shows what will change** (a one-line preview). Always read it.

**The numbers do not add up** between **Personas**, each person's page and **Sugerencias** (suggested): do not try
to reconcile them.

---

## 3. What you will find

1. **Grabaciones** (recordings) holds the recordings assigned to you. Click the name of the one you will work on. The
   first time it may say «Preparando la grabación…» (preparing the recording) for a while.
2. **Personas** (people) opens. At the top are the recording's tabs: **Personas · Sugerencias · Historial · Guía ·
   Ayuda** (people, suggested, log, guide, help). Nearly all your work happens in **Personas** and on each person's
   page.
3. Above the list, a sentence says how many people there are, in this form: «… de las detecciones nítidas están en
   N personas con al menos 50 detecciones nítidas cada una» (… of the clear detections are in N people with at
   least 50 clear detections each). There are two tabs:
   - **Personas (N)**: the rows above that line of 50 clear detections. There are usually fewer real people than
     rows: the ones that appear most (many detections, several cameras) are usually nearly right; many of the
     others are **a piece of another person** that must be joined. **Most of the mistakes are here.**
   - **Sin asignar** (unassigned): the small pieces, below that line. They are optional (step 5).

![Example of the Personas page](images/personas.png)

Top right, **Imágenes** (images) changes the image size: use **grandes** (large) if you cannot make out the
clothes well.

**Whom does the image follow?** Each image is centred on the person it is about. If there are several people and
you are in doubt, **click the image**: it opens large; tick **Mostrar la pose** (show the pose). The green skeleton
is drawn on that person, and from then on in every image strip too (it stays on when you come back to the page;
untick it the same way). **Cerrar** (close) goes back. On an image, **C** shows the camera's full image (press
**C** again to remove it) and **L** turns on a magnifier.

![The image opened large with «Mostrar la pose» ticked: the green skeleton is on the person it follows](images/mostrar_pose.png)

---

## 4. The steps, in order

Steps 1 to 4 happen in **Personas** and on each person's page.

### Step 1. Join, in Personas, the rows that are clearly the same person

**Most of the value of your work is in this step.**

1. In **Personas**, keep the order **Las que más aparecen primero** (most seen first). Start at the top and look at
   each row's images until you recognise the people who appear most: clothes, hair, shoes, build.
2. When you see two or more rows that are clearly the same person, **tick the box** at the left of each (the screen
   reminds you: «Marca dos o más personas que son la misma persona.», tick two or more people who are the same
   person). A bar appears with «2 personas elegidas» (2 people chosen) and the button **Son la misma persona** (1).
   **✕** (Esc) clears the selection.
3. Press **Son la misma persona** (1). The **preview** appears below: a line saying what will change. Read it. If
   it is what you expect, press **Hacerlo** (do it, Enter). The joined rows become one.
4. If the preview brings a yellow **warning**, see «Warnings when joining» below.

Say they are the same person only by this rule.

**The rule for saying «La misma»** (the same). The face is almost never visible. Say **La misma** only when **all
three** hold:

1. **The look matches.** Body and head always: build, height, hair, skin, tattoos, man or woman. Clothing (shirt,
   trousers, shoes, cap) only between images **close in time**: the end of one part and the start of the other,
   or two parts less than a minute apart. With a long time between them, the person may have taken off a
   sweatshirt, changed their shirt or put on a cap: there, different clothing does not contradict it, and the same
   clothing proves little.
2. **Place and time fit**: one part ends where and when the other starts, or both show the same spot or the same
   machine.
3. **Nothing contradicts it**: they are not seen **apart at the same moment**, as two people.

If any one is missing, do not join them. Clothing alone is never enough.

**«No es la misma»** (not the same): **one** of these is enough: they are seen **apart at the same moment**; it is
visibly **someone else** by body or head (a man and a woman, other hair, other build, other skin colour, tattoos
the other does not have), at any time; or, at two moments **close in time**, the clothing is clearly different.

Examples:

- **La misma:** a woman with glasses and a grey shirt leaves one camera's view on a bench, and a second later
  another camera shows her on that same bench.
- **La misma:** a tall bald man with a tattoo on his arm, in a red sweatshirt until 0:40 and in a T-shirt from
  4:10, in the same area. With more than three minutes in between the clothes may have changed; body, head and
  tattoo match.
- **No lo sé** (I don't know): two pieces in a black shirt, one at the machines at the back and one at the door, a
  minute later.
- **No es la misma:** a man at the start of the recording and a woman with a ponytail at the end.

**Conflicts the machine flags.** Some rows show a **N preguntas abiertas** (N open questions) button. Settle them
when you reach that row: press the button and the tool asks only that person's questions («Preguntas abiertas
sobre Persona N: quedan k», k left); at the end it returns you to their page (**Volver a Persona N**). How to answer
each question is in section 5. On a person's page, the **Qué falta para esta persona** (what this person still
needs) box also gives facts: **Posibles coincidencias** (possible matches; if it says **Podría ser Persona M**,
could be Persona M, **Abrir** shows them; if they meet the rule, come back and press **Es la misma persona que…**,
same person as…, J), **Posibles cambios dentro** (possible changes inside), **Sin verse más de 30 s** (unseen for
more than 30 s) and **Se ve m:ss–m:ss de …** (seen from … to … of the recording's length). They are aids, not a verdict.

![The «Qué falta para esta persona» box](images/que_falta.png)

#### Warnings when joining

The preview may bring a yellow warning with the button **Es la misma persona de todos modos** (same person
anyway). With a warning, **Enter** confirms nothing: that button has to be clicked. The same holds in
**Sugerencias**, where **Listo** becomes **Es la misma persona de todos modos**. What to do depends on the warning:

- **«Se ven distintos (parecido …)»** (they look different, similarity …): the machine does not recognise the
  person by appearance (light, posture, from behind). Look at the images again: if the three conditions for «La
  misma» hold, you may press the button. Otherwise **Cancelar**.
- **«Una cámara muestra a las dos a la vez, como dos personas, en N momentos»** (one camera shows both at once, as
  two people, at N moments): almost always one of the two rows holds a tracklet that is not that person. Below come
  two images (for example «cam-2 a las 1:03: a la izquierda, Persona 12…; a la derecha, Persona 30…», on the left /
  on the right) and the tracklet the tool believes is wrong («Lo más probable es que ese tracklet no sea de Persona
  12», most likely that tracklet is not Persona 12). Look at the two images:
  - if that tracklet's image **does not show that person** (an empty box, the date, a pillar or someone else):
    press **Quitar ese tracklet y unir** (take that tracklet out and join, Enter). The second preview says «2
    cambios como una sola respuesta…» (2 changes as one answer): first that tracklet becomes unassigned, then the
    two are joined. Read it and press **Hacerlo** (Enter). It is one answer: **Deshacer** undoes both;
  - press **Es la misma persona de todos modos** only if you are sure both images show **the same person seen
    twice**;
  - if it is not clear to you, or the tool says it is not clear which one is wrong: **Cancelar**, and do not join
    them.
- **Any other warning** (for example «las vistas de cam-5 y cam-6 no coinciden…», the cam-5 and cam-6
  views do not agree): **Cancelar**, and do not join them.

**The date text or a pillar hides the person:** press **C** and look at another camera at the same moment.

### Step 2. Inside each person: «Mira estos primero»

Open each person by clicking their name. If it has **Mira estos primero** (look at these first; above the tracklet
list, for example «Mira estos primero: 3 tracklets coinciden menos con el resto», 3 tracklets match the rest less
well), review them:

1. Click the first one. The bar **Sospechoso 1 de N** (suspect 1 of N) opens on that tracklet.
2. Look at the whole of it and decide:
   - if it is this person: **✓ Está bien: es Persona N** (it's fine: it is Persona N);
   - if it is another person the whole time: **No es esta persona** (1) and choose where it goes (see «Where do
     they go?» in section 5);
   - if it starts as this person and then is someone else: **Separar…** (3), and follow section 5b;
   - if it is not a person: **No es una persona** (2);
   - if only some images are wrong (someone else, two people in one box, a bad pose): verdict **O**, **M** or **B**
     on each of those images;
   - if you are not sure: do nothing.
3. Move to the next with **Siguiente sospechoso** (next suspect, ▶). **Sospechoso anterior** (previous suspect, ◀)
   goes back.

If a person has no **Mira estos primero**, there is nothing to check in it.

**The time filter** helps in steps 2 to 4. In the header of the tracklet list on a person's page, **Solo los tracklets a la hora del
deslizador (…)** (only the tracklets at the slider's time) keeps in the list only the tracklets at the slider's moment
(«Tracklets a la hora del deslizador (…) · x de y», tracklets at the slider's time · x of y); **Mostrar todos** (show all) removes the filter. A selected tracklet left outside says
«seleccionado, fuera de este momento» (selected, outside this moment). Opening **Mira estos primero** shows them all
again («Mostrando todos (para revisar sospechosos)», showing all, to review the suspects).

![«Mira estos primero» and the «Sospechoso 1 de N» bar](images/mira_estos_primero.png)

**Repeat steps 1 and 2** until every row in **Personas (N)** is a real person different from the others.
Corrections in step 2 often make clear that two rows are the same person, and the other way round.

**When a row is only a piece.** A row that drops below the line of 50 clear detections leaves **Personas** and
moves to **Sin asignar**. If all that is left to join is in **Sin asignar**, you have identified everybody: go on
to step 3.

### Step 3. Inside each person: fill the significant gaps

On each person's page, press **¿Qué podría faltar?** (what might be missing?). It opens **Hueco i de n · m:ss–m:ss
(… s)** (gap i of n): a stretch when the person is not seen, with the unassigned pieces seen then. The gaps are in
time order, and it opens on the longest.

1. Look at each piece. If it meets the «La misma» rule: **Es Persona N** (it is Persona N). If it is visibly
   someone else: **No es la misma**. If in doubt, do not mark it (there is no «No estoy seguro» here). If only its
   end is wrong, do not accept it and say so.
2. Move to the next gap with **N** (▶); **Shift+N** (◀) goes back. Look at the length in brackets and deal with the
   long gaps first.
3. Stop when the gaps left are a few seconds long and the pieces shown are not this person. At the end you see
   «Este es el último hueco.» (this is the last gap).

### Step 4. In the people who appear most: the 3D row

After steps 1 to 3, open each of the people who appear most (the top ones with the order **Las que más aparecen
primero**). In the timeline at the top, between **Tracks (clic) y huecos** (tracks,
click, and gaps) and the camera rows, is the **3D** row: «Cuánto coinciden las cámaras en cada momento. No dice si
la persona está bien.» (how well the cameras agree at each moment; it does not say whether the person is right). If
it says «Calculando la fila 3D…» (working out the 3D row), wait. Work **only** on these two colours:

**Magenta, «una cámara no coincide»** (one camera doesn't match).

1. Click the magenta stretch. The slider goes to its start, the tracklet list is filtered to that stretch and that
   camera's tracklet is selected. Above the list it reads, for example, «cam-0: el tracklet 36 no coincide con
   las otras cámaras aquí. Tracklets en 0:15–0:40 · 6 de 19» (tracklet 36 doesn't match the other cameras here).
2. Look at that tracklet: is it this person? If so, leave it. If it is someone else the whole time: **No es esta
   persona** (1). If it changes person: **Separar…** (3). If it is not a person: **No es una persona** (2). If only
   some images are wrong: the verdict on each.
3. **Mostrar todos ✕** removes the filter. In **Qué falta para esta persona**, the list **Donde una cámara no
   coincide** (where a camera doesn't match; for example «cam-0, tracklet 36: 0:15–0:40») gathers these stretches so that you
   miss none.

**Pale yellow, «solo 2 cámaras»** (only 2 cameras), and only if the stretch is long.

1. Click the stretch. Above the list it reads «Solo 2 cámaras aquí: otra cámara tiene el lugar a la vista y ninguna
   detección de la persona.» (only 2 cameras here: another camera has the place in view and no detection of the
   person). Press **¿Qué podría faltar aquí?** (what might be missing here?).
2. The stretch opens (for example «solo 2 cámaras · 0:19–0:25 (6 s)») with the unassigned pieces seen then: **Es Persona N** or
   **No es la misma**, as in step 3.
3. Below, **Tracklets de otras personas vistos en el lugar de Persona N entonces** (tracklets of other people seen at
   Persona N's place then): each card says «ahora en Persona M» (now in Persona M) and has **Quitárselo a Persona M:
   es Persona N** (take it from Persona M: this is Persona N). These proposals are loose: several may come up and be
   wrong. Press it only if the images show it is this person (the «La misma» rule). Read the preview («1 tracklet
   pasa de Persona M a Persona N…», 1 tracklet moves from Persona M to Persona N); if it brings a warning, follow
   «Warnings when joining». If in doubt: **Cancelar**.

**What needs nothing:**

- **green**, «las cámaras coinciden» (the cameras agree). But green only says the cameras agree, not that the
  person is right: if all of them follow the wrong person together, it is green too. That is why steps 1 and 2 are
  still needed;
- on a camera row, the faint **«visto, no se usa aquí»** (seen, not used here): the person is hidden or cut off in
  that camera and the others are enough; the tool already leaves that camera out. There will be many: do not chase
  them, and do not mark **B** on those hidden or cut-off poses.

Through all the steps, mark what you come across: a tracklet that is not a person, mixed images, visibly wrong
skeletons (the table in section 2). Do not hunt for these image by image.

### Step 5. Optional: Sugerencias and Sin asignar

Only after step 3, if you have time left.

**Sugerencias** (suggested) gathers the machine's questions. The first time you open it, the box **Cómo funciona
Sugerencias** (how Suggested works) appears; read it and press **Empezar** (start). **The machine's questions are
often wrong, above all the ones asking whether a tracklet changes person**: look for yourself and answer what you
see, even when it goes against the question. Sugerencias almost never empties: each answer makes the tool check
again and ask something new. Stop when you like.

Besides answering, each question has two ways out: **No lo sé** (4) and **Saltar** (skip, N). What you answered
«No lo sé» or skipped is **set aside**: **Sugerencias** shows **Apartadas por ti: N** (set aside by you), and each
person's page lists it under **Apartadas (no lo sé o saltadas)** with **Volver a mirar** (look again). Later, when
you know the people better, answer what you can.

**Sin asignar** (a tab of **Personas**): each box is a piece that belongs to nobody. Under some the tool shows
**Sugerida: Persona N** (suggested), with **sugerencia fuerte**, **media** or **débil** (strong, medium, weak).
Look only at the groups with a strong suggestion in **Sin asignar**: **Es Persona N** (Y) or **No es Persona N**
(X). If you are not sure, leave it unanswered: **No estoy seguro: luego** (not sure: later, Q) brings it back later
as many small questions, one per tiny piece.

![An unassigned piece with its suggestion](images/sin_asignar.png)

---

## 5. How to answer each question

Questions come through the **N preguntas abiertas** button (step 1) and in **Sugerencias** (step 5). Each brings
the images it is about and the buttons below.

### a) «¿Cuáles de estas N son la misma persona que Persona M?»

(Which of these N are the same person as Persona M?) Persona M is at the top; numbered cards below. On each card:
**La misma** (Y), **No es la misma** (X) or **No lo sé** (Q), by the rule in step 1. **Ver más de cerca ▸** (look
closer) opens a card with many more images. **Ninguno de los demás es Persona M** (none of the others is Persona M,
Shift+X) marks all unmarked cards at once. When every card has an answer, read the preview and press **Listo**
(done, Enter); it may bring the same warnings as joining (step 1). Use each card's own **No lo sé** (Q), not the
one at the bottom: the bottom one sets the whole question aside.

![Question «¿Cuáles de estas 5 son la misma persona…?»](images/pregunta_compara.png)

It also arrives as: **«Persona N parecía ser dos aspectos unidos por un solo enlace, así que la máquina los separó.
¿Es la misma persona que Persona M?»** (seemed to be two looks held together by one link, so the machine split
them). One half looked different (for example, they took off a sweatshirt). Same rule. If the question says a
camera showed two people at the same moments, do not answer **La misma** before taking the wrong tracklet out
(section 7, «A mixed person»).

### b) «¿Este tracklet de cam-5 cambia de persona? Mira cerca de 2:49.5.»

(Does this cam-5 tracklet change person? Look near 2:49.5.) The tracklet opens as a strip of images, zoomed to
that moment. **The moment shown is only a hint:** the change may be elsewhere, or there may be no change. Press
**Todo el carril** (the whole lane) and go along the whole strip before answering; **🔍 N en medio** zooms in
between two images (it appears only where 10 or more images are hidden; short stretches are shown whole). The image
of the moment asked about has a border and the label **Se pregunta aquí** (asked about here). If several people are together, use **Mostrar la pose** to see which one the tracklet follows.

- If it is the same person the whole time: **Sin cambios: una sola persona todo el tiempo** (no change, Y).
- If it changes person: press **✂ Empieza aquí** (starts here) on the first image of the other person. Below
  appears **2 partes: ¿quién es cada una?** (2 parts: who is each?). Each part says **¿quién? (sin decir)** (who?
  not said yet), with the tool's **Sugerencia: …** (suggestion) and its reason. The suggestion can be wrong: press
  it only if you see it is so; otherwise press **¿quién?** and choose yourself. While a part is missing, the confirm
  button is off and says «Primero di quién es cada parte» (first say who each part is). Read the preview and
  confirm. If someone else is there at the start **and** at the end, press **✂ Empieza aquí** at both changes: you
  get **3 partes**.
- If **¿A dónde va esto?** (where does this go?) appears afterwards, choose only if you are sure; otherwise leave
  it: that part stays unassigned.

**Separar…** (3) on a person's page opens the same tool.

![A split with two parts, each «¿quién? (sin decir)» with its suggestion](images/pregunta_cambia.png)

### c) «¿Es una persona? cam-6, 408 detecciones.»

(Is it a person?) **Sí, es una persona** (Y) or **No es una persona** (2). Not a person: a reflection in a mirror, a
poster, a machine.

![Question «¿Es una persona?»](images/pregunta_es_persona.png)

### d) «Algunos de estos tracklets de Persona M pueden ser otra persona.»

(Some of these tracklets of Persona M may be someone else.) The suspects come already selected, with images of the
rest of Persona M to compare. If one is someone else: leave only that one selected and press **No es esta
persona** (1). If they are all Persona M: **Son todos Persona M** (Y).

### Where do they go?

When you take a tracklet out, the tool asks whom it belongs to, with suggested people. Choose one only if you are
sure; otherwise **Todavía no lo sé (dejar sin asignar)** (don't know yet, leave unassigned): it stays unassigned,
that is fine, and you need not find its owner. If the list says «Pensando…» (thinking), wait a moment. If **Qué
pasa con los demás** (what happens to the others: other parts the machine had joined to that person through what
you take out) appears next, leave the default option.

---

## 6. How to know you are finished

You decide. The tool gives you facts (**Qué falta para esta persona**, the gaps), but marks nobody as finished. You
are finished when:

1. **every real person is a single row** in **Personas**, and what is left to join is in **Sin asignar** (steps 1
   and 2);
2. you have reviewed each person's **Mira estos primero** (step 2);
3. you have filled each person's long gaps (step 3);
4. you have checked, in the **3D** row of the people who appear most, the magenta stretches and the long yellow ones (step 4).

The **3D** row is a measurement, not a finished mark. The list **Donde una cámara no coincide** is a fact to look
at, not a score.

Step 5 is optional: **Sugerencias** will still have questions; do not wait for it to empty.

When you finish, or if you are stuck, **tell whoever assigned you the recording** (in the Slack channel).

---

## 7. When you are not sure, and what you must never do

**Never guess.** Every answer of yours is treated as a fact seen by a person.

- **Not sure → No lo sé** (4; Q on a card), or do nothing. Nothing is recorded.
- **Not looked at properly yet → Saltar** (N). It comes back later. Skip and No lo sé do not keep card marks you
  did not confirm with **Listo**, nor an unconfirmed split: finish and confirm before moving on.
- **¿A dónde va?** (where does it go?) and you don't know → **Todavía no lo sé (dejar sin asignar)**.

**Never:**
- join rows, or say **La misma**, **Son todos…**, **Es Persona N** or **Está bien: es…**, if you are not sure;
- join two people only because they dress the same;
- press **Es la misma persona de todos modos** without being sure (step 1);
- confirm without reading the preview. If it says far more detections change than you expected, cancel;
- go ahead if the preview says **Esto contradice una respuesta anterior** (this contradicts an earlier answer) or
  **Estas respuestas no pueden ser todas ciertas** (these answers cannot all be true) and you don't know which is
  wrong: press **Cancelar** and note the person and time.

**If you made a mistake:**
- **A recent answer:** **Deshacer** (undo) in **Respuestas recientes** (recent answers), or **Z** for the last.
- **An older answer:** in **Historial**, choose your own e-mail under **Quién** (who): only your answers remain,
  newest first, each with its images (camera and time) and **Deshacer**. They do not show the person's number:
  recognise them by the images and the time.
- **A mixed person** (for example a man and a woman in the same row), or a wrong tracklet you notice at any time:
  you do not need to find any answer. Open their page, expand the cameras under **Tracklets**, tick each tracklet
  of the other person and press **No es esta persona** (1).

**Grey images:** they take a few seconds; wait. **Questions** or **Puede estar trabado** (may be stuck): write to
whoever assigned you the recording (in the Slack channel), with the person («Persona 12»), the time and, if you can, a screenshot.

---

## 8. Quick reference

**The order:** 1. join in Personas · 2. Mira estos primero in each person (repeat 1 and 2) · 3. gaps · 4. the 3D row of
the people who appear most · 5. optional: Sugerencias and Sin asignar.

**The keys worth learning first** (**?** shows all the keys that work where you are)

| Key | Does |
|---|---|
| **1** | In **Personas**, with two or more rows ticked: Son la misma persona |
| **1 / 2 / 3** | With tracklets selected: No es esta persona · No es una persona · Separar… |
| **J** | On a person's page: Es la misma persona que… |
| **Y** | Yes: «La misma», «Son todos…», «Sin cambios…», «Sí, es una persona», «Es Persona N» |
| **X** | «No es la misma», «No es Persona N» |
| **Shift+X** | Ninguno de los demás es Persona M |
| **4** (or **Q** on a card) | No lo sé |
| **N** | Saltar; in the gaps, the next gap (**Shift+N**, the previous one) |
| **Enter** | Confirm, after reading the preview (never confirms when there is a warning: click) |
| **Esc** | Cancel, close |
| **Z** | Undo your last answer (where **Respuestas recientes** is shown) |
| **C / L** | Camera's full image · magnifier |

**The 3D row** (a person's page): **las cámaras coinciden** (green, the cameras agree: nothing to do) · **solo 2
cámaras** (pale yellow, only 2 cameras: if long, **¿Qué podría faltar aquí?**) · **una cámara no coincide**
(magenta, one camera doesn't match: click and check the tracklet) · **las cámaras no se cruzan: sin 3D** (red
hatched, the cameras don't meet: no 3D) · **una sola cámara: sin 3D** (grey, one camera only: no 3D). On the camera
rows: **visto, no coincide** (magenta, seen, doesn't match) · **visto, no se usa aquí** (faint, seen, not used here:
nothing to do). Filter: **Solo los tracklets a la hora del deslizador (…)** · **Mostrar todos**.

**Image verdicts** (pointer on the image and the letter; the ⚑ corner opens the same menu). Use them when you come
across such an image or a question asks for them.

| Key | Verdict | When | Example |
|---|---|---|---|
| **F** | Está bien (fine) | The image is fine (clears an earlier verdict). | A person partly hidden by a pillar, but it is them: **F**, not **U**. |
| **P** | No es una persona (not a person) | Reflection, poster, machine. | An empty box, or a skeleton on a machine with nobody on it. |
| **M** | Dos personas en una pose (two people in one pose) | The box mixes two people. | Two people together in one box, with one skeleton. |
| **B** | Pose incorrecta (wrong pose) | The right person, but the skeleton is visibly wrong (not just hidden or cut off). | The skeleton's arms on the bar, not on the person. |
| **U** | Imagen inservible (unusable) | Too blurred, small or hidden to judge. | Only an arm visible behind a pillar. |
| **O** | Es otra persona… (another person) | This image is of a different person from the rest of the tracklet. | |
