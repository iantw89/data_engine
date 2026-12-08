# Guide: one person for every real person

Version 4 · for the practice recording · English copy for Ian. The Spanish `guia.md` is the master; screen text
is quoted in Spanish (as the labelers see it), with the English meaning after it.

What to do in a recording, in what order, and how to know you are finished. Read it through once before starting
(about 15 minutes); it is always in the **Guía** tab. A quick reference is at the end.

---

## 1. The goal

A recording is the same stretch of time in a gym filmed by several cameras at once (in the practice: 5 minutes,
7 cameras). When you finish, the tool must have **one row for every real person** who was in the room. Each must
hold **all** the images of that real person, from every camera and for all the time they were there, and **no
image of anyone else**.

The two possible mistakes do not weigh the same:

- **Two real people under one name is serious.** A person mixed with another spoils everything learned from them.
  Avoiding it is the most important part of your work.
- **One real person split in two is only incomplete.** It is a minor defect.

So join only when the rule in section 5a holds; if it does not, do not join: two separate parts are better than
two different people joined. At the end
you get feedback on which person, at what moment, and what was wrong.

---

## 2. How the tool organises what the cameras saw

The tool uses four words. They appear all over the screen:

| On screen | What it is |
|---|---|
| **Detección** (detection) | One image: the box around a person in one camera's image, at one moment. |
| **Tracklet** | The consecutive detections of one person in **a single camera**, while that camera follows them. When the camera loses them, the tracklet ends and another starts. |
| **Track** | Tracklets from several cameras over the same stretch. You do not work with tracks. |
| **Persona** (or **Identidad**; person, identity) | The real person over the whole recording, with all their tracklets. Shown as «Persona 12». The cameras are called «golden-0» to «golden-6». |

Mistakes always take one of three forms:

- **one person split over several rows** (they must be **joined**). By far the most common;
- **a tracklet in the wrong person** (it must be **taken out**);
- **a tracklet that changes person** half way, because the camera jumped from one person to another passing close
  by (it must be **split** at the moment of the change).

**The machine has already made a first attempt, and it is quite good.** The large people are already nearly right.
Your work is to **review and correct**, starting with what the tool flags as doubtful.

**Your answers take effect at once and can be undone** (section 7). Nothing needs saving at the end.

**Before you confirm, the tool shows what will change** (a one-line preview). Always read it.

**The numbers do not add up** between **Personas**, each person's page and **Trabajo**: do not try to reconcile
them.

---

## 3. What you will find

1. **Grabaciones** (recordings) holds only your recording. Click its name.
2. **Trabajo** (work) opens. The first time it says «Preparando la grabación…» (preparing the recording) for a few
   seconds, then the **Cómo funciona Trabajo** (how Work works) box appears. Read it and press **Empezar** (start).

![The «Cómo funciona Trabajo» box the first time](images/trabajo_primera_vez.png)

3. Go to **Personas** (people). You will see about **40 rows** (tab **Personas (40)**) and a **Sin asignar**
   (unassigned) tab with hundreds of small pieces. There are far fewer real people than rows:
   - **the first 13 rows** are large people (thousands of detections, 5–7 cameras). They are already nearly right;
   - **the other rows** are pieces (one camera, a short time). Many are **a piece of another person** that must be
     joined. **Most of the mistakes are here.**

![The Personas page](images/personas.png)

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

### Step 1. The small rows: join each to its person (the most important)

**Most of the value of your work is in this step.** Keep going until every real person is a single row.

In **Personas**, choose the order **Con preguntas abiertas primero** (with open questions first). Each row with
questions shows a **N preguntas abiertas** (N open questions) button. Start with the first small row (few cameras,
a short time):

1. Click its name. On its page, the **Qué falta para esta persona** (what this person still needs) box lists its
   questions («N preguntas abiertas sobre esta persona») and some facts: **Posibles coincidencias** (possible
   matches), **Posibles cambios dentro** (possible changes inside), **Sin verse más de 30 s** (unseen for more than
   30 s) and **Se ve m:ss–m:ss de 5:00** (seen from … to … of 5:00). They are aids: the tool does not decide when a
   person is finished; section 6 does.

![The «Qué falta para esta persona» box](images/que_falta.png)

2. Click the question **«¿Cuáles de estas N son la misma persona que Persona M?»** (which of these N are the same
   person as Persona M?) and answer it with the rule in section 5a. If there are several, start with the first:
   the order does not matter, and answering one often makes the others disappear by themselves. Work asks only
   this person's questions («Preguntas abiertas sobre Persona N: quedan k», k left) and at the end returns you to
   their page (**Volver a Persona N**).
3. If under **Posibles coincidencias** it says **Podría ser Persona M** (could be Persona M), press **Abrir** (open) to see
   them. If they meet the rule in section 5a, come back, press **Es la misma persona que…** (same person as…, key
   J), choose Persona M, read the preview and confirm.
4. Go back with **← Todas las personas** (all people) and move to the next small row.

A row that is joined disappears from the list. A real person who was there only briefly stays as their own row.

### Step 2. The large people: one pass, time-boxed

The 13 large people are already nearly right. Give each **about 5 minutes at most**:

1. Open their page and look at their images at the top until you recognise them: clothes, hair, shoes, build.
2. In **Mira estos primero** (look at these first, above the tracklet list), click the first one. The bar
   **Sospechoso 1 de N** (suspect 1 of N) opens. Go through them **once**:
   - if it is this person: **✓ Está bien: es Persona N** (it's fine: it is Persona N);
   - if it is another person the whole time: **No es esta persona** (not this person, 1) and choose where it goes
     (see «Where do they go?» in section 5);
   - if it starts as this person and then is someone else: **Separar…** (split, 3), and follow section 5b;
   - if you are not sure: do nothing and move to the next with **▶**.
3. Move to the next large person. If one has no **Mira estos primero**, there is nothing to check in it.

![«Mira estos primero» and the «Sospechoso 1 de N» bar](images/mira_estos_primero.png)

**Do not chase questions that come back.** After your answers the tool checks again and may ask new questions
about people you already reviewed. That is normal: they go to Trabajo (step 3).

### Step 3. Trabajo and Sin asignar

**Trabajo: about 30 minutes.** Answer the questions one by one. Trabajo almost never empties: each answer makes the
tool check again and ask something new. Use the whole time even if several in a row are hard (that is what
**Mostrar la pose** is for), and after 30 minutes stop, even if questions remain.

**Sin asignar** (a tab of **Personas**): each box is a piece that belongs to nobody. Under some the tool shows
**Sugerida: Persona N** (suggested), with **sugerencia fuerte**, **media** or **débil** (strong, medium, weak).
Answer only the **strong** ones: **Es Persona N** (Y) or **No es Persona N** (X). If you are not sure, leave it
unanswered: **No estoy seguro: luego** (not sure: later, Q) brings it back later as many small questions, one per
tiny piece.

![An unassigned piece with its suggestion](images/sin_asignar.png)

### Step 4. What you set aside

What you answered «No lo sé» (I don't know) or skipped is **set aside**: **Trabajo** shows **Apartadas por ti: N**;
each person's page lists it under **Apartadas (no lo sé o saltadas)** with **Volver a mirar** (look again). Now
that you know the people, answer what you can, in a single pass. Then you are finished.

---

## 5. How to answer each question

Each question brings the images it is about and the buttons below. Besides answering, there are always two ways
out: **No lo sé** (4) and **Saltar** (skip, N).

### a) «¿Cuáles de estas N son la misma persona que Persona M?»

Persona M is at the top; numbered cards below. On each card: **La misma** (the same, Y), **No es la misma** (not the
same, X) or **No lo sé** (Q). **Ver más de cerca ▸** (look closer) opens a card with many more images. **Ninguno
de los demás es Persona M** (none of the others is Persona M, Shift+X) marks all unmarked cards at once. When every
card has an answer, read the preview and press **Listo** (done, Enter). Use each card's own **No lo sé** (Q), not
the one at the bottom: the bottom one sets the whole question aside.

![Question «¿Cuáles de estas 5 son la misma persona…?»](images/pregunta_compara.png)

**The rule for saying «La misma».** The face is almost never visible. Say **La misma** only when **all three**
hold:

1. **The look matches.** Body and head always: build, height, hair, skin, tattoos, man or woman. Clothing (shirt,
   trousers, shoes, cap) only between images **close in time**: the end of one part and the start of the other,
   or two parts less than a minute apart. With a long time between them, the person may have taken off a sweatshirt,
   changed their shirt or put on a cap: there, different clothing does not contradict it, and the same clothing
   proves little.
2. **Place and time fit**: one part ends where and when the other starts, or both show the same spot or the same
   machine.
3. **Nothing contradicts it**: they are not seen **apart at the same moment**, as two people.

If any one is missing, answer **No lo sé**. Clothing alone is never enough.

**The rule for saying «No es la misma».** **One** of these is enough: they are seen **apart at the same moment**;
it is visibly **someone else** by body or head (a man and a woman, other hair, other build, other skin colour,
tattoos the other does not have), at any time; or, at two moments **close in time**, the clothing is clearly
different.

Examples:

- **La misma:** a woman with glasses and a grey shirt leaves one camera's view on a bench, and a second later
  another camera shows her on that same bench.
- **La misma:** a tall bald man with a tattoo on his arm, in a red sweatshirt until 0:40 and in a T-shirt from
  4:10, in the same area. With more than three minutes in between the clothes may have changed; body, head and tattoo match.
- **No lo sé:** two pieces in a black shirt, one at the machines at the back and one at the door, a minute later.
- **No es la misma:** a man at the start of the recording and a woman with a ponytail at the end.

**Questions that also arrive this way:**

- **«Persona N parecía ser dos aspectos unidos por un solo enlace, así que la máquina los separó. ¿Es la misma
  persona que Persona M?»** (seemed to be two looks held together by one link, so the machine split them). The
  One half looked different (for example, they took off a sweatshirt). Same rule.
- **A row that looks mixed:** do not join it to anyone; repair it first (section 7, «A mixed person»).

### b) «¿Este tracklet de golden-5 cambia de persona? Mira cerca de 2:49.5.»

(Does this golden-5 tracklet change person? Look near 2:49.5.) The tracklet opens as a strip of images, zoomed to
that moment. **The moment shown is only a hint:** the change may be elsewhere. Press **Todo el carril** (the whole
lane) and go along the whole strip before answering; **🔍 N en medio** zooms in between two images. If several
people are together, use **Mostrar la pose** (section 3) to see which one the tracklet follows before saying **No
lo sé**.

- If it is the same person the whole time: **Sin cambios: una sola persona todo el tiempo** (no change, Y).
- If it changes person: press **✂ Empieza aquí** (starts here) on the first image of the other person. Below
  appears **2 partes: ¿quién es cada una?** (2 parts: who is each?). Each part says **¿quién? (sin decir)** (who?
  not said yet), with the tool's **Sugerencia: …** (suggestion) and its reason. The suggestion can be wrong: look at
  each part's images and press the suggestion only if you see it is so; otherwise press **¿quién?** and choose
  yourself. While a part is missing, the confirm button is off and says «Primero di quién es cada parte» (first say
  who each part is). Read the preview and confirm. If someone else is there at the start **and** at the end, press
  **✂ Empieza aquí** at both changes: you get **3 partes**.
- If **¿A dónde va esto?** (where does this go?) appears afterwards, choose only if you are sure; otherwise leave
  it: that part stays unassigned.

![A split with two parts, each «¿quién? (sin decir)» with its suggestion](images/pregunta_cambia.png)

### c) «¿Es una persona? golden-6, 408 detecciones.»

(Is it a person?) **Sí, es una persona** (Y) or **No es una persona** (2). Not a person: a reflection in a mirror, a
poster, a machine.

![Question «¿Es una persona?»](images/pregunta_es_persona.png)

### d) «Algunos de estos tracklets de Persona M pueden ser otra persona.»

(Some of these tracklets of Persona M may be someone else.) The suspects come already selected, with images of the
rest of Persona M to compare. If one is someone else: leave only that one selected and press **No es esta
persona** (1). If they are all Persona M: **Son todos Persona M** (Y).

### e) The gaps: «¿Qué podría faltar?»

On a person's page, **¿Qué podría faltar?** (what might be missing?) opens **Hueco i de n · m:ss–m:ss** (gap i of
n): the stretches where they are not seen, with the unassigned pieces seen then, each with **Es Persona N** and
**No es la misma**. Go through the gaps with **N** (▶) until «Este es el último hueco.» (this is the last gap);
**Shift+N** (◀) goes back. If you doubt a piece, do not mark it (there is no «No estoy seguro» here); if only its
end is wrong, do not accept it and tell Ian.

### The warnings with «Es la misma persona de todos modos»

When joining (also when pressing **Listo** with a card on **La misma**), the preview may bring a yellow warning
with the button **Es la misma persona de todos modos** (same person anyway). What to do depends on the warning:

- **«Se ven distintos (parecido …)»** (they look different, similarity …): the machine does not recognise the
  person by appearance (light, posture, from behind). Look at the images again: if the three conditions for «La
  misma» hold (section 5a), you may press the button. Otherwise **Cancelar**.
- **«Una cámara muestra a las dos a la vez, como dos personas, en N momentos»** (one camera shows both at once, as
  two people, at N moments): **never press the button**; see below.
- **Any other warning** (for example «las vistas de golden-5 y golden-6 no coinciden…», the golden-5 and golden-6
  views do not agree): **Cancelar** and **No lo sé**.

**The «a la vez, en N momentos» warning** means **one of the two rows holds something that is not that person**.
If you confirm, the tool afterwards cuts another part of the person off and asks again. Press **Cancelar** and look
at the two example images:
  - if both show **different people**, they are not the same person: do not join them;
  - if one image **shows nobody** (only the date, a pillar) **or shows someone else**, that tracklet is the
    problem. Take it out first, then join the two rows:
    1. The warning names the camera and time («Las dos se ven en golden-2 a las 1:03», both seen in golden-2 at
       1:03). Open the page of each of the two rows and, under **Tracklets**, expand (**▸**) that camera's lane.
    2. Find the tracklet that covers that time and whose images do not show the person. Click its checkbox. At
       the bottom appears **1 tracklet seleccionado** with **No es esta persona** (1), **No es una persona** (2)
       and **Separar…** (3).
    3. Press **No es esta persona** (1). Under **¿A dónde va?**, press **Todavía no lo sé (dejar sin asignar)**.
       Read the preview («1 tracklet sale de Persona N…», 1 tracklet leaves Persona N) and press **Hacerlo** (do
       it, Enter).
    4. Join again with **Es la misma persona que…** (J). Sometimes this is not needed: the tool joins them by
       itself as soon as the tracklet is out, and one of the two rows disappears.
  - if you cannot find that tracklet, do not join them and tell Ian in the Slack channel.

The same rule holds for the question **«La cámara golden-2 mostró a dos personas en los mismos momentos (…) así que
la máquina quitó los N enlaces que las unían. ¿Es la misma persona que Persona M?»** (camera golden-2 showed two
people at the same moments, so the machine removed the N links joining them): do not answer **La misma** until you
have taken out the tracklet that is not that person.

![The «22 momentos» warning: the first image shows only the date and a pillar](images/aviso_momentos.png)

![That golden-2 tracklet, selected, with the buttons to take it out](images/tracklet_sin_persona.png)

**The date text or a pillar hides the person:** press **C** and look at another camera at the same moment.

**Where do they go?** When you take a tracklet out, the tool asks whom it belongs to, with suggested people. Choose
one only if you are sure; otherwise **Todavía no lo sé (dejar sin asignar)**: it stays unassigned, that is fine,
and you need not find its owner. If the list says «Pensando…» (thinking), wait a moment. If **Qué pasa con los
demás** (what happens to the others: other parts the machine had joined to that person through what you take
out) appears next, leave the default option.

---

## 6. How to know you are finished

You are finished when:

1. **every real person is a single row** in **Personas** (step 1);
2. you have gone through each large person's **Mira estos primero** **once** (step 2);
3. you have spent your 30 minutes in **Trabajo** and answered the strong suggestions in **Sin asignar** (step 3);
4. you have gone once through **Apartadas por ti** (step 4).

Trabajo will still have questions: do not wait for it to empty. The tool marks nobody as finished: these four points
are all that counts.

When you finish, or if you are stuck, **tell Ian in the Slack channel**.

---

## 7. When you are not sure, and what you must never do

**Never guess.** Every answer of yours is treated as a fact seen by a person.

- **Not sure → No lo sé** (4; Q on a card). Nothing is recorded; the question is set aside.
- **Not looked at properly yet → Saltar** (N). It comes back later. Skip and No lo sé do not keep card marks you
  did not confirm with **Listo**, nor an unconfirmed split: finish and confirm before moving on.
- **¿A dónde va?** (where does it go?) and you don't know → **Todavía no lo sé (dejar sin asignar)**.

**Never:**
- say **La misma**, **Son todos…**, **Es Persona N** or **Está bien: es…** if you are not sure;
- join two people only because they dress the same;
- press **Es la misma persona de todos modos** on the «a la vez, en N momentos» warning (section 5);
- confirm without reading the preview. If it says far more detections change than you expected, cancel;
- go ahead if the preview says **Esto contradice una respuesta anterior** (this contradicts an earlier answer) or
  **Estas respuestas no pueden ser todas ciertas** (these answers cannot all be true) and you don't know which is
  wrong: press **Cancelar**, answer **No lo sé** and note the person and time;

**If you made a mistake:**
- **A recent answer:** **Deshacer** in **Respuestas recientes**, or **Z** for the last.
- **An older answer:** in **Historial**, choose your own e-mail under **Quién** (who): only your answers remain,
  newest first, each with its images (camera and time) and **Deshacer**. They do not show the person's number:
  recognise them by the images and the time.
- **A mixed person** (for example a man and a woman in the same row), or a wrong tracklet you notice outside any
  question: you do not need to find any answer. Open their page, expand the cameras under **Tracklets**, tick each tracklet of the other person and press **No es esta
  persona** (1), as in section 5.

**Grey images:** they take a few seconds; wait. **Questions** or **Puede estar trabado** (may be stuck): write to
Ian in the Slack channel, with the person («Persona 12»), the time and, if you can, a screenshot.

---

## 8. Quick reference

**The order:** 1. small rows, join · 2. large people, one pass · 3. Trabajo (30 min) and Sin asignar · 4. what you
set aside.

**The keys worth learning first** (**?** shows all the keys that work where you are)

| Key | Does |
|---|---|
| **Y** | Yes: «La misma», «Son todos…», «Sin cambios…», «Sí, es una persona», «Es Persona N» |
| **X** | «No es la misma», «No es Persona N» |
| **Shift+X** | Ninguno de los demás es Persona M |
| **4** (or **Q** on a card) | No lo sé |
| **N** | Saltar |
| **1 / 2 / 3** | With tracklets selected: No es esta persona · No es una persona · Separar… |
| **J** | On a person's page: Es la misma persona que… |
| **Enter** | Confirm, after reading the preview |
| **Esc** | Cancel, close |
| **Z** | Undo your last answer (where **Respuestas recientes** is shown) |
| **C / L** | Camera's full image · magnifier |

**Image verdicts** (pointer on the image and the letter; the ⚑ corner opens the same menu). Use them only when a
question asks for them or when an image is clearly not a person or mixes two.

| Key | Verdict | When | Example |
|---|---|---|---|
| **F** | Está bien (fine) | The image is fine (clears an earlier verdict). | A person partly hidden by a pillar, but it is them: **F**, not **U**. |
| **P** | No es una persona (not a person) | Reflection, poster, machine. | An empty box, or a skeleton on a machine with nobody on it. |
| **M** | Dos personas en una pose (two people in one pose) | The box mixes two people. | Two people together in one box, with one skeleton. |
| **B** | Pose incorrecta (wrong pose) | The right person, but the skeleton is wrong. | |
| **U** | Imagen inservible (unusable) | Too blurred, small or hidden to judge. | Only an arm visible behind a pillar. |
| **O** | Es otra persona… (another person) | This image is of a different person from the rest of the tracklet. | |
