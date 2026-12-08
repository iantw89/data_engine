# Guide: one person for every real person

Version 2 · for the practice recording · English copy for Ian. The Spanish `guia.md` is the master; screen text
is quoted in Spanish (as the labelers see it), with the English meaning after it.

This guide explains what to do in a Data Engine recording, in what order, and how to know you are finished. Read
it through once before starting (about 15 minutes). It is always at hand in the tool's **Guía** tab. The last
section is a quick reference.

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

So, when in doubt, **join nothing**: two separate parts are better than two different people joined.

At the end your result is compared with a known correct solution: where each person was in the room over time. You
get feedback on which person, at what moment, and what was wrong.

---

## 2. How the tool organises what the cameras saw

The tool uses four words. They appear all over the screen:

| On screen | What it is |
|---|---|
| **Detección** (detection) | One image: the box around a person in one camera's image, at one moment. |
| **Tracklet** | The consecutive detections of one person in **a single camera**, while that camera follows them. When the camera loses them, the tracklet ends and another starts. |
| **Track** | Tracklets from several cameras showing the same person over one continuous period. It only groups what is seen; you do not work with tracks. |
| **Persona** (or **Identidad**; person, identity) | The real person over the whole recording, with all their tracklets. Shown as «Persona 12». The cameras are called «golden-0» to «golden-6». |

Mistakes always take one of three forms:

- **one person split over several rows** (they must be **joined**). By far the most common;
- **a tracklet in the wrong person** (it must be **taken out**);
- **a tracklet that changes person** half way, because the camera jumped from one person to another passing close
  by (it must be **split** at the moment of the change).

**The machine has already made a first attempt, and it is quite good.** The large people are already nearly right.
Your work is to **review and correct**, starting with what the tool flags as doubtful.

**Your answers take effect at once and can be undone.** Nothing needs saving at the end. The **Historial**
(history) tab shows all your answers, each with **Deshacer** (undo). Where the **Respuestas recientes** (recent
answers) column is shown, it also has **Deshacer**, and the **Z** key undoes the last one.

**Before you confirm, the tool shows what will change** (a one-line preview). Always read it.

**The numbers do not add up between pages, and they do not need to:** the **Personas** list, each person's page
and **Trabajo** count questions and pieces differently. Do not try to reconcile them.

---

## 3. What you will find

1. **Grabaciones** (recordings) holds only your recording. Click its name.
2. **Trabajo** (work) opens. The first time it says «Preparando la grabación…» (preparing the recording) for a few
   seconds, then the **Cómo funciona Trabajo** (how Work works) box appears. Read it and press **Empezar** (start).

![The «Cómo funciona Trabajo» box the first time](images/trabajo_primera_vez.png)

3. Go to **Personas** (people). You will see about **40 rows** (tab **Personas (40)**) and a **Sin asignar**
   (unassigned) tab with hundreds of small pieces. There are far fewer real people than rows:
   - **the first 13 rows** are large people, with thousands of detections, seen by 5–7 cameras nearly all the
     time. They are already nearly right;
   - **the other rows** are pieces: a few hundred detections, usually one camera and a short time. Many are **a
     piece of another person** (large or small) that must be joined. **Most of the mistakes are here.**

![The Personas page](images/personas.png)

Top right, **Imágenes** (images) changes the image size: use **grandes** (large) if you cannot make out the
clothes well. On any image: **K** shows or hides the skeleton, **C** shows the camera's full image (to see who is
nearby; press **C** again to remove it, because it stays on in the following pages) and **L** turns on a
magnifier.

---

## 4. The steps, in order

### Step 1. The small rows: join each to its person (the most important)

**Most of the value of your work is in this step.** Keep going until every real person is a single row.

In **Personas**, choose the order **Con preguntas abiertas primero** (with open questions first). Each row with
questions shows a **N preguntas abiertas** (N open questions) button. Start with the first small row (few cameras,
a short time):

1. Click its name. On its page, the **Qué falta para esta persona** (what this person still needs) box lists its
   questions («N preguntas abiertas sobre esta persona»).
2. Click the question **«¿Cuáles de estas N son la misma persona que Persona M?»** (which of these N are the same
   person as Persona M?) and answer it with the rule in section 5a. Work asks only this person's questions
   («Preguntas abiertas sobre Persona N: quedan k», k left) and at the end returns you to their page (**Volver a
   Persona N**).
3. If **Completa** (complete) says **Podría ser Persona M** (could be Persona M), press **Abrir** (open) to see
   them. If they meet the rule in section 5a, come back, press **Es la misma persona que…** (same person as…, key
   J), choose Persona M, read the preview and confirm.
4. Go back with **← Todas las personas** (all people) and move to the next small row.

A row that is joined disappears from the list (its images go to the other person). A row that is a different real
person, there only briefly, stays as its own row: that is fine.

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
3. Move to the next large person.

![«Mira estos primero» and the «Sospechoso 1 de N» bar](images/mira_estos_primero.png)

**Do not chase questions that come back.** After your answers the tool checks again and may ask new questions
about people you already reviewed, even ones marked **terminada** (finished). That is normal. Leave them for the
end (step 4).

![A «terminada» person that still has open questions](images/persona_terminada_con_preguntas.png)

### Step 3. Trabajo and Sin asignar

**Trabajo:** answer the remaining questions one by one, until it says **Por ahora no queda nada que preguntar.**
(nothing left to ask for now) or only questions you have already seen remain.

**Sin asignar** (a tab of **Personas**): each box is a piece that belongs to nobody. Under some the tool shows
**Sugerida: Persona N** (suggested), with **sugerencia fuerte**, **media** or **débil** (strong, medium, weak).
Answer only the **strong** ones: **Es Persona N** (Y), **No es Persona N** (X) or **No estoy seguro: luego** (not
sure: later, Q). Leave the rest.

![An unassigned piece with its suggestion](images/sin_asignar.png)

### Step 4. What you set aside, and a last round

What you answered «No lo sé» (I don't know) or skipped is **set aside**: **Trabajo** shows **Apartadas por ti: N**;
each person's page lists it under **Apartadas (no lo sé o saltadas)** with **Volver a mirar** (look again). Now
that you know the people, answer what you can. Then answer the new questions that appeared **once more**, and
finish.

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

1. **Clothing and build match**: shirt, trousers, shoes, hair, what they carry.
2. **Place and time fit**: one part ends where and when the other starts, or both show the same spot or the same
   machine.
3. **Nothing contradicts it**: they are not seen **apart at the same moment**, as two people.

If any one is missing, answer **No lo sé**. Clothing alone is not enough.

Examples:

- **Yes:** a woman with glasses and a grey shirt sitting on a bench leaves one camera's view; a second later
  another camera shows a woman with glasses and a grey shirt on that same bench. Clothes, place and time fit, and
  they are never seen at once: **La misma**.
- **Don't know:** two pieces in a black shirt and shorts, but one is at the machines at the back and the other at
  the door, a minute apart. The clothes match; place and time say nothing: **No lo sé**.
- **Not the same:** two pieces in the same clothes seen **at the same time** in two different places in the room:
  two people.

**Questions that also arrive this way:**

- **«Persona N parecía ser dos aspectos unidos por un solo enlace, así que la máquina los separó. ¿Es la misma
  persona que Persona M?»** (seemed to be two looks held together by one link, so the machine split them). The
  machine split a person in two because one half looked different from the other. Answer with the same rule.
- **A small row that looks mixed** (some images are one person, some another): do not join it to anyone. Open its
  page, select the tracklets that are not that person and press **No es esta persona** (1).

### b) «¿Este tracklet de golden-5 cambia de persona? Mira cerca de 2:49.5.»

(Does this golden-5 tracklet change person? Look near 2:49.5.) The tracklet opens as a strip of images, zoomed to
that moment. **The moment shown is only a hint:** the change may be elsewhere. Press **Todo el carril** (the whole
lane) and go along the whole strip before answering; **🔍 N en medio** zooms in between two images.

- If it is the same person the whole time: **Sin cambios: una sola persona todo el tiempo** (no change, Y).
- If it changes person: press **✂ Empieza aquí** (starts here) on the first image of the other person. Below
  appears **2 partes: ¿quién es cada una?** (2 parts: who is each?), with a person proposed for each part (marked
  «sugerida»). **Never just accept the proposals:** press **¿quién?** (who?) on each part and choose the person
  yourself, or **Todavía no lo sé (dejar sin asignar)** (don't know yet, leave unassigned). Read the preview and
  confirm.

![Question «¿Este tracklet cambia de persona?» with the image strip](images/pregunta_cambia.png)

### c) «¿Es una persona? golden-6, 408 detecciones.»

(Is it a person?) **Sí, es una persona** (Y) or **No es una persona** (2). Not a person: a reflection in a mirror, a
poster, a machine.

![Question «¿Es una persona?»](images/pregunta_es_persona.png)

### d) «Algunos de estos tracklets de Persona M pueden ser otra persona.»

(Some of these tracklets of Persona M may be someone else.) The suspects come already selected, with images of the
rest of Persona M to compare. If one is someone else: leave only that one selected and press **No es esta
persona** (1). If they are all Persona M: **Son todos Persona M** (Y).

### e) «No aparece de … a …: ¿a quién se vio entonces?»

(Not seen from … to …: who was seen then?) On a person's page, a gap in their timeline opens this list of
unassigned pieces seen in that stretch. Buttons: **Es Persona N**, **No es la misma**, **Son Persona N**, **Ninguna
es Persona N**. There is no «No estoy seguro»: if you doubt a piece, do not mark it. If a proposal is right except
its end (the last images are someone else), do not accept it whole: leave it and tell Ian.

### Confusing situations

- **The warning «Una cámara muestra a las dos a la vez, como dos personas, en N momentos»** (one camera shows both
  at once, as two people, at N moments). It appears when joining two people. It means **one of the two rows holds
  something that is not that person**. **Never press «Es la misma persona de todos modos»** (same person anyway):
  the tool would afterwards cut another part of the person off and ask again. Press **Cancelar** and look at the
  two example images:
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

  The same rule holds for the question **«La cámara golden-2 mostró a dos personas en los mismos momentos (…) así
  que la máquina quitó los N enlaces que las unían. ¿Es la misma persona que Persona M?»** (camera golden-2 showed
  two people at the same moments, so the machine removed the N links joining them): do not answer **La misma**
  until you have taken out the tracklet that is not that person.

![The «22 momentos» warning: the first image shows only the date and a pillar](images/aviso_momentos.png)

![That golden-2 tracklet, selected, with the buttons to take it out](images/tracklet_sin_persona.png)

- **The date text or a pillar hides the person:** press **C** and look at another camera at the same moment.

**Where do they go?** When you take a tracklet out, the tool asks whom it belongs to, with suggested people. Choose
one only if you are sure; otherwise **Todavía no lo sé (dejar sin asignar)**. What you leave unanswered stays
unassigned, and that is fine.

**After answering:** **✓ Esta pregunta quedó resuelta.** (this question is resolved) appears and the next one
comes. If part is still unanswered, the question stays with a line **Guardado: … Falta responder: …** (saved: …
still to answer: …).

---

## 6. How to know you are finished

You are finished when:

1. **every real person is a single row** in **Personas** (step 1);
2. you have gone through each large person's **Mira estos primero** **once** (step 2);
3. **Trabajo** is empty or holds only questions you set aside;
4. you have answered the new questions at the end once more (step 4).

Questions that reappear are the tool checking again: answer them once at the end, do not chase them. The
**terminada** label and the line «… de las detecciones claras resueltas» are the tool's own; you do not need to
reach 100 %.

**How long it takes:** count on **about 4 to 5 hours** for the practice the first time. Take your time: quality
matters more than speed.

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
- join two people only because they dress alike;
- press **Es la misma persona de todos modos** (same person anyway; see «Confusing situations», section 5);
- confirm without reading the preview. If it says far more detections change than you expected, cancel;
- go ahead if the preview says **Esto contradice una respuesta anterior** (this contradicts an earlier answer) or
  **Estas respuestas no pueden ser todas ciertas** (these answers cannot all be true) and you don't know which is
  wrong: press **Cancelar**, answer **No lo sé** and note the person and time;
- change the options under **Qué pasa con los demás** (what happens to the others) if they appear: leave the
  **default**.

**If you made a mistake:** **Deshacer** in **Historial** (or in **Respuestas recientes**, or **Z** for the last).

**If the tool is slow:** images can take a few seconds to appear (they show grey); wait. If a strip at the bottom
says **Puede estar trabado** (may be stuck), tell Ian.

**Questions:** write them to Ian in the Slack channel, with the person («Persona 12»), the time and, if you can, a
screenshot.

---

## 8. Quick reference

**The pages**

| Page | What for |
|---|---|
| **Grabaciones** | Open your recording. |
| **Trabajo** | The questions, one at a time. |
| **Personas** | All people (tab **Personas**) and the pieces with no owner (tab **Sin asignar**). |
| **Persona N** (click a name) | One person in depth: **Qué falta para esta persona**, **Mira estos primero**, their tracklets. |
| **Historial** | All your answers, with Deshacer. |
| **Guía** | This guide. |
| **Ayuda** | The four words and the keyboard. |

**The order:** 1. small rows, join · 2. large people, one pass · 3. Trabajo and Sin asignar · 4. what you set aside.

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
| **K / C / L** | Skeleton · camera's full image · magnifier |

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
