# Guide: one person for every real person

Version 1 · for the practice recording · English copy for Ian. The Spanish `guia.md` is the master; screen text
is quoted in Spanish (as the labelers see it), with the English meaning after it.

This guide explains what to do in a Data Engine recording, in what order, and how to know you are finished. Read
it through once before starting (about 15 minutes). It is always at hand in the tool's **Guía** tab. The last
section is a quick reference.

---

## 1. The goal

A recording is the same stretch of time in a gym filmed by several cameras at once (in the practice: 5 minutes,
7 cameras). When you finish, the tool must hold **one person for every real person** who was in the room. Each
must hold **all** the pictures of that real person, from every camera and for all the time they were there, and
**no picture of anybody else**.

The two possible mistakes do not weigh the same:

- **Two real people under one name is serious.** A person mixed with another spoils everything learned from them.
  Avoiding it is the most important part of your work.
- **One real person split in two is only incomplete.** A minor defect.

So, when in doubt, **join nothing**: better to leave two parts apart than to join two different people.

At the end your result is compared with a known correct solution: where each person was in the room over time.
You get feedback on which person, at what moment, and what was wrong.

---

## 2. How the tool organises what the cameras saw

The tool uses four words. They appear all over the screen:

| On screen | What it is |
|---|---|
| **Detección** (detection) | One picture: the box around a person in one camera's image, at one moment. |
| **Tracklet** | Consecutive detections of the same person in **one camera only**, while that camera follows them. When the camera loses them, the tracklet ends and another begins. |
| **Track** | Tracklets from several cameras showing the same person over one continuous period. Only groups what is seen; you do not work with tracks. |
| **Persona** (or **Identidad**) | The real person over the whole recording, with all their tracklets. Shown as "Persona 12". The cameras are called "golden-0" to "golden-6". |

Mistakes always take one of three shapes:

- **one person split over several rows** (**join** them). The most frequent;
- **a tracklet in the wrong person** (**take it out**);
- **a tracklet that changes person** part way, because the camera jumped from one person to another passing close
  by (**split** it at the moment of the change).

**The machine has already made a first attempt, and it is quite good.** Nearly everything is in place. Your job
is to **review and correct**, starting with what the tool points out as doubtful.

**Your answers take effect at once and can be undone.** Nothing to save at the end. Each answer appears on the
right under **Respuestas recientes** (recent answers), with **Deshacer** (undo). **Z** undoes the last one. The
**Historial** (log) tab shows all your answers.

**Before you confirm, the tool shows what will change** (a preview line). Always read it.

---

## 3. What you will find

1. **Grabaciones** (recordings) shows only your recording. Click its name.
2. **Trabajo** (work) opens. The first time it says "Preparando la grabación…" (preparing the recording) for a
   few seconds, then the box **Cómo funciona Trabajo** (how Work works) appears. Read it and press **Empezar**
   (start).

![The "Cómo funciona Trabajo" box on the first visit](images/trabajo_primera_vez.png)

3. Go to **Personas** (people). You will see about **40 rows** (tab **Personas (40)**) and a tab **Sin asignar**
   (unassigned) with hundreds of small pieces. There are far fewer real people than rows:
   - **the first 13 rows** are large people, with thousands of detections, seen by 5–7 cameras nearly all the
     time. They are nearly complete;
   - **the other rows** are pieces: a few hundred detections, usually one camera and a short stretch. Many are
     **a piece of one of the large people** and must be joined;
   - some large people have **pictures of someone else mixed in**, which must be taken out.

![The Personas page](images/personas.png)

At the top right, **Imágenes** (images) changes the picture size: use **grandes** (large) if you cannot see
clothes well. On any picture: **K** shows or hides the skeleton, **C** shows the whole camera image (to see who is
near) and **L** turns on a magnifier.

---

## 4. The steps, in order

Work **person by person**: that way you know each person well before deciding which pieces are theirs.

### Step 1. The large people: take out what is not theirs

In **Personas**, with the order **Las que más aparecen primero** (most seen first), click the name on the first
row ("Persona 3"). Its page opens. First look at its pictures at the top until you recognise the person: clothes,
hair, shoes, build.

Then look at the box **Qué falta para esta persona** (what is left for this person):

![The "Qué falta para esta persona" box](images/que_falta.png)

**a) Open questions.** If it says "N preguntas abiertas sobre esta persona" (N open questions about this person),
click the first. Work asks only this person's questions ("Preguntas abiertas sobre Persona N: quedan 3") and then
brings you back to the person's page. How to answer each kind of question: section 5.

**b) Mira estos primero** (look at these first). Above the list of tracklets is a box **Mira estos primero**: the
tracklets least like the rest of the person. Click the first. A bar **Sospechoso 1 de N** (suspect 1 of N) opens:

![“Mira estos primero” and the "Sospechoso 1 de N" bar](images/mira_estos_primero.png)

For each suspect, look at its pictures:
- if it is this person: **✓ Está bien: es Persona N** (looks right: it is Persona N);
- if it is someone else all along: **No es esta persona** (not this person, 1) and choose where it goes (see
  "¿A dónde van?" in section 5);
- if it starts as this person and then is someone else: **Separar…** (split, 3), and follow question b in
  section 5;
- if you are not sure: do nothing and move to the next one with **▶**.

**c) The rest.** **Completa** (complete), **Cubierta** (covered) and **Toda la grabación** (whole recording) nearly
always carry ✓ on the large people. If **Completa** says **Podría ser Persona M** (could be Persona M), you will
see it in step 2.

Go back with **← Todas las personas** (all people) and continue with the next row, until all 13 large ones are
done.

**Note:** the green label **terminada** (finished) beside the title is set by the tool from its own checks. It
can say "terminada" while there are still open questions or someone else's pictures inside. Review every person
even if it says terminada.

![A "terminada" person that still has open questions](images/persona_terminada_con_preguntas.png)

### Step 2. The pieces: join them to their person

Now the small rows, top to bottom. For each, open its page and look at **Qué falta para esta persona**:

- **Open questions** "¿Cuáles de estas N son la misma persona que Persona M?" (which of these N are the same person
  as Persona M?): click and answer them (section 5, question a). It is the fastest way to join pieces.
- **Completa: no falta nadie** with **Podría ser Persona M**: press **Abrir** (open) to see Persona M. If it is the
  same real person, come back, press **Es la misma persona que…** (same person as…, 3), choose Persona M, read the
  preview and confirm. If it is not, or you are not sure, do nothing.

A piece that is joined disappears from the list (its pictures go to the other person). A piece that is a
different real person who was there only briefly stays as its own row: that is fine.

**How to be sure before joining:** look at several pictures of each (**Ver más de cerca ▸**, look closer). Two
people in black T-shirts are not the same person because of the T-shirt: look at hair, shoes, trousers, build,
what they carry. If the two appear **at the same time** in different places, they are two people. If in doubt, do
not join.

### Step 3. Whatever is left in Work

Go to **Trabajo** and answer the remaining questions one by one, until it says **Por ahora no queda nada que
preguntar.** (nothing left to ask for now).

### Step 4. Unassigned: strong suggestions only

In **Personas**, tab **Sin asignar**. Each box is a piece that belongs to nobody. Under some, the tool proposes
whom it belongs to: **Sugerida: Persona N**, with **sugerencia fuerte**, **media** or **débil** (strong, medium,
weak), and a picture of that person beside it to compare.

![An unassigned piece with its suggestion](images/sin_asignar.png)

In this practice, answer only those with a **strong suggestion**:
- clearly that person: **Es Persona N** (is Persona N, Y);
- not that person: **No es Persona N** (not Persona N, X);
- not sure: **No estoy seguro: luego** (not sure: later, Q).

Leave the rest as they are.

### Step 5. Go back to what you set aside

What you answered "No lo sé" (I don't know) or skipped is **set aside**. At the top right of **Trabajo** you see
**Apartadas por ti: N** (set aside by you: N); on each person's page it appears under **Apartadas (no lo sé o
saltadas)** with **Volver a mirar** (look again). Now that you know the people, answer those you can.

---

## 5. How to answer each question

Every question brings the pictures it is about and the buttons at the bottom. Besides answering, there are always
two ways out: **No lo sé** (4) and **Saltar** (skip, N).

**a) "¿Cuáles de estas N son la misma persona que Persona M?"**
Persona M at the top; numbered cards below. On each card: **La misma** (same, Y), **No es la misma** (not the
same, X) or **No lo sé** (Q). **Ver más de cerca ▸** unfolds a card with many more pictures: use it whenever in
doubt. **Ninguno de los demás es Persona M** (none of the others is Persona M, Shift+X) marks all unmarked cards at
once. When every card has an answer, read the preview and press **Listo** (done, Enter).

![Question "Which of these 5 are the same person…?"](images/pregunta_compara.png)

**b) "¿Este tracklet de golden-5 cambia de persona? Mira cerca de 2:49.5."** (does this tracklet change person?
look near 2:49.5)
The tracklet opens as a strip of pictures, zoomed at that moment. **Todo el carril** (whole lane) shows the whole
tracklet; **🔍 N en medio** (N in between) zooms in between two pictures. Go through all of it, not only the
moment given.
- Same person all along: **Sin cambios: una sola persona todo el tiempo** (no change: one person all the way, Y).
- It changes person: press **✂ Empieza aquí** (starts here) on the first picture of the other person. Below
  appears **2 partes: ¿quién es cada una?** (2 parts: who is each?), with a person proposed for each part (marked
  "sugerida", suggested). **Check each proposal**: press **¿quién?** (who?) to choose another person, or
  **Todavía no lo sé (dejar sin asignar)** if you do not know who that part is. Read the preview and confirm.

![Question "Does this tracklet change person?" with the strip](images/pregunta_cambia.png)

**c) "¿Es una persona? golden-6, 408 detecciones."** (is it a person?)
**Sí, es una persona** (yes, Y) or **No es una persona** (not a person, 2). Not a person: a reflection in a
mirror, a poster, a machine.

![Question "Is it a person?"](images/pregunta_es_persona.png)

**d) "Algunos de estos tracklets de Persona M pueden ser otra persona."** (some of these tracklets of Persona M may
be someone else)
The suspects come selected, with pictures of the rest of Persona M to compare. If one is someone else: leave only
that one selected and press **No es esta persona** (1). If all are Persona M: **Son todos Persona M** (Y).

**¿A dónde van?** (where do they go?) When you take a tracklet out, the tool asks whom it belongs to, with
suggested people. Choose one only if you are sure; otherwise **Todavía no lo sé (dejar sin asignar)** (I don't
know yet, leave unassigned). Whatever you leave unanswered stays unassigned, and that is fine.

**After answering:** **✓ Esta pregunta quedó resuelta.** (this question is settled) appears and the next one
comes. If part is still open, the question stays with a line **Guardado: … Falta responder: …** (saved: … still to
answer: …).

---

## 6. How you know you are finished

**With each person**, when on its page:
- no open questions are left in **Qué falta para esta persona** (or only those you set aside because you do not
  know);
- you went through every suspect of **Mira estos primero**;
- and the label says **terminada**, or **resuelta dentro de su tiempo** (settled within its time) if the person
  arrived late or left early (that is correct).

**With the recording**, when:
1. you did steps 1 and 2 for every row of **Personas**;
2. **Trabajo** says **Por ahora no queda nada que preguntar.**;
3. you answered the strong suggestions in **Sin asignar**;
4. you looked again at what you set aside.

The line at the top ("… de las detecciones claras resueltas", … of clear detections settled) is an estimate; you
do not need to reach 100 %.

**How long it takes:** count on **about 4 to 5 hours** for the practice the first time: about 2–3 minutes per
question when you look carefully, about 40 rows to review and about 50 open questions at the start. Take your time:
quality matters more than speed.

When you are finished, say so in the team's Slack channel.

---

## 7. When you are not sure, and what never to do

**Never guess.** Every answer you give is treated as a fact a person saw.

- **Not sure → No lo sé** (4; Q on a card). Nothing is recorded; the question is set aside.
- **Not looked at properly yet → Saltar** (N). It comes back later. Note: Saltar discards the card marks you did
  not confirm with **Listo** (done). If you have a split started or another change not confirmed yet, Saltar and No
  lo sé ask first: **Conservarlo y terminarlo** (keep it and finish it) or **Descartarlo** (discard it).
- **¿A dónde va?** and you don't know → **Todavía no lo sé (dejar sin asignar)**.

**Never:**
- say **La misma**, **Son todos…**, **Es Persona N** or **Está bien: es…** unless you are sure;
- join two people only because they dress alike;
- confirm without reading the preview. If it says many more detections change than you expected, cancel;
- go ahead if the preview says **Esto contradice una respuesta anterior** (this contradicts an earlier answer) or
  **Estas respuestas no pueden ser todas ciertas** (these answers cannot all be true) and you do not know which is
  wrong: press **Cancelar**, answer **No lo sé** and note the person and time;
- change the choices under **Qué pasa con los demás** (what happens to the others) if they appear: leave what comes
  **por defecto** (by default).

**If you made a mistake:** **Deshacer** in **Respuestas recientes**, or **Z** for the last one.

**If the tool is slow:** pictures may take a few seconds to appear (they show grey); wait. If a strip at the bottom
says **Puede estar trabado** (may be stuck), tell us.

**Questions:** write them in the team's Slack channel, with the person ("Persona 12"), the time and, if you can, a
screenshot.

---

## 8. Quick reference

**The pages**

| Page | For |
|---|---|
| **Grabaciones** | Opening your recording. |
| **Trabajo** | The questions, one at a time. |
| **Personas** | All people (tab **Personas**) and the pieces with no owner (tab **Sin asignar**). |
| **Persona N** (click a name) | One person in depth: **Qué falta para esta persona**, **Mira estos primero**, its tracklets. |
| **Historial** | All your answers, with Deshacer. |
| **Guía** | This guide. |
| **Ayuda** | The four words and the keyboard. |

**The keys worth learning first** (**?** shows every key that works where you are)

| Key | Does |
|---|---|
| **Y** | Yes: "La misma", "Son todos…", "Sin cambios…", "Sí, es una persona", "Es Persona N" |
| **X** | "No es la misma", "No es Persona N" |
| **4** (or **Q**) | No lo sé |
| **N** | Saltar |
| **1 / 2 / 3** | With tracklets selected: No es esta persona · No es una persona · Separar… |
| **3** | On a person's page, nothing selected: Es la misma persona que… |
| **Enter** | Confirm, after reading the preview |
| **Esc** | Cancel, close |
| **Z** | Undo your last answer |
| **K / C / L** | Skeleton · whole camera image · magnifier |

**The picture verdicts** (pointer on the picture and the letter; the ⚑ corner opens the same menu). Use them only
when a question asks for them or when a picture is clearly not a person or mixes two.

| Key | Verdict | When |
|---|---|---|
| **F** | Está bien (fine) | The picture is fine (clears an earlier verdict). |
| **P** | No es una persona (not a person) | Reflection, poster, machine. |
| **M** | Dos personas en una pose (two people in one pose) | The box mixes two people. |
| **B** | Pose incorrecta (bad pose) | The right person, but the skeleton is placed wrong. |
| **U** | Imagen inservible (unusable) | Too blurry, small or hidden to judge. |
| **O** | Es otra persona… (someone else) | This picture is of a different person from the rest of the tracklet. |
