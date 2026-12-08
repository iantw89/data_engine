# Guide: one person for every real person

Version 0 · for the practice recording · English copy for Ian. The Spanish `guia.md` is the master; screen text
is quoted here in Spanish (as the labelers see it), with the English meaning after it.

This guide explains what to do in a Data Engine recording, in what order, and how to know you are finished. Read
it through once before starting (about 15 minutes) and keep it open while you work. The last page is a quick
reference.

---

## 1. The goal

A recording is the same stretch of time in a gym filmed by several cameras at once (in the practice: about 5
minutes and 7 cameras). When you finish, the tool must hold **one person for every real person** who was in the
room. Each of those people must hold **all** the pictures of that real person, from every camera and for all the
time they were there, and **no picture of anybody else**.

The two possible mistakes do not weigh the same:

- **Two real people under one name is serious.** A person mixed with another spoils everything learned from them.
  Avoiding this is the most important part of your work.
- **One real person split in two is only incomplete.** It is a minor defect and can be fixed later.

So, when in doubt, **join nothing**: it is better to leave two parts apart than to join two different people.

At the end your result is compared with a known correct solution: where each person was in the room over time.
You get feedback on which person, at what moment, and what was wrong.

---

## 2. How the tool organises what the cameras saw

The tool uses four words. They appear all over the screen; learn them now:

| On screen | What it is |
|---|---|
| **Detección** (detection) | One picture: the box around a person in one camera's image, at one moment. The smallest unit. |
| **Tracklet** | Consecutive detections of the same person in **one camera only**, while that camera follows them. When the camera loses them (someone passes in front, they leave the frame), the tracklet ends and another begins. |
| **Track** | Tracklets from any camera showing the same person over one continuous period. Only a way of grouping what is seen; you do not work with tracks directly. |
| **Persona** (or **Identidad**) | The real person over the whole recording, with all their tracklets. Shown as "Persona 12". |

The chain is always the same: **detection → tracklet → person**. Mistakes always have the same shape too:

- a tracklet in the wrong person (take it out);
- a tracklet that **changes person** part way, because the camera jumped from one person to another passing close
  by (**split** it at the moment of the change);
- two people in the tool who are the same real person (**join** them).

**Sin asignar** (unassigned) are the small pieces that do not belong to any large person yet: short tracklets the
machine did not know where to put.

**The machine has already made a first attempt.** When you open the recording, the tool has already grouped
nearly everything into people. Your job is not to start from zero but to **review and correct** that attempt,
starting with what the tool points out as doubtful.

**Your answers take effect at once and can be undone.** There is nothing to save at the end. Each answer appears
at the side under **Respuestas recientes** (recent answers), each with **Deshacer** (undo). The **Z** key undoes
the last one. The **Historial** (log) tab shows all your answers, also with Deshacer.

**Before every answer the tool shows what will change** (a preview line: how many detections change person and
whether anything stands against it). Always read it before confirming with **Enter** or **Hacerlo** (do it).

---

## 3. The steps, in order

The tabs at the top are **Trabajo** (work), **Personas** (people), **Historial** (log) and **Ayuda** (help). At
the top right, **Imágenes** (images) changes the picture size: pick one where you can see clothes and face well.

Three keys work on any picture and help in every step: **K** shows or hides the skeleton drawn over the person,
**C** shows the whole camera image (to see where the person is in the room and who is near) and **L** turns on a
magnifier.

### Step 1. Open the recording

1. Sign in and go to **Grabaciones** (recordings). You see only the recording given to you. Click its name.
2. **Trabajo** opens. The first time, a box **Cómo funciona Trabajo** (how Work works) appears: read it and press
   **Empezar** (start).

### Step 2. Get to know the people (5 minutes, answer nothing)

1. Go to **Personas**. Each row is one person of the tool over time, with some pictures; those seen most come
   first.
2. Look at the top rows. Notice clothes, hair, shoes, build. Use **C** on a picture to see the whole room.
3. Try to count how many real people are in the room. You will need it at the end: you should finish with one row
   for each.

### Step 3. Answer Work's questions until none are left

Go back to **Trabajo**. The tool asks **one question at a time**, with the pictures it is about and the answer
buttons at the bottom. It picks first the questions that settle the most. You do not have to look for anything:
only answer what you see.

Besides answering, every question always has two ways out: **No lo sé** (I don't know, key 4) and **Saltar**
(skip, key N). Use them without fear (see section 5).

These are the questions you will see and how to answer them:

**a) "¿Cuáles de estas N son la misma persona que Persona X?"** (which of these N are the same person as Persona
X?; or "¿Es la misma persona que Persona X?")
Persona X is at the top; below, up to 8 candidate cards. On each card mark **La misma** (same, Y), **No es la
misma** (not the same, X) or **No lo sé** (Q). **Ver más de cerca ▸** (look closer) unfolds a card with many more
pictures: use it whenever in doubt. **Ninguno de los demás es Persona X** (none of the others is Persona X,
Shift+X) marks every card you left unmarked at once. When every card has an answer, read the preview and press
**Listo** (done, Enter).
*Say "La misma" only if you are sure: same clothes, same body, and never two different places at the same time.*

**b) "¿Este tracklet de [camera] cambia de persona? Mira cerca de [time]."** (does this tracklet change person?
look near [time])
The tracklet opens as a strip of pictures over time, zoomed at the suspected moment. Go through it.
- If it is the same person all along: **Sin cambios: una sola persona todo el tiempo** (no change: one person all
  the way, Y).
- If the camera jumps to another person: on the first picture of the other person press **✂ Empieza aquí**
  (starts here). The strip is now in parts. Say who each part is (by painting it: the current person, another
  person or a new person), read the preview and confirm.

**c) "¿Es una persona? [camera], N detecciones."** (is it a person?)
**Sí, es una persona** (yes, a person, Y) or **No es una persona** (not a person, 2). Not a person: a reflection
in a mirror, a poster, a machine, a shadow.

**d) "Algunos de estos tracklets de Persona X pueden ser otra persona."** (some of these tracklets of Persona X
may be someone else)
The suspect tracklets are shown open and already selected; below are pictures of the rest of Persona X to compare.
Look at each suspect:
- If one is another person: leave it selected (unselect the others with a click) and press **No es esta persona**
  (not this person, 1). The tool asks **¿A dónde van?** (where do they go?): choose the right person among the
  suggestions, **Una persona nueva** (a new person) or **Todavía no lo sé (dejar sin asignar)** (I don't know yet,
  leave unassigned).
- If they are all Persona X: **Son todos Persona X** (they are all Persona X, Y).
- One variant says a camera shows two tracklets of Persona X **at the same moments**. A person cannot be in one
  picture twice: if you see two people, **No es la misma** (X); if it is one person anyway, **La misma** (Y).

**e) "¿Qué pasa con esta imagen?"** (what is wrong with this picture?)
One large picture and its neighbours. Answer with one of the picture verdicts (see the reference at the end).

**After each answer:**
- If the question is settled, **✓ Esta pregunta quedó resuelta.** (this question is settled) appears and the next
  one comes by itself (or with **Siguiente pregunta**, next question, Enter).
- If part of it is still open, the question stays with a line **Guardado: … Falta responder: …** (saved: … still
  to answer: …). Answer what is left.
- If your answer left a piece loose, **¿A dónde va esto?** (where does this go?) appears with suggestions. Choose
  only if you are sure; whatever you leave unanswered stays unassigned for now, and that is fine.

Keep going until Work says **Por ahora no queda nada que preguntar.** (nothing left to ask for now).

### Step 4. Review each person, largest first

The questions do not find everything. Now review every person once.

1. In **Personas**, click the name on the first row ("Persona N"). Its page opens.
2. Look at the box **Qué falta para esta persona** (what is left for this person). It holds a list of checks;
   those that pass carry ✓. Resolve what is left in this order:

   **a) Open questions.** If it says "N preguntas abiertas sobre esta persona" (N open questions about this
   person), click one: Work asks only this person's questions and then brings you back.

   **b) Pura: no hay nadie más dentro** (pure: nobody else inside). The most important check. Above the list of
   tracklets is **Mira estos primero** (look at these first): the tracklets least like the rest of the person.
   Click the first. A bar **Sospechoso 1 de N** (suspect 1 of N) opens. For each suspect:
   - if it is this person: **Está bien: es Persona N** (looks right: it is Persona N);
   - if it is another person: with it selected, **No es esta persona** (1) and choose where it goes;
   - if it starts as this person and then is someone else: **Separar…** (split, 3), mark **✂ Empieza aquí** where
     it changes and say who each part is;
   - if you are not sure: **No lo sé** (4).

   Move on with **Siguiente sospechoso** (next suspect) until the list is done.
   If while looking you see **a single picture** of someone else inside a tracklet, put the pointer on it and press
   **O** (**Es otra persona…**, someone else): the tool opens the split of that tracklet.

   **c) Completa: no falta nadie** (complete: nobody missing). If it says **Podría ser Persona M** (could be
   Persona M), press **Abrir** (open) to see Persona M. If it is the same real person (see step 5 on how to be
   sure), come back and use **Es la misma persona que…** (same person as…, J), choose Persona M, read the preview
   and confirm. If not the same, do nothing.

   **d) Cubierta: sin huecos largos** (covered: no long gaps). A gap is a stretch where the person does not
   appear. Press **No aparece de [time] a [time]: ¿qué podría faltar?** (not seen from … to …: what could be
   missing?). The tool shows unassigned pieces seen in that stretch, likeliest first. For each: **Es Persona N**
   (is Persona N), **No es la misma** (not the same), or **Ninguna es Persona N** (none is Persona N). If the
   person left the room or nobody saw them then, the gap is real: leave it.

   **e) Toda la grabación: se ve de principio a fin** (whole recording: seen from start to end). If the person
   arrived late or left before the end, this check does not pass, and that is correct. Nothing to do.

3. Go back to **Personas** (**← Todas las personas**, all people) and continue with the next row.

### Step 5. Join the same person shown in two rows

In **Personas**, look for rows that are the same real person (same clothes, same body), especially a large row
and another that appears just when the first disappears.

1. Tick the box of both (or more) rows.
2. Press **Son la misma persona** (they are the same person, 1).
3. Read the preview. If it warns that they were **seen apart** or that **one camera shows both at once**, they
   are not the same person: cancel.
4. Confirm with **Hacerlo** (Enter).

**How to be sure before joining:** look at several pictures of each, in several cameras (**Ver más de cerca**).
Two people in black T-shirts are not the same person because of the T-shirt: look for hair, shoes, trousers,
build, what they carry. If the two appear **at the same time** in different places, they are two people. If in
doubt, do not join.

### Step 6. Unassigned: the suggested groups

In **Personas**, open the **Sin asignar** tab. Each box is a piece that belongs to nobody. The tool puts some
together in **suggested groups** and proposes whom they belong to (**Sugerida: Persona N**, with **sugerencia
fuerte**, **media** or **débil**: strong, medium, weak), showing pictures of that person beside them to compare.

For each group with a suggestion, top to bottom:
- if the pictures are clearly that person: **Son Persona N** (they are Persona N, Y);
- if not: **No es Persona N** (not Persona N, X);
- if you are not sure: **No estoy seguro: luego** (not sure: later, Q);
- if it is not a person: select it and use **No es una persona**.

With a **weak suggestion**, or with the warning that **aquí las personas se solapan** (people overlap here), look
picture by picture (**Mostrar cada recuadro ▸**, show every box) and untick any that is someone else before
answering.

Leave pieces **without a suggestion** as they are in this practice.

### Step 7. Go back to what you set aside

What you answered "No lo sé" or skipped is **set aside**. At the top of **Trabajo** you see **Apartadas por ti:
N** (set aside by you: N). Click it: the tool shows them again. Now that you know the people better, answer those
you can; for the rest, **Sigo sin saberlo** (still not sure).

---

## 4. How you know you are finished

**With each person**, when on their page the box **Qué falta para esta persona** says:
- **terminada** (finished): every check with ✓; or
- **resuelta dentro de su tiempo** (settled within its time): everything with ✓ except "whole recording", because
  the person was not there the whole time. That is a correct end.

and you have also gone through the whole **Mira estos primero** list. If only a gap is left that you looked at and
is real (the person was not there or nobody saw them), that person is also finished for you.

**With the recording**, when all five hold:
1. **Trabajo** says **Por ahora no queda nada que preguntar.**
2. In **Personas**, the order **Con preguntas abiertas primero** (open questions first) says **Nadie tiene una
   pregunta abierta.** (nobody has an open question).
3. You reviewed every row of **Personas** (step 4), and each is finished as described above.
4. The number of rows in **Personas** is close to the number of real people you counted: no two rows of the same
   person are left that you can join safely.
5. You answered the groups with a suggestion in **Sin asignar**, and looked again at what you set aside (step 7).

The **Avance** (progress) shown at the top is the tool's estimate; you do not need to reach 100 %.

When you are finished, tell Ian.

---

## 5. When you are not sure, and what never to do

**Never guess.** Every answer you give is treated as a fact a person saw. A guessed answer is worse than none.

- **Not sure → No lo sé** (4; Q on a card). Nothing is recorded as an answer; the question is set aside and comes
  back later if something changes.
- **Not looked at properly yet → Saltar** (N). It comes back when nothing else is left.
- **¿A dónde va?** and you don't know → **Todavía no lo sé (dejar sin asignar)**.

**Never:**
- say **La misma**, **Son todos…** or **Está bien: es…** unless you are sure. Joining two different people is the
  serious mistake;
- join two people only because they dress alike;
- confirm without reading the preview. If it says many more detections change than you expected, cancel and look
  again;
- go ahead if the preview says **Esto contradice una respuesta anterior** (this contradicts an earlier answer) or
  **Estas respuestas no pueden ser todas ciertas** (these answers cannot all be true) and you do not know which is
  wrong: press **Cancelar**, answer **No lo sé** and note the person and time for Ian;
- change the choices under **Qué pasa con los demás** (what happens to the others) when it appears in a preview:
  leave what comes **por defecto** (by default).

**If you made a mistake:** **Deshacer** in **Respuestas recientes**, or **Z** for the last one. Everything it
changed goes back to how it was.

**If the tool is slow:** a strip at the bottom says what it is working on. Wait. If it says **Puede estar
trabado** (may be stuck), tell Ian.

**Questions:** write them in the channel Ian gave you, with the person ("Persona 12"), the time and, if you can, a
screenshot.

---

## 6. Quick reference

**The pages**

| Page | For |
|---|---|
| **Grabaciones** | Opening your recording. |
| **Trabajo** | The guided questions, one at a time. Steps 3 and 7. |
| **Personas** | All people over time (tab **Personas**) and the pieces with no owner (tab **Sin asignar**). Joining two people. Steps 2, 5 and 6. |
| **Persona N** (click a name) | One person in depth: **Qué falta para esta persona**, **Mira estos primero**, its tracklets per camera. Step 4. |
| **Historial** | All your answers, with Deshacer. |
| **Ayuda** | The four words and the keyboard. |

**The keys worth learning first** (**?** shows every key that works where you are)

| Key | Does |
|---|---|
| **Y** | Yes: "La misma", "Son todos…", "Una sola persona todo el tiempo", "Sí, es una persona" |
| **X** | "No es la misma" |
| **4** (or **Q**) | No lo sé |
| **N** | Saltar |
| **1 / 2 / 3** | With tracklets selected: No es esta persona · No es una persona · Separar… |
| **Enter** | Confirm, after reading the preview |
| **Esc** | Cancel, close |
| **Z** | Undo your last answer |
| **K / C / L** | Skeleton · whole camera image · magnifier |
| **?** | The key sheet |

**The picture verdicts** (put the pointer on the picture and press the letter; the ⚑ corner of every picture opens
the same menu)

| Key | Verdict | When |
|---|---|---|
| **F** | Está bien (fine) | The picture is fine (clears an earlier verdict). |
| **P** | No es una persona (not a person) | Reflection, poster, machine, shadow. |
| **M** | Dos personas en una pose (two people in one pose) | The box mixes two people. |
| **B** | Pose incorrecta (bad pose) | The right person, but the skeleton is placed wrong. |
| **U** | Imagen inservible (unusable) | Too blurry, small or hidden to judge. |
| **O** | Es otra persona… (someone else) | This picture is of a different person from the rest of the tracklet. |

On day one, use the verdicts when a question asks for them or when a picture is clearly not a person or mixes two.
There is no need to hunt for bad poses.
