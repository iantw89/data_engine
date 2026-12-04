# Activity labelling guide

Outline (activity initiative M0). The rulings of 2026-12-04 are applied. Items marked "(open: the owner decides)" or
"(proposal)" are listed in [section 7](#7-open-questions-for-the-owner) and are not settled; until they are, the
default written here applies. The tool that shows this guide is planned ([activity.md](activity.md)); reference clips
and the Spanish text are added in M2.

How to label exercise in gym video, one person at a time. Back to the [root README](../README.md). The labels, the
tool and how they are published are described in [activity.md](activity.md); this guide is what the labeler reads.
Every rule here must be decidable from what is on the screen.

**What you see.** Video at 10 frames per second (one frame every 0.1 s) from several wide cameras on the ceiling and
walls of a CrossFit gym. People are often partly hidden by racks, equipment and other people. A skeleton (lines
joining the joints) can be shown over the person. You label one person at a time, over a stretch of time.

## Glossary

| Word | Meaning |
|---|---|
| Bar | The long metal bar (barbell) that weight plates go on. Dumbbells and kettlebells are hand weights, not bars. |
| Rack | The metal frame that holds the bar at shoulder height between sets. Also the pull-up frame. |
| Plates | The round weights slid onto the ends of the bar. |
| Hips | The joint where the legs meet the body. "Hips straight" means the body and legs make one straight line. |
| Lockout | Arms (or legs) fully straight at the end of a lift, with the weight still. |
| Front rack position | The bar resting on the front of the shoulders, near the throat, elbows pointing forward. |
| Overhead | The weight held above the head with straight arms. |
| Hang | The bar held still in the hands with straight arms, off the floor: at the hips, the thighs or the knees. |
| Kip | A swing of the legs and hips used to throw the body up, for example on the pull-up bar. |
| Rep | One complete movement of an exercise, for example going down and standing up once in a squat. |
| Set | Several reps in a row with no rest. You do not label sets; they are worked out from the reps. |
| Phase | One part of a rep, for example "going down" or "standing up". |
| Pause | A part of a rep where the moving body part stays still. |
| Look-alike | A different movement that looks like one of the listed exercises. |

## 1. What you label

You label one person, over a stretch of time. You can mark:

- **A rep**: where it starts and ends, the exercise, the side (left, right, both or not visible) and the quality
  (complete, partial or failed). A failed or partial rep is still a rep and is labelled. The exercise is one of the
  ten, one of the two groups in [section 5](#5-coarser-options), "Other exercise" or "Exercise, can't see which".
- **The phases inside a rep**: the machine proposes them; you move a boundary when it is wrong. A rep of "Other
  exercise" or "Exercise, can't see which" has no phases.
- **A hold**: the person keeps a still position on purpose (a timed hold). No listed exercise is a hold yet; the tool
  has the option for later. Today a hold is marked as "other exercise" (open: the owner decides on an isometric class).
- **Exercise without marked reps**: a stretch of time marked "Other exercise" or "Exercise, can't see which" without
  marking its reps. The stretch then says "exercise happened here, reps not marked", never "no reps".
- **Reviewed**: you assert that, for this person in this stretch, everything that is exercise has been labelled. The
  rest of the stretch then counts as "not exercising". Mark a stretch reviewed only when you have looked at all of it.

**The ten exercises** (closed list): squat, deadlift, bench press, overhead press, push press, clean, hang clean, row,
pull-up, curl.

**When it is not one of the ten, or you cannot see which**, there are three different choices:

| Choice | What it means | What happens to it |
|---|---|---|
| Other exercise | You can see it is exercise, and it is NOT one of the ten | Published. Counts as exercise. Tells the model "none of the ten". |
| Exercise, can't see which | You can see the person is exercising, but not which exercise; it could be one of the ten | Published as exercise time. Says nothing about which exercise. |
| Can't tell if exercising | You cannot see enough to say whether the person is exercising at all | Not published. Left out of the reviewed time; goes to the owner. |

You do not type a name for other exercise; the owner groups these later. In the published taxonomy "Exercise, can't
see which" is `any_exercise`. Both exercise choices can be given to a single rep, when you can see and mark the reps
(the rep then gets a side and a quality, but no phases), or to a stretch of time without marking reps. Whether you are
asked to mark the reps inside other-exercise time is open (the owner decides); until then, marking the stretch is
enough.

**The exercise is chosen for each rep**, not for the whole set. A person may do one clean and then hang cleans, or
strict presses that turn into push presses when they get tired. Look at each rep.

**Not exercise** (leave it unlabelled; it becomes "not exercising" once the stretch is reviewed):

- resting, standing, sitting, walking, drinking, chatting, watching others;
- loading or unloading plates, carrying equipment, adjusting the rack or a bench;
- setting up: gripping the bar, getting into position, chalking hands;
- taking the bar off the rack and walking it out, and putting it back;
- picking a bar up off the floor once in order to move it or carry it away;
- stretching: holding a position to stretch (for example sitting in a deep squat, hanging on a bar to stretch)
  (proposal);
- warm-up drills that move a body part loosely without a rep pattern: arm circles, leg swings, swinging a PVC pipe
  over the head and back, jogging around the room.

**Warm-up reps of a listed exercise are exercise.** An empty bar, a PVC pipe or no weight at all does not change the
exercise: ten squats with no weight are ten squat reps. Conditioning movements that are not on the list (jumping
jacks, burpees, skipping rope) are "other exercise", even in a warm-up. The rule: a repeated movement with a clear
start and end, done for reps, is exercise; holding a position or loosening up is not.

## 2. General rules

### Where a rep starts and ends

- A rep **starts** at the first frame of movement of its first phase (the phases of each exercise are in
  [section 3](#3-phase-templates)).
- A rep **ends** at the last frame before the next rep's first phase starts, or, for the last rep, at the last frame
  before the person stops the exercise (racks the bar, lets go, puts the weight down, walks away) (proposal).
- **A pause belongs to the rep it follows.** The still moment at the bottom of a deadlift is the end of the rep before
  it, not the start of the next one.
- There is no gap between reps in a set: one rep ends on the frame before the next begins.

### How to pick the frame

At 10 frames per second a movement moves a lot between frames. Step through frame by frame.

- **Start of a movement**: the first frame where the bar, hips or hands (whichever the exercise names) have visibly
  moved compared with the frame before.
- **End of a movement**: the last frame before they stop moving or change direction.
- If two frames are equally good, take the earlier one.

### Which camera to use

- Use the camera where the moving body part (the bar, the hips, the hands) is clearly visible, ideally from the side.
- When it becomes hidden (a rack post, another person), switch to another camera. A rep is one rep for the person,
  whichever camera you saw it in.
- **Never label what you cannot see.** If the person is hidden in every camera during a stretch, mark it "can't tell
  if exercising".
  Do not fill in a rep because the reps before and after it were there.

### Quality

| Quality | Meaning | Examples |
|---|---|---|
| Complete | The full movement, to the full range this person reaches on their other reps | A squat down to the same depth as the person's other squats and back up to standing |
| Partial | The person did not reach the full range that they reach on their other reps (proposal), or only part of the movement was done (for example lowering only) | A squat that stops half way down; a pull-up where the chin does not reach the bar; lowering slowly from the top of a pull-up after jumping up |
| Failed | The attempt was abandoned | The bar is dropped; a spotter takes it; the person could not stand up or could not straighten the arms |

Judge depth against **this person's own reps**, not against a rule about how deep a squat should be. Labelers do not
judge technique.

### Side

Every rep of every exercise gets a side, including reps of "other exercise" and "exercise, can't see which".

| Side | When |
|---|---|
| Both | Both arms (or both legs) do the work together. Most reps. |
| Left | Only the person's left arm (or leg) does the work, for example a one-arm dumbbell row with the left hand. |
| Right | Only the person's right arm (or leg) does the work. |
| Not visible | You cannot see which side does the work, or which way the person faces. |

**One-arm or one-leg versions of any exercise take the working side**: a one-arm press, a one-arm dumbbell clean, a
single-leg (pistol) squat. **Alternating work** (left arm, then right arm) is one rep per arm, each with its side.

**Left means the person's own left**, not the left of the picture. When the person faces the camera, their left hand
is on the right of the picture. When they face away (you see their back), their left is on the left of the picture.
To tell which way they face, look at the face, the toes and the chest. If you cannot tell which way they face in any
camera, the side is "not visible".

### When to use a coarser option or "can't tell"

- **Do not guess between look-alikes.** Each look-alike section below names the visible sign that decides. If that
  sign is hidden in every camera, choose the coarser option for the group ([section 5](#5-coarser-options)), for
  example "overhead press of some kind" when the knees are hidden.
- If you can see it is exercise but not which group, choose "exercise, can't see which".
- If you cannot see whether the person is exercising at all, choose "can't tell if exercising".

## 3. Phase templates

Each exercise belongs to a family, and the family gives the phases in order. The machine proposes the phase
boundaries; you correct them. Each boundary is a visible event.

| Family | Phases, in order | Exercises |
|---|---|---|
| Cyclic, lowering first | eccentric (going down), bottom pause, concentric (coming up), top pause | squat, bench press |
| Cyclic, lifting first | concentric (lifting), top pause, eccentric (lowering), bottom pause | deadlift, overhead press, row, pull-up, curl |
| Explosive | load, drive, receive, recover, return | clean, hang clean, push press |
| Isometric | hold | none yet |

- **Eccentric** means the weight (or body) goes the way gravity pulls it: down. **Concentric** means the person
  lifts it against gravity.
- **Pauses are optional.** A pause exists when the moving body part shows no visible movement for at least 3 frames
  (0.3 s). Shorter than that, the pause has zero length and the boundary is the turning frame.
- **Partial reps keep only the phases that happened.** Lowering only (for example from the top of a pull-up) is an
  eccentric with no concentric, marked partial.
- **Explosive phases**, in general: load = dipping or lowering to the start; drive = the fast push or pull; receive =
  the catch or the lockout; recover = standing up to the finished position; return = bringing the weight back down.
  Each exercise below defines them concretely (proposal).

### Explosive reps: which phases may be missing, and where recover ends

- **Drive and receive are required** for a complete rep. **Load, recover and return are optional**: each may have
  zero length or be absent.
  - No load: a clean from the floor (the bar is already at the start), or a hang clean that starts in the hang.
  - No recover: the person caught the bar standing tall, or locked out a push press with the knees already straight,
    and the weight starts down in the very next frame.
  - No return: the bar is dropped from the top (the rep ends at the last frame the hands hold the bar), or the next
    rep starts from the top position.
- **Recover ends, and return starts, at the first frame the weight moves down out of the finished position**: off the
  shoulders for a clean or hang clean, down from straight arms overhead for a push press. Until that frame the person
  is still in recover, however long they stand holding the weight. Standing up from the catch and standing still with
  the weight are both recover.
- **Return ends** when the weight is still at the place the next rep starts from (floor, hang, or the shoulders for a
  push press), or leaves the hands.
- A rep with a drive but no receive (the bar never reached the shoulders, or never locked out) is partial or failed.

## 4. The exercises

Every exercise has the same sub-headings. A class is a movement pattern with its phases, not a load or a piece of
equipment: an empty bar, no weight, dumbbells or kettlebells do not change the exercise. Where a variant is still
open, it is marked "(open: the owner decides)" and the default written here applies until then.

### 4.1 Squat

**How to recognise it.** The person stands, bends the knees and hips to go down until the thighs are about level with
the floor or lower, and stands back up. The feet stay flat and in place. The back stays fairly upright. Where the
weight is varies, and all of these count: a bar on the upper back behind the neck (back squat); a bar in the front
rack position (front squat); a dumbbell or kettlebell held at the chest (goblet squat); a dumbbell in each hand; no
weight (air squat). A bar held overhead with straight arms (overhead squat) counts as squat. A single-leg (pistol)
squat, one leg held off the floor in front, counts as squat with a side. Box squats, where the person touches a box
briefly and stands up at once, count.

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| Thruster | other exercise (open: the owner decides) | On the way up, the bar keeps going from the shoulders to overhead in one movement |
| Wall ball | other exercise | A large ball is held at the chest and thrown up at the wall on the way up |
| Sitting down on a box or bench | not exercise | The person stays sitting, puts the weight down, or stands up slowly to do something else |
| The catch of a clean | part of the clean | The bar was pulled up from below just before and lands on the shoulders as the person drops; label the whole thing as clean |
| Lunge, split squat | other exercise | One foot is in front of the other, both feet on the floor |
| Single-leg (pistol) squat | squat, with the side of the standing leg | One leg is off the floor and the person squats on the other |
| Kettlebell swing | other exercise (open: the owner decides) | The hips go back but the knees bend only a little, and the weight swings forward between the legs |

**Phases** (cyclic, lowering first).

- Eccentric starts: the first frame the hips move down.
- Bottom pause starts: the hips stop going down.
- Concentric starts: the first frame the hips move up.
- Top pause starts: knees and hips straight, standing still.

**Start and end of the rep.** Taking the bar off the rack and stepping back is setup. The first rep starts when the
hips first move down. The last rep ends when the person starts walking forward to the rack, puts the weight down, or
stops standing still (the top pause ends).

**Partial and failed.** Partial: stops going down well above the person's usual depth, or comes up only half way and
goes down again. Failed: cannot stand back up and sits down, drops the bar behind them, or the bar is caught on the
rack's safety arms.

**Left / right.** Almost always both. One-arm loads (a single kettlebell at one shoulder) are still both: both legs do
the work. A single-leg (pistol) squat takes the side of the standing leg.

### 4.2 Deadlift

**How to recognise it.** The bar starts on the floor. The person bends down, grips it with straight arms, and stands up
until hips and knees are straight and the bar hangs at the hips. Then they lower it back to the floor. The arms stay
straight the whole time. Wide feet with hands inside the legs (sumo) and feet narrow with hands outside the legs
(conventional) both count. Dumbbells, kettlebells and a hexagon-shaped bar (trap bar) count. A deadlift with the
knees kept almost straight from the floor (stiff-legged) counts. A Romanian deadlift (the bar is lowered from the hips
only to about the shins and does not return to the floor between reps) is other exercise (open: the owner decides;
it needs its own class or a different first phase, because its reps start by lowering).

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| Clean | clean | Deadlift: the bar ends at the hips with straight arms. Clean: the bar keeps going up and lands on the shoulders |
| Romanian deadlift | other exercise (open: the owner decides) | The bar does not touch the floor between reps; the knees stay almost straight |
| Bent-over row | row | The torso stays bent over the whole set and the elbows bend to pull the bar to the body |
| Picking a bar up to move it | not exercise | One lift, then the person walks away with it or puts it on the rack |
| Kettlebell swing | other exercise (open: the owner decides) | The weight swings forward up to chest or head height |

**Phases** (cyclic, lifting first).

- Concentric starts: the first frame the bar leaves the floor.
- Top pause starts: hips and knees straight, bar still at the hips.
- Eccentric starts: the first frame the bar moves down.
- Bottom pause starts: the bar touches the floor. Zero length if the person lifts again at once ("touch and go").

**Start and end of the rep.** Gripping the bar and getting ready is setup; the rep starts when the bar leaves the
floor. The rep ends at the last frame before the bar leaves the floor again, or, for the last rep, when the person lets
go of the bar or stands up without it.

**Partial and failed.** Partial: the bar comes up only to the knees and goes back down on purpose. Failed: the bar
does not leave the floor or stops below the knees and the person gives up; the bar is dropped from part way.

**Left / right.** Both, except a one-arm dumbbell or kettlebell deadlift: the side of the hand that holds the weight.

### 4.3 Bench press

**How to recognise it.** The person lies on their back on a bench, feet on the floor. They lower the bar (or two
dumbbells) to the chest and push it back up until the arms are straight. Only the arms move; the body stays on the
bench. Dumbbells count. An inclined bench (back raised) counts as bench press; so does a declined bench.

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| Floor press | other exercise | The person lies on the floor, not on a bench |
| Barbell hip thrust | other exercise | Only the shoulders are on the bench, the bar lies across the hips; the hips move up and down and the arms do not push |
| Push-up | other exercise (open: the owner decides) | The person faces the floor and pushes the body up, hands on the floor |
| Dumbbell fly | other exercise | The arms open wide to the sides with the elbows almost straight |
| Lying on the bench to rest | not exercise | The bar stays in the rack or the arms do not move |

**Phases** (cyclic, lowering first).

- Eccentric starts: the first frame the bar moves down toward the chest.
- Bottom pause starts: the bar stops at or near the chest.
- Concentric starts: the first frame the bar moves up.
- Top pause starts: arms straight, bar still above the chest.

**Start and end of the rep.** Lifting the bar out of the rack and moving it over the chest is setup. The first rep
starts when the bar first moves down. The last rep ends when the bar moves back toward the rack or the dumbbells are
lowered to the sides or the floor.

**Partial and failed.** Partial: the bar is lowered only half way. Failed: the bar stops on the way up and a spotter
takes it, or it is lowered back to the chest and rolled off.

**Left / right.** Both, unless only one dumbbell is pressed: the side of the arm that presses.

### 4.4 Overhead press

**How to recognise it.** The person stands (or sits) with the bar in the front rack position, or dumbbells at the
shoulders, and pushes the weight straight up until the arms are straight overhead, then lowers it back to the
shoulders. **The knees and hips stay straight and still the whole time.** Dumbbells, kettlebells and seated presses
count.

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| Push press | push press | Any bend of the knees (a dip) just before the bar leaves the shoulders |
| Push jerk, split jerk | other exercise (open: the owner decides) | The person drops under the bar a second time as it goes up: the knees bend again, or the feet jump apart or forward and back |
| Thruster | other exercise (open: the owner decides) | The rep starts from a full squat and the bar is pushed up as the person stands |
| Handstand push-up | other exercise | The person is upside down |

**Phases** (cyclic, lifting first).

- Concentric starts: the first frame the bar leaves the shoulders upward.
- Top pause starts: arms straight overhead, bar still.
- Eccentric starts: the first frame the bar moves down.
- Bottom pause starts: the bar rests on the shoulders again.

**Start and end of the rep.** Unracking and stepping back is setup; the first rep starts when the bar first leaves the
shoulders. The last rep ends when the person walks the bar to the rack or lowers it from the shoulders.

**Partial and failed.** Partial: the arms never get straight and the bar comes back down on purpose. Failed: the bar
stops below the head and comes back down, or is dropped.

**Left / right.** Both, except a one-arm dumbbell or kettlebell press: the side of the arm that presses. With
alternating arms, each arm's press is its own rep with its side.

### 4.5 Push press

**How to recognise it.** Like the overhead press, but the person first bends the knees a little (a dip), then
straightens the legs fast and uses that push to drive the bar from the shoulders to overhead. The feet stay in place
and the knees bend only once per rep. Dumbbells and kettlebells count.

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| Overhead press | overhead press | The knees stay straight before the bar leaves the shoulders |
| Push jerk | other exercise (open: the owner decides) | After the bar leaves the shoulders, the knees bend a second time to drop under it |
| Split jerk | other exercise (open: the owner decides) | The feet jump into a split stance, one forward and one back |
| Thruster | other exercise (open: the owner decides) | The dip is a full squat (thighs about level with the floor or lower) |

**Phases** (explosive) (proposal).

- Load starts: the first frame the knees bend and the bar on the shoulders moves down (the dip).
- Drive starts: the first frame the knees start straightening; the bar leaves the shoulders.
- Receive starts: the arms reach straight; it lasts until the bar stops moving up (the lockout).
- Recover starts: the bar is still overhead and the person stands still (often zero length).
- Return starts: the first frame the bar moves down; it ends when the bar rests on the shoulders.

**Start and end of the rep.** The rep starts at the first frame of the dip. It ends at the last frame before the next
dip, or, for the last rep, when the person racks or drops the bar or lowers it from the shoulders.

**Partial and failed.** Partial: the arms never get straight. Failed: the bar stops below the head and comes back
down, or is dropped.

**Left / right.** As for the overhead press.

### 4.6 Clean

**How to recognise it.** The bar starts **on the floor**. The person pulls it up fast, jumps the hips forward, pulls
themselves under the bar and catches it in the front rack position (on the shoulders, elbows forward), then stands up
tall. Catching high with only a small knee bend (power clean) and catching in a full squat (squat clean) are both
clean. Dumbbell and kettlebell cleans from the floor count.

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| Hang clean | hang clean | Where the bar starts: clean from the floor; hang clean from a still hold above the floor, without touching it |
| Deadlift | deadlift | The bar stops at the hips with straight arms |
| Snatch | other exercise (open: the owner decides) | The bar goes in one movement from the floor straight to overhead, with a very wide grip |
| Clean and jerk | clean, then other exercise | Label the clean as clean; the jerk that follows (bar from shoulders to overhead with a second dip or split feet) is other exercise (open: the owner decides) |
| Squat (front squat) | squat | The rep starts with the bar already on the shoulders |
| Clean pull | partial clean | The bar is pulled up fast but never lands on the shoulders (a drive without a receive). You cannot see what the person meant to do, so it is a partial clean |

**Phases** (explosive) (proposal).

- Load: lowering the bar to the start. For a clean from the floor this has zero length, because the bar is already at
  the start; getting set over the bar is setup.
- Drive starts: the first frame the bar leaves the floor. It lasts while the bar goes up, until the elbows start to
  turn under the bar (the bar's highest free point).
- Receive starts: the elbows turn under. It lasts until the bar sits on the shoulders and the person stops going down
  (the catch, including sinking into the squat).
- Recover starts: the first frame the person rises from the catch. It ends when the person stands tall, knees and hips
  straight.
- Return starts: the first frame the bar moves down from the shoulders. It ends when the bar touches the floor (or
  hangs still at the hips, if the next rep starts from the hang).

**Start and end of the rep.** The rep starts when the bar leaves the floor. It ends at the last frame before the next
rep's first movement, or when the person lets go of the bar, drops it, or starts something else (for example a jerk).

**Partial and failed.** Partial: the bar does not reach the shoulders but the person keeps hold of it and lowers it,
for example it stops at the chest. A clean pull (the bar is pulled up fast but never lands on the shoulders) is a
partial clean. How deep the person catches does not decide quality, because power and squat cleans are the same
class. Failed: the person misses the catch and the bar falls, or cannot stand up from
the squat and drops the bar.

**Left / right.** Both, except a one-arm dumbbell or kettlebell clean: the side of the hand that holds the weight.

### 4.7 Hang clean

**How to recognise it.** Like a clean, but the bar starts **from a still hold above the floor** (at the hips, the
thighs or just above or below the knees) and does not touch the floor before the pull. The person often stands up
with the bar first, lowers it to the hang position by pushing the hips back, then pulls it up fast and catches it on
the shoulders. Power and squat catches both count. Dumbbell and kettlebell hang cleans count.

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| Clean | clean | The bar starts on the floor |
| Curl | curl | In a curl the body stays still and only the forearms move; in a hang clean the hips drive forward, the elbows swing around and the bar lands on the shoulders |
| Kettlebell swing | other exercise (open: the owner decides) | The weight swings forward up to chest or head height instead of landing on the shoulders |
| Clean pull from the hang | partial hang clean | The bar is pulled up fast from the hang but never lands on the shoulders (a drive without a receive) |
| Romanian deadlift | other exercise (open: the owner decides) | The bar goes down to about the knees or shins and back up slowly, the arms stay straight, and there is no fast pull |

**Phases** (explosive) (proposal).

- Load starts: the first frame the bar moves down from standing to the hang position (the bar slides down the
  thighs, the hips go back). Zero length if the person starts already in the hang.
- Drive starts: the first frame the bar moves up from the hang. It lasts until the elbows start to turn under.
- Receive, recover and return: as for the clean, except that return ends when the bar hangs still at the hips or
  thighs, or when the next rep's load begins.

**Start and end of the rep.** The rep starts at the first frame of the load (or of the drive, if there is no load).
Picking the bar up off the floor to get to the first hang is setup, not a deadlift rep. The rep ends at the
last frame before the next rep's load or drive, or when the person puts the bar down.

**Partial and failed.** As for the clean: a pull from the hang that never lands on the shoulders is a partial hang
clean.

**Left / right.** As for the clean.

### 4.8 Row

**How to recognise it.** The person pulls a weight toward the body by bending the elbows, while the body stays still,
then lets the arms straighten again. These count:

- bent-over barbell row: standing, torso bent forward and kept still, bar pulled to the stomach;
- one-arm dumbbell row: one knee and hand on a bench, the other hand pulls a dumbbell to the side;
- cable row: pulling a cable handle toward the stomach, for example sitting;
- ring row and inverted row: the body hangs under rings or a low bar with the heels on the floor, and the person pulls
  the chest up to the hands.

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| Deadlift | deadlift | The person stands up straight with the bar; the elbows stay straight |
| Rowing machine | other exercise (open: the owner decides) | The person sits on a sliding seat and the legs push as well |
| Upright row | other exercise | The person stands up straight and pulls the bar up the front of the body to the chin |
| Pull-up | pull-up | The person hangs from the bar with the feet off the floor |

**Phases** (cyclic, lifting first).

- Concentric starts: the first frame the weight (or the chest, for a ring row) moves toward the body.
- Top pause starts: the weight stops at or near the body.
- Eccentric starts: the first frame the weight moves away.
- Bottom pause starts: the arms are straight.

**Start and end of the rep.** Lifting the bar from the floor and bending over is setup. The first rep starts with the
first pull. The last rep ends when the person stands up or puts the weight down.

**Partial and failed.** Partial: the weight is pulled only half way to the body. Failed: the weight stops and is put
down.

**Left / right.** One-arm rows: the side of the arm that pulls. Two-handed rows: both.

### 4.9 Pull-up

**How to recognise it.** The person hangs from a bar with straight arms and the feet off the floor, and pulls the body
up until the chin is above the bar, then lowers back down. **The body stays still and fairly straight: the legs do
not swing to help.** Palms facing away (pull-up) and palms facing the person (chin-up) are both pull-up. A strict pull
to the chest (chest-to-bar) is pull-up. A pull-up with a rubber band under the feet to help is pull-up.

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| Kipping or butterfly pull-up | other exercise (open: the owner decides) | The legs and hips swing back and forth to throw the body up |
| Jumping pull-up | other exercise | The feet push off the floor or a box to get up |
| Muscle-up | other exercise | The person goes on up over the bar (or rings) until the arms are straight and the hips are at the bar |
| Toes-to-bar, hanging knee raise | other exercise | The arms stay straight; the legs are lifted toward the bar |
| Hanging still (dead hang) | other exercise (open: the owner decides) | The person hangs without pulling, on purpose, for a while |
| Hanging between pull-ups | part of the pull-up | A short still hang between pull-ups is the bottom pause of the rep before |

**Phases** (cyclic, lifting first).

- Concentric starts: the first frame the head and shoulders move up.
- Top pause starts: the body stops at the top (chin at or above the bar).
- Eccentric starts: the first frame the body moves down.
- Bottom pause starts: the arms are straight, hanging.

**Start and end of the rep.** Jumping up to grab the bar is setup. The first rep starts with the first pull. The last
rep ends when the person lets go or puts the feet down.

**Partial and failed.** Partial: the chin does not reach the bar on a rep where other reps of this person do; jumping
to the top and only lowering (eccentric only). Failed: the person pulls but cannot get up, and drops off.

**Left / right.** Both. One-arm pull-ups are rare: the side of the arm that pulls.

### 4.10 Curl

**How to recognise it.** The person stands (or sits) with the arms hanging and bends the elbows to lift the weight up
toward the shoulders, then lowers it. **The upper arms stay at the sides; only the forearms move.** The hips and
knees stay still. Barbell, bent bar (EZ bar), dumbbell, cable and kettlebell curls count. Palms up, palms facing each
other (hammer curl) and palms down (reverse curl) are all curl. A curl on a sloped pad (preacher curl) counts.

**Look-alikes and how to tell them apart.**

| Look-alike | It is | Deciding sign |
|---|---|---|
| The pull of a hang clean | hang clean | The hips drive forward, the elbows travel up and around, and the bar lands on the shoulders |
| Upright row | other exercise | The elbows go up and out to the sides, higher than the hands |
| Row | row | The torso is bent forward or the person sits, and the weight is pulled toward the stomach |
| Carrying a dumbbell | not exercise | The arm moves once and the person walks |

**Phases** (cyclic, lifting first).

- Concentric starts: the first frame the forearms move up.
- Top pause starts: the weight stops near the shoulders.
- Eccentric starts: the first frame the weight moves down.
- Bottom pause starts: the arms are straight.

**Start and end of the rep.** Picking the weights up is setup; the first rep starts with the first lift. The last rep
ends when the person puts the weights down or lets the arms hang and stops.

**Partial and failed.** Partial: the weight goes only half way up. Failed: the weight stops and is lowered without
reaching the top, when this is not the person's usual range.

**Left / right.** Both arms together: both. One arm: its side. **Alternating curls** (left arm, then right arm): each
arm's curl is its own rep with its side.

## 5. Coarser options

When the deciding sign between two exercises is hidden in every camera, choose the coarser option instead of
guessing. There are exactly two groups:

| Option | Taxonomy id | Means one of | Typical reason |
|---|---|---|---|
| Overhead press of some kind | `overhead_press_any` | overhead press, push press | The knees are hidden behind a rack or a person |
| Clean of some kind | `clean_any` | clean, hang clean | The bottom of the bar's path (floor or hang) is hidden |

The members of a group share one phase template, so you still mark the phases of a rep under a group. A group counts
the rep, and tells the model only "one of these".

When you cannot narrow it down to one of these groups, choose "Exercise, can't see which"
([section 1](#1-what-you-label)). For example, only the bar leaving the floor is visible and the top is hidden (deadlift or clean), or you see a
pull-up but cannot see whether the legs swing (kipping pull-ups are other exercise, open: the owner decides).

**Other exercise is not the same as can't see which.** Choose "other exercise" when you can see that the movement is
NOT one of the ten. Choose "exercise, can't see which" (or a group) when it could be one of the ten but you cannot see
enough to decide. Choose "can't tell if exercising" when you cannot see whether the person is exercising at all. What
each choice does is in the table in [section 1](#1-what-you-label).

## 6. Other exercises seen often at a CrossFit gym

These are "other exercise". Do not force them into the ten. The ones marked "(open: the owner decides)" may become
classes of their own; until then they are other exercise. Inverted rows and ring rows are row
([section 4.8](#48-row)), not other exercise.

| Exercise | What it looks like | Most confused with |
|---|---|---|
| Thruster (open: the owner decides) | Front squat that drives straight into pushing the bar overhead, in one movement | Squat, push press |
| Snatch (open: the owner decides) | Bar from the floor (or hang) to overhead in one movement, wide grip | Clean |
| Jerk (push jerk, split jerk) (open: the owner decides) | Bar from the shoulders to overhead, dropping under it with a second knee bend or a split of the feet | Push press |
| Wall ball | Squat holding a big ball at the chest, then throwing it up at a target on the wall | Squat |
| Kettlebell swing (open: the owner decides) | Hips push forward, the kettlebell swings between the legs and up to chest or head height | Deadlift, hang clean |
| Box jump | Jumping up onto a box with both feet and stepping or jumping down | Squat (the dip before the jump) |
| Box step-up | Stepping up onto a box with one foot, bringing the other foot up, and stepping down | Squat, lunge |
| Barbell hip thrust | Shoulders on a bench, bar across the hips; the hips move up and down, the arms do not push | Bench press |
| Burpee | Dropping to the floor chest-down, getting up and jumping | Push-up, squat |
| Kipping pull-up (open: the owner decides) | Pull-up driven by swinging the legs and hips | Pull-up |
| Toes-to-bar | Hanging from the bar, swinging the feet up to touch it | Pull-up |
| Muscle-up | Pulling up and over the bar or rings until the arms are straight above it | Pull-up |
| Push-up (open: the owner decides) | Face down, hands on the floor, pushing the straight body up and down | Bench press |
| Lunge | Stepping forward or back into a deep split and standing up | Squat |
| Cardio machines: rowing machine, air bike, bike, ski machine (open: the owner decides) | Sitting on a machine and pulling a handle, pedalling (on an air bike the arms push and pull handles too), or pulling handles down from standing | Row (rowing machine) |
| Holds: dead hang, plank and other still positions held on purpose (open: the owner decides) | The person keeps one position still for a while, on purpose | Pull-up (dead hang) |
| Double-unders (jump rope) | Jumping on the spot while turning a rope | None; may look like standing |
| Sit-up | Lying on the back and sitting up, often feet held together | None |
| Handstand push-up | Upside down against the wall, lowering the head and pushing back up | Overhead press |

## 7. Open questions for the owner

Everything else in this guide is settled. Until the owner decides these, the default written in the guide applies:
the movements in items 1 to 9 are "other exercise".

1. **Kipping pull-up**: other exercise today, or its own class?
2. **Romanian deadlift**: other exercise today. As a class it needs its own class or a different first phase, because
   its reps start by lowering and the bar does not return to the floor.
3. **The jerk** (the jerk of a clean and jerk, push jerk, split jerk): other exercise today; the clean before it is
   labelled clean.
4. **Thruster**: other exercise today.
5. **Snatch**: other exercise today.
6. **Kettlebell swing**: other exercise today.
7. **Push-up**: other exercise today.
8. **Cardio machines** (rowing machine, air bike, bike, ski machine): other exercise today.
9. **An isometric class** (dead hang and other holds): holds are marked other exercise until one exists.
10. **Reps inside other-exercise time**: are labelers asked to mark the reps of other exercise? It costs labeler time;
    without it, counting of exercises outside the ten is neither trained nor measured. Today marking the stretch is
    enough.
11. **Phase boundaries of each explosive exercise** (proposal): for the clean and hang clean, drive ends when the
    elbows start to turn under and receive ends at the bottom of the catch; load has zero length for a clean from the
    floor (getting set is setup); for the push press, receive is the lockout and recover is the still moment overhead
    (often zero). Which phases are required, and where return starts, are settled
    ([section 3](#explosive-reps-which-phases-may-be-missing-and-where-recover-ends)).
12. **End of the last rep of a set** (proposal): the last frame before the person stops the exercise (racks the bar,
    lets go, puts the weight down, walks away).
13. **Stretching is not exercise** (proposal): holding a position to stretch, such as sitting in a deep squat or
    hanging on a bar to stretch, is left unlabelled.
14. **Partial means short of this person's own range** (proposal): a rep is partial when it does not reach the range
    the same person reaches on their other reps, not a fixed standard of depth.
