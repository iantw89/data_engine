# web: pages and shared tools

The web application: a FastAPI server returning JSON, plus static pages (vanilla ES modules, no build step) in
`static/`. Pages only compose the shared tools; they own no edit logic, and every change goes through the one edit path
([src/de2/README.md](../README.md#what-a-person-can-say-and-the-one-edit-path)). Back to the
[root README](../../../README.md). Detail: [docs/REDESIGN.md](../../../docs/REDESIGN.md) sections 9, 12-15. Running it:
[operations](../../../docs/operations.md#commands).

Do not add files to `static/` that are not part of the application. `static/*` is packaged, and the tests scan it.

## Pages

| Page | For | Shows | Requirements |
|---|---|---|---|
| Recordings | Choosing a recording | Ready recordings, each opening on its People page; for admins also recordings in preparation with stage and progress ("Not ready yet") and each recording's appearance vectors (up to date, out of date, partly computed, not computed, or not computed because prepared for prelabels only; a requested recomputation; `de2.embed.status`); for admins and managers, who labels each one, with a choice to change it | A labeler sees only their recording |
| People (**People** / **Personas**, the first tab; where a recording opens) | The whole recording at a glance: the main workflow | One lane per identity over time, largest first, thumbnails chosen for clarity and consistency, a marker for open questions, the counts of what is left (possible matches, open questions, possible switches inside, gaps; never a "done" badge); the Unassigned list with suggested groups | Join two people; order by open questions; bigger thumbnails at the person's image size |
| Suggested (**Suggested** / **Sugerencias**, the second tab; `/r/{dataset}/suggested`, the earlier `/r/{dataset}/work` redirecting to it with its query) | The machine's questions, one at a time | One prompt at a time, the answer buttons at the bottom, Recent answers at the side; a short box "How Suggested works" on this browser's first visit to the page, and from "How does this work?" | Stays on a prompt until it is settled; "Next question" waits for an open follow-up; never an endless "getting ready". Every act that replaces the prompt shown (Skip, Not sure, Still not sure, Next question, the prompt an undo brings back; button or key) goes through one gate: while the prompt holds an unsaved edit (an edit bar's, or a compare's card marks before Done), its holder asks the unsaved-edit question (Keep it · Discard it; for card marks inside the sticky answer bar, which then shows only the question) and the act runs only after Discard; leaving the page with card marks asks too. On a compare with marks, the answer bar says Not sure and Skip are about the whole question and ask about the marks first; a prompt settled meanwhile (by a change made elsewhere) waits with "Next question" instead of moving on under it. A **person run** (`/suggested?person=N`, from "N open questions" on People or a question on a Person page) serves only that person's open questions, says so at the top ("Open questions about Person N: k left · Back to Person N"), and returns to the person's page when none are left; when it set something aside it first offers "Look again at the k set aside". Any other way into Suggested is the usual queue; the run ends, said, when the person's number no longer exists. A **review run** (`/suggested?aside=1`, `&person=N` for one person; from Look again, the head's "Set aside by you: N", or the end of a person run) goes through what this user set aside, what came back first; "Still not sure" and Skip move on, and it ends back where it started. A prompt says when this user set it aside before, and why it is asked again when it came back ([set-aside questions](../README.md#set-aside-questions)) |
| Person | One identity in depth | Its tracks, each expandable into tracklets per camera, with images; the timeline with the 3D row and one row per camera under the Tracks row, a time slider and a floor plan ([camera rows and floor plan](#camera-rows-and-floor-plan)); "What is left for this person"; rename; same person as… | The full tracklet tool; "What is left" appears when ready and never blocks the page. It lists the open items the machine can see ([what is left](../README.md#what-is-left-for-a-person)), each kind as "<kind>: none" when nothing is listed, never a tick or a "done". It lists what was set aside under the check each item keeps open (pairs under Complete, purity, looks and change prompts under Pure, is-this-a-person prompts and notes on their own lines), with Look again; a note has Show and Remove note; a manager sees others' items and may mark a pair two or more people were not sure about "Nobody can tell" (and Ask again) |
| Log | The record | Every statement with who, when, what it changed, and undo | Opening a person from here uses a dialog, the one place a dialog hosts a viewer |
| Guide (**Guide** / **Guía** in the header of every page, for every role; `/guide`, or `/r/{dataset}/guide` beside a recording's tabs) | How a labeler works: the labelers' guide | The guide in the interface's language (Spanish: `guia.md`, English: `guide.en.md`; the other one, said, when only that exists), a table of contents from its headings, a Print button | Read from `<data root>/_guide` at each request (`guide.py`, filled by `guide-publish`, [operations](../../../docs/operations.md#the-labelers-guide)), so a corrected guide shows without a release; "The guide is not available yet" without it. Rendered on the server to safe HTML (raw HTML escaped; only http, https, mailto or relative links; images only from `_guide/images`). Static reading: it reads nothing of a recording (no progress in the header), opens no tool, takes no lock; image keys do nothing there, `?` and K C L work, Z (Ctrl+Z) says where answers are undone, as on every page without Recent answers |
| Help | The four words, and the way to the guide | A link to the Guide at the top, the glossary, the keyboard | How to work is the guide's, not Help's |
| Users (admin only; the **Users** button beside the name in the header, on every page) | The accounts, and how long each person worked | Every account with its role and recording; add a manager or labeler by e-mail, switch between the two, remove. Below, **Time spent** ([time spent](#time-spent)) | Admins are listed but cannot be changed here; removing signs the person out at once. To see the application as one of them: the header's "View as…" box ([viewing as someone](#viewing-as-someone-admins)) |
| Admin (admin only) | Preparing and finishing a recording | Sections: **Pipeline** (stages and progress), **Alignment** (confirm a generation stretch by stretch, or correct it), **Calibration** (a pipeline recording's camera decisions; for an imported recording, its version and "Active differs", switch by version), **Reconcile** (plan, then apply; the same-time rule over every person), **Publish** ([publishing](../../../docs/publishing.md)) | Every plan is shown before it is applied, and applied exactly as shown |

**Common to all pages.**

- Every route is behind sign-in ([accounts and signing in](#accounts-and-signing-in)). A development mode on the
  local machine signs in as a local admin.
- Nothing a labeler can fetch carries file paths, engine internals, scores or another person's work.
- One image-size setting applies everywhere.
- Scroll position and focus are preserved across every redraw.
- Leaving a page with an unsaved edit asks first.
- **Tabs of a recording** (`app.js` `TABS`): People, Suggested, Log, Guide, Help (and Admin for an admin). A
  recording's own address `/r/{dataset}` opens its People page; the recordings list and the Users page link to that
  address, so where a recording opens is decided in one place (the router). A link that targets something inside a
  recording keeps its target: a person's page, a question on Suggested ("N open questions" on People, a question
  under "What is left" or Look again on a Person page, "Set aside by you"), Admin and Publish.
- The recording a page is about is set by the router from the page's address, for every page (none on Recordings,
  Users, `/help` and the Guide); no page sets it or keeps the one of the page before (`app.js` → `kit.js` `ctx`).
- The key map is loaded on every page from the first one (`app.js`).

## Accounts and signing in

`auth.py`; the server's settings are in [operations](../../../docs/operations.md#signing-in), the timings in `config.py`
(`SIGNIN_*`).

- **Signing in** is GymView's: "Sign in with Google", or an e-mail address, then the 6-digit code sent to it through
  Resend. Only an address with an account gets in. A code request always answers "If an account exists for … you will
  receive a sign-in code", with the same status and timing, so the page cannot be used to find out who has an account.
  Codes expire after 10 minutes, allow 5 tries, can be asked for once a minute per address and 30 times an hour in all.
  A session lasts 24 hours after a code and 30 days after Google. Signing out ends the session on the server.
- **Roles.**

  | Role | Who | Sees | May |
  |---|---|---|---|
  | admin | Only the addresses in `signin.toml` `admin_emails` | Everything | Everything, including the Admin pages and the Users page |
  | manager | Accounts the admin adds | Every recording | Label like a labeler on any recording; give recordings to labelers (Recordings page) |
  | labeler | Accounts the admin adds | Only the recording given to them; nothing when they have none | Label that recording |

  One labeler per recording and one recording per labeler. Taking an address off `admin_emails`, removing an account
  or changing its role applies to its open sessions at once. A removed person's answers stay in the logs under their
  e-mail address, which is the name the statement log records.
- **Accounts** are added and removed on the Users page or with `python -m de2 user add|remove|list`.

### Viewing as someone (admins)

The owner (2026-12-08): "a mode for admins only where i can impersonate a user to see what they see ... i should be
able to exit the impersonation, but otherwise everything else will look to me as it would for that user." For
supporting a labeler: the admin sees that person's recordings, tabs, language, answers ("Recent answers"), "Set aside by
you" and everything else per person, refused where they are refused, and saves nothing.

- **One resolution.** The admin's own session carries "viewing as <account>" (`account_sessions.viewing_as` in
  `app.sqlite3`; the cookie never changes, no session of the person is created, their sessions and sign-in codes are
  untouched). `auth.Auth.resolve` is the one place that says who a request is: the real user (the session's) and the
  effective user (the account viewed, else the real user). The gate puts the effective one in `request.state.user`,
  which every route reads; no page or route knows about the mode. `GET /api/me` returns the effective user, plus
  `view` (whom, and the admin's own name and language, for the banner only).
- **Nothing is saved.** While viewing, the gate refuses every call that is not a read (`GET`/`HEAD`/`OPTIONS`) with
  `view_as.read_only` ("You are viewing as <name>: nothing is saved. Exit to make changes.", in the admin's language),
  before any role check, so a route added later is refused too (`tests_de2/test_view_as.py` scans every route). The
  exceptions store nothing: `POST edit/preview` (the preview before a confirm, so the admin sees what the person would
  see), `POST crops` and `POST prefetch` (images into the cache; a hint is keyed by the session's own account, so the
  admin's hints never replace the person's), `POST /api/client-error` (logged under the admin, "viewing as <name>") and
  `POST /api/logout` (`auth.VIEW_ONLY_CALLS`). No GET stores anything a person said: the prompt, edit and publish reads
  only compute (the questions engine's per-person reference changes only on an answer or a skip, both POST; `GET
  admin/alignment/check` writes only its derived cache). The person's language cannot be changed: the language
  switch then changes this page only.
- **Admins only, judged on the real user.** `GET /api/view-as/users` (the list; e-mail addresses reach admins only),
  `POST /api/view-as {id, back}` (start, or replace the account viewed: no nesting) and `POST /api/view-as/exit` are
  the real user's (`auth.VIEW_AS_API`) and always reachable while viewing. An admin may view as another admin: their
  view, still read-only. At every request the real user must still be an admin and the account viewed must still be
  able to sign in, else the mode ends there and `GET /api/me` says why once (`view_as.ended.*`). Signing out ends it.
  It survives a reload, navigation and a server restart (it is on the session, which is in `app.sqlite3`).
- **The control** (`static/viewas.js`): for an admin not viewing, a "View as…" search box in the header beside the
  Users button: a dropdown of every account (e-mail, role), filtered as one types, arrows to move, Enter to choose,
  Esc to close; while typing, page keys do nothing (keys.js ignores typing). Choosing loads the person's landing (the
  Recordings page). No name or address is ever put in an address: the account goes by id in the request's body.
- **While viewing**, the header shows what the person sees (their language, their name and role, their tabs, no Users
  button or Admin tab), under a striped banner that is the admin's, in the admin's language, on every page, never
  dismissed: "Viewing as <name> (<role>) · nothing is saved · their current state, not their screen live", the same
  search box (to view as someone else instead) and **Exit**, which returns to the admin's page from before the start.
  A frame round the window keeps the mode in sight while scrolling. There is no Exit key (every free letter is a page
  key); Exit is reached with Tab.
- **Every API answer says whom the session views** (`X-De2-Viewing`: an account id or `-`). A page drawn for someone
  else (another tab started, replaced or ended the mode, or it ended by itself) says "This page is out of date" with
  Reload at the top, at its next request (`api.js` → `viewas.js` `outOfDate`).
- **Honest limits** (also in the banner's tooltip): what is shown is the person's current state on the server, not
  their screen in real time. What this browser keeps (image size, folded panels, first-visit boxes, skeletons on or
  off) is the admin's browser's, not the person's. A person who never chose a language is shown in this browser's.
- **Record.** No log of admin actions exists (the accounts table keeps only who added an account); starting and
  ending are written to the server's own log (`de2.web.auth`, "view as: ...": who, whom, when), not to a store.

The person's states and events:

| Event | Admin, not viewing | Viewing as P |
|---|---|---|
| Choose a person in the box | Viewing as P, on P's landing (Recordings) | Viewing as the new person (no nesting); Exit still returns to the page before the first start |
| Navigate, reload | As always | Still viewing as P; every page drawn for P |
| Open a recording P may not open | Opens | "This recording does not exist", as for P |
| An admin page or the Users page | Opens | Refused or absent as for P (unless P is an admin) |
| A write key or button (an answer, undo, verdict, skip, not sure, rename, set aside, language, accounts, publish) | Saved | Refused in place: "You are viewing as P: nothing is saved. Exit to make changes."; the page stays as it was |
| A preview before a confirm | Shown | Shown, as P would see it; its confirm is refused |
| Exit | – | Admin again, on the page before the start |
| Sign out | Signed out | Signed out; the mode ends with the session |
| P removed or can no longer sign in | – | At the next request: the admin again; the page says it is out of date; after Reload "Viewing as another user has ended: that account was removed or can no longer sign in" |
| The admin is taken off `admin_emails` | Signed out (as before) | Signed out; the mode ends with the session |
| The session expires | Sign-in page | Sign-in page; the mode is gone with the session |
| A second tab of the same browser (one session) | Starting in one tab makes the other say "This page is out of date · Reload" at its next request | Exit or a new person in one tab: the same in the other |

The copy of the truth this adds is "viewing as" on the session row (`viewing_as`, `viewing_back`, `view_ended`):

| Reader / event | How it stays exact |
|---|---|
| Every request (the gate) | Read afresh from `app.sqlite3` with the session; the account viewed is read afresh too (role, language, recording), so a change of P's role, recording or language applies at once |
| P removed or unable to sign in; the real user no longer an admin | Checked by `resolve` at every request; the mode ends there (`view_ended` set, said once by `/api/me`) |
| Exit, a new start, sign-out, session expiry | Exit and start write the row; sign-out deletes it; an expired session is no session |
| A page's copy (what it was drawn for) | `X-De2-Viewing` on every API answer; a different value makes the page say it is out of date |
| A server restart | The row is in `app.sqlite3`: the mode survives, as the session does |
| Removing P's account | Deletes P's own sessions only; the admin's row keeps `viewing_as` until the next request ends it |

## Time spent

How long a person worked on a recording, for the admin (owner, 2026-12-08: the labelers are paid for their time).
`timespent.py` (the definition and the routes), `static/presence.js` (the page's signal), the Users page's section;
the design and its measurement: [REDESIGN 9](../../../docs/REDESIGN.md), the person and system tables there.

- **What counts.** A person's moments in a recording: their answers, undos, skips and not sure (already in the
  recording's statement log and `asked` rows), and the page's **activity signal**. Active time is the sum of the pauses
  between consecutive moments shorter than `config.ACTIVITY_IDLE_S` (5 minutes, measured on the mock labelers); a
  longer pause counts nothing. Two tabs or devices are one timeline. It is computed on each read, never kept.
- **What is recorded, and why** (the labelers are told in the guide). While a person uses a page (a key, a click,
  scrolling, moving the pointer, a slider), the page sends at most every 30 seconds per tab: the recording in its
  address and the page kind (people, person, suggested, log, guide, help, admin, recordings, users), stamped with the
  server's time. Nothing about what is on the page, no keys, no pointer positions. Only while the tab is visible; an
  open tab nobody uses sends nothing; polling and images prepared ahead never count. Stored in `app.sqlite3`
  (`user_activity`, one row per person and recording at most every 10 s), kept like the statement log.
- **What it cannot see.** Reading or looking without touching the page for longer than 5 minutes, work on paper or
  another screen, time offline. Days before the signal existed, or any day with answers and no signal, are marked
  "answers only, undercounts".
- **Recordings list, Users, and the Guide or Help outside a recording** are recorded without a recording and shown in
  a row of their own, never added to a recording. The Guide and Help inside a recording's tabs count for it. A
  recording still being prepared is hidden from labelers; a page of the recording waiting for its first prompt counts
  only while the person uses it.
- **Across a reset.** Resetting a recording to its pristine state replaces the state the answers are read from. The
  reset first copies the people's answer events into the recording (`resets/`), and the table counts them
  (`timespent.with_kept`): time and answer counts are the same after a reset
  ([operations](../../../docs/operations.md#resetting-a-recording-to-its-pristine-state)).
- **Who sees it.** Admins only: the Users page's **Time spent** (per person per recording: active time, per day, first
  and last activity, answers / undone / skipped, and how much of the time answers alone show), in the admin's own time
  zone, named. Labelers and managers see nothing; the signal is written for every signed-in role, never in `--dev`
  mode, never for a signed-out page, and never while an admin views the application as another user.

An activity timeline editor and clip player on the Person page are planned, not built
([labelling tools](../../../docs/activity.md#labelling-tools)).

## The shared tools

One component per level of the data model, used by every page (`static/tools/`). A person who has learned a tool on
one page knows it on all of them.

### The image

Every picture of a detection is the same component: the crop at the person's chosen size, a caption with camera number
and time, and a badge for any verdict in force.

- **One key away:** skeleton overlay (on by default, fading under the pointer so the picture stays visible), room view
  (where this person stands in 3D), magnifier, step earlier or later along its tracklet, enlarge.
- **Small images inside buttons** (a chain's tracklets, the people view's "Look at these first") are plain images
  without those controls, but they carry the same skeleton: on with K, fading under the pointer.
- **Verdict keys act on the image under the pointer**, wherever it is. If a split session is open on that image's
  tracklet, the verdict goes into the session.
- An image shown only for looking (inside a chain) has the viewing keys but no verdict keys, and says why.
- An image whose frame cannot be decoded says "image not available". The video reader that failed is dropped and
  the frame tried once more from the file opened afresh (a failed decode can leave a reader unusable: it once made
  every later image of that part of the video unavailable until a restart). Errors are never cached
  (`Cache-Control: no-store`), so the image is asked again when it is drawn again.

### Prepared before it is opened

An image the server has not made yet costs a video seek and decode (about 1–2 s on felix); a made one is a cache hit
(milliseconds). So wherever a page can tell what the person will most likely open next, it says so in a hint
(`static/prefetch.js` → `POST /api/r/{dataset}/prefetch`) and the server makes those images in the background
(`prefetch.py` → `images.Images.warm`) while the person is still reading. The page names the images at the sizes it
will show them, because only it knows the person's image size, screen density and whether the room view is on.

| When | What is prepared | Where |
|---|---|---|
| A person's tracklets are drawn (Person page, a prompt's viewer, People's "Closer") | the next four "Look at these first" tracklets from the one in focus, as opening each draws it (`V.revealImages`, the reveal and lane rules: its row and the rows on the screen with it, then the rows near it, then its track's folded lanes; first parts of all four before later parts), the other flagged rows, then the filmstrips of folded tracks, then the first rows of folded lanes | `viewer.js` `V.likely` |
| "Look at these first" arrives | the strips the split tool and "Over time" open with, for the first three | `viewer.js` `V.hintStrips` |
| "What is left" lists "may change person" questions | the split session strip of each | `person.js` |
| The gap panel shows a gap's suggestions | the next gap the way the person last moved: its suggestions read ahead (`remember` / `recall`, as a link's person data) and its card images | `identity.js` |
| A prompt is shown (Suggested) | the next prompt (`upcoming`): its images at the sizes it shows them, its person's first view and "Look at these first" list, a compare's card images | `work.js` `preload` |
| The pointer rests on a link to a person, or on "Closer" | the person's data (handed to the page, once, within 15 s, never across an answer) and the images of its first view | `tools/linkhints.js` |
| The pointer rests on an image | its enlarged image (and the magnifier's, when on) | `crop.js` |
| The room view is turned on (C) | the room view of every image on the page, in page order | `crop.js` |
| An image is stepped along its tracklet (, .) | the next three images that way | `detection.js` |
| A chain is shown | every link's images | `chainview.js` |

How the server keeps this from costing anyone (`prefetch.py` says it in full):

- A hint replaces the earlier hint of its scope (one area of one page, per signed-in person), the newest scope is
  served first, and leaving a page cancels its hints, so what is no longer likely is never made at the expense of
  what is.
- Three workers make the images, each taking a run of one camera close in time in frame order, on video readers of
  their own, and they stand back while four or more image requests are being answered.
- Nothing new is stored: the images land in the same memory and `cache/crops/` caches the pages read, under the same
  keys (detection, size, generation). A warm-up never opens a recording a page has not opened, and releasing a
  recording (the pipeline rebuilding it) drops its hints.
- `GET /api/r/{dataset}/prefetch` (admin) counts what was hinted, made and already there.

Measured on felix (scratch copy, 2026-12-07): the lane of a "Look at these first" tracklet opened 10 s after its
Person page loaded 20 images in 1–25 ms each, against 0.3–1.4 s before. The page's own first images took as long as
before (0.5–2.5 s, cold). A Person page opened from a link the pointer rested on for 3 s used the data read ahead, and
its first images came in at 2–3 ms.

Stepping through suspects with the review bar (felix 12-22 test copy, people nobody had opened, 2026-12-07): before,
the hint named only each suspect's own row and its lane up to it, and a person's whole list was cut at the 400-image
limit, so 80 % of a step's images were not hinted and 4–6 per step took 0.4–2.2 s. With the reveal rules: every
image of the next suspects was ready (8 s per suspect: 5–34 ms each; 3 s per suspect: every image shown 0.55–0.7 s
after the click, 3 of about 140 slower than 0.2 s). The ~0.5 s before the first image is the page redrawing, not
images.

### When the recording changes

What a page shows is a copy of the State, read when it was drawn. One event says the State moved, the change bus
(`kit.changed`): after this page's own answer or undo, and when the page sees a change made elsewhere (another person,
another tab, a machine job). While a recording's page is in view it asks `GET epoch` every 5 seconds and when the tab
comes back into view; a version this page did not make re-reads the page exactly as an answer here does.

- **Two phases.** First every part of the page re-reads what it shows (`kit.onChanged`, side by side). Then what floats
  over the page and is about it (`kit.afterChanged`): a viewer's edit bar, the People page's bar, the identity tool's
  "same person as", a split session, a whole-track split.
- **A pending edit follows the State.** Its targets are looked up in the fresh read: those no longer there leave the
  selection, and the People page's bar says so. Its preview is asked again for what is selected now; the person's
  choices (where they go, the picks under what stands against it, ticked groups) are kept. A split session whose
  tracklet changed says "This changed meanwhile" with Reload (the marks are kept when the tracklet is unchanged); one
  whose tracklet is unchanged previews again. A whole-track split on a changed track closes. An edit being saved is
  left alone: its own answer clears it. While it is being saved the bar keeps the selection's size and the sentence
  and says "Your answer is being saved"; nothing is derived from the selection (the page has already re-read) and no
  action can be started. A preview the server could not give is said in place with "Try again" (and "Try again with
  the suggested choices for the others" after a changed choice); the pending edit is kept
  ([REDESIGN 12.7, 15.2](../../../docs/REDESIGN.md)).
- **A preview is valid for one request at one State version** (`kit.stateVersion`). A newer version asks again, and
  the server checks a commit's accept list against the State as it is anyway (409 `edit.needs_accept` with the fresh
  preview).
- **Nothing open is thrown away.** The People page keeps a lane's open "Closer" viewer across a redraw and reads it
  again in place; the "Someone else" dialog reads its person again.
- A new floating element that holds a preview or a selection subscribes with `afterChanged`. It never keeps a copy the
  bus does not reach.
- **The version is `<opening>.<epoch>`.** Every opening of a recording's State has its own token (`State.opening`), so
  a State opened again - after a restart, after the pipeline rebuilt the recording, after a reset to the pristine
  state - is another version even when its counter is the same number. While a recording is rebuilt or reset its
  requests answer 409 `recording.preparing` (a toast); the quiet version check keeps what it has and re-reads the
  page once the recording is back ([REDESIGN 19.5](../../../docs/REDESIGN.md)).

### The viewer and the edit bar

An identity is shown as its few tracks; a track unfolds into lanes per camera; a lane into tracklet rows with images.
Selecting a track selects its tracklets. The tracklet tool is always multi-select: a click on a tracklet, a track, a lane
or a run of one-line rows (or W / E) adds it to the selection, or takes it out when all of it is already selected; nothing
else selected is dropped.

- `/r/{dataset}/people/{id}?split=<tracklet>&at=<detection>` opens the person with the split session on that
  tracklet (a chain's "Split this tracklet instead" opens it in a new window, so the answer in progress stays).
- A selection docks an **edit bar** with the actions for it: not this person, not a person, split, not sure. Choosing
  one makes it the pending edit and shows its preview line; Enter commits. "Not sure" with no prompt open records a
  note in the user's set-aside list for that person.
- "Not this person" shows, above the chooser, the person's card images it is said against ("Not Person 51 as shown
  here:"; [a move's statement](../README.md#what-a-person-can-say-and-the-one-edit-path)); the preview waits for them.
  The edit bar stays under the last row the person selected themself: rows a suggestion ticks elsewhere in the list
  (look-alikes) never carry it out of view.
- **A join's same-time warning** (`tools/preview.js`, every preview that joins two people: the Person page's "Same
  person as…" and its gap and fragment joins, the People page's bar, a Suggested compare's "Same", the edit bar, the split
  session and the whole-track split) names each pair of tracklets that causes it: the two images at one shared instant
  side by side, the camera, the time and which person each tracklet is in. Its main button is **"Take that tracklet out
  and join"** (Enter): the next preview is of one answer, "Not this person" for that tracklet (left unassigned) and the
  join, and lists both; "Don't take anything out" goes back. When it is not clear which tracklet is the mistake, a
  button per person ("Take out the one in Persona 13 and join") and neither is the main one. **"Same person anyway"**
  stays, as a secondary button. The choice is kept with the pending edit and sent through `preview.asked` with every
  preview and the commit; it belongs to the request it was offered for (another selection or other marks drop it).
- **Enter never confirms over a warning** (`preview.enterOf`, `previewButtons`, `enterBinding`: the one rule for every
  preview, from every way in above and the Suggested compare's Done, its same-time "Same" and the review bar). The
  override of any warning (a same-time conflict, other measured geometry, "they look different", all the one accept
  `geometry`) is never on Enter, never the primary button and shows no Enter hint; it stays a button the person clicks.
  Enter does: the clear take-out when one is offered; else, while a pick is missing, that sentence; else, under a
  warning, it says in place "Enter does not confirm over a warning. If you are sure, click “Same person anyway”" (the
  button's own label) and does nothing else; with no warning, the commit.
- "Not this person" asks **where they go** with the one **person chooser**: suggested people first with thumbnails, a
  new person, or "I don't know yet".
- **The person chooser** (`tools/chooser.js`) is the same everywhere a person is picked: "Same person as…", "Where
  does it go?", "Who is B?" in a split session, the whole-track split, the People page's "belongs to", and the "Where do
  these go?" card. While it is open it stays the same chooser when what is around it is drawn again (a preview, images
  or a suggestion arriving, the change bus): the search text, the focus, the lists already loaded and the order of the
  cards stay. A pick or a cancel closes it; the next opening starts with an empty search box and asks afresh. A search
  answer that arrives after the box has changed is dropped.
- **Its cards are drawn once, and a drawn card never moves.** Each opening asks for the machine's suggestions (`GET
  edit/suggest`) and the people seen around that time (`GET edit/people`) together, and shows "Thinking…" in a card row
  reserved from the start until both are known or 1 s has passed (`chooser.js` `SUGGEST_WAIT_MS`, a page wait like the
  others in the page modules, not a data threshold); then it draws them in one go, suggestions first. After that:

  | What happens | What the person sees |
  |---|---|
  | Both arrive within 1 s (pool or suggestions first) | One drawing, suggestions first, then the people seen then |
  | 1 s passes first | What is known is drawn; what arrives later goes after the drawn cards (into a free card place, else first behind "Show more"), and "N likely" counts late suggestions. A drawn card that turns out to be a suggestion gets its mark and reason in place |
  | Either request fails | It counts as known with nothing in it; the other's list is drawn (both failed: "Nobody matches.") |
  | A search is typed meanwhile | Its answer is shown (0.2 s after the last key); an emptied box shows the list again, held or drawn |
  | A digit or + is pressed while held | "The list is still coming: one moment." |
  | The chooser is closed meanwhile | Nothing more is drawn; the next opening asks afresh |
  | A quick filter (same time, this camera) | The person's own act: the list is ranked afresh |
- "Not this person" keeps a slot of one image's height for the person's card images above the chooser from the start
  ("(their images are coming)", or "(no images of them to show)"), so their arrival never pushes the chooser down.
- **One-line folds.** While a pre-selection is shown, every other track, lane and tracklet row is one 28 px line (time
  range, camera, count, a fold icon).
- **Look at these first** lists the tracklets that agree least with the rest of the person by appearance (`GET
  edit/agreement`). A click on one reveals and selects it and opens a small **review bar** (`tools/reviewnav.js`),
  sticky at the top right of the tracklet column: "Suspect k of n", previous / next, and "Looks right: it is <name>".
  Looks right is the purity answer "They are all <name>" for that one tracklet: its images on screen are linked to the
  person's summary images (the identity panel's), the other flagged tracklets stay open, and anything that stands
  against it (measured apart, a statement) is shown in the bar for the usual choice first. A flagged tracklet held in
  the person by a human `same` statement is no longer listed (undo lists it again). The bar never blocks the page: any
  other tool still acts on any tracklet, and a flagged one moved out or split leaves the list. It closes with ×, when
  no flagged tracklet is left, or with the page.
- Thumbnails for a person or tracklet are chosen for clarity and for being typical of it, not the first frame.
- A person who changed clothes (two to four looks; more than three only when a person confirmed them, ✓) is shown with a row of images per look, each saying when it was
  worn ("Look 1 until 21:57 · Look 2 from 26:26"): on the People lanes, the Person page, and the Suggested page's reference card and
  person candidates (two images per look there, so the pinned card stays one row high). Smaller cards (the person
  chooser) show the looks' images in turn, so two images already show both outfits.

### The split session

One session per tracklet, the same from every way in: the Split action, a change prompt, "split it first", the done box,
"someone else" on a long tracklet, or an image verdict whose neighbours look the same. It opens inline in the viewer's
edit bar, never as a dialog over a task, and never two at once. Opening it scrolls only as far as needed to show the
panel's head, never past the tracklet's own row. A change prompt shows its tracklet whole and the rest of the person
one line, as a pre-selection does ([one-line folds](../../../docs/REDESIGN.md)).

- A strip of images in one row that scrolls sideways: 12 spread over what it shows, with "🔍 N between" between two
  of them to look closer. A fold never hides fewer than `STRIP_FOLD_MIN` (10) images: a smaller gap is shown whole,
  so a short stretch is simply all its images (`GET edit/strip` with `folds`). Zooming between two images, or out to
  the whole tracklet, never changes the strip's height.
- Opened from a prompt that points at a place ("Look around 6:22.1"), the strip shows the 49 images around it with
  that image in the middle, ringed and labelled "Asked about here". The label is a pointer for the eye only: it
  marks nothing and nothing about it is saved. It stays among the images when the person zooms out.
- It always has parts, starting with one whole part whose person is not said yet ("who? (not said yet)"). With no cut
  that part says nothing: "one person all the way" and verdict paints work on it as they are.
- No label is pre-chosen. Each part shows the server's suggestion for it (stays this person, another person, or
  nobody known), with its why, as a one-click "Suggested: …" button; the suggestion is never applied by itself. While
  a cut exists and a part's person is not said, the preview is not asked for, the confirm button is off and says why,
  and Enter says the same. Any change to the session takes back what Enter would confirm until the new preview is
  shown.
- The **whole-track split** (the edit bar on a whole track) follows the same rule: "From this moment on it is: who?
  (not said yet)" until the person picks a person, a new person or "I don't know yet" in the chooser (suggested people
  first); until then no preview, the confirm button says why, and Enter says it too.
- **"Starts here"** on an image begins a new part. Each part is painted as a person (A, B, …): this person, another
  person or a new one. The first image shows "tracklet starts here".
- **A verdict key** paints a stretch with that verdict. Painting a person cuts and assigns; painting a verdict does not
  cut. The "after" bars show one lane with a hatched gap.
- **"Someone else"** on an image is a mark in the session.
- No assumption about which part keeps the original person: the person says who each part is.
- One confirm is ONE answer with one undo. Cancelling a touched session asks first, and so does every act on Suggested
  that replaces the prompt (Skip, Not sure, Next question: the Suggested row above).
- Leaving the page with a touched session (or a "not this person" with a destination chosen) asks first. A session or
  edit bar no longer on the page holds nothing and asks nothing. The person's viewer that "Someone else" opens in a
  dialog asks before it closes over an unsaved edit, and lets the edit go when it closes.

### Suggested selections

Three features share one behaviour:
- a pre-selected set tagged "suggested", and a listed set shown unticked;
- one reason line, with caps stated in words;
- "Untick all";
- the ordinary preview, counting exactly what is selected, and one confirm.

Nothing happens to what stays unticked. The selection or verdict shows at once; the suggestion arrives after.

- **Neighbours check.** A verdict on one image asks whether its neighbours look the same. If so, the split session
  opens with the stretch marked and painted. The stretch extends as far as the neighbours keep looking the same, with
  no fixed time window. Over 300 images it is offered ("Paint all N"), never pre-selected. For "not a person",
  standing still is never the signal.
- **Look-alikes.** Selecting one tracklet with "Not this person" pre-ticks that person's tracklets that look like it.
  At most 30 tracklets and 5,000 detections are ticked, and never more than half the person. The rest are listed
  unticked by camera lane, with an explicit "Tick all N (M detections)". After the move: "Look at the remaining N".
- **Purity hints.** A prompt opens the person view with the suspects pre-selected. "They are all <name>" records a
  statement, covers only the selected suspects, and says how many.
- **Did <name> change clothes?** A person whose appearance changes in time in a way the machine does not use on its
  own (a short look, a few tracklets on the wrong side) is asked: one row per look with when it was worn and its
  images, the person's viewer below. Yes (Y) and No (X) answer for every change shown; when only some changes are
  new clothes (the others the same clothes in other light), each look after the first has "New clothes" / "Same
  clothes as Look n": a mark previews the answer at once, Enter records it, an unmarked change stays asked. A look that is someone else has
  a "Someone else" button, which selects its tracklets below and opens Not this person at once. A confirmed change
  is marked ✓ on the person's cards.

**Suggested groups (Unassigned).** Unassigned people are offered as groups built from short tracker chains (gaps up to
2 s), each with a strength band and a crowding warning. Accepting a group records one statement per member, planned
together, so one wrong member gives way alone. Groups in crowded scenes (a row of bicycles) do mix people: the warning
is real, and such a group should be checked member by member.

### The chain view

A chain asks which earlier answer is wrong, so every link must be judgeable and every tracklet inspectable.

- The chain is drawn as a loop closed on the first tracklet; long chains collapse the middle.
- **Every link on one line**, with its own choice: "This one is wrong" on a person's answer; "gives way by default" or
  "stays" on a machine link.
- **An earlier answer given about images the edit flags out is not in the chain.** It no longer speaks for that
  tracklet ([REDESIGN 12.12](../../../docs/REDESIGN.md)); the preview says so in a note (`edit.note.silent`) and asks
  nothing.
- **A link marked wrong is part of the pending edit.** It is kept with the edit and sent through `preview.asked` with
  every preview and the commit, from every tool that draws a preview (no tool adds it to its request itself). So the
  next preview is of the edit with that answer giving way: it stops blocking, or shows the chain that is left.
- **Opening a link shows what it was based on.**
  - A person's answer: who, when, where it was given, and the images they saw.
  - A machine link: the rule in words, a strength (strong, medium, weak; never a score), and the rule's anchor images.
    The import rules of the two imported recordings are named "earlier engine".
- **Each tracklet** opens as a strip inside the chain. "Find it in the list" jumps to it, with a button back to the
  unsaved answer.
- **One box per earlier answer.** When an edit meets a statement of an earlier answer directly and that same answer is
  also a link of a chain, the statement is drawn inside the chain's box ("In the same answer, … said …", it gives way
  with the edit), never as a second box; the box is titled by that answer (who, when). Every statement item lists
  first the images it saw that lie in what the edit changes, outlined (`here`, `edits._touched_tracklets`).

### Recent answers

A column at the side, never over the work: the last 8 answers of this person on this recording, one sentence each, with
Undo beside each; Z undoes the newest one still in force, and only where this panel is on the page (Suggested, People,
Person, Log), so what Z undoes is always listed in front of the person. An answer that cannot be undone now says why. The follow-up "Where do these go?" sits in the flow of
the page, under the edit it belongs to; while it is computed it says which stage it is on and for how long, not just
"Thinking…".

### What the server is working on

`activity.js`: a strip at the bottom says what the server is doing for the recording (`GET /api/r/{dataset}/activity`,
`de2/activity.py`), in one of two states:
- **Waiting for the server**: a request of the page to the recording has been out for 1.5 s. Each task with its progress
  and time, how many requests wait, and "No progress for N s. This may be stuck" after a minute without movement.
- **The server is still working on your change**: the follow-up and re-check of an answer this page made (Commit or
  Undo) has been running for 1.5 s. The board names the answer each follow-up belongs to, from the commit until the
  job ends, including while it is queued behind earlier answers. Only that work is shown, never other background work,
  and also while the page's requests wait behind it (then with what else the server is on and how many requests wait).
  The stage is left out while the "Where do these go?" card showing it is on screen.

The strip is one episode. Its counter runs from when it appeared. Once it is up, any request of the page keeps it up,
and it goes 2 s after the last request is back and the page's own change is finished. It does not blink in the
gaps between a series of re-reads or between polls queued behind the State's lock.

### Camera rows and floor plan

On the Person page, under the Tracks row of the timeline, each camera has a row over the same time axis
(`tools/sight.js`, server `de2/sight.py`, `GET edit/sight?identity=&have=`; [the design](../../../docs/REDESIGN.md)
12.5.1):

| Colour | Means |
|---|---|
| Seen | One of the person's detections at that instant is in this camera |
| Outside its view | Not seen, and the person's place is outside the camera's frame or beyond where it sees the floor at that bearing (a wall). Someone or something passing in front is not "outside" |
| In view, not seen | Not seen, and the place is inside the camera's view |
| Unknown (thin) | No 3D position at that instant (seen by one camera only, or no calibration) |

- A slider over the rows and the cursor line move together; a press or drag on any row moves them too. Arrow keys step
  one instant (Shift: 1 s, Page Up / Down: 10 s) while the slider has the focus.
- Below the rows: a floor plan of the recording, north up, shaded where people stood, with each camera's mark. At the
  slider's time a dot shows where the person is (hollow: the nearest measured place within 1 s) and a line runs from
  each camera that sees them. The dot and lines follow the slider in the next frame without asking the server.
- Hovering a row or a camera mark shows the area that camera sees.
- **The gap panel** ("What might be missing?", from the button, a gap on the Tracks row, or a gap under "What is left")
  lists the unassigned people seen in one gap of the person, best fit first. Its head says "Gap i of n · 1:04–1:39
  (35 s)" between previous and next (Shift+N / N). It opens at the longest gap inside the person's time and moves in
  time order; after an answer or a change elsewhere it stays on the gap it was on, or the nearest one after it when
  that gap is gone. The rules and states: `tools/gaps.js`, [REDESIGN 12.10](../../../docs/REDESIGN.md).
- **The look-alike panel** ("Look-alike pieces" beside "What might be missing?"; `tools/identity.js`, server
  `GET edit/person/{id}/lookalikes`, [de2 README](../README.md#what-a-person-can-say-and-the-one-edit-path)) lists
  the small unassigned pieces that look like this person's tracklets, on full, unoccluded views, as
  fragment cards, all ticked. The panel says what it does, when to use it (after the person's tracklets are checked;
  not on a person that may be two people or changes clothes) and that Undo takes it all back. "Add N pieces (M
  detections) to <name>" commits the ticked ones as one answer (`identity.lookalikes`). With too few clear views of
  the person it says so. The list is read again after every save or undo.
- The rows are asked for again after every save or undo, keeping the slider's time; a reply with the same content is a
  short "same". A labeler sees the same rows.

**The 3D row** (`tools/sight.js`, rules in `tools/qrow.js`, server `de2/quality.py`, `GET edit/quality?identity=&have=`;
[REDESIGN 12.5.3](../../../docs/REDESIGN.md)) sits between the Tracks row and the camera rows, set apart from
both by a space, with its own legend right under it (the camera rows' legend, under them, holds only the camera states).
It says how well the cameras agree at each moment, never whether the person is right:

| Colour | Means | What to do |
|---|---|---|
| Green | The cameras agree | Nothing to look at here |
| Pale yellow | Only 2 cameras: a third camera has the place in view and no detection of the person | Click: "What might be missing here?" |
| Magenta | One camera doesn't match: that camera's tracklet does not match the others (also magenta on its camera row) | Click: the tracklet is selected; open it |
| Red, hatched | The cameras don't meet: two cameras, no 3D | Look at both tracklets |
| Thin grey | One camera only: no 3D | Click: "What might be missing here?" |

- A camera row's faint magenta is "seen, not used here": a brief mismatch of a tracklet that otherwise matches; the
  export already leaves it out. Never listed.
- While the server works the row out it says "Working out the 3D row… k of n moments"; after a change the old row is
  faded until the new one arrives.
- A click on a stretch that is not green moves the slider there and filters the tracklet list to it (the chip says so;
  "Show all ✕" ends it). "Only the tracklets at the slider's time (0:30)", in the tracklet list's header while the filter is
  off, makes the list follow the slider. "Look at
  these first" turns the filter off and says so. A selected tracklet outside the filter stays listed and marked.
- The gap panel opened from a too-few-cameras stretch also lists other people's tracklets measured at the person's
  place, each with "Take it from <holder>", which shows the usual preview (what changes, what it opposes) first.
- "What is left" lists "Where a camera doesn't match": one line per camera, its stretches as small time buttons in time
  order (the tracklet in the tooltip; an opened one is marked while the page is open). This page only; no totals.

### Keys

One key map with one listener (`tools/keys.js`, `tools/keyroute.js`). Keys are routed by the image under the pointer and
by the open tool, never by keyboard focus. Scope order: unsaved-edit question, person chooser, image under the pointer,
chain view, split session, edit bar, prompt, viewer, page.

| Keys | Where | Does |
|---|---|---|
| F P M B U O | Image under the pointer | Fine · not a person · two people · bad pose · unusable · someone else |
| V · , . | Image | Its menu · step along its tracklet |
| K C L | Anywhere | Skeleton · room view · magnifier |
| 1–8, 9, 0, + | Person chooser | A card · a new person · I don't know yet · more |
| Enter / D | Unsaved-edit question | Keep it / discard it |
| 1–9, Shift+P/M/U, 5 | Split session | Paint a part · verdict paints · one person all the way |
| 1 2 3 4 | Edit bar | Not this person · not a person · split · not sure |
| Y | Prompt | Its "nothing wrong here" answer |
| X, Q, Shift+X, 1–8 | Compare | Not the same · not sure · none of the others · choose a card |
| N | Prompt | Skip |
| Arrows, Space, A W E T I | Viewer | Move · select · all · track · lane · over time · more |
| S, G, Shift+G | Chain view | Next link · open it · this one is wrong |
| N / Shift+N | Person page, the gap panel open | Next / previous gap |
| I / N | Publish list, row under the pointer | Export this person / do not export |
| Enter · Esc | Open tool | Its primary action (never the override of a warning) · back one level |
| Z (also Ctrl+Z, routed as Z) | Where Recent answers is on the page | Undo the newest answer; anywhere else it says where answers are undone |
| ? | Anywhere | The key sheet |

- Focus left by a mouse click, a redraw or a closing dialog never captures Enter or Space. Only a control reached with
  Tab is pressed by them.
- An unavailable action says why in place when its key is pressed; it never does nothing.
- The "?" sheet lists only keys that work where the person is now.
- The same key does the same thing on Suggested and Person.
- A focused slider (the Person page's time slider) steps with its own arrow, Home / End and Page keys.

### Errors and language

- Every failure says which kind it is:
  - the server refused (its own sentence);
  - the server crashed ("your answer was NOT saved");
  - the server could not be reached ("not known whether saved");
  - the page itself failed (never "the server").

  After a saved answer, a page failure says "Your answer was saved", with a Reload button.
- The server returns an error code and values, never English prose (`errors.py`). Every user-visible string exists in
  English and Spanish (`static/i18n.json`).
- Pop-ups are the application's own, not the browser's.
- Unhandled server errors and reported browser errors go to one log file with request, stack, recording and prompt
  ([operations](../../../docs/operations.md#error-log)).

## Files

| File | Purpose |
|---|---|
| `app.py`, `auth.py`, `errors.py`, `images.py` | The application and routes; sign-in, accounts, roles, assignment, viewing as someone; the error format; crops and frames from the shared video |
| `static/viewas.js` | Viewing as someone: the header's search box, the banner, Exit, "This page is out of date" |
| `static/tools/totop.js` | "Back to top": a button at the top centre while the person scrolls up a long page; gone 4 s after the scrolling stops |
| `prefetch.py`, `static/prefetch.js`, `static/tools/linkhints.js` | Images (and a person's data) prepared before they are opened |
| `timespent.py`, `static/presence.js` | Time spent: the definition, the admin's table, the page's activity signal |
| `api_state.py`, `api_edit.py`, `api_admin.py`, `api_publish.py` | Reads (People, Log, the State's version); the edit path and prompts; reconcile, recalibration, same-time; done and publishing |
| `static/pages/*.js` | One module per page (`publish.js` is the Admin → Publish section) |
| `static/tools/*.js` | The shared tools, key map and preview |
| `static/tools/sight.js` | The Person page's 3D row, camera rows, time slider and floor plan |
| `static/tools/qrow.js` | The rules of the 3D row's clicks and the tracklet list's time filter (no DOM; tested in node) |
| `static/i18n.json` | Every string, English and Spanish |
| `guide.py`, `static/pages/guide.js` | The Guide page: reading `<data root>/_guide`, the Markdown renderer, the image route, `guide-publish`'s copy. The guide's text is in `docs/labeler_guide/`, never in `static/` |

## Known issues

- Viewing as someone: the banner, the frame and the search box have not been looked at on screen yet (built
  2026-12-08 from tests only). Starting the mode loses an unsaved edit of the admin's own only after the page's
  unsaved-edit question.

- "Not a person" stretches can over-reach onto a seated real person.
- The "Where do these go?" card does not offer taking a tracklet out first: a placement that meets a same-time
  conflict is refused there with the warning's sentence, and the person opens the person to answer it.
- When an earlier answer saw other images of a tracklet, "Both may be right: split it first" is the primary button but
  Enter presses "Proceed: my new answer replaces it" (the Enter rule covers warnings only, not earlier answers).
- A take-out chosen in a pending edit whose tracklets then change elsewhere is refused as stale; the person cancels and
  asks again.
- Splitting several tracklets of one lane together was removed with the single split session; whole-track split
  remains.
- The Publish button does not say beside it why it is disabled (roadmap).
- Time spent's 5-minute pause limit (`config.ACTIVITY_IDLE_S`) was measured on mock labelers who were agents, not
  people (no pause between 5 and 30 min, so the data cannot argue for more): re-measure on the labelers' first week
  with the page signal.
- The person chooser's 1 s wait (`SUGGEST_WAIT_MS`) is the owner's figure, not measured: how long `GET edit/suggest`
  takes on felix and golden is still to be measured. The reserved card row is one row high: a narrow chooser whose
  first cards wrap onto a second row still moves what is below it.
</content>
