// The routing decision of THE key map (keys.js), with no DOM of its own so that it can be checked on its own (node:
// tests_de2/test_keys_route.py). keys.js gathers what the page looks like at the moment of a key press (the layers,
// the element under the pointer, an open dialog, the focused element and HOW it got the focus) and acts on the answer.
//
// The rules (docs/REDESIGN.md 12.7, rule 4):
// * Keys are routed by the image under the pointer and by the tool that is open, never by which element has the focus.
//   Scopes are served in SCOPES order; within a scope the layer whose element holds the pointer first, then the one
//   holding the focus, then the one used last. The first binding that takes the key (run() !== false) ends it.
// * Enter / Space on a control (a button, a link, a summary, a checkbox...): a control the person reached BY KEYBOARD
//   (Tab, Shift+Tab, or a tool's own arrow keys) is pressed by the browser, as everywhere on the web - no scope sees the
//   key. A control that has the focus only because it was clicked (or because a redraw put the focus back) does NOT
//   capture Enter / Space: the scopes get the key as if nothing had the focus, and the browser does not press the
//   control again, even when no scope takes the key. So after a mouse click Enter is always "the scope's Enter".
// * The keys a focused slider steps with (the arrows, Home, End, Page Up / Down, with or without Shift) are the
//   slider's, however it got the focus: no scope sees them (a slider's arrows are what the person is using it for; a
//   click on a slider's thumb is how most people start).
// * A binding whose action is unavailable right now says why instead of doing nothing: why(e) -> a sentence (or
//   {text, at}) ends the key with that explanation, shown in place by keys.js. Bindings without why() that return
//   false leave the key to the next binding / scope.
// * on(): whether a binding applies at all on this page right now (a key that does nothing here is neither routed nor
//   listed in the "?" sheet). A layer's keys may be a function (a view whose keys change with what it shows).
// * Ctrl+Z (Cmd+Z) is Z: the same key, routed the same way through the same scopes (undo has one entry point: where Z
//   is unavailable Ctrl+Z says the same why; in a text field both are the field's). Every other key with Ctrl, Cmd or
//   Alt is the browser's: the key map does not route it (routed(e) false).
export const undoChord = (e) => (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && (e.key || '').toLowerCase() === 'z';
export const routed = (e) => !(e.ctrlKey || e.metaKey || e.altKey) || undoChord(e);
export const SCOPES =['question', 'chooser', 'image', 'chain', 'session', 'bar', 'prompt', 'viewer', 'page', 'global'];

export const keyName = (e) => (e.key && e.key.length === 1 ? e.key.toUpperCase() : e.key);

export function matches(b, e) {
  const k = keyName(e);
  return b.keys.some((x) => {
    const shift = x.startsWith('Shift+');
    const base = shift ? x.slice(6) : x;
    if (base.length === 1 && /[A-Z]/.test(base)) return k === base && Boolean(e.shiftKey) === shift;
    return k === base.toUpperCase() || e.key === base;
  });
}

export const bindingsOf = (L) => (typeof L.keys === 'function' ? L.keys() : L.keys) || [];
export const applies = (b) => !b.on || Boolean(b.on());

// Enter / Space: what a focused control would do with them natively
const ACTIVATING = ['Enter', ' ', 'Spacebar'];
export const activating = (e) => ACTIVATING.includes(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey;
const CONTROL = 'button, a[href], summary, [role="button"], [role="link"], input[type="checkbox"], input[type="radio"], '
  + 'input[type="button"], input[type="submit"], input[type="reset"]';
export function control(target) {
  if (!target || !target.closest) return null;
  return target.closest(CONTROL);
}
const STEPPING = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'];
export const stepping = (e) => STEPPING.includes(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey;
export function slider(target) {
  if (!target || !target.closest) return null;
  return target.closest('input[type="range"], [role="slider"]');
}

function rank(L, pointer, target) {
  const el = L.el;
  if (!el) return 0;
  if (pointer && el.contains(pointer)) return 3;
  if (target && !target.isBody && el.contains(target)) return 2;
  return 1;
}

// env: {layers: [layer], image: [binding] (the image keys), globals: [binding], pointer, target (the focused element),
// dialog (an open dialog other than an enlarged image), helpOpen, inInput (typing into a text field), live(L),
// keyboardFocus: whether the focused control got its focus by keyboard}.
// -> {kind: 'ran' | 'explain' | 'native' | 'swallow' | 'none', binding, layer, scope, why}
export function route(e, env) {
  if (!routed(e)) return { kind: 'none' };
  const ctl = activating(e) ? control(env.target) : null;
  if (ctl && env.keyboardFocus) return { kind: 'native' };
  if (stepping(e) && slider(env.target)) return { kind: 'native' };
  const live = env.live || (() => true);
  const tryBinding = (b, L, scope) => {
    if (!matches(b, e) || !applies(b)) return null;
    if (env.inInput && !b.inInput) return null;
    const why = b.why ? b.why(e) : null;
    if (why) return { kind: 'explain', binding: b, layer: L, scope, why };
    if (b.run(e) !== false) return { kind: 'ran', binding: b, layer: L, scope };
    return null;
  };
  for (const scope of SCOPES) {
    if (scope === 'image') {
      if (env.inInput || env.dialog || env.helpOpen) continue;
      for (const b of env.image || []) { const r = tryBinding(b, null, scope); if (r) return r; }
      continue;
    }
    if (scope === 'global') {
      if (env.inInput || env.dialog) break;
      for (const b of env.globals || []) { const r = tryBinding(b, null, scope); if (r) return r; }
      break;
    }
    const cands = (env.layers || []).filter((L) => L.scope === scope && live(L) && (!env.dialog || (L.el && env.dialog.contains(L.el))))
      .sort((a, b) => rank(b, env.pointer, env.target) - rank(a, env.pointer, env.target) || b.used - a.used);
    for (const L of cands) {
      for (const b of bindingsOf(L)) { const r = tryBinding(b, L, scope); if (r) return r; }
    }
  }
  // nobody took Enter / Space: a control focused by a click is not pressed again
  return ctl ? { kind: 'swallow' } : { kind: 'none' };
}

// The "?" sheet: per scope, the keys that work NOW - live layers, bindings that apply, labelled; a key a higher scope's
// live binding takes is not listed again below it (it would never arrive there). The image keys depend on the pointer:
// listed, but they shadow nothing.
export function sheet(env) {
  const live = env.live || (() => true);
  const groups = new Map(); // scope -> Map(label -> Set(keys))
  const taken = new Set();
  const add = (scope, b) => {
    if (!applies(b)) return;
    const keys = b.keys.filter((k) => !taken.has(k));
    if (scope !== 'image') for (const k of b.keys) taken.add(k);
    if (!b.label || b.show === false || !keys.length) return;
    if (!groups.has(scope)) groups.set(scope, new Map());
    const g = groups.get(scope);
    if (!g.has(b.label)) g.set(b.label, new Set());
    for (const k of keys) g.get(b.label).add(k);
  };
  for (const scope of SCOPES) {
    if (scope === 'image') { for (const b of env.image || []) add(scope, b); continue; }
    if (scope === 'global') { for (const b of env.globals || []) add(scope, b); continue; }
    for (const L of (env.layers || []).filter((x) => x.scope === scope && live(x))) for (const b of bindingsOf(L)) add(scope, b);
  }
  return SCOPES.filter((s) => groups.has(s)).map((s) => ({ scope: s, rows: [...groups.get(s).entries()].map(([label, keys]) => ({ label, keys: [...keys] })) }));
}
