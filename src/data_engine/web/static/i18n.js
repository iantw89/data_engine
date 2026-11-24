// Words of the pages a labeler or a validator sees, in English and Spanish. The admin's pages (the engine's
// dashboard, users) are English only. t('key', {n: 3}) fills {n}; a key missing in Spanish falls back to English.
// The Spanish is a first draft by the developer: a Spanish-speaking validator is expected to correct it.

export const LANGUAGES = { en: 'English', es: 'Español' };

const EN = {
  'inc.title': 'Suspected inconsistencies', 'inc.open': 'Look',
  'inc.homeText': 'Answers that cannot all be right, and things that look wrong. Suspicions, not facts: look and say what you see.',
  'menu.help': 'How to', 'board.link': 'Open', 'board.title': 'People', 'board.open': 'click a row to open the person',
  'board.undecided': 'pairs left undecided', 'board.aside': 'tasks set aside', 'board.asideTitle': 'Set aside', 'board.asideSub': 'tasks that were skipped, for the final check',
  'board.asideNone': 'Nothing was set aside.', 'board.by': 'By', 'board.when': 'When', 'board.answer': 'Answer it',
  'review.title': 'Person: track {n}', 'review.summary': '{tracks} tracks, {views} clear views', 'review.built': 'finished',
  'review.how': 'Every track joined into this person, in time order. If a track is not this person, press "Not this person" on it; if a single image is not this person, press the X on it. Then press Record. What you leave alone says nothing.',
  'review.howRead': 'Every track joined into this person, in time order.',
  'review.views': '{n} clear views', 'review.trackOut': 'Not this person', 'review.cropOut': 'This image is not this person',
  'review.hint': 'Nothing is marked.', 'review.marked': '{tracks} tracks and {crops} images marked as not this person.', 'review.record': 'Record',
  'review.recorded': 'Recorded', 'review.readOnly': 'You can look; marks are made by whoever is working on this recording now.',
  'review.pending': 'Marks waiting for the computer', 'review.pendingTracks': 'tracks taken out: {list}', 'review.pendingCrops': '{n} images marked', 'review.undo': 'Take back',
  'menu.signOut': 'Sign out', 'menu.language': 'Language', 'menu.myWork': 'My work', 'menu.datasets': 'Datasets', 'menu.users': 'Users',
  'login.title': 'Sign in', 'login.name': 'Name', 'login.password': 'Password', 'login.button': 'Sign in',
  'login.help': 'Accounts are created by the project admin. If you cannot sign in, ask them.',
  'home.title': 'My work',
  'home.none': 'No recording is assigned to you yet.', 'home.noneText': 'When one is, it appears here with what to do. Nothing else is needed from you now.',
  'home.others': 'Your other recordings',
  'stage.setup': 'being prepared', 'stage.people': 'building people', 'stage.engine': 'waiting for the computer', 'stage.questions': 'questions',
  'stage.check': 'final check', 'stage.handover': 'checked', 'stage.published': 'done',
  'now.build': 'Next: build people',
  'now.buildText': '{n} people or pieces are left to go through. For each one you pick the tracks that show the same person.',
  'now.buildText1': '1 person or piece is left to go through. You pick the tracks that show the same person.',
  'now.questions': 'Next: answer {n} open questions', 'now.questions1': 'Next: answer 1 open question',
  'now.questionsText': 'Each one shows a few images and asks one thing. "Unsure" is always a valid answer.',
  'now.finishPeople': 'Everybody has been gone through',
  'now.finishPeopleText': 'If nothing is left that you can decide, finish this step. The computer then works on the recording; it comes back to you if questions follow.',
  'now.undecided': '{n} pairs of a person and a track were left undecided. You can go through them again first, or finish.',
  'now.finishQuestions': 'All questions are answered', 'now.finishQuestionsText': 'Finish this step. The recording goes on to the computer and then to the final check.',
  'now.engine': 'The computer is working on this recording', 'now.engineText': 'It is using your answers. Nothing is needed from you; it comes back here if questions follow.',
  'now.engineOther': 'Your answers are in. This recording waits for the computer and for you to finish the one in hand.',
  'now.check': 'This recording is at the final check', 'now.checkText': 'Somebody else is checking it. You can still look at the people below.',
  'now.checkMine': 'Final check', 'now.checkMineText': 'Look through the people and the open questions. When you find nothing more, hand the recording over.',
  'now.handover': 'Checked', 'now.handoverText': 'This recording is with the project admin now.',
  'btn.build': 'Build people', 'btn.questions': 'Answer {n} questions', 'btn.questions1': 'Answer 1 question', 'btn.again': 'Undecided again ({n})',
  'btn.finish': 'I have finished this step', 'btn.finishCheck': 'Check finished: hand over', 'btn.start': 'Start', 'btn.goAgain': 'Go through again',
  'finish.confirm': 'Finish this step? You cannot change your answers on this recording afterwards.',
  'finish.stillOpen': 'Something is still open on this recording.',
  'tile.done': 'of the clear views are in a finished person', 'tile.people': 'main people finished', 'tile.pieces': 'pieces left over',
  'tile.question': 'question open', 'tile.questions': 'questions open', 'tile.waiting': 'answers waiting for the computer',
  'section.people': 'People', 'section.peopleSub': 'who is tracked when, as built so far', 'section.tasks': 'Open tasks',
  'tasks.task': 'Task', 'tasks.open': 'Open', 'tasks.nothing': 'Nothing is open.', 'tasks.done': 'done', 'tasks.undecided': '{n} undecided',
  'tasks.buildFirst': 'Pick the tracks that show the same person, one person at a time.',
  'tasks.buildAgain': 'Everybody has been gone through once. {n} pairs of a person and a track were left undecided and can be gone through again.',
  'tasks.buildDone': 'Everybody has been gone through.',
  'people.none': 'The people of this recording are not available yet.',
  'chart.done': '{pct} done', 'chart.doneText': ' - the share of the clear views of people that belong to a finished person. It moves with every screen you answer.',
  'chart.finished': 'finished people {pct} ({n} of {m})', 'chart.unfinished': 'people not finished yet {pct}', 'chart.pieces': 'pieces left over {pct}',
  'chart.rows': 'One row per person tracked for {min} minutes or more: when in the recording they are tracked, and +n for the tracks you joined to them. ',
  'chart.left': '{n} pieces are left over: ', 'chart.leftDetail': '{a} short tracks ({pa} of the clear views) and {b} too unclear to be shown ({pb}).',
  'chart.undecided': ' {n} pairs of a person and a track were left undecided.',
  'chart.track': 'track {n}', 'chart.piecesRow': '{n} pieces', 'chart.min': '{n} min',
  'type.cluster.title': 'Build people', 'type.continuity.title': 'One person all the way?', 'type.cross_view_match.title': 'Same person in another camera',
  'type.reidentify.title': 'Who came back?', 'type.swap_check.title': 'Did two people swap?', 'type.detection_triage.title': 'Is this a person?',
  'type.pose_ownership.title': 'One person or two?', 'type.answer_conflict.title': 'Two answers that contradict each other',
  'type.visibility_check.title': 'Visible or hidden?', 'type.pose_correction.title': 'Correct a pose', 'type.audit.title': 'Check a sample',
};

const ES = {
  'inc.title': 'Posibles incoherencias', 'inc.open': 'Mirar',
  'inc.homeText': 'Respuestas que no pueden ser todas ciertas y cosas que parecen estar mal. Son sospechas, no hechos: mira y di lo que ves.',
  'menu.help': 'Cómo se hace', 'board.link': 'Abrir', 'board.title': 'Personas', 'board.open': 'pulsa una fila para abrir la persona',
  'board.undecided': 'pares sin decidir', 'board.aside': 'tareas apartadas', 'board.asideTitle': 'Apartadas', 'board.asideSub': 'tareas que se saltaron, para la revisión final',
  'board.asideNone': 'No se apartó nada.', 'board.by': 'Quién', 'board.when': 'Cuándo', 'board.answer': 'Responder',
  'review.title': 'Persona: pista {n}', 'review.summary': '{tracks} pistas, {views} vistas claras', 'review.built': 'terminada',
  'review.how': 'Todas las pistas unidas a esta persona, en orden de tiempo. Si una pista no es esta persona, pulsa «No es esta persona» en ella; si una sola imagen no es esta persona, pulsa su X. Después pulsa Guardar. Lo que dejas sin tocar no dice nada.',
  'review.howRead': 'Todas las pistas unidas a esta persona, en orden de tiempo.',
  'review.views': '{n} vistas claras', 'review.trackOut': 'No es esta persona', 'review.cropOut': 'Esta imagen no es esta persona',
  'review.hint': 'No hay nada marcado.', 'review.marked': '{tracks} pistas y {crops} imágenes marcadas como que no son esta persona.', 'review.record': 'Guardar',
  'review.recorded': 'Guardado', 'review.readOnly': 'Puedes mirar; las marcas las hace quien está trabajando ahora con esta grabación.',
  'review.pending': 'Marcas esperando al ordenador', 'review.pendingTracks': 'pistas quitadas: {list}', 'review.pendingCrops': '{n} imágenes marcadas', 'review.undo': 'Deshacer',
  'menu.signOut': 'Cerrar sesión', 'menu.language': 'Idioma', 'menu.myWork': 'Mi trabajo', 'menu.datasets': 'Grabaciones', 'menu.users': 'Usuarios',
  'login.title': 'Iniciar sesión', 'login.name': 'Nombre', 'login.password': 'Contraseña', 'login.button': 'Entrar',
  'login.help': 'Las cuentas las crea el administrador del proyecto. Si no puedes entrar, pregúntale.',
  'home.title': 'Mi trabajo',
  'home.none': 'Todavía no tienes ninguna grabación asignada.', 'home.noneText': 'Cuando la tengas, aparecerá aquí con lo que hay que hacer. Por ahora no hace falta nada más.',
  'home.others': 'Tus otras grabaciones',
  'stage.setup': 'en preparación', 'stage.people': 'formando personas', 'stage.engine': 'esperando al ordenador', 'stage.questions': 'preguntas',
  'stage.check': 'revisión final', 'stage.handover': 'revisada', 'stage.published': 'terminada',
  'now.build': 'Siguiente: formar personas',
  'now.buildText': 'Quedan {n} personas o fragmentos por repasar. En cada uno eliges las pistas que muestran a la misma persona.',
  'now.buildText1': 'Queda 1 persona o fragmento por repasar. Eliges las pistas que muestran a la misma persona.',
  'now.questions': 'Siguiente: responder {n} preguntas abiertas', 'now.questions1': 'Siguiente: responder 1 pregunta abierta',
  'now.questionsText': 'Cada una muestra unas imágenes y pregunta una sola cosa. «No estoy seguro» siempre es una respuesta válida.',
  'now.finishPeople': 'Ya se ha repasado a todo el mundo',
  'now.finishPeopleText': 'Si no queda nada que puedas decidir, termina este paso. Después el ordenador trabaja con la grabación; vuelve a ti si surgen preguntas.',
  'now.undecided': 'Quedaron {n} pares de persona y pista sin decidir. Puedes repasarlos primero o terminar.',
  'now.finishQuestions': 'Todas las preguntas están respondidas', 'now.finishQuestionsText': 'Termina este paso. La grabación pasa al ordenador y después a la revisión final.',
  'now.engine': 'El ordenador está trabajando con esta grabación', 'now.engineText': 'Está usando tus respuestas. No hace falta nada de tu parte; vuelve aquí si surgen preguntas.',
  'now.engineOther': 'Tus respuestas están guardadas. Esta grabación espera al ordenador y a que termines la que tienes entre manos.',
  'now.check': 'Esta grabación está en la revisión final', 'now.checkText': 'Otra persona la está revisando. Puedes seguir viendo a las personas más abajo.',
  'now.checkMine': 'Revisión final', 'now.checkMineText': 'Repasa las personas y las preguntas abiertas. Cuando no encuentres nada más, entrega la grabación.',
  'now.handover': 'Revisada', 'now.handoverText': 'Esta grabación ya está con el administrador del proyecto.',
  'btn.build': 'Formar personas', 'btn.questions': 'Responder {n} preguntas', 'btn.questions1': 'Responder 1 pregunta', 'btn.again': 'Indecisos otra vez ({n})',
  'btn.finish': 'He terminado este paso', 'btn.finishCheck': 'Revisión terminada: entregar', 'btn.start': 'Empezar', 'btn.goAgain': 'Repasar otra vez',
  'finish.confirm': '¿Terminar este paso? Después no podrás cambiar tus respuestas en esta grabación.',
  'finish.stillOpen': 'Todavía queda algo abierto en esta grabación.',
  'tile.done': 'de las vistas claras están en una persona terminada', 'tile.people': 'personas principales terminadas', 'tile.pieces': 'fragmentos sobrantes',
  'tile.question': 'pregunta abierta', 'tile.questions': 'preguntas abiertas', 'tile.waiting': 'respuestas esperando al ordenador',
  'section.people': 'Personas', 'section.peopleSub': 'quién está seguido y cuándo, según lo formado hasta ahora', 'section.tasks': 'Tareas abiertas',
  'tasks.task': 'Tarea', 'tasks.open': 'Abiertas', 'tasks.nothing': 'No hay nada abierto.', 'tasks.done': 'hecho', 'tasks.undecided': '{n} sin decidir',
  'tasks.buildFirst': 'Elige las pistas que muestran a la misma persona, una persona cada vez.',
  'tasks.buildAgain': 'Ya se ha repasado a todo el mundo una vez. Quedaron {n} pares de persona y pista sin decidir que se pueden repasar otra vez.',
  'tasks.buildDone': 'Ya se ha repasado a todo el mundo.',
  'people.none': 'Las personas de esta grabación todavía no están disponibles.',
  'chart.done': '{pct} hecho', 'chart.doneText': ' - la parte de las vistas claras de personas que pertenece a una persona terminada. Cambia con cada pantalla que respondes.',
  'chart.finished': 'personas terminadas {pct} ({n} de {m})', 'chart.unfinished': 'personas sin terminar {pct}', 'chart.pieces': 'fragmentos sobrantes {pct}',
  'chart.rows': 'Una fila por persona seguida durante {min} minutos o más: cuándo aparece seguida en la grabación, y +n por las pistas que le uniste. ',
  'chart.left': 'Sobran {n} fragmentos: ', 'chart.leftDetail': '{a} pistas cortas ({pa} de las vistas claras) y {b} demasiado poco claras para mostrarse ({pb}).',
  'chart.undecided': ' Quedaron {n} pares de persona y pista sin decidir.',
  'chart.track': 'pista {n}', 'chart.piecesRow': '{n} fragmentos', 'chart.min': '{n} min',
  'type.cluster.title': 'Formar personas', 'type.continuity.title': '¿Una sola persona todo el tiempo?', 'type.cross_view_match.title': 'La misma persona en otra cámara',
  'type.reidentify.title': '¿Quién ha vuelto?', 'type.swap_check.title': '¿Se intercambiaron dos personas?', 'type.detection_triage.title': '¿Es una persona?',
  'type.pose_ownership.title': '¿Una persona o dos?', 'type.answer_conflict.title': 'Dos respuestas que se contradicen',
  'type.visibility_check.title': '¿Visible u oculto?', 'type.pose_correction.title': 'Corregir una pose', 'type.audit.title': 'Revisar una muestra',
};

const STRINGS = { en: EN, es: ES };

// Other modules bring their own words (the task screens: i18n_runner.js): extend({ en: {...}, es: {...} }).
export function extend(catalogs) { for (const [name, words] of Object.entries(catalogs)) Object.assign(STRINGS[name] || (STRINGS[name] = {}), words); }
let current = 'en';

export function setLanguage(language) { current = STRINGS[language] ? language : 'en'; document.documentElement.lang = current; }
export function language() { return current; }

export function t(key, values) {
  const template = STRINGS[current][key] ?? EN[key] ?? key;
  return values ? template.replace(/\{(\w+)\}/g, (_, name) => (values[name] ?? `{${name}}`)) : template;
}

// A key that may not exist (task titles of types added later): the fallback text is used then.
export function tOr(key, fallback, values) { return (STRINGS[current][key] ?? EN[key]) === undefined ? fallback : t(key, values); }
