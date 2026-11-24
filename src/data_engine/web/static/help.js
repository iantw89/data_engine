// How to do each kind of task: /help, for labelers and validators, in English and Spanish. Written for somebody who
// has never seen the engine: what the screen shows, what to do, what to do when unsure. The Spanish is a first draft
// by the developer for a Spanish-speaking validator to correct.
import { h, setChildren, setCrumbs } from './util.js';
import { language, t } from './i18n.js';

const EN = {
  title: 'How to do the work',
  intro: 'You work on one recording at a time. The page "My work" always says what to do next. These are the rules for all tasks, then one section per kind of task.',
  rules: ['The rules for everything', [
    'You decide from the images only. A skeleton drawn on an image shows which person the question is about.',
    'When you cannot tell, say so: "Unsure" is always a valid answer and is better than a guess. A wrong answer costs more than no answer.',
    'When a task makes no sense, or you do not know what to do with it, skip it (S). Skipped tasks are set aside and the person who does the final check looks at them. You do not have to explain.',
    'Hold the pointer over an image to magnify it (L switches the magnifier). Click the arrows button on an image to see it large; C shows the whole camera picture around the person.',
    'Backspace takes back your last answer.',
    'When everything is done, press "I have finished this step" on "My work". The computer then works with your answers; the recording comes back to you if questions follow.',
  ]],
  sections: [
    ['Build people', 'cluster', [
      'On top you see one person as built so far. Below are up to nine tracks that look similar. A track is one stretch of time in which the computer followed one person.',
      'Click a track (or press its number) when it shows the same person: it is ruled IN. Press Shift and its number when it clearly shows somebody else: it is ruled OUT. Leave it alone when you cannot tell: it stays open and nothing is recorded.',
      'Hold the pointer over a track to see more images of it. If one image in a track shows a different person from the rest of that track, hold the pointer over that image and press X.',
      'One of the tracks on every screen is a check: it is somebody who is in the room at the same time as the person on top, so it should normally be ruled out or left.',
      'Enter records the screen. The next screen is about the same person with what you added, until you add nothing; then the next person follows.',
    ]],
    ['One person all the way?', 'continuity', [
      'A row of images in time order. They should all show the same person.',
      'If they do, confirm. If another person takes over at some point, click the first image that shows the other person. More than one place can be marked.',
    ]],
    ['Same person in another camera', 'cross_view_match', [
      'A shows a person in one camera. The candidates are people seen by other cameras at the same moment.',
      'Pick the candidate that is the same person as A, or "none of these". Compare clothes, hair, what they carry and where they stand.',
    ]],
    ['Who came back?', 'reidentify', [
      'A is a person who appears at some moment. The candidates are people who were followed earlier and disappeared.',
      'Mark every candidate that is the same person as A (more than one can be right when a person was lost several times), or "none of these".',
    ]],
    ['Did two people swap?', 'swap_check', [
      'Two people came close to each other. A is one of them before that moment; the candidates are the people after it.',
      'Pick who A is afterwards. "Neither" and "both" can be right answers.',
    ]],
    ['Is this a person?', 'detection_triage', [
      'One camera saw something the computer could not match with anybody.',
      'Say whether it is a real person, a reflection or an object, or part of somebody already followed.',
    ]],
    ['One person or two?', 'pose_ownership', [
      'Two skeletons are drawn very close together in one image.',
      'Say whether they are the same person drawn twice, or two different people.',
    ]],
    ['The page of a person', 'person_review', [
      'On "People" you can open any person and see every track that was joined into it, in time order.',
      'If a whole track is not this person, press "Not this person" on it. If a single image is not this person, press the X on that image. Then press "Record". What you leave alone says nothing.',
    ]],
    ['Suspected inconsistencies', 'inconsistency', [
      'Under the task, and on "My work", there is a list of places where the answers given cannot all be right, or where something looks wrong to the computer: two answers that contradict each other, a join of two people who are tracked at the same time, a track that may hold two people, an image that looks like someone else.',
      'They are suspicions, not facts. Open one, look at the images, and say what you see: "this answer was wrong", "nothing is wrong", or "not sure". Your verdict is a new answer; nobody\'s earlier answer is changed, and you can take your verdict back until the computer has used it.',
    ]],
  ],
};

const ES = {
  title: 'Cómo se hace el trabajo',
  intro: 'Trabajas con una grabación cada vez. La página «Mi trabajo» siempre dice qué toca hacer. Primero van las reglas para todas las tareas y después una sección por cada tipo de tarea.',
  rules: ['Las reglas para todo', [
    'Decides solo con las imágenes. El esqueleto dibujado sobre una imagen indica de qué persona trata la pregunta.',
    'Cuando no puedas saberlo, dilo: «No estoy seguro» siempre es una respuesta válida y es mejor que adivinar. Una respuesta equivocada cuesta más que no responder.',
    'Cuando una tarea no tenga sentido o no sepas qué hacer con ella, sáltala (S). Las tareas saltadas se apartan y las mira la persona que hace la revisión final. No hace falta explicar nada.',
    'Deja el puntero sobre una imagen para ampliarla (L activa o desactiva la lupa). Pulsa el botón de las flechas de una imagen para verla grande; C muestra la imagen completa de la cámara alrededor de la persona.',
    'Retroceso deshace tu última respuesta.',
    'Cuando todo esté hecho, pulsa «He terminado este paso» en «Mi trabajo». Después el ordenador trabaja con tus respuestas; la grabación vuelve a ti si surgen preguntas.',
  ]],
  sections: [
    ['Formar personas', 'cluster', [
      'Arriba ves a una persona tal como está formada hasta ahora. Debajo hay hasta nueve pistas que se le parecen. Una pista es un tramo de tiempo en el que el ordenador siguió a una persona.',
      'Pulsa una pista (o su número) cuando muestre a la misma persona: queda DENTRO. Pulsa Mayúsculas y su número cuando muestre claramente a otra persona: queda FUERA. Déjala como está cuando no puedas saberlo: sigue abierta y no se guarda nada.',
      'Deja el puntero sobre una pista para ver más imágenes de ella. Si una imagen de una pista muestra a una persona distinta del resto de esa pista, deja el puntero sobre esa imagen y pulsa X.',
      'Una de las pistas de cada pantalla es una comprobación: es alguien que está en la sala al mismo tiempo que la persona de arriba, así que normalmente debe quedar fuera o sin tocar.',
      'Intro guarda la pantalla. La siguiente pantalla trata de la misma persona con lo que añadiste, hasta que no añadas nada; entonces sigue la persona siguiente.',
    ]],
    ['¿Una sola persona todo el tiempo?', 'continuity', [
      'Una fila de imágenes en orden de tiempo. Todas deberían mostrar a la misma persona.',
      'Si es así, confírmalo. Si en algún momento pasa a ser otra persona, pulsa la primera imagen que muestre a la otra persona. Se puede marcar más de un sitio.',
    ]],
    ['La misma persona en otra cámara', 'cross_view_match', [
      'A muestra a una persona en una cámara. Los candidatos son personas vistas por otras cámaras en el mismo momento.',
      'Elige el candidato que sea la misma persona que A, o «ninguno de estos». Compara la ropa, el pelo, lo que llevan y dónde están.',
    ]],
    ['¿Quién ha vuelto?', 'reidentify', [
      'A es una persona que aparece en un momento dado. Los candidatos son personas que se siguieron antes y desaparecieron.',
      'Marca todos los candidatos que sean la misma persona que A (puede haber más de uno correcto si a una persona se la perdió varias veces), o «ninguno de estos».',
    ]],
    ['¿Se intercambiaron dos personas?', 'swap_check', [
      'Dos personas se acercaron mucho. A es una de ellas antes de ese momento; los candidatos son las personas después.',
      'Elige quién es A después. «Ninguno» y «los dos» pueden ser respuestas correctas.',
    ]],
    ['¿Es una persona?', 'detection_triage', [
      'Una cámara vio algo que el ordenador no pudo relacionar con nadie.',
      'Di si es una persona real, un reflejo o un objeto, o parte de alguien a quien ya se sigue.',
    ]],
    ['¿Una persona o dos?', 'pose_ownership', [
      'Hay dos esqueletos dibujados muy juntos en una imagen.',
      'Di si son la misma persona dibujada dos veces o dos personas distintas.',
    ]],
    ['Posibles incoherencias', 'inconsistency', [
      'Debajo de la tarea, y en «Mi trabajo», hay una lista de sitios donde las respuestas dadas no pueden ser todas ciertas, o donde algo le parece mal al ordenador: dos respuestas que se contradicen, una unión de dos personas que se siguen al mismo tiempo, una pista que puede tener dos personas, una imagen que parece de otra persona.',
      'Son sospechas, no hechos. Abre una, mira las imágenes y di lo que ves: «esta respuesta estaba mal», «no hay nada mal» o «no estoy seguro». Tu veredicto es una respuesta nueva; no se cambia la respuesta anterior de nadie, y puedes retirar tu veredicto hasta que el ordenador lo haya usado.',
    ]],
    ['La página de una persona', 'person_review', [
      'En «Personas» puedes abrir cualquier persona y ver todas las pistas que se le unieron, en orden de tiempo.',
      'Si una pista entera no es esta persona, pulsa «No es esta persona» en ella. Si una sola imagen no es esta persona, pulsa la X de esa imagen. Después pulsa «Guardar». Lo que dejas sin tocar no dice nada.',
    ]],
  ],
};

export async function renderHelp(root) {
  const words = language() === 'es' ? ES : EN;
  setCrumbs([{ text: t('home.title'), href: '/' }, { text: words.title }]);
  const wanted = location.hash.replace('#', '');
  const page = h('div', { class: 'page help-page' });
  root.replaceChildren(page);
  setChildren(page,
    h('h1', {}, words.title), h('p', { class: 'muted' }, words.intro),
    h('section', { class: 'panel help-section' }, h('h2', {}, words.rules[0]), h('ul', {}, words.rules[1].map((line) => h('li', {}, line)))),
    words.sections.map(([title, type, lines]) => h('section', { class: 'panel help-section', id: type },
      h('h2', {}, title), lines.map((line) => h('p', {}, line)))));
  if (wanted && document.getElementById(wanted)) document.getElementById(wanted).scrollIntoView();
}
