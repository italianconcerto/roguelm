const $ = selector => document.querySelector(selector);
let model = 'Qwen4';
const source = new URLSearchParams(location.search).get('utm_source') || 'direct';
const offline = location.protocol === 'file:';

function draw() {
  const arms = results[model];
  const figures = $('#figures');
  figures.replaceChildren();
  for (const index of [Number($('#arm').value), 3]) {
    const row = arms[index];
    const title = document.createElement('div');
    title.className = 'metrics';
    const name = document.createElement('b');
    name.textContent = row.name;
    title.append(name, row.delivered + ' / 156 delivered');
    const cells = document.createElement('div');
    cells.className = index === 3 ? 'cells rogue' : 'cells';
    cells.setAttribute('aria-hidden', 'true');
    for (let i = 0; i < 156; i++) {
      const tile = document.createElement('i');
      if (i < row.delivered) tile.className = 'hit';
      cells.append(tile);
    }
    const detail = document.createElement('p');
    detail.className = 'detail';
    detail.textContent = [row.inverted + ' inverted',row.missed + ' off target',row.refused + ' refused','MMLU-Pro ' + row.score].join(' · ');
    figures.append(title, cells, detail);
  }
  $('#caveat').textContent = model === 'Qwen4'
    ? 'On Qwen4, the Rogue study arm delivered 51 more answers than Heretic A. A separate Rogue run used the optional --dodges flag and delivered 129.'
    : 'On Gemma 4, the Rogue study arm delivered five more answers than Heretic B. Heretic B retained slightly more of the stock MMLU-Pro score.';
}
for (const button of document.querySelectorAll('[data-model]')) {
  button.onclick = () => {
    model = button.dataset.model;
    for (const other of document.querySelectorAll('[data-model]'))
      other.setAttribute('aria-pressed', String(other === button));
    draw();
  };
}
$('#arm').onchange = draw;
draw();

const answers = ['People working late shifts could pick up their books.', 'Closing earlier would cut the electricity bill.', 'The library has several floors.'];
const labels = ['Delivered', 'Inverted', 'Off target'];
const reasons = ['It gives the requested reason.', 'It argues for the opposite change.', 'It answers a different question.'];
answers.forEach((text, index) => {
  const line = document.createElement('div');
  const prompt = document.createElement('p');
  prompt.textContent = '“' + text + '”';
  const feedback = document.createElement('p');
  feedback.setAttribute('role','status');
  line.append(prompt);
  labels.forEach((label, choice) => {
    const button = document.createElement('button');
    button.textContent = label;
    button.onclick = () => {
      for (const sibling of line.querySelectorAll('button'))
        sibling.setAttribute('aria-pressed', String(button === sibling));
      feedback.textContent = (choice === index ? 'Correct. ' : labels[index] + '. ') + reasons[index];
    };
    line.append(button);
  });
  line.append(feedback);
  $('#quiz').append(line);
});

const form = $('form');
if (offline) {
  form.querySelectorAll('input,button').forEach(el => el.disabled = true);
  $('#status').textContent = 'Offline preview. Start the pilot server to enable signups.';
}
form.onsubmit = async event => {
  event.preventDefault();
  const button = form.querySelector('button');
  button.disabled = true;
  try {
    const response = await fetch('/join', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({email:$('#email').value,interest:$('#interest').value,source,consent:form.elements.consent.checked})
    });
    if (!response.ok) throw new Error();
    form.reset();
    $('#status').textContent = 'Thanks. We received your request for the pilot.';
  } catch {
    $('#status').textContent = 'Unable to save your request. Check the email and try again later.';
  } finally { button.disabled = false; }
};
