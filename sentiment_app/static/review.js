const form = document.querySelector('#review-form');
const review = document.querySelector('#review');
const result = document.querySelector('#result');
const submit = document.querySelector('#submit');

function show(status, title, detail) {
  const heading = document.createElement('strong');
  heading.textContent = title;
  const message = document.createElement('p');
  message.textContent = detail;
  result.replaceChildren(heading, message);
  result.dataset.status = status;
  result.hidden = false;
}

document.querySelector('#clear').addEventListener('click', () => {
  form.reset();
  result.hidden = true;
  review.focus();
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  submit.disabled = true;
  try {
    const response = await fetch('/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: review.value}),
    });
    const data = await response.json();
    if (data.status === 'ok') {
      const label = data.sentiment === 'positive' ? 'Positive sentiment' : 'Negative sentiment';
      show(data.status, label, `Positive score ${data.positive_score.toFixed(3)}`);
    } else if (data.status === 'uncertain') {
      show(data.status, 'Uncertain sentiment', `${data.message} Positive score ${data.positive_score.toFixed(3)}.`);
    } else {
      show('invalid', 'More input needed', data.message ?? 'Try again in a moment.');
    }
  } catch {
    show('invalid', 'The model could not respond', 'Try again in a moment.');
  } finally {
    submit.disabled = false;
  }
});
