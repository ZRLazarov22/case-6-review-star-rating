const form = document.querySelector('#review-form');
const result = document.querySelector('#result');
const message = document.querySelector('#message');
const submit = form.querySelector('button[type=submit]');
let activeRequest;

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  activeRequest?.abort();
  const request = new AbortController();
  activeRequest = request;
  result.hidden = true;
  submit.disabled = true;
  message.textContent = 'Estimating a rating…';
  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({review: form.elements.review.value}),
      signal: request.signal,
    });
    const data = await response.json();
    if (activeRequest !== request) return;
    if (!response.ok) {
      message.textContent = data.error || 'Unable to estimate a rating. Try again.';
      return;
    }
    document.querySelector('#score').textContent = data.suggested_stars;
    const uncertainty = data.uncertainty;
    document.querySelector('#uncertainty').textContent = uncertainty.method === 'within_one_mass'
      ? `${Math.round(uncertainty.mass * 100)}% of the model’s assigned probability lies within one star of the suggestion.`
      : `Approximate range ${uncertainty.lower.toFixed(1)}–${uncertainty.upper.toFixed(1)} stars, based on validation errors.`;
    document.querySelector('#warning').textContent = data.warning;
    document.querySelector('#override').value = data.suggested_stars;
    result.hidden = false;
    message.textContent = 'Rating suggestion ready.';
  } catch (error) {
    if (activeRequest === request && error.name !== 'AbortError') {
      message.textContent = 'Could not reach the model. Try again.';
    }
  } finally {
    if (activeRequest === request) {
      activeRequest = null;
      submit.disabled = false;
    }
  }
});

form.addEventListener('reset', () => {
  activeRequest?.abort();
  activeRequest = null;
  result.hidden = true;
  message.textContent = '';
  submit.disabled = false;
});
