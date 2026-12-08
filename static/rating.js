const catalog = JSON.parse(document.querySelector('#model-catalog').textContent);
const form = document.querySelector('#review-form');
const review = form.elements.review;
const result = document.querySelector('#result');
const message = document.querySelector('#message');
const submit = form.querySelector('button[type=submit]');
const live = document.querySelector('#live');
const $ = (selector) => document.querySelector(selector);
let activeRequest;
let typingTimer;

function cancelPrediction() {
  clearTimeout(typingTimer);
  activeRequest?.abort();
  activeRequest = null;
  submit.disabled = false;
  result.classList.remove('loading');
  message.textContent = '';
}

const selectedModel = () => form.ownerDocument.querySelector('input[name=model]:checked')?.value || catalog.default;
const modelInfo = (key) => catalog.models.find((m) => m.key === key);
const wordCount = (text) => (text.match(/[A-Za-z']+/g) || []).length;

function renderStars(stars) {
  $('#stars').innerHTML = Array.from({length: 10}, (_, i) => `<span class="${i < stars ? 'on' : ''}">★</span>`).join('');
}

function setConfidence(fraction, label) {
  $('#confidence-bar').style.width = `${Math.round(Math.max(0, Math.min(1, fraction)) * 100)}%`;
  $('#confidence-label').textContent = label;
}

function showRating(data) {
  $('#rating-view').hidden = false;
  $('#sentiment-view').hidden = true;
  $('#override-row').hidden = false;
  $('#result-title').textContent = 'Suggested rating';
  $('#score').textContent = data.suggested_stars;
  renderStars(data.suggested_stars);
  const u = data.uncertainty;
  if (u.method === 'within_one_mass') {
    setConfidence(u.mass, u.weak ? 'Low' : u.mass > 0.8 ? 'High' : 'Medium');
    $('#uncertainty').textContent = `${Math.round(u.mass * 100)}% of the model’s probability lies within one star of ${data.suggested_stars}.`;
  } else {
    const width = u.upper - u.lower;
    setConfidence(1 - Math.min(width, 6) / 6, u.weak ? 'Low' : width <= 1.5 ? 'High' : 'Medium');
    $('#uncertainty').textContent = `Likely between ${u.lower.toFixed(1)} and ${u.upper.toFixed(1)} stars (covers about ${Math.round(u.validation_coverage * 100)}% of validation reviews).`;
  }
  $('#warning').textContent = data.warning;
  const history = data.historical_reliability;
  $('#historical-reliability').hidden = !history;
  $('#historical-reliability').textContent = history
    ? `Historically, ${Math.round(history.within_one * 100)}% of ${data.suggested_stars}-star suggestions were within one star of the reviewer's rating (${history.count} validation reviews). This is past performance, not confidence in this review.`
    : '';
  $('#override').value = data.suggested_stars;
}

function showSentiment(data) {
  $('#historical-reliability').hidden = true;
  $('#rating-view').hidden = true;
  $('#sentiment-view').hidden = false;
  $('#override-row').hidden = true;
  $('#result-title').textContent = 'Sentiment';
  const score = data.positive_score;
  const verdict = $('#verdict');
  verdict.className = `verdict ${data.status === 'uncertain' ? 'uncertain' : data.sentiment}`;
  verdict.textContent = data.status === 'uncertain' ? 'Mixed / unsure' : data.sentiment === 'positive' ? 'Positive' : 'Negative';
  $('#polarity').style.width = `${Math.round(score * 100)}%`;
  const certainty = Math.abs(score - 0.5) * 2;
  setConfidence(certainty, data.status === 'uncertain' ? 'Low' : certainty > 0.8 ? 'High' : 'Medium');
  $('#uncertainty').textContent = `Positive score ${score.toFixed(2)} on a 0–1 scale.`;
  $('#warning').textContent = data.status === 'uncertain'
    ? 'Add more context, or switch to a star-rating model for a finer answer.'
    : 'This model only says positive or negative. Pick a star-rating model for a 1–10 suggestion.';
}

async function requestPrediction({quiet = false} = {}) {
  activeRequest?.abort();
  const request = new AbortController();
  activeRequest = request;
  submit.disabled = true;
  result.classList.add('loading');
  if (!quiet) message.textContent = 'Estimating…';
  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({review: review.value, model: selectedModel()}),
      signal: request.signal,
    });
    const data = await response.json();
    if (activeRequest !== request) return;
    if (!response.ok) {
      result.hidden = true;
      message.textContent = data.error || 'Unable to estimate a rating. Try again.';
      return;
    }
    if (data.kind === 'sentiment') showSentiment(data); else showRating(data);
    result.hidden = false;
    message.textContent = quiet ? '' : 'Suggestion ready.';
  } catch (error) {
    if (activeRequest === request && error.name !== 'AbortError') {
      message.textContent = 'Could not reach the model. Try again.';
    }
  } finally {
    if (activeRequest === request) {
      activeRequest = null;
      submit.disabled = false;
      result.classList.remove('loading');
    }
  }
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  clearTimeout(typingTimer);
  requestPrediction();
});

review.addEventListener('input', () => {
  const words = wordCount(review.value);
  $('#counter').textContent = `${words} word${words === 1 ? '' : 's'}`;
  clearTimeout(typingTimer);
  cancelPrediction();
  result.hidden = true;
  if (!live.checked) return;
  if (words < 5) {
    activeRequest?.abort();
    result.hidden = true;
    message.textContent = words ? 'Keep writing: a few more words are needed for a suggestion.' : '';
    return;
  }
  typingTimer = setTimeout(() => requestPrediction({quiet: true}), 600);
});

document.querySelectorAll('input[name=model]').forEach((input) => input.addEventListener('change', () => {
  cancelPrediction();
  result.hidden = true;
  const info = modelInfo(input.value);
  review.maxLength = info.max_characters;
  $('#architecture').src = `/architecture/${input.value}.png`;
  $('#architecture-caption').textContent = info?.name || '';
  if (wordCount(review.value) >= 5) requestPrediction({quiet: true});
}));

live.addEventListener('change', () => { if (!live.checked) cancelPrediction(); });

form.addEventListener('reset', (event) => {
  event.preventDefault();
  review.value = '';
  cancelPrediction();
  clearTimeout(typingTimer);
  activeRequest?.abort();
  activeRequest = null;
  result.hidden = true;
  message.textContent = '';
  submit.disabled = false;
  $('#counter').textContent = '0 words';
});
