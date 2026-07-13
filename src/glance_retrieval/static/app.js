const form = document.querySelector('#search-form');
const input = document.querySelector('#query');
const gallery = document.querySelector('#gallery');
const status = document.querySelector('#status');
const title = document.querySelector('#result-title');
const intentElement = document.querySelector('#intent');
const template = document.querySelector('#result-card-template');
const resultsSection = document.querySelector('.results');

function checked(name) {
  return [...document.querySelectorAll(`input[name="${name}"]:checked`)].map((item) => item.value);
}

function render(results) {
  gallery.replaceChildren();
  for (const result of results) {
    const node = template.content.cloneNode(true);
    const image = node.querySelector('img');
    image.src = result.image_url;
    image.alt = result.caption || `Fashion result ${result.rank}`;
    node.querySelector('.rank').textContent = `#${String(result.rank).padStart(2, '0')}`;
    node.querySelector('.score').textContent = `${Math.round(result.score * 100)}% fit`;
    node.querySelector('h3').textContent = result.scene ? result.scene.replace('_', ' ') : 'fashion look';
    node.querySelector('.caption').textContent = result.caption || 'No caption available.';
    const tags = node.querySelector('.tags');
    (result.matched_attributes.length ? result.matched_attributes : ['semantic match']).forEach((tag) => {
      const label = document.createElement('span');
      label.textContent = tag;
      tags.append(label);
    });
    gallery.append(node);
  }
}

async function search(event) {
  if (event) event.preventDefault();
  const query = input.value.trim();
  if (query.length < 2) return;
  const submit = document.querySelector('#submit');
  submit.disabled = true;
  resultsSection.setAttribute('aria-busy', 'true');
  status.textContent = 'Tracing scene, style, and garment evidence…';
  try {
    const response = await fetch('/api/search', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, k: 8, scenes: checked('scene'), styles: checked('style') }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || 'Search could not be completed.');
    render(body.results);
    const parsed = body.intent;
    const details = [parsed.scene, parsed.style, parsed.activity, ...parsed.garments.map((item) => `${item.color || ''} ${item.category}`.trim())].filter(Boolean);
    title.textContent = body.results.length ? `${body.results.length} looks, ranked.` : 'No matching looks yet.';
    intentElement.textContent = details.length ? `Parsed: ${details.join(' · ')}` : 'Parsed: open semantic search';
    status.textContent = `${body.corpus_size.toLocaleString()} indexed images · score explanations use localized garment evidence.`;
  } catch (error) {
    gallery.replaceChildren();
    title.textContent = 'The archive is not ready.';
    intentElement.textContent = 'Start the indexer, then come back here.';
    status.textContent = error.message;
  } finally {
    submit.disabled = false;
    resultsSection.setAttribute('aria-busy', 'false');
  }
}

form.addEventListener('submit', search);
document.querySelectorAll('[data-query]').forEach((button) => button.addEventListener('click', () => {
  input.value = button.dataset.query;
  search();
}));
