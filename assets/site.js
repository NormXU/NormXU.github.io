const root = document.documentElement;
const theme = document.querySelector('#theme');
theme.hidden = false;
theme.addEventListener('click', () => {
  const dark = root.dataset.theme === 'dark';
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('theme', root.dataset.theme); } catch {}
});

const filters = document.querySelector('.filters');
if (filters) {
  const rows = [...document.querySelectorAll('.posts li')];
  const showcase = document.querySelector('.showcase');
  const preview = new Image();
  preview.className = 'preview';
  preview.alt = '';
  let hovered;
  let focused;

  function updatePreview() {
    const cover = (hovered || focused)?.querySelector('.cover');
    if (cover && preview.src !== cover.src) {
      preview.src = cover.src;
      if (!preview.isConnected) showcase.append(preview);
    }
    showcase.classList.toggle('previewing', Boolean(cover));
  }

  for (const row of rows) {
    row.addEventListener('pointerenter', event => {
      if (event.pointerType === 'touch') return;
      hovered = row;
      updatePreview();
    });
    row.addEventListener('pointerleave', () => {
      hovered = null;
      updatePreview();
    });
    row.addEventListener('focusin', event => {
      if (!event.target.matches(':focus-visible')) return;
      focused = row;
      updatePreview();
    });
    row.addEventListener('focusout', () => {
      focused = null;
      updatePreview();
    });
  }

  const topics = filters.querySelectorAll('[data-tag]');
  const search = document.querySelector('#search');
  const query = document.querySelector('#query');
  const empty = document.querySelector('.empty');
  let topic = '';

  function update() {
    const term = query.value.trim().toLowerCase();
    for (const row of rows) {
      const matchesTopic = !topic || row.dataset.tags.split(' ').includes(topic);
      row.hidden = !matchesTopic || !row.textContent.toLowerCase().includes(term);
    }
    empty.hidden = rows.some(row => !row.hidden);
    if (hovered?.hidden) hovered = null;
    if (focused?.hidden) focused = null;
    updatePreview();
  }

  filters.hidden = false;
  for (const button of topics) {
    button.addEventListener('click', () => {
      topic = button.dataset.tag;
      for (const other of topics) other.setAttribute('aria-pressed', other === button);
      update();
    });
  }

  function toggleSearch() {
    query.hidden = !query.hidden;
    search.setAttribute('aria-expanded', !query.hidden);
    if (query.hidden) {
      query.value = '';
      update();
      search.focus();
    } else {
      query.focus();
    }
  }

  search.addEventListener('click', toggleSearch);
  query.addEventListener('input', update);
  query.addEventListener('keydown', event => {
    if (event.key === 'Escape') toggleSearch();
  });
}

const back = document.querySelector('.to-top');
if (back) {
  function showBackLink() { back.hidden = window.scrollY < window.innerHeight; }
  window.addEventListener('scroll', showBackLink, { passive: true });
  showBackLink();
}
