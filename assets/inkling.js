for (const panel of document.querySelectorAll('[data-inkling]')) {
  const t = (zh, en) => document.documentElement.lang === 'zh-CN' ? zh : en;
  const get = key => panel.querySelector('[data-' + key + ']');
  const range = panel.querySelector('input');
  const notes = get('notes').children;
  const frame = panel.querySelector('img');
  const folder = new URL('.', frame.src);
  const play = get('play');
  const jumps = panel.querySelectorAll('[data-step], [data-pass]');
  let step, timer;

  // Goodfire Fig. 4 shows inputs. Derive the reads and subsequent writes
  // from the block boundaries, independently of the measured percentages.
  function trace(layer, pass, core) {
    const block = Math.ceil(layer / 6);
    const first = (layer - 1) % 6 === 0;
    const completed = ['E', 'B1', 'B2', 'B3'].slice(0, block);
    const local = 'S' + block;
    const sources = first ? completed : [...completed, local];
    const prior = core && pass > 1 ? 'Loop ' + (pass - 1) + ' · B2, B3' : '—';
    const output = layer % 6 === 0 ? 'B' + block : local;
    const rows = [
      [t('本轮读取', 'Depth read'), sources.join(', ')],
      [t('跨轮来源', 'Prior pass'), prior],
      [t('首次写入', 'Attn write'), local + '′ = ' + (first ? '' : local + ' + ') + 'Attn(L' + layer + ')'],
      [t('MoE 读取', 'MoE read'), [...completed, local + '′'].join(', ')],
      [t('再次写入', 'MoE write'), output + ' = ' + local + '′ + MoE(L' + layer + ')']
    ];
    if (layer === 18 && pass < 3) rows.push([t('保存消息', 'Save'), 'Loop ' + pass + ' · (B2, B3) → Loop ' + (pass + 1)]);
    if (step === 42) rows.push(['Coda', 'E, B1, B2, B3 → L19']);
    if (step === 48) rows.push([t('输出', 'Output'), 'Read(E, B1, B2, B3, B4) → RMSNorm → logits']);
    get('path').replaceChildren(...rows.map(([name, value]) => {
      const row = document.createElement('div');
      const label = document.createElement('b');
      label.textContent = name;
      row.append(label, document.createTextNode(value));
      return row;
    }));
  }

  function render(n) {
    step = Math.max(1, Math.min(48, n));
    range.value = step;
    get('count').textContent = step + ' / 48';
    get('prev').disabled = step === 1;
    get('next').disabled = step === 48;
    const pass = Math.ceil((step - 6) / 12);
    const core = step >= 7 && step <= 42;
    const layer = core ? 7 + (step - 7) % 12 : step > 42 ? step - 24 : step;
    for (const button of jumps) {
      const target = +button.dataset.step;
      const active = button.dataset.pass ? core && pass === +button.dataset.pass
        : target === 1 ? step <= 6 : step >= 43;
      button.setAttribute('aria-pressed', active);
    }
    const stage = core ? 'Loop ' + pass : step <= 6 ? 'Prelude' : 'Coda';
    frame.alt = 'Goodfire · ' + stage + ' · L' + layer;
    frame.src = new URL(step + '.webp', folder);
    get('full').href = frame.src;
    get('title').textContent = stage + ' · L' + layer;
    for (const [i, note] of Array.from(notes).entries()) note.hidden = i !== step - 1;
    trace(layer, pass, core);
    for (const button of panel.querySelectorAll('[data-frame]')) {
      button.setAttribute('aria-pressed', +button.dataset.frame === step);
    }
    if (step === 48) stop();
  }

  function stop() {
    clearInterval(timer);
    timer = null;
    play.textContent = t('播放', 'Play');
  }
  function syncLink() {
    const hash = '#' + panel.dataset.inkling + '-' + step;
    history.replaceState(null, '', hash);
    for (const link of document.querySelectorAll('.languages a')) link.hash = hash;
  }
  function show(n) {
    stop();
    render(n);
    syncLink();
  }
  for (const button of panel.querySelectorAll('[data-frame]')) button.onclick = () => show(+button.dataset.frame);
  range.oninput = () => show(+range.value);
  get('prev').onclick = () => show(step - 1);
  get('next').onclick = () => show(step + 1);
  for (const button of jumps) button.onclick = () => {
    const offset = step >= 7 && step <= 42 ? (step - 7) % 12 : 0;
    show(+button.dataset.step || 7 + (+button.dataset.pass - 1) * 12 + offset);
  };
  play.onclick = () => {
    if (timer) return show(step);
    if (step === 48) render(1);
    play.textContent = t('暂停', 'Pause');
    timer = setInterval(() => {
      render(step + 1);
      syncLink();
    }, 2800);
  };
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
  render(1);
  panel.hidden = false;
  function followStep() {
    const [model, n] = location.hash.slice(1).split('-');
    if (model === panel.dataset.inkling && Number.isInteger(+n) && +n >= 1 && +n <= 48) {
      show(+n);
      panel.scrollIntoView();
    }
  }
  window.addEventListener('hashchange', followStep);
  followStep();
}
