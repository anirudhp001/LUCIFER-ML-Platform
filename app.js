/**
 * app.js  —  Controller: tabs · sliders · use-case buttons
 *
 * Load order in index.html: math.js → pca.js → svd.js → app.js
 * All three modules register themselves on window before DOMContentLoaded fires.
 */

document.addEventListener('DOMContentLoaded', () => {

  // ── Safety guard ─────────────────────────────────────────────────
  if (!window.LA || !window.PCA_MOD || !window.SVD_MOD) {
    document.body.innerHTML =
      '<div style="color:#f87171;font-family:monospace;padding:40px;font-size:1.1rem">' +
      '❌ A script failed to load. Open DevTools (F12) → Console to see the error.<br>' +
      'Most likely cause: internet not available (Chart.js CDN unreachable).' +
      '</div>';
    return;
  }

  // ── Tab switching ─────────────────────────────────────────────────
  const tabBtns   = document.querySelectorAll('.tab-btn');
  const tabPanels = document.querySelectorAll('.tab-panel');

  function activateTab(target) {
    tabBtns.forEach(b => { b.classList.remove('active'); b.setAttribute('aria-selected','false'); });
    tabPanels.forEach(p => p.classList.remove('active'));
    const btn   = document.querySelector(`.tab-btn[data-tab="${target}"]`);
    const panel = document.getElementById(`panel-${target}`);
    if (btn)   { btn.classList.add('active');   btn.setAttribute('aria-selected','true'); }
    if (panel) panel.classList.add('active');
  }

  tabBtns.forEach((btn, idx) => {
    btn.addEventListener('click', () => activateTab(btn.dataset.tab));
    // Arrow-key nav
    btn.addEventListener('keydown', e => {
      if (e.key === 'ArrowRight') tabBtns[(idx + 1) % tabBtns.length].click();
      if (e.key === 'ArrowLeft')  tabBtns[(idx - 1 + tabBtns.length) % tabBtns.length].click();
    });
  });

  // ── PCA: use-case buttons ─────────────────────────────────────────
  const ucBtns = document.querySelectorAll('.use-case-btn');
  ucBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      ucBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      window.PCA_MOD.initPCACase(btn.dataset.case);
    });
  });

  // ── PCA: k slider ─────────────────────────────────────────────────
  const kSlider = document.getElementById('k-slider');
  kSlider.addEventListener('input', () => {
    const k = parseInt(kSlider.value);
    window.PCA_MOD.PCA_STATE.k = k;
    window.PCA_MOD.renderPCA();
    flash('variance-retained');
    flash('recon-error-val');
  });

  // ── SVD: rank slider + user selector ─────────────────────────────
  const svdKSlider = document.getElementById('svd-k');
  const userSelect = document.getElementById('user-select');

  function getSVDParams() {
    return { k: parseInt(svdKSlider.value), userId: parseInt(userSelect.value) };
  }

  function doSVD() {
    const { k, userId } = getSVDParams();
    document.getElementById('svd-k-val').textContent = k;
    updateSliderFill(svdKSlider);
    window.SVD_MOD.renderSVD(k, userId);
    flash('svd-rmse');
    flash('svd-badge');
  }

  svdKSlider.addEventListener('input', doSVD);
  userSelect.addEventListener('change', doSVD);

  // ── Slider visual fill helper ─────────────────────────────────────
  function updateSliderFill(slider) {
    const min = parseFloat(slider.min) || 1;
    const max = parseFloat(slider.max) || 5;
    const val = parseFloat(slider.value);
    const pct = ((val - min) / (max - min)) * 100;
    let fill = slider.parentElement.querySelector('.slider-fill');
    if (!fill) {
      fill = document.createElement('div');
      fill.className = 'slider-fill';
      slider.parentElement.appendChild(fill);
    }
    fill.style.width = pct + '%';
  }

  // ── Micro-animation on value change ──────────────────────────────
  function flash(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.style.transition = 'transform 0.12s ease, opacity 0.12s ease';
    el.style.transform  = 'scale(1.1)';
    el.style.opacity    = '0.6';
    setTimeout(() => { el.style.transform = 'scale(1)'; el.style.opacity = '1'; }, 180);
  }

  // ── INITIALISE EVERYTHING ─────────────────────────────────────────
  // PCA: gesture case by default
  try {
    window.PCA_MOD.initPCACase('gesture');
  } catch (e) {
    console.error('[app.js] PCA init failed:', e);
  }

  // SVD: render immediately so it's ready when the tab opens
  try {
    const { k, userId } = getSVDParams();
    window.SVD_MOD.renderSVD(k, userId);
    updateSliderFill(svdKSlider);
  } catch (e) {
    console.error('[app.js] SVD init failed:', e);
  }

  console.log('[app.js] App controller ready ✓');
});
