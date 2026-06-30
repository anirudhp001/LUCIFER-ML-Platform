/**
 * svd.js  —  SVD Collaborative Filtering Recommender
 *
 * Depends on window.LA (math.js must load first).
 * Exposes: window.SVD_MOD = { renderSVD }
 */

const {
  Matrix, matTranspose, matMultiply, thinSVD, rmseOnKnown
} = window.LA;

// ──────────────────────────────────────────────
//  DOMAIN DATA
// ──────────────────────────────────────────────
const MOVIES = [
  { name: 'Inception',    genre: '🧠' },
  { name: 'Titanic',      genre: '💕' },
  { name: 'Mad Max',      genre: '🔥' },
  { name: 'La La Land',   genre: '🎶' },
  { name: 'Interstellar', genre: '🚀' },
  { name: 'The Notebook', genre: '💕' },
  { name: 'John Wick',    genre: '🔥' },
  { name: 'Whiplash',     genre: '🎵' },
  { name: 'Avengers',     genre: '⚡' },
  { name: 'Her',          genre: '🧠' },
];

const USERS = ['Alice', 'Bob', 'Carol', 'Dave', 'Eve'];

// NaN = missing rating
const RAW = [
  //Incep  Titan  MMax  LaLa  Inter  NtBk  JWick  Whip  Avgrs  Her
  [  5,     4,    null,   3,    5,   null,  null,   4,   null,   5 ],  // Alice
  [null,    3,     5,   null,   4,   null,   5,   null,   5,   null],  // Bob
  [  4,   null,  null,   5,   null,   5,   null,   5,   null,   4 ],  // Carol
  [null,  null,   4,   null,   3,   null,   4,   null,   4,   null],  // Dave
  [  3,     5,   null,   4,   null,   5,   null,   3,   null,   4 ],  // Eve
];

// ──────────────────────────────────────────────
//  Build R, mask, and mean-filled Rfill once
// ──────────────────────────────────────────────
function buildMatrices() {
  const m = 5, n = 10;
  const R    = new Matrix(m, n);
  const mask = new Matrix(m, n);
  const Rf   = new Matrix(m, n);

  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++) {
      const v = RAW[i][j];
      if (v !== null && v !== undefined && !isNaN(v)) {
        R.set(i, j, v);
        mask.set(i, j, 1);
      }
    }

  // Per-user mean fill
  for (let i = 0; i < m; i++) {
    let sum = 0, cnt = 0;
    for (let j = 0; j < n; j++)
      if (mask.get(i, j)) { sum += R.get(i, j); cnt++; }
    const mu = cnt ? sum / cnt : 3.0;
    for (let j = 0; j < n; j++)
      Rf.set(i, j, mask.get(i, j) ? R.get(i, j) : mu);
  }

  return { R, mask, Rf };
}

const MATS = buildMatrices();

// ──────────────────────────────────────────────
//  Truncated reconstruction  R̂ = Uk Σk Vkᵀ
// ──────────────────────────────────────────────
function reconstruct(Rf, k) {
  const { U, S, V } = thinSVD(Rf);

  // Build rank-k approximation
  const Uk = new Matrix(U.rows, k);
  const Sk = new Matrix(k, k);
  const Vk = new Matrix(V.rows, k);

  for (let i = 0; i < U.rows; i++)
    for (let j = 0; j < k; j++) Uk.set(i, j, U.get(i, j));

  for (let i = 0; i < k; i++) Sk.set(i, i, S[i]);

  for (let i = 0; i < V.rows; i++)
    for (let j = 0; j < k; j++) Vk.set(i, j, V.get(i, j));

  const UkSk = matMultiply(Uk, Sk);
  const VkT  = matTranspose(Vk);
  const Rhat = matMultiply(UkSk, VkT);

  // Clamp ratings to [1, 5]
  for (let i = 0; i < Rhat.rows; i++)
    for (let j = 0; j < Rhat.cols; j++)
      Rhat.set(i, j, Math.max(1, Math.min(5, Rhat.get(i, j))));

  return { Rhat, S };
}

// ──────────────────────────────────────────────
//  Colour scale for heatmap cells (1=cool blue → 5=warm violet)
// ──────────────────────────────────────────────
function cellColor(v, missing) {
  if (missing) return 'rgba(255,255,255,0.04)';
  const t = (Math.max(1, Math.min(5, v)) - 1) / 4;
  const r = Math.round(60  + t * 172);
  const g = Math.round(80  - t * 30);
  const b = Math.round(180 + t * 20);
  const a = 0.45 + t * 0.5;
  return `rgba(${r},${g},${b},${a})`;
}

// ──────────────────────────────────────────────
//  Render heatmap
// ──────────────────────────────────────────────
function renderHeatmap(elId, M, mask, isOriginal) {
  const el = document.getElementById(elId);
  if (!el) return;

  let html = '<table class="heatmap-table"><thead><tr><th class="col-label"></th>';
  for (let j = 0; j < 10; j++)
    html += `<th class="col-label" title="${MOVIES[j].name}">${MOVIES[j].name.slice(0,5)}</th>`;
  html += '</tr></thead><tbody>';

  for (let i = 0; i < 5; i++) {
    html += `<tr><td class="row-label">${USERS[i]}</td>`;
    for (let j = 0; j < 10; j++) {
      const known   = mask.get(i, j) === 1;
      const missing = isOriginal && !known;
      const v       = M.get(i, j);
      const display = missing ? '—' : v.toFixed(1);
      const bg      = cellColor(v, missing);
      html += `<td style="background:${bg}" title="${USERS[i]} → ${MOVIES[j].name}: ${display}">${display}</td>`;
    }
    html += '</tr>';
  }
  html += '</tbody></table>';
  el.innerHTML = html;
}

// ──────────────────────────────────────────────
//  Render recommendation list
// ──────────────────────────────────────────────
function renderReco(userId, Rhat, mask) {
  const listEl = document.getElementById('reco-list');
  const nameEl = document.getElementById('reco-user-name');
  if (!listEl) return;

  nameEl.textContent = `${USERS[userId]} (User ${userId + 1})`;

  // Collect unseen items
  const unseen = [];
  for (let j = 0; j < 10; j++)
    if (!mask.get(userId, j))
      unseen.push({ j, score: Rhat.get(userId, j) });

  unseen.sort((a, b) => b.score - a.score);

  if (!unseen.length) {
    listEl.innerHTML = '<p style="color:var(--text-muted);padding:16px">All items already rated!</p>';
    return;
  }

  const stars = s => '★'.repeat(Math.round(s)) + '☆'.repeat(5 - Math.round(s));

  listEl.innerHTML = unseen.map(({ j, score }, rank) => `
    <div class="reco-item" style="animation-delay:${rank * 0.06}s">
      <div class="reco-rank">#${rank + 1}</div>
      <div class="reco-details">
        <div class="reco-name">${MOVIES[j].name}</div>
        <div class="reco-score">Predicted: ${score.toFixed(2)} / 5.00</div>
        <div class="reco-stars">${stars(score)}</div>
      </div>
      <div style="font-size:1.3rem">${MOVIES[j].genre}</div>
    </div>`).join('');
}

// ──────────────────────────────────────────────
//  Singular-value chart
// ──────────────────────────────────────────────
let _svChart = null;

function renderSVChart(S, k) {
  if (_svChart) { try { _svChart.destroy(); } catch(e){} _svChart = null; }

  const labels = ['σ₁','σ₂','σ₃','σ₄','σ₅'];
  const vals   = S.slice(0, 5).map(v => +v.toFixed(3));
  const colors = vals.map((_, i) => i < k ? '#7c3aed' : '#374151');
  const bords  = vals.map((_, i) => i < k ? '#a78bfa' : '#4b5563');

  const ctx = document.getElementById('sv-chart');
  if (!ctx) return;

  _svChart = new Chart(ctx.getContext('2d'), {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label:'Singular value', data:vals, backgroundColor:colors, borderColor:bords, borderWidth:1, borderRadius:4 }]
    },
    options: {
      responsive:true, maintainAspectRatio:false,
      animation:{ duration:300 },
      plugins: {
        legend:{ display:false },
        tooltip:{
          backgroundColor:'rgba(15,20,35,0.95)', borderColor:'rgba(124,58,237,0.4)', borderWidth:1,
          titleColor:'#e2e8f0', bodyColor:'#94a3b8',
          callbacks:{ label: ctx => `σ = ${ctx.parsed.y.toFixed(3)}` }
        }
      },
      scales:{
        x:{ ticks:{color:'#64748b',font:{family:'JetBrains Mono',size:12}}, grid:{display:false} },
        y:{ title:{display:true,text:'σᵢ',color:'#94a3b8'}, ticks:{color:'#64748b'}, grid:{color:'rgba(99,120,200,0.08)'}, beginAtZero:true }
      }
    }
  });
}

// ──────────────────────────────────────────────
//  Main entry point
// ──────────────────────────────────────────────
function renderSVD(k, userId) {
  const { R, mask, Rf } = MATS;
  const { Rhat, S } = reconstruct(Rf, k);

  // RMSE on known entries
  const rmse = rmseOnKnown(R, Rhat, mask);
  const rmseEl = document.getElementById('svd-rmse');
  const badgeEl = document.getElementById('svd-badge');
  if (rmseEl)  rmseEl.textContent  = rmse.toFixed(3);
  if (badgeEl) badgeEl.textContent = `k = ${k}`;

  renderHeatmap('heatmap-orig',  R,    mask, true);
  renderHeatmap('heatmap-recon', Rhat, mask, false);
  renderReco(userId, Rhat, mask);
  renderSVChart(S, k);
}

// ──────────────────────────────────────────────
//  Global export
// ──────────────────────────────────────────────
window.SVD_MOD = { renderSVD, MOVIES, USERS };

console.log('[svd.js] SVD recommender module loaded ✓');
