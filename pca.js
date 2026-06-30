/**
 * pca.js  —  PCA computation + Chart.js rendering
 *
 * Depends on window.LA (math.js must load first).
 * Exposes: window.PCA_MOD = { initPCACase, renderPCA, PCA_STATE }
 */

// ──────────────────────────────────────────────
//  Destructure from the math engine
// ──────────────────────────────────────────────
const { Matrix, matTranspose, matMultiply, centerMatrix, covariance, jacobiEigen } = window.LA;

// ──────────────────────────────────────────────
//  Seeded LCG random — reproducible datasets
// ──────────────────────────────────────────────
function seededRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = ((s * 1664525) + 1013904223) >>> 0;
    return (s / 4294967296) - 0.5;   // [-0.5, 0.5]
  };
}

// ──────────────────────────────────────────────
//  USE-CASE DEFINITIONS
// ──────────────────────────────────────────────
const USE_CASES = {

  gesture: {
    label: 'Gesture Signals (Accelerometer + Gyro)',
    dims: 6,
    classes: ['Swipe ↑', 'Swipe →', 'Rotate ↺', 'Tap'],
    insight: (k, vr) =>
      `With k = ${k} of 6 components, gesture signals retain ${(vr*100).toFixed(1)}% of variance. ` +
      `Acc-Z and Gyr-Y dominate PC1 (vertical motion), while Acc-X/Y drive PC2 (lateral sway). ` +
      `In LUCIFER: feed these ${k} PC-scores directly into your SVM / k-NN classifier — ` +
      `noise drops sharply and inference latency improves ~${Math.round(6/k)}×.`,
    generate() {
      const rng = seededRng(42);
      const rows = [], labels = [];
      const means = [
        [2.1, 0.3, -1.2,  0.5,  1.8, -0.3],
        [0.2, 2.8,  0.1, -0.4,  0.2,  1.6],
        [-0.3,-0.5,  0.8,  2.2, -1.1,  2.4],
        [0.1, 0.2,  0.3,  0.1,  0.2,  0.1],
      ];
      const scale = [0.6, 0.5, 0.8, 0.4, 0.7, 0.5];
      for (let cls = 0; cls < 4; cls++)
        for (let i = 0; i < 30; i++) {
          rows.push(means[cls].map((m, d) => m + rng() * scale[d] * (cls === 3 ? 0.3 : 1.0)));
          labels.push(cls);
        }
      return { X: Matrix.fromArray(rows), labels };
    }
  },

  audio: {
    label: 'Audio MFCCs (13 coefficients)',
    dims: 13,
    classes: ['Vowel /a/', 'Vowel /e/', 'Fricative', 'Nasal', 'Stop'],
    insight: (k, vr) =>
      `k = ${k} MFCCs → ${(vr*100).toFixed(1)}% variance. ` +
      `The first 2–3 PCs of MFCC space form the eigenvoice subspace: PC1 tracks ` +
      `front/back tongue position, PC2 the jaw aperture. ` +
      `For LUCIFER's speaker-independent pipeline, project MFCC frames into this ` +
      `${k}D subspace before feeding a GMM or CTC-trained LSTM.`,
    generate() {
      const rng = seededRng(7);
      const rows = [], labels = [];
      const centers = [
        [ 4.2,-2.1, 1.8,-0.5, 0.9,-0.3, 0.4,-0.2, 0.10, 0.05,-0.10, 0.08,-0.05],
        [ 3.5, 1.2,-0.8, 0.7,-0.4, 0.5,-0.3, 0.2,-0.15, 0.10, 0.05,-0.08, 0.03],
        [-2.8, 3.1, 0.5,-1.2, 0.8,-0.6, 0.3,-0.4, 0.20,-0.10, 0.15,-0.05, 0.07],
        [ 0.3,-3.2, 2.1, 1.0,-0.7, 0.4,-0.5, 0.3,-0.20, 0.12,-0.08, 0.06,-0.04],
        [-1.5,-1.0,-2.5, 0.8, 0.5,-0.9, 0.7,-0.3, 0.25,-0.15, 0.10,-0.07, 0.05],
      ];
      for (let cls = 0; cls < 5; cls++)
        for (let i = 0; i < 25; i++) {
          rows.push(centers[cls].map((m, d) =>
            m + rng() * (0.9 - d * 0.05) * (cls % 2 === 0 ? 1.1 : 0.9)));
          labels.push(cls);
        }
      return { X: Matrix.fromArray(rows), labels };
    }
  },

  object: {
    label: 'Object Descriptors (HOG / shape, 20D)',
    dims: 20,
    classes: ['Chair', 'Cup', 'Phone', 'Keyboard', 'Monitor'],
    insight: (k, vr) =>
      `Object descriptors (20D HOG/shape) → ${(vr*100).toFixed(1)}% variance with k = ${k}. ` +
      `PC1 captures elongation, PC2 aspect ratio, PC3 texture density. ` +
      `For LUCIFER's object recognition module, project 20D descriptors to ${k}D before ` +
      `nearest-centroid or SVM — inference is ~${Math.round(20/k)}× faster and typically more robust.`,
    generate() {
      const rng = seededRng(13);
      const rows = [], labels = [];
      const centers = Array.from({length: 5}, (_, cls) =>
        Array.from({length: 20}, (_, d) => Math.sin((cls+1)*(d+1)*0.4)*3));
      for (let cls = 0; cls < 5; cls++)
        for (let i = 0; i < 30; i++) {
          rows.push(centers[cls].map((m, d) => m + rng() * (0.7 + 0.3*Math.cos(d*0.5))));
          labels.push(cls);
        }
      return { X: Matrix.fromArray(rows), labels };
    }
  }
};

// ──────────────────────────────────────────────
//  PCA COMPUTATION
// ──────────────────────────────────────────────
function runPCA(X) {
  const { Xc, mu } = centerMatrix(X);
  const C = covariance(Xc);
  const { values: eigenvalues, vectors: eigenvectors } = jacobiEigen(C);

  const totalVar = eigenvalues.reduce((a, b) => a + b, 0) || 1;

  // Projection scores: Xc × V  →  n × d
  const scores = matMultiply(Xc, eigenvectors);

  // Variance explained per component
  const varExplained = eigenvalues.map(ev => ev / totalVar);

  // Cumulative variance
  const cumVar = [];
  varExplained.forEach((v, i) => cumVar.push((cumVar[i-1] || 0) + v));

  // Reconstruction error curve E(k) = 1 − cumVar[k−1]
  const errorCurve = cumVar.map(cv => 1 - cv);

  return { scores, varExplained, cumVar, errorCurve, eigenvalues };
}

// ──────────────────────────────────────────────
//  Chart.js colour palette
// ──────────────────────────────────────────────
const PALETTE = ['#a78bfa','#67e8f9','#34d399','#fbbf24','#f87171','#c084fc','#38bdf8','#4ade80'];

// ──────────────────────────────────────────────
//  Module-level chart handles
// ──────────────────────────────────────────────
let _scatter = null, _bar = null, _error = null;

function _destroyAll() {
  [_scatter, _bar, _error].forEach(c => { try { if (c) c.destroy(); } catch(e){} });
  _scatter = _bar = _error = null;
}

// ──────────────────────────────────────────────
//  Global PCA state
// ──────────────────────────────────────────────
const PCA_STATE = {
  caseKey: 'gesture',
  k: 2,
  data: null,     // { X: Matrix, labels: number[] }
  pca:  null,     // result of runPCA()
  varianceRetained: 0,
};

// ──────────────────────────────────────────────
//  RENDER  — called whenever k or caseKey changes
// ──────────────────────────────────────────────
function renderPCA() {
  const uc   = USE_CASES[PCA_STATE.caseKey];
  const { data, pca, k } = PCA_STATE;

  if (!data || !pca) { console.warn('[pca.js] renderPCA called before data ready'); return; }

  const { labels, X } = data;
  const { scores, varExplained, cumVar, errorCurve } = pca;
  const d = X.cols;

  _destroyAll();

  // ── Stat chips ────────────────────────────
  const varRetained = Math.min(cumVar[k - 1] || 0, 1);
  PCA_STATE.varianceRetained = varRetained;

  document.getElementById('variance-retained').textContent = (varRetained * 100).toFixed(1) + '%';
  document.getElementById('recon-error-val').textContent   = ((1 - varRetained) * 100).toFixed(1) + '%';
  document.getElementById('dims-chip').textContent         = `${d}D → ${k}D`;
  document.getElementById('k-of-n').textContent            = ` / ${d}`;
  document.getElementById('k-val').textContent             = k;

  // Slider fill
  const pct = d > 1 ? ((k - 1) / (d - 1)) * 100 : 100;
  const fillEl = document.getElementById('slider-fill');
  if (fillEl) fillEl.style.width = pct + '%';

  // ── Scatter chart (PC1 vs PC2) ────────────
  const classSets = {};
  for (let i = 0; i < labels.length; i++) {
    const cls = labels[i];
    if (!classSets[cls]) classSets[cls] = [];
    classSets[cls].push({ x: scores.get(i, 0), y: scores.get(i, 1) });
  }

  _scatter = new Chart(
    document.getElementById('scatter-chart').getContext('2d'),
    {
      type: 'scatter',
      data: {
        datasets: Object.entries(classSets).map(([cls, pts], idx) => ({
          label: uc.classes[+cls] || `Class ${cls}`,
          data:  pts,
          backgroundColor: PALETTE[idx % PALETTE.length] + 'bb',
          borderColor:     PALETTE[idx % PALETTE.length],
          pointRadius: 5, pointHoverRadius: 8,
        }))
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        animation: { duration: 300 },
        plugins: {
          legend: { labels: { color:'#94a3b8', font:{family:'Inter',size:11}, boxWidth:10, padding:14 } },
          tooltip: {
            backgroundColor:'rgba(15,20,35,0.95)', borderColor:'rgba(124,58,237,0.4)', borderWidth:1,
            titleColor:'#e2e8f0', bodyColor:'#94a3b8',
            callbacks: { label: ctx => `(${ctx.parsed.x.toFixed(3)}, ${ctx.parsed.y.toFixed(3)})` }
          }
        },
        scales: {
          x: { title:{display:true,text:'PC1',color:'#94a3b8'}, grid:{color:'rgba(99,120,200,0.08)'}, ticks:{color:'#64748b'} },
          y: { title:{display:true,text:'PC2',color:'#94a3b8'}, grid:{color:'rgba(99,120,200,0.08)'}, ticks:{color:'#64748b'} }
        }
      }
    }
  );

  // ── Bar chart  (variance per component) ───
  const barLabels  = Array.from({length: d}, (_, i) => `PC${i+1}`);
  const barData    = varExplained.slice(0, d).map(v => +(v * 100).toFixed(3));
  const barBgColor = barData.map((_, i) => i < k ? '#7c3aed' : '#374151');
  const barBorder  = barData.map((_, i) => i < k ? '#a78bfa' : '#4b5563');

  _bar = new Chart(
    document.getElementById('bar-chart').getContext('2d'),
    {
      type: 'bar',
      data: {
        labels: barLabels,
        datasets: [{
          label: '% Variance',
          data:  barData,
          backgroundColor: barBgColor,
          borderColor:     barBorder,
          borderWidth: 1, borderRadius: 4,
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        animation: { duration: 300 },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor:'rgba(15,20,35,0.95)', borderColor:'rgba(124,58,237,0.4)', borderWidth:1,
            titleColor:'#e2e8f0', bodyColor:'#94a3b8',
            callbacks: { label: ctx => `${ctx.parsed.y.toFixed(2)}% variance` }
          }
        },
        scales: {
          x: { ticks:{color:'#64748b', font:{family:'JetBrains Mono',size:10}}, grid:{display:false} },
          y: { title:{display:true,text:'% Variance',color:'#94a3b8'}, ticks:{color:'#64748b'}, grid:{color:'rgba(99,120,200,0.08)'} }
        }
      }
    }
  );

  // ── Reconstruction error curve ─────────────
  const errX = Array.from({length: d}, (_, i) => i + 1);
  const errY = errorCurve.slice(0, d).map(v => +(v * 100).toFixed(3));
  // Highlight dot at current k
  const dotY = errX.map(ki => ki === k ? errY[ki-1] : null);

  _error = new Chart(
    document.getElementById('error-chart').getContext('2d'),
    {
      type: 'line',
      data: {
        labels: errX,
        datasets: [
          {
            label: 'Reconstruction error (%)',
            data: errY,
            borderColor:'#06b6d4', backgroundColor:'rgba(6,182,212,0.08)',
            borderWidth:2.5, fill:true, tension:0.4,
            pointRadius:4, pointBackgroundColor:'#06b6d4',
          },
          {
            label: `k = ${k} selected`,
            data: dotY,
            borderColor:'#f59e0b', backgroundColor:'#f59e0b',
            pointRadius:9, pointStyle:'circle', showLine:false, borderWidth:0,
            spanGaps: false,
          }
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        animation: { duration: 300 },
        plugins: {
          legend: { labels:{color:'#94a3b8', font:{family:'Inter',size:11}, boxWidth:10} },
          tooltip: {
            backgroundColor:'rgba(15,20,35,0.95)', borderColor:'rgba(6,182,212,0.4)', borderWidth:1,
            titleColor:'#e2e8f0', bodyColor:'#94a3b8',
          }
        },
        scales: {
          x: { title:{display:true,text:'k (components)',color:'#94a3b8'}, ticks:{color:'#64748b'}, grid:{color:'rgba(99,120,200,0.08)'} },
          y: { title:{display:true,text:'% Error',color:'#94a3b8'}, ticks:{color:'#64748b'}, grid:{color:'rgba(99,120,200,0.08)'}, min:0, max:100 }
        }
      }
    }
  );

  // ── Insight text ───────────────────────────
  document.getElementById('insight-text').textContent =
    uc.insight(k, varRetained);

  // ── Scatter subtitle ───────────────────────
  document.getElementById('scatter-note').textContent =
    `${uc.label} — ${labels.length} samples · ` +
    `PC1 = ${(varExplained[0]*100).toFixed(1)}%  PC2 = ${(varExplained[1]*100).toFixed(1)}%`;
}

// ──────────────────────────────────────────────
//  Initialise a use-case (generates data + runs PCA)
// ──────────────────────────────────────────────
function initPCACase(caseKey) {
  PCA_STATE.caseKey = caseKey;
  const uc = USE_CASES[caseKey];

  PCA_STATE.data = uc.generate();
  PCA_STATE.pca  = runPCA(PCA_STATE.data.X);

  // Clamp k to valid range for new dimensionality
  PCA_STATE.k = Math.min(2, uc.dims);

  // Sync slider attributes
  const slider = document.getElementById('k-slider');
  slider.min   = 1;
  slider.max   = uc.dims;
  slider.value = PCA_STATE.k;

  renderPCA();
}

// ──────────────────────────────────────────────
//  Global export
// ──────────────────────────────────────────────
window.PCA_MOD = { initPCACase, renderPCA, PCA_STATE };

console.log('[pca.js] PCA module loaded ✓');
