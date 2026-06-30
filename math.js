/**
 * math.js  —  Robust linear algebra for PCA & SVD
 *
 * Uses a plain Matrix class (2D array wrapper) instead of Float64Array hacks,
 * so .rows / .cols are never lost during copy operations.
 */

class Matrix {
  constructor(rows, cols, fill = 0) {
    this.rows = rows;
    this.cols = cols;
    // Store data as a flat regular Array (not typed) for simplicity & safety
    this.data = new Array(rows * cols).fill(fill);
  }

  get(i, j)      { return this.data[i * this.cols + j]; }
  set(i, j, v)   { this.data[i * this.cols + j] = v; return this; }

  clone() {
    const m = new Matrix(this.rows, this.cols);
    m.data = this.data.slice();
    return m;
  }

  static fromArray(arr2d) {
    const r = arr2d.length, c = arr2d[0].length;
    const m = new Matrix(r, c);
    for (let i = 0; i < r; i++)
      for (let j = 0; j < c; j++)
        m.set(i, j, arr2d[i][j]);
    return m;
  }

  // Returns a specific row as a plain JS array
  row(i) {
    return this.data.slice(i * this.cols, (i + 1) * this.cols);
  }

  // Print to console for debugging
  print(label = '') {
    if (label) console.log(label);
    for (let i = 0; i < this.rows; i++)
      console.log(this.row(i).map(v => v.toFixed(4)).join('\t'));
  }
}

// ──────────────────────────────────────────────
//  Basic operations
// ──────────────────────────────────────────────

function matTranspose(M) {
  const T = new Matrix(M.cols, M.rows);
  for (let i = 0; i < M.rows; i++)
    for (let j = 0; j < M.cols; j++)
      T.set(j, i, M.get(i, j));
  return T;
}

function matMultiply(A, B) {
  if (A.cols !== B.rows)
    throw new Error(`Shape mismatch: (${A.rows}×${A.cols}) × (${B.rows}×${B.cols})`);
  const C = new Matrix(A.rows, B.cols);
  for (let i = 0; i < A.rows; i++)
    for (let k = 0; k < A.cols; k++) {
      const aik = A.get(i, k);
      if (aik === 0) continue;
      for (let j = 0; j < B.cols; j++)
        C.data[i * C.cols + j] += aik * B.get(k, j);
    }
  return C;
}

// ──────────────────────────────────────────────
//  Centering
// ──────────────────────────────────────────────

function colMeans(X) {
  const mu = new Array(X.cols).fill(0);
  for (let i = 0; i < X.rows; i++)
    for (let j = 0; j < X.cols; j++)
      mu[j] += X.get(i, j);
  for (let j = 0; j < X.cols; j++) mu[j] /= X.rows;
  return mu;
}

function centerMatrix(X) {
  const mu = colMeans(X);
  const Xc = X.clone();
  for (let i = 0; i < Xc.rows; i++)
    for (let j = 0; j < Xc.cols; j++)
      Xc.set(i, j, Xc.get(i, j) - mu[j]);
  return { Xc, mu };
}

// ──────────────────────────────────────────────
//  Covariance matrix  C = Xcᵀ Xc / (n-1)
// ──────────────────────────────────────────────

function covariance(Xc) {
  const n = Xc.rows, d = Xc.cols;
  const C = new Matrix(d, d);
  for (let i = 0; i < d; i++)
    for (let j = i; j < d; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += Xc.get(k, i) * Xc.get(k, j);
      s /= (n - 1);
      C.set(i, j, s);
      C.set(j, i, s);
    }
  return C;
}

// ──────────────────────────────────────────────
//  Jacobi eigen-decomposition  (symmetric matrix)
//  Returns { values: number[], vectors: Matrix }  sorted descending
// ──────────────────────────────────────────────

function jacobiEigen(C) {
  const n = C.rows;
  const A = C.clone();
  // Eigenvector matrix starts as identity
  const V = new Matrix(n, n);
  for (let i = 0; i < n; i++) V.set(i, i, 1);

  const MAX_ITER = 1000 * n * n;
  for (let iter = 0; iter < MAX_ITER; iter++) {
    // Find largest off-diagonal element
    let p = 0, q = 1, maxVal = 0;
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        const v = Math.abs(A.get(i, j));
        if (v > maxVal) { maxVal = v; p = i; q = j; }
      }
    if (maxVal < 1e-12) break;

    // Jacobi rotation angle
    const App = A.get(p, p), Aqq = A.get(q, q), Apq = A.get(p, q);
    const theta = (Aqq - App) / (2 * Apq);
    const t = Math.sign(theta) / (Math.abs(theta) + Math.sqrt(1 + theta * theta));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    // Update A diagonal
    A.set(p, p, App - t * Apq);
    A.set(q, q, Aqq + t * Apq);
    A.set(p, q, 0);
    A.set(q, p, 0);

    // Update remaining rows/cols
    for (let r = 0; r < n; r++) {
      if (r === p || r === q) continue;
      const Arp = A.get(r, p), Arq = A.get(r, q);
      A.set(r, p, c * Arp - s * Arq); A.set(p, r, c * Arp - s * Arq);
      A.set(r, q, s * Arp + c * Arq); A.set(q, r, s * Arp + c * Arq);
    }

    // Update eigenvector matrix
    for (let r = 0; r < n; r++) {
      const Vrp = V.get(r, p), Vrq = V.get(r, q);
      V.set(r, p, c * Vrp - s * Vrq);
      V.set(r, q, s * Vrp + c * Vrq);
    }
  }

  // Extract eigenvalues from diagonal of A
  const values = [];
  for (let i = 0; i < n; i++) values.push(A.get(i, i));

  // Sort descending
  const idx = values.map((v, i) => i).sort((a, b) => values[b] - values[a]);
  const sortedVals = idx.map(i => values[i]);
  const sortedVecs = new Matrix(n, n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++)
      sortedVecs.set(i, j, V.get(i, idx[j]));

  return { values: sortedVals, vectors: sortedVecs };
}

// ──────────────────────────────────────────────
//  Thin SVD  via  AᵀA eigen trick
//  Returns { U: Matrix, S: number[], V: Matrix }
// ──────────────────────────────────────────────

function thinSVD(A) {
  const m = A.rows, n = A.cols;
  const AT  = matTranspose(A);
  const AtA = matMultiply(AT, A);
  const { values: lambdas, vectors: V } = jacobiEigen(AtA);

  // σᵢ = √λᵢ  (clip tiny negatives from floating point)
  const S = lambdas.map(l => l > 1e-10 ? Math.sqrt(l) : 0);

  // U = A V Σ⁻¹
  const AV = matMultiply(A, V);
  const U  = new Matrix(m, n);
  for (let j = 0; j < n; j++) {
    if (S[j] < 1e-10) continue;
    for (let i = 0; i < m; i++)
      U.set(i, j, AV.get(i, j) / S[j]);
  }

  return { U, S, V };
}

// ──────────────────────────────────────────────
//  RMSE on known entries
//  mask: Matrix where 1 = known, 0 = missing
// ──────────────────────────────────────────────

function rmseOnKnown(R, Rhat, mask) {
  let sum = 0, count = 0;
  for (let i = 0; i < R.rows; i++)
    for (let j = 0; j < R.cols; j++)
      if (mask.get(i, j) === 1) {
        const d = R.get(i, j) - Rhat.get(i, j);
        sum += d * d; count++;
      }
  return count > 0 ? Math.sqrt(sum / count) : 0;
}

// ──────────────────────────────────────────────
//  Global export
// ──────────────────────────────────────────────
window.LA = {
  Matrix, matTranspose, matMultiply,
  colMeans, centerMatrix, covariance,
  jacobiEigen, thinSVD, rmseOnKnown
};

console.log('[math.js] Linear algebra engine loaded ✓');
