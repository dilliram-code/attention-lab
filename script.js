/**
 * Attention Lab — Interactive Transformer Self-Attention Explainer
 * ------------------------------------------------------------------
 * Pure Vanilla ES6+ JavaScript. Zero external ML libraries.
 * All numerical outputs are computed dynamically from the math engine below.
 */
(function () {
  "use strict";

  /* ========================================================================
     1. MATHEMATICAL ENGINE (Pure Functions, Dimension-Checked, Reusable)
     ======================================================================== */

  /**
   * Validate that a value is a non-empty rectangular 2D array of finite numbers.
   */
  function assertMatrix(matrix, name = "matrix") {
    if (!Array.isArray(matrix) || matrix.length === 0) {
      throw new Error(`${name} must be a non-empty 2D array.`);
    }
    const cols = matrix[0]?.length;
    if (!cols || cols === 0) {
      throw new Error(`${name} rows must be non-empty arrays.`);
    }
    matrix.forEach((row, r) => {
      if (!Array.isArray(row) || row.length !== cols) {
        throw new Error(`${name} row ${r} has inconsistent length (expected ${cols}).`);
      }
      row.forEach((val, c) => {
        if (typeof val !== "number" || Number.isNaN(val)) {
          throw new Error(`${name}[${r}][${c}] is not a valid number.`);
        }
      });
    });
  }

  /**
   * Compute the dot product of two equal-length numeric vectors.
   * Formula: sum_i (vectorA[i] * vectorB[i])
   */
  function dotProduct(vectorA, vectorB) {
    if (!Array.isArray(vectorA) || !Array.isArray(vectorB)) {
      throw new Error("dotProduct expects two arrays.");
    }
    if (vectorA.length !== vectorB.length || vectorA.length === 0) {
      throw new Error(
        `dotProduct length mismatch: ${vectorA.length} vs ${vectorB.length}.`
      );
    }
    return vectorA.reduce((sum, val, idx) => sum + val * vectorB[idx], 0);
  }

  /**
   * Transpose an (R x C) matrix into a (C x R) matrix.
   */
  function transposeMatrix(matrix) {
    assertMatrix(matrix, "transposeMatrix input");
    const rows = matrix.length;
    const cols = matrix[0].length;
    return Array.from({ length: cols }, (_, c) =>
      Array.from({ length: rows }, (_, r) => matrix[r][c])
    );
  }

  /**
   * Multiply matrix A (R x K) by matrix B (K x C) -> result (R x C).
   */
  function matrixMultiply(A, B) {
    assertMatrix(A, "Matrix A");
    assertMatrix(B, "Matrix B");
    const rowsA = A.length;
    const colsA = A[0].length;
    const rowsB = B.length;
    const colsB = B[0].length;

    if (colsA !== rowsB) {
      throw new Error(
        `Matrix dimension mismatch: (${rowsA}×${colsA}) cannot multiply (${rowsB}×${colsB}).`
      );
    }

    const B_T = transposeMatrix(B);
    return A.map((rowA) => B_T.map((colB) => dotProduct(rowA, colB)));
  }

  /**
   * Divide every score in a matrix (or 1D array) by sqrt(dk).
   */
  function scaleScores(scores, dk) {
    if (typeof dk !== "number" || dk <= 0) {
      throw new Error(`scaleScores requires dk > 0, got ${dk}.`);
    }
    const factor = Math.sqrt(dk);
    if (Array.isArray(scores[0])) {
      assertMatrix(scores, "scaleScores matrix");
      return scores.map((row) => row.map((val) => val / factor));
    }
    return scores.map((val) => val / factor);
  }

  /**
   * Apply a causal (lower-triangular) mask M to an (n x n) score matrix:
   * M[i][j] = 0 when j <= i (allowed), -Infinity when j > i (future token blocked).
   */
  function applyCausalMask(scoreMatrix) {
    assertMatrix(scoreMatrix, "applyCausalMask input");
    return scoreMatrix.map((row, i) =>
      row.map((val, j) => (j > i ? -Infinity : val))
    );
  }

  /**
   * Numerically stable 1D Softmax:
   * softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
   * Handles -Infinity cleanly (exp(-Infinity) === 0).
   */
  function softmax(scores) {
    if (!Array.isArray(scores) || scores.length === 0) {
      throw new Error("softmax expects a non-empty array of numbers.");
    }
    const finiteValues = scores.filter((v) => Number.isFinite(v));
    if (finiteValues.length === 0) {
      return scores.map(() => 0);
    }
    const maxVal = Math.max(...finiteValues);
    const exps = scores.map((s) => (s === -Infinity ? 0 : Math.exp(s - maxVal)));
    const sumExps = exps.reduce((acc, val) => acc + val, 0);
    return exps.map((e) => (sumExps === 0 ? 0 : e / sumExps));
  }

  /**
   * Apply softmax independently to each row of a 2D score matrix.
   */
  function softmaxMatrix(scoreMatrix) {
    assertMatrix(scoreMatrix, "softmaxMatrix input");
    return scoreMatrix.map((row) => softmax(row));
  }

  /**
   * Compute a single weighted sum vector from 1D weights and 2D Value vectors.
   * Output[d] = sum_i (weights[i] * values[i][d])
   */
  function calculateWeightedSum(weights, values) {
    assertMatrix(values, "values");
    if (!Array.isArray(weights) || weights.length !== values.length) {
      throw new Error(
        `weights length (${weights?.length}) must match values count (${values.length}).`
      );
    }
    const dim = values[0].length;
    return Array.from({ length: dim }, (_, d) =>
      weights.reduce((sum, w, i) => sum + w * values[i][d], 0)
    );
  }

  /**
   * Compute scaled dot-product attention from Q, K, V matrices.
   * Returns every intermediate matrix so the UI can inspect each stage.
   */
  function calculateAttention(Q, K, V, options = {}) {
    assertMatrix(Q, "Q");
    assertMatrix(K, "K");
    assertMatrix(V, "V");
    const dk = options.dk ?? K[0].length;
    const causalMask = Boolean(options.causalMask);

    const K_T = transposeMatrix(K);
    const rawScores = matrixMultiply(Q, K_T);
    const scaledScores = scaleScores(rawScores, dk);
    const maskedScores = causalMask ? applyCausalMask(scaledScores) : scaledScores;
    const weights = softmaxMatrix(maskedScores);
    const output = matrixMultiply(weights, V);

    return { dk, K_T, rawScores, scaledScores, maskedScores, weights, output };
  }

  /**
   * Full self-attention starting from input embeddings X and weight matrices.
   */
  function calculateFullSelfAttention(X, W_Q, W_K, W_V, options = {}) {
    const Q = matrixMultiply(X, W_Q);
    const K = matrixMultiply(X, W_K);
    const V = matrixMultiply(X, W_V);
    const attention = calculateAttention(Q, K, V, options);
    return { X, W_Q, W_K, W_V, Q, K, V, ...attention };
  }

  /* ========================================================================
     2. DEFAULT DATASETS & APPLICATION STATE
     ======================================================================== */

  const DEFAULT_E2E_DATA = {
    tokens: ["The", "cat", "sat"],
    X: [
      [1, 0, 2, 1],
      [0, 1, 1, 2],
      [1, 1, 0, 1],
    ],
    W_Q: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
      [0, 0, 0],
    ],
    W_K: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
      [0, 0, 0],
    ],
    W_V: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
      [0, 0, 0],
    ],
  };

  // Illustrative embeddings for Module 2 (distinct from E2E integer dataset)
  const M2_SAMPLE_EMBEDDINGS = {
    the: { id: 101, vec: [0.2, 0.5, 0.1, 0.8] },
    cat: { id: 205, vec: [0.7, 0.3, 0.9, 0.2] },
    sat: { id: 310, vec: [0.4, 0.8, 0.2, 0.6] },
    on: { id: 142, vec: [0.1, 0.4, 0.6, 0.3] },
    mat: { id: 418, vec: [0.8, 0.2, 0.7, 0.4] },
    transformers: { id: 512, vec: [0.9, 0.6, 0.4, 0.9] },
    pay: { id: 604, vec: [0.3, 0.7, 0.5, 0.2] },
    attention: { id: 777, vec: [0.8, 0.9, 0.3, 0.7] },
    fast: { id: 830, vec: [0.5, 0.6, 0.8, 0.1] },
  };

  // Illustrative 10-token sentence data for Module 1 & Section 7
  const SENTENCE_TOKENS = [
    "The", "cat", "sat", "on", "the", "mat", "because", "it", "was", "tired",
  ];

  // Illustrative 4D Value vectors for Section 7 live weighted sum calculation
  const SENTENCE_VALUES = [
    [0.2, 0.1, 0.1, 0.4], // The
    [0.9, 0.8, 0.2, 0.6], // cat
    [0.3, 0.4, 0.9, 0.2], // sat
    [0.1, 0.2, 0.4, 0.1], // on
    [0.2, 0.1, 0.1, 0.3], // the
    [0.4, 0.3, 0.5, 0.7], // mat
    [0.1, 0.2, 0.3, 0.8], // because
    [0.5, 0.5, 0.4, 0.5], // it
    [0.2, 0.3, 0.6, 0.4], // was
    [0.6, 0.9, 0.3, 0.9], // tired
  ];

  const SENTENCE_PROFILES = {
    1: {
      queryVec: [0.85, 0.72, 0.15, 0.40],
      weights: [0.11, 0.38, 0.20, 0.03, 0.02, 0.06, 0.03, 0.08, 0.03, 0.06],
      note: 'Token "cat" attends strongly to itself, "sat" (its action), and "The" (its determiner).',
    },
    2: {
      queryVec: [0.35, 0.45, 0.92, 0.25],
      weights: [0.04, 0.34, 0.22, 0.11, 0.03, 0.18, 0.02, 0.03, 0.01, 0.02],
      note: 'Action token "sat" links to who sat ("cat") and where ("on", "mat").',
    },
    5: {
      queryVec: [0.42, 0.25, 0.55, 0.68],
      weights: [0.02, 0.08, 0.21, 0.15, 0.18, 0.28, 0.02, 0.03, 0.01, 0.02],
      note: 'Noun "mat" looks back at its determiner "the", preposition "on", and verb "sat".',
    },
    7: {
      queryVec: [0.78, 0.84, 0.22, 0.65],
      weights: [0.03, 0.54, 0.04, 0.02, 0.02, 0.06, 0.05, 0.07, 0.04, 0.13],
      note: 'Pronoun "it" collects strong context from "cat" (0.54) and "tired" (0.13) to resolve what "it" refers to.',
    },
    9: {
      queryVec: [0.58, 0.88, 0.28, 0.91],
      weights: [0.02, 0.29, 0.05, 0.01, 0.01, 0.03, 0.12, 0.22, 0.08, 0.17],
      note: 'Adjective "tired" connects back to "cat" (who is tired), "it", and "because".',
    },
  };

  function cloneMatrix(m) {
    return m.map((row) => [...row]);
  }

  const appState = {
    completedSections: new Set(),
    quizAnswers: {}, // { questionId: { selectedIdx, correct } }

    // Module 1
    m1SelectedToken: null,

    // Module 2
    m2Sentence: "The cat sat",
    m2SelectedTokenIdx: 1,

    // Module 3
    m3SelectedRole: "Q",
    m3ProjMatrix: "Q",
    m3TargetCell: { row: 0, col: 0 },

    // Module 4
    m4QueryIdx: 1,
    m4KeyIdx: 1,
    m4Q: [
      [1, 0, 2],
      [0, 1, 1],
      [1, 1, 0],
    ],
    m4K: [
      [1, 0, 2],
      [0, 1, 1],
      [1, 1, 0],
    ],

    // Module 5
    m5Dk: 9,

    // Module 6
    m6Scores: [2, 4, 4],

    // Module 7
    m7Weights: [0.14, 0.43, 0.43],
    m7AutoNormalize: true,
    m7Values: [
      [1, 2, 3],
      [3, 5, 7],
      [2, 8, 1],
    ],

    // Section 5: End-to-End Calculator
    e2e: {
      tokens: [...DEFAULT_E2E_DATA.tokens],
      X: cloneMatrix(DEFAULT_E2E_DATA.X),
      W_Q: cloneMatrix(DEFAULT_E2E_DATA.W_Q),
      W_K: cloneMatrix(DEFAULT_E2E_DATA.W_K),
      W_V: cloneMatrix(DEFAULT_E2E_DATA.W_V),
      activeStage: 6, // 0..6
      revealedUpTo: 6,
      showDetails: false,
    },

    // Section 6: Heatmap
    hmMode: "live", // 'live' | 'illustrative'
    hmSelectedCell: { row: 0, col: 1 },
    hmSelectedRow: 0,

    // Section 7: Sentence Viz
    s7SelectedToken: 7,

    // Section 8: Cross-Attention
    s8SelectedDecIdx: 1,

    // Section 9: Causal Mask
    s9MaskEnabled: true,

    // Section 10: Multi-Head
    s10ActiveHead: 0,
    s10CompareAll: false,

    // Section 14: Advanced Topic
    s14ActiveTopic: "pos",
    s14SeqLen: 512,
    s14KvStep: 3,
  };

  /* ========================================================================
     3. SHARED HELPERS & RENDERERS
     ======================================================================== */

  function fmt(num, decimals = 2) {
    if (num === -Infinity) return "-∞";
    if (!Number.isFinite(num)) return "0.00";
    const fixed = Number(num).toFixed(decimals);
    return fixed === "-0.00" ? "0.00" : fixed;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /**
   * Reusable matrix HTML renderer.
   */
  function renderMatrix(matrix, options = {}) {
    const {
      label = "",
      labelClass = "",
      decimals = 2,
      rowLabels = null,
      colLabels = null,
      highlightRow = -1,
      highlightCol = -1,
      targetCell = null,
      clickable = false,
      dataTag = "",
    } = options;

    const cols = matrix[0].length;
    let html = `<div class="matrix-box">`;
    if (label) {
      html += `<div class="matrix-label ${labelClass}">${label}</div>`;
    }

    if (colLabels) {
      const gridCols = rowLabels
        ? `auto repeat(${cols}, minmax(48px, 1fr))`
        : `repeat(${cols}, minmax(48px, 1fr))`;
      html += `<div class="matrix-grid" style="grid-template-columns: ${gridCols}">`;
      if (rowLabels) html += `<div></div>`;
      colLabels.forEach((cl) => {
        html += `<div class="matrix-cell" style="background:none;color:var(--text-muted);font-weight:700;">${escapeHtml(cl)}</div>`;
      });
    } else {
      html += `<div class="matrix-grid" style="grid-template-columns: repeat(${cols}, minmax(46px, 1fr))">`;
    }

    matrix.forEach((row, r) => {
      if (rowLabels) {
        html += `<div class="matrix-cell" style="background:none;color:var(--text-muted);font-weight:700;">${escapeHtml(rowLabels[r])}</div>`;
      }
      row.forEach((val, c) => {
        const classes = ["matrix-cell"];
        if (clickable) classes.push("clickable");
        if (r === highlightRow) classes.push("hl-row");
        if (c === highlightCol) classes.push("hl-col");
        if (targetCell && targetCell.row === r && targetCell.col === c) {
          classes.push("hl-target");
        }
        const valueStr = Number.isInteger(val) && decimals === 0 ? String(val) : fmt(val, decimals);
        if (clickable) {
          html += `<button type="button" class="${classes.join(" ")}" data-matrix-tag="${dataTag}" data-row="${r}" data-col="${c}" title="Inspect cell (${r + 1}, ${c + 1})">${valueStr}</button>`;
        } else {
          html += `<div class="${classes.join(" ")}">${valueStr}</div>`;
        }
      });
    });

    html += `</div></div>`;
    return html;
  }

  /**
   * Reusable heatmap table renderer.
   */
  function renderHeatmap(matrix, tokens, options = {}) {
    const {
      selectedCell = null,
      selectedRow = -1,
      interactive = true,
      idPrefix = "hm",
      maskedFuture = false,
    } = options;

    let html = `<table class="hm-table"><thead><tr><th scope="col" class="hm-col-head">Q \\ K</th>`;
    tokens.forEach((tok) => {
      html += `<th scope="col" class="hm-col-head c-k">${escapeHtml(tok)}</th>`;
    });
    html += `</tr></thead><tbody>`;

    matrix.forEach((row, r) => {
      const rowActive = r === selectedRow ? "active" : "";
      html += `<tr><th scope="row" class="hm-row-head">`;
      if (interactive) {
        html += `<button type="button" class="hm-row-btn ${rowActive}" data-hm-row="${r}" title="Show full distribution for ${escapeHtml(tokens[r])}">${escapeHtml(tokens[r])}</button>`;
      } else {
        html += `<span class="c-q">${escapeHtml(tokens[r])}</span>`;
      }
      html += `</th>`;

      row.forEach((weight, c) => {
        const isMasked = maskedFuture && c > r;
        const isCellActive = selectedCell && selectedCell.row === r && selectedCell.col === c;
        const alpha = Math.max(0.08, Math.min(0.95, weight));
        const bg = isMasked
          ? "rgba(244, 63, 94, 0.16)"
          : `rgba(59, 130, 246, ${alpha.toFixed(2)})`;
        const textColor = isMasked
          ? "var(--rose)"
          : alpha > 0.45
          ? "#FFFFFF"
          : "var(--text-primary)";

        html += `<td>`;
        if (interactive) {
          html += `<button type="button" class="hm-cell-btn ${isCellActive ? "active" : ""}" data-${idPrefix}-cell="1" data-row="${r}" data-col="${c}" style="background:${bg};color:${textColor};" title="${escapeHtml(tokens[r])} → ${escapeHtml(tokens[c])}: ${fmt(weight, 3)}">${isMasked ? "0.00 🔒" : fmt(weight, 2)}</button>`;
        } else {
          html += `<div class="hm-cell-btn" style="display:grid;place-items:center;cursor:default;background:${bg};color:${textColor};">${isMasked ? "0.00 🔒" : fmt(weight, 2)}</div>`;
        }
        html += `</td>`;
      });
      html += `</tr>`;
    });

    html += `</tbody></table>`;
    return html;
  }

  /**
   * Draw animated SVG curved arcs from queryIdx to all target tokens.
   */
  function drawAttentionArcs(svgEl, tokens, queryIdx, weights) {
    if (!svgEl) return;
    const vb = svgEl.viewBox.baseVal;
    const width = vb && vb.width ? vb.width : 900;
    const height = vb && vb.height ? vb.height : 150;
    const n = tokens.length;
    const colW = width / n;
    const baseY = height - 8;
    const startX = (queryIdx + 0.5) * colW;

    let paths = "";
    weights.forEach((w, idx) => {
      const endX = (idx + 0.5) * colW;
      const strokeW = Math.max(1.4, w * 14);
      const opacity = Math.max(0.12, Math.min(0.96, w * 1.45));
      const color = idx === queryIdx ? "#22D3EE" : w >= 0.2 ? "#A78BFA" : "#3B82F6";

      if (idx === queryIdx) {
        // Self-loop arc
        paths += `<path class="arc-path arc-animated" d="M ${startX - 10} ${baseY} C ${startX - 24} ${baseY - 46}, ${startX + 24} ${baseY - 46}, ${startX + 10} ${baseY}" stroke="${color}" stroke-width="${strokeW.toFixed(1)}" stroke-opacity="${opacity.toFixed(2)}" />`;
      } else {
        const dist = Math.abs(idx - queryIdx);
        const arcHeight = Math.min(height - 20, 32 + dist * 16);
        const midX = (startX + endX) / 2;
        const ctrlY = baseY - arcHeight;
        paths += `<path class="arc-path arc-animated" d="M ${startX} ${baseY} Q ${midX} ${ctrlY} ${endX} ${baseY}" stroke="${color}" stroke-width="${strokeW.toFixed(1)}" stroke-opacity="${opacity.toFixed(2)}" />`;
      }
    });

    svgEl.innerHTML = `<title>Attention connections from ${escapeHtml(tokens[queryIdx])}</title>${paths}`;
  }

  function updateInspector(title, liveHtml) {
    const titleEl = document.getElementById("inspector-title");
    const liveEl = document.getElementById("inspector-live-event");
    if (title && titleEl) titleEl.textContent = title;
    if (liveHtml && liveEl) liveEl.innerHTML = liveHtml;
  }

  function typesetMath(root = document.body) {
    if (typeof window.renderMathInElement === "function") {
      try {
        window.renderMathInElement(root, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "$", right: "$", display: false },
          ],
          throwOnError: false,
        });
      } catch (e) {
        // Ignore KaTeX edge errors silently
      }
    }
  }

  /* ========================================================================
     4. MODULE 1: WHAT IS ATTENTION? (Pronoun "it" Resolution)
     ======================================================================== */

  function getM1WeightsForToken(idx) {
    if (SENTENCE_PROFILES[idx]) return SENTENCE_PROFILES[idx].weights;
    // Generate normalized illustrative weights centered on token & neighbors
    const raw = SENTENCE_TOKENS.map((_, j) => {
      const dist = Math.abs(idx - j);
      if (dist === 0) return 2.2;
      if (dist === 1) return 1.2;
      return 0.2;
    });
    return softmax(raw);
  }

  function renderModule1() {
    const rowEl = document.getElementById("m1-token-row");
    const svgEl = document.getElementById("m1-arc-svg");
    const readoutEl = document.getElementById("m1-readout");
    if (!rowEl || !svgEl || !readoutEl) return;

    const qIdx = appState.m1SelectedToken;
    const weights = qIdx !== null ? getM1WeightsForToken(qIdx) : null;

    rowEl.innerHTML = SENTENCE_TOKENS.map((tok, i) => {
      const isQuery = i === qIdx;
      const w = weights ? weights[i] : null;
      const isHigh = !isQuery && w !== null && w >= 0.2;
      const cls = [
        "token-pill-btn",
        isQuery ? "is-query" : "",
        isHigh ? "is-target-high" : "",
      ]
        .filter(Boolean)
        .join(" ");
      return `
        <button type="button" class="${cls}" data-m1-idx="${i}" aria-pressed="${isQuery}">
          <span>${escapeHtml(tok)}</span>
          <span class="token-score-tag">${w !== null ? fmt(w, 2) : "—"}</span>
        </button>`;
    }).join("");

    if (qIdx === null) {
      svgEl.innerHTML = "";
      readoutEl.innerHTML =
        'Click <strong>[it]</strong> (or any word) above, or press <strong>“Show me how attention works”</strong> to trace how context flows.';
      return;
    }

    drawAttentionArcs(svgEl, SENTENCE_TOKENS, qIdx, weights);

    // Find top non-self attended token
    let topIdx = 0;
    let topW = -1;
    weights.forEach((w, i) => {
      if (i !== qIdx && w > topW) {
        topW = w;
        topIdx = i;
      }
    });

    const selectedWord = SENTENCE_TOKENS[qIdx];
    const topWord = SENTENCE_TOKENS[topIdx];
    const customMsg =
      qIdx === 7
        ? `<strong>“${selectedWord}”</strong> sends its Query across the sentence and collects its strongest context from <strong>“${topWord}”</strong> (illustrative weight <code>${fmt(topW, 2)}</code>) and <strong>“tired”</strong> (<code>${fmt(weights[9], 2)}</code>).`
        : `<strong>“${selectedWord}”</strong> attends most strongly to <strong>“${topWord}”</strong> (illustrative weight <code>${fmt(topW, 2)}</code>) and itself (<code>${fmt(weights[qIdx], 2)}</code>).`;

    readoutEl.innerHTML = customMsg;
    updateInspector(
      "Module 1: What is Attention?",
      `Selected Query: <strong>"${selectedWord}"</strong><br>Top context token: <strong>"${topWord}"</strong> (${fmt(topW * 100, 0)}%)`
    );
  }

  /* ========================================================================
     5. MODULE 2: TOKENIZATION & EMBEDDINGS
     ======================================================================== */

  function getIllustrativeTokenData(word, position) {
    const clean = word.toLowerCase().replace(/[^a-z0-9]/g, "");
    if (M2_SAMPLE_EMBEDDINGS[clean]) {
      return M2_SAMPLE_EMBEDDINGS[clean];
    }
    // Deterministic illustrative hash for any user-typed word
    let hash = 100 + position * 37;
    for (let i = 0; i < word.length; i += 1) {
      hash = (hash * 31 + word.charCodeAt(i)) % 900;
    }
    const id = 100 + hash;
    const vec = [0, 1, 2, 3].map((d) => {
      const val = ((hash * (d + 3) + word.length * (d + 7)) % 90) / 100 + 0.08;
      return Number(Math.min(0.98, val).toFixed(2));
    });
    return { id, vec };
  }

  function renderModule2() {
    const cardsEl = document.getElementById("m2-token-cards");
    const inspectorEl = document.getElementById("m2-vector-inspector");
    if (!cardsEl || !inspectorEl) return;

    const words = appState.m2Sentence.trim().split(/\s+/).filter(Boolean).slice(0, 8);
    if (words.length === 0) {
      cardsEl.innerHTML = "<p>Please enter at least one word above.</p>";
      inspectorEl.innerHTML = "";
      return;
    }

    if (appState.m2SelectedTokenIdx >= words.length) {
      appState.m2SelectedTokenIdx = 0;
    }

    const tokenObjs = words.map((word, idx) => ({
      word,
      ...getIllustrativeTokenData(word, idx),
    }));

    cardsEl.innerHTML = tokenObjs
      .map((t, idx) => {
        const active = idx === appState.m2SelectedTokenIdx ? "active" : "";
        return `
          <button type="button" class="token-card-btn ${active}" data-m2-idx="${idx}" aria-pressed="${idx === appState.m2SelectedTokenIdx}">
            <span class="token-card-word">${escapeHtml(t.word)}</span>
            <span class="token-card-id">Token ID: ${t.id}</span>
            <span class="token-card-vec">[${t.vec.map((v) => fmt(v, 1)).join(", ")}]</span>
          </button>`;
      })
      .join("");

    const sel = tokenObjs[appState.m2SelectedTokenIdx];
    const dimNames = ["Dim 1 (Entity)", "Dim 2 (Action)", "Dim 3 (Context)", "Dim 4 (Grammar)"];
    inspectorEl.innerHTML = `
      <div>
        <strong>Inspecting Token:</strong> <span class="mono-badge">${escapeHtml(sel.word)}</span>
        → ID <code>${sel.id}</code> → Embedding Vector <code>[${sel.vec.join(", ")}]</code>
      </div>
      <div class="vec-bars">
        ${sel.vec
          .map(
            (v, d) => `
          <div class="vec-dim-item">
            <div class="vec-dim-head"><span>${dimNames[d]}</span><strong>${fmt(v, 2)}</strong></div>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.round(v * 100)}%;background:var(--cyan);"></div></div>
          </div>`
          )
          .join("")}
      </div>`;

    updateInspector(
      "Module 2: Tokens & Embeddings",
      `Token <strong>"${escapeHtml(sel.word)}"</strong> (ID ${sel.id})<br>Vector: [${sel.vec.join(", ")}]`
    );
  }

  /* ========================================================================
     6. MODULE 3: QUERY, KEY, VALUE & MATRIX PROJECTION EXPLORER
     ======================================================================== */

  const QKV_INFO = {
    Q: {
      title: "Query (Q) — Blue",
      colorClass: "c-q",
      meaning: "“What information am I looking for?”",
      role: "Each token creates a Query vector to search for relevant context in every other token.",
      analogy: "Like typing a search phrase into a library catalog: “books about sleepy animals”.",
      math: "Q = X · W_Q   (shape: 3×4 multiplied by 4×3 → 3×3)",
      example: "For token 'cat' with X₂ = [0, 1, 1, 2], multiplying by W_Q produces Q₂ = [0, 1, 1].",
    },
    K: {
      title: "Key (K) — Purple",
      colorClass: "c-k",
      meaning: "“What information do I contain?”",
      role: "Each token creates a Key vector acting as an index label so Queries can score how well they match.",
      analogy: "Like the subject tags printed on the spine of every library book.",
      math: "K = X · W_K   (shape: 3×4 multiplied by 4×3 → 3×3)",
      example: "For token 'The' with X₁ = [1, 0, 2, 1], multiplying by W_K produces K₁ = [1, 0, 2].",
    },
    V: {
      title: "Value (V) — Orange",
      colorClass: "c-v",
      meaning: "“What information should I contribute?”",
      role: "Once attention weights decide how much each book matches, the Value vector provides the actual content to blend.",
      analogy: "Like the chapters inside the book that you read and summarize after finding a match.",
      math: "V = X · W_V   (shape: 3×4 multiplied by 4×3 → 3×3)",
      example: "For token 'sat' with X₃ = [1, 1, 0, 1], multiplying by W_V produces V₃ = [1, 1, 0].",
    },
  };

  function renderModule3() {
    const detailEl = document.getElementById("m3-qkv-detail");
    const stageEl = document.getElementById("m3-matrix-stage");
    const breakdownEl = document.getElementById("m3-cell-breakdown");
    if (!detailEl || !stageEl || !breakdownEl) return;

    const roleData = QKV_INFO[appState.m3SelectedRole];
    detailEl.innerHTML = `
      <h4 class="${roleData.colorClass}">${roleData.title}</h4>
      <p><strong>Meaning:</strong> ${roleData.meaning}</p>
      <p><strong>Role:</strong> ${roleData.role}</p>
      <p><strong>Library Analogy:</strong> ${roleData.analogy}</p>
      <p><strong>Math:</strong> <code>${roleData.math}</code></p>
      <p style="margin-bottom:0;"><strong>Numerical Example:</strong> ${roleData.example}</p>
    `;

    // Matrix Projection Explorer
    const X = DEFAULT_E2E_DATA.X;
    const projName = appState.m3ProjMatrix;
    const W =
      projName === "Q"
        ? DEFAULT_E2E_DATA.W_Q
        : projName === "K"
        ? DEFAULT_E2E_DATA.W_K
        : DEFAULT_E2E_DATA.W_V;
    const result = matrixMultiply(X, W);
    const colorCls = projName === "Q" ? "c-q" : projName === "K" ? "c-k" : "c-v";
    const { row, col } = appState.m3TargetCell;

    stageEl.innerHTML = `
      ${renderMatrix(X, {
        label: "X (3×4)",
        decimals: 0,
        highlightRow: row,
      })}
      <div class="matrix-op">×</div>
      ${renderMatrix(W, {
        label: `W_${projName} (4×3)`,
        labelClass: colorCls,
        decimals: 0,
        highlightCol: col,
      })}
      <div class="matrix-op">=</div>
      ${renderMatrix(result, {
        label: `${projName} (3×3)`,
        labelClass: colorCls,
        decimals: 0,
        targetCell: { row, col },
        clickable: true,
        dataTag: "m3-result",
      })}
    `;

    const rowVec = X[row];
    const colVec = W.map((r) => r[col]);
    const terms = rowVec.map((val, k) => `(${val} × ${colVec[k]})`).join(" + ");
    const cellSum = dotProduct(rowVec, colVec);

    breakdownEl.innerHTML = `
      <strong>Computing <span class="${colorCls}">${projName}[${row + 1}, ${col + 1}]</span></strong>
      (Row ${row + 1} of <code>X</code> · Column ${col + 1} of <code class="${colorCls}">W_${projName}</code>):<br>
      <code>${terms} = <strong>${cellSum}</strong></code>
    `;
  }

  /* ========================================================================
     7. MODULE 4: STEP 1 — ATTENTION SCORES (DOT PRODUCT & HEATMAP)
     ======================================================================== */

  function renderModule4Sliders() {
    const slidersEl = document.getElementById("m4-vector-sliders");
    if (!slidersEl) return;

    const qIdx = appState.m4QueryIdx;
    const kIdx = appState.m4KeyIdx;
    const qVec = appState.m4Q[qIdx];
    const kVec = appState.m4K[kIdx];
    const tokens = DEFAULT_E2E_DATA.tokens;

    slidersEl.innerHTML = `
      <div class="vec-editor-card">
        <div class="c-q" style="margin-bottom:6px;">Query Vector <strong>Q_${tokens[qIdx]}</strong> = <span id="m4-q-vec-text">[${qVec.join(", ")}]</span></div>
        ${qVec
          .map(
            (val, d) => `
          <div class="slider-mini-row">
            <span>q${d + 1}</span>
            <input type="range" min="-2" max="4" step="1" value="${val}" data-m4-vec="Q" data-dim="${d}" aria-label="Query dimension ${d + 1}">
            <strong id="m4-q-val-${d}">${val}</strong>
          </div>`
          )
          .join("")}
      </div>
      <div class="vec-editor-card">
        <div class="c-k" style="margin-bottom:6px;">Key Vector <strong>K_${tokens[kIdx]}</strong> = <span id="m4-k-vec-text">[${kVec.join(", ")}]</span></div>
        ${kVec
          .map(
            (val, d) => `
          <div class="slider-mini-row">
            <span>k${d + 1}</span>
            <input type="range" min="-2" max="4" step="1" value="${val}" data-m4-vec="K" data-dim="${d}" aria-label="Key dimension ${d + 1}">
            <strong id="m4-k-val-${d}">${val}</strong>
          </div>`
          )
          .join("")}
      </div>
    `;
  }

  function renderModule4(animatePulse = false, rebuildSliders = true) {
    const visualEl = document.getElementById("m4-dot-visual");
    const rawMatEl = document.getElementById("m4-raw-matrix");
    const scaledMatEl = document.getElementById("m4-scaled-matrix");
    if (!visualEl || !rawMatEl || !scaledMatEl) return;

    if (rebuildSliders) {
      renderModule4Sliders();
    }

    const qIdx = appState.m4QueryIdx;
    const kIdx = appState.m4KeyIdx;
    const qVec = appState.m4Q[qIdx];
    const kVec = appState.m4K[kIdx];
    const tokens = DEFAULT_E2E_DATA.tokens;

    const qTextEl = document.getElementById("m4-q-vec-text");
    const kTextEl = document.getElementById("m4-k-vec-text");
    if (qTextEl) qTextEl.textContent = `[${qVec.join(", ")}]`;
    if (kTextEl) kTextEl.textContent = `[${kVec.join(", ")}]`;
    qVec.forEach((v, d) => {
      const el = document.getElementById(`m4-q-val-${d}`);
      if (el) el.textContent = String(v);
    });
    kVec.forEach((v, d) => {
      const el = document.getElementById(`m4-k-val-${d}`);
      if (el) el.textContent = String(v);
    });

    const products = qVec.map((qVal, d) => qVal * kVec[d]);
    const rawDot = dotProduct(qVec, kVec);
    const dk = qVec.length;
    const sqrtDk = Math.sqrt(dk);
    const scaled = rawDot / sqrtDk;

    visualEl.innerHTML = `
      <div><strong>Element-by-Element Dot Product (<span class="c-q">Q_${tokens[qIdx]}</span> · <span class="c-k">K_${tokens[kIdx]}</span>):</strong></div>
      <div class="dot-terms-row">
        ${qVec
          .map(
            (qv, d) => `
          <div class="dot-term-card ${animatePulse ? "pulse" : ""}">
            (<span class="c-q">${qv}</span> × <span class="c-k">${kVec[d]}</span>) = <strong>${products[d]}</strong>
          </div>`
          )
          .join('<span class="wf-arrow">+</span>')}
        <span class="wf-arrow">=</span>
        <span class="mono-badge">Raw Score: ${rawDot}</span>
      </div>
      <div>
        <strong>Divide by √d<sub>k</sub> (√${dk} ≈ ${fmt(sqrtDk, 3)}):</strong>
        <code>${rawDot} / ${fmt(sqrtDk, 3)} = <strong>${fmt(scaled, 3)}</strong></code>
      </div>
    `;

    const K_T = transposeMatrix(appState.m4K);
    const rawMatrix = matrixMultiply(appState.m4Q, K_T);
    const scaledMatrix = scaleScores(rawMatrix, dk);

    rawMatEl.innerHTML = renderMatrix(rawMatrix, {
      decimals: 0,
      rowLabels: tokens,
      colLabels: tokens,
      targetCell: { row: qIdx, col: kIdx },
    });
    scaledMatEl.innerHTML = renderMatrix(scaledMatrix, {
      decimals: 2,
      rowLabels: tokens,
      colLabels: tokens,
      targetCell: { row: qIdx, col: kIdx },
    });
  }

  /* ========================================================================
     8. MODULE 5: STEP 2 — WHY DIVIDE BY SQRT(d_k)?
     ======================================================================== */

  function renderModule5() {
    const dk = appState.m5Dk;
    const sqrtDk = Math.sqrt(dk);
    const baseScores = [2, 8, 4];
    const scaledInputs = baseScores.map((s) => s / sqrtDk);

    const unscaledProbs = softmax(baseScores);
    const scaledProbs = softmax(scaledInputs);

    const dkValEl = document.getElementById("m5-dk-val");
    const sqrtValEl = document.getElementById("m5-sqrt-val");
    const stdValEl = document.getElementById("m5-std-val");
    const unscaledInputEl = document.getElementById("m5-unscaled-input");
    const scaledInputEl = document.getElementById("m5-scaled-input");
    const unscaledBarsEl = document.getElementById("m5-unscaled-bars");
    const scaledBarsEl = document.getElementById("m5-scaled-bars");
    const unscaledNoteEl = document.getElementById("m5-unscaled-note");
    const scaledNoteEl = document.getElementById("m5-scaled-note");
    if (!dkValEl) return;

    dkValEl.textContent = String(dk);
    sqrtValEl.textContent = fmt(sqrtDk, 2);
    stdValEl.textContent = `${fmt(sqrtDk, 2)}×`;
    unscaledInputEl.textContent = `softmax([${baseScores.join(", ")}])`;
    scaledInputEl.textContent = `softmax([${scaledInputs.map((v) => fmt(v, 2)).join(", ")}])`;

    const labels = ["Token 1", "Token 2", "Token 3"];
    unscaledBarsEl.innerHTML = unscaledProbs
      .map(
        (p, i) => `
      <div class="prob-bar-row">
        <span>${labels[i]}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%;background:var(--orange-v);"></div></div>
        <span>${(p * 100).toFixed(1)}%</span>
      </div>`
      )
      .join("");

    scaledBarsEl.innerHTML = scaledProbs
      .map(
        (p, i) => `
      <div class="prob-bar-row">
        <span>${labels[i]}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%;background:var(--green);"></div></div>
        <span>${(p * 100).toFixed(1)}%</span>
      </div>`
      )
      .join("");

    const maxUnscaled = Math.max(...unscaledProbs);
    const maxScaled = Math.max(...scaledProbs);
    unscaledNoteEl.textContent = `Peak weight ${(maxUnscaled * 100).toFixed(1)}% — saturated peak leaves tiny gradients for Tokens 1 & 3.`;
    scaledNoteEl.textContent =
      dk === 1
        ? "At d_k = 1, √1 = 1 so scaled equals unscaled."
        : `Peak softened to ${(maxScaled * 100).toFixed(1)}% — healthy gradient flow across tokens!`;
  }

  /* ========================================================================
     9. MODULE 6: STEP 3 — SOFTMAX PLAYGROUND
     ======================================================================== */

  function renderModule6Sliders() {
    const slidersEl = document.getElementById("m6-sliders");
    if (!slidersEl) return;
    const names = ["The", "cat", "sat"];
    slidersEl.innerHTML = appState.m6Scores
      .map(
        (s, i) => `
      <div class="score-slider-card">
        <div class="score-slider-head">
          <span>Score x<sub>${i + 1}</sub> (${names[i]})</span>
          <input type="number" class="score-num-input" min="-5" max="10" step="0.5" value="${s}" data-m6-input="${i}" aria-label="Numeric score for ${names[i]}">
        </div>
        <input type="range" min="-5" max="10" step="0.5" value="${s}" data-m6-slider="${i}" aria-label="Slider score for ${names[i]}">
      </div>`
      )
      .join("");
  }

  function renderModule6(rebuildSliders = true) {
    const slidersEl = document.getElementById("m6-sliders");
    const tbodyEl = document.getElementById("m6-table-body");
    const sumExpEl = document.getElementById("m6-sum-exp");
    const sumProbEl = document.getElementById("m6-sum-prob");
    const svgEl = document.getElementById("m6-arc-svg");
    if (!slidersEl || !tbodyEl) return;

    if (rebuildSliders || slidersEl.children.length === 0) {
      renderModule6Sliders();
    } else {
      appState.m6Scores.forEach((s, i) => {
        const numInput = slidersEl.querySelector(`[data-m6-input="${i}"]`);
        const rangeInput = slidersEl.querySelector(`[data-m6-slider="${i}"]`);
        if (numInput && document.activeElement !== numInput) numInput.value = String(s);
        if (rangeInput && document.activeElement !== rangeInput) rangeInput.value = String(s);
      });
    }

    const scores = appState.m6Scores;
    const names = ["The", "cat", "sat"];
    const exps = scores.map((s) => Math.exp(s));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    const probs = softmax(scores);

    tbodyEl.innerHTML = probs
      .map(
        (p, i) => `
      <tr>
        <td><strong>${names[i]}</strong></td>
        <td><code>${fmt(scores[i], 1)}</code></td>
        <td><code>${fmt(exps[i], 2)}</code></td>
        <td><code>${fmt(p, 3)}</code></td>
        <td>
          <div style="display:flex;align-items:center;gap:8px;">
            <div class="bar-track" style="flex:1;"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%;background:var(--cyan);"></div></div>
            <span style="min-width:46px;font-family:var(--font-mono);">${(p * 100).toFixed(1)}%</span>
          </div>
        </td>
      </tr>`
      )
      .join("");

    sumExpEl.textContent = fmt(sumExps, 2);
    const totalProb = probs.reduce((a, b) => a + b, 0);
    sumProbEl.innerHTML = `<strong>${fmt(totalProb, 3)}</strong>`;

    // Mini SVG preview from Query to 3 target tokens
    if (svgEl) {
      const xs = [120, 300, 480];
      let svgHtml = `<text x="300" y="18" text-anchor="middle" fill="#3B82F6" font-size="13" font-weight="700">Query Token</text>`;
      probs.forEach((p, i) => {
        const sw = Math.max(1.5, p * 12);
        const op = Math.max(0.2, p);
        svgHtml += `
          <line x1="300" y1="26" x2="${xs[i]}" y2="70" stroke="#22D3EE" stroke-width="${sw.toFixed(1)}" stroke-opacity="${op.toFixed(2)}" />
          <rect x="${xs[i] - 42}" y="70" width="84" height="22" rx="6" fill="rgba(59,130,246,0.22)" stroke="#3B82F6" />
          <text x="${xs[i]}" y="85" text-anchor="middle" fill="currentColor" font-size="11" font-family="monospace">${names[i]} ${(p * 100).toFixed(0)}%</text>
        `;
      });
      svgEl.innerHTML = svgHtml;
    }
  }

  /* ========================================================================
     10. MODULE 7: STEP 4 — WEIGHTED SUM VALUE MIXER
     ======================================================================== */

  function renderModule7Controls() {
    const controlsEl = document.getElementById("m7-mixer-controls");
    if (!controlsEl) return;
    const weights = appState.m7Weights;
    const values = appState.m7Values;

    controlsEl.innerHTML = values
      .map((vec, i) => {
        const w = weights[i];
        const contrib = vec.map((v) => w * v);
        return `
          <div class="value-card">
            <div class="value-card-head">
              <strong class="c-v">V<sub>${i + 1}</sub></strong>
              <span class="mono-badge" id="m7-w-badge-${i}">α<sub>${i + 1}</sub> = ${fmt(w, 2)}</span>
            </div>
            <label style="font-size:0.78rem;display:block;margin-bottom:4px;">
              Attention weight α<sub>${i + 1}</sub>:
              <input type="range" min="0" max="1" step="0.01" value="${w.toFixed(2)}" data-m7-w="${i}" style="width:100%;" aria-label="Attention weight ${i + 1}">
            </label>
            <div class="v-dim-inputs">
              ${vec
                .map(
                  (val, d) => `
                <label>d${d + 1}
                  <input type="number" min="-5" max="15" step="1" value="${val}" data-m7-v="${i}" data-dim="${d}" aria-label="V${i + 1} dimension ${d + 1}">
                </label>`
                )
                .join("")}
            </div>
            <div id="m7-contrib-${i}" style="font-family:var(--font-mono);font-size:0.76rem;color:var(--text-secondary);">
              α<sub>${i + 1}</sub>·V<sub>${i + 1}</sub> = [${contrib.map((c) => fmt(c, 2)).join(", ")}]
            </div>
          </div>`;
      })
      .join("");
  }

  function renderModule7(rebuildControls = true) {
    const controlsEl = document.getElementById("m7-mixer-controls");
    const breakdownEl = document.getElementById("m7-math-breakdown");
    if (!controlsEl || !breakdownEl) return;

    if (rebuildControls || controlsEl.children.length === 0) {
      renderModule7Controls();
    } else {
      appState.m7Values.forEach((vec, i) => {
        const w = appState.m7Weights[i];
        const badge = document.getElementById(`m7-w-badge-${i}`);
        if (badge) badge.innerHTML = `α<sub>${i + 1}</sub> = ${fmt(w, 2)}`;
        const wSlider = controlsEl.querySelector(`[data-m7-w="${i}"]`);
        if (wSlider && document.activeElement !== wSlider) wSlider.value = w.toFixed(2);
        const contrib = vec.map((v) => w * v);
        const contribEl = document.getElementById(`m7-contrib-${i}`);
        if (contribEl) {
          contribEl.innerHTML = `α<sub>${i + 1}</sub>·V<sub>${i + 1}</sub> = [${contrib.map((c) => fmt(c, 2)).join(", ")}]`;
        }
      });
    }

    const weights = appState.m7Weights;
    const values = appState.m7Values;
    const output = calculateWeightedSum(weights, values);
    const sumW = weights.reduce((a, b) => a + b, 0);

    const dimLines = [0, 1, 2].map((d) => {
      const terms = values
        .map((vec, i) => `(${fmt(weights[i], 2)} × ${vec[d]})`)
        .join(" + ");
      const partial = values.map((vec, i) => fmt(weights[i] * vec[d], 2)).join(" + ");
      return `<div class="dim-calc-line"><strong>Dim ${d + 1}:</strong> ${terms} = ${partial} = <strong>${fmt(output[d], 2)}</strong></div>`;
    });

    breakdownEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <strong>Element-by-Element Weighted Sum (Σ α = ${fmt(sumW, 2)})</strong>
        <span class="pill pill-green">Final Output = [${output.map((v) => fmt(v, 2)).join(", ")}]</span>
      </div>
      ${dimLines.join("")}
      <div class="vec-bars" style="margin-top:10px;">
        ${output
          .map(
            (val, d) => `
          <div class="vec-dim-item">
            <div class="vec-dim-head"><span>Output Dim ${d + 1}</span><strong>${fmt(val, 2)}</strong></div>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Math.max(0, (val / 10) * 100)).toFixed(1)}%;background:var(--orange-v);"></div></div>
          </div>`
          )
          .join("")}
      </div>
    `;
  }

  /* ========================================================================
     11. SECTION 5: COMPLETE END-TO-END ATTENTION CALCULATOR
     ======================================================================== */

  const E2E_STAGES = [
    { id: 0, short: "Input X", title: "Stage 0: Input Embeddings (X)" },
    { id: 1, short: "Q, K, V", title: "Stage 1: Q, K, V Projections" },
    { id: 2, short: "Scores QKᵀ", title: "Stage 2: Raw Attention Scores (QKᵀ)" },
    { id: 3, short: "Scale / √d_k", title: "Stage 3: Scaling by √d_k" },
    { id: 4, short: "Softmax", title: "Stage 4: Softmax Normalization (A)" },
    { id: 5, short: "Weighted Sum", title: "Stage 5: Weighted Sum (A × V)" },
    { id: 6, short: "Final Output", title: "Stage 6: Final Contextual Output" },
  ];

  function renderE2EInputs() {
    const gridEl = document.getElementById("e2e-inputs-grid");
    if (!gridEl) return;

    const specs = [
      { key: "X", title: "X (3×4) Input", color: "" },
      { key: "W_Q", title: "W_Q (4×3)", color: "c-q" },
      { key: "W_K", title: "W_K (4×3)", color: "c-k" },
      { key: "W_V", title: "W_V (4×3)", color: "c-v" },
    ];

    gridEl.innerHTML = specs
      .map(({ key, title, color }) => {
        const mat = appState.e2e[key];
        const cols = mat[0].length;
        return `
          <div class="editable-matrix-card">
            <h4 class="${color}">${title}</h4>
            <div class="editable-grid" style="grid-template-columns:repeat(${cols}, 1fr);">
              ${mat
                .map((row, r) =>
                  row
                    .map(
                      (val, c) =>
                        `<input type="number" step="1" min="-9" max="9" value="${val}" data-e2e-mat="${key}" data-r="${r}" data-c="${c}" aria-label="${key} row ${r + 1} col ${c + 1}">`
                    )
                    .join("")
                )
                .join("")}
            </div>
          </div>`;
      })
      .join("");
  }

  function renderE2ECalculator() {
    const navEl = document.getElementById("e2e-pipeline-nav");
    const outEl = document.getElementById("e2e-stage-output");
    if (!navEl || !outEl) return;

    const { X, W_Q, W_K, W_V, tokens, activeStage, revealedUpTo, showDetails } = appState.e2e;
    const res = calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: W_K[0].length });

    navEl.innerHTML = E2E_STAGES.map((st) => {
      const active = st.id === activeStage ? "active" : "";
      const revealed = st.id <= revealedUpTo ? "revealed" : "";
      return `
        <button type="button" role="tab" aria-selected="${st.id === activeStage}" class="pipe-step-btn ${active} ${revealed}" data-e2e-stage="${st.id}">
          <span class="pipe-num">Step ${st.id}</span>
          <span>${st.short}</span>
        </button>`;
    }).join("");

    let bodyHtml = "";
    const detailBtn = document.getElementById("e2e-detail-btn");
    if (detailBtn) detailBtn.setAttribute("aria-pressed", String(showDetails));

    if (activeStage === 0) {
      bodyHtml = `
        <h3>${E2E_STAGES[0].title}</h3>
        <p>We begin with 3 tokens (<code>The</code>, <code>cat</code>, <code>sat</code>), each represented by a 4-dimensional embedding vector.</p>
        <div class="stage-matrices-flex">
          ${renderMatrix(res.X, { label: "X (3×4)", decimals: 0, rowLabels: tokens })}
        </div>`;
    } else if (activeStage === 1) {
      bodyHtml = `
        <h3>${E2E_STAGES[1].title}</h3>
        <p><strong>Equations:</strong> <code class="c-q">Q = XW_Q</code>, <code class="c-k">K = XW_K</code>, <code class="c-v">V = XW_V</code></p>
        <p>Multiplying each (3×4) input by a (4×3) weight matrix projects every token into 3-dimensional Q, K, and V vectors.</p>
        <div class="stage-matrices-flex">
          ${renderMatrix(res.Q, { label: "Q (3×3)", labelClass: "c-q", decimals: 1, rowLabels: tokens })}
          ${renderMatrix(res.K, { label: "K (3×3)", labelClass: "c-k", decimals: 1, rowLabels: tokens })}
          ${renderMatrix(res.V, { label: "V (3×3)", labelClass: "c-v", decimals: 1, rowLabels: tokens })}
        </div>`;
    } else if (activeStage === 2) {
      bodyHtml = `
        <h3>${E2E_STAGES[2].title}</h3>
        <p><strong>Equation:</strong> <code>Raw Scores = Q × Kᵀ</code></p>
        <p>We transpose <code class="c-k">K</code> and compute the dot product between every Query row and Key column.</p>
        <div class="stage-matrices-flex">
          ${renderMatrix(res.K_T, { label: "Kᵀ (3×3)", labelClass: "c-k", decimals: 1 })}
          ${renderMatrix(res.rawScores, { label: "QKᵀ (3×3)", decimals: 1, rowLabels: tokens, colLabels: tokens })}
        </div>`;
    } else if (activeStage === 3) {
      bodyHtml = `
        <h3>${E2E_STAGES[3].title}</h3>
        <p><strong>Equation:</strong> <code>S = QKᵀ / √${res.dk}</code> (where <code>√${res.dk} ≈ ${fmt(Math.sqrt(res.dk), 3)}</code>)</p>
        <p>Dividing every score by √d<sub>k</sub> keeps dot-product magnitudes stable before softmax.</p>
        <div class="stage-matrices-flex">
          ${renderMatrix(res.rawScores, { label: "Before: QKᵀ", decimals: 2, rowLabels: tokens, colLabels: tokens })}
          ${renderMatrix(res.scaledScores, { label: "After: S = QKᵀ/√d_k", decimals: 3, rowLabels: tokens, colLabels: tokens })}
        </div>`;
    } else if (activeStage === 4) {
      bodyHtml = `
        <h3>${E2E_STAGES[4].title}</h3>
        <p><strong>Equation:</strong> <code>A = softmax(S)</code> applied row-by-row</p>
        <p>Each row is exponentiated and normalized so every token's attention weights sum to <code>1.00</code>.</p>
        <div class="stage-matrices-flex">
          ${renderMatrix(res.weights, { label: "Attention Weights A (3×3)", decimals: 3, rowLabels: tokens, colLabels: tokens })}
        </div>`;
    } else if (activeStage === 5) {
      bodyHtml = `
        <h3>${E2E_STAGES[5].title}</h3>
        <p><strong>Equation:</strong> <code>Output = A × V</code></p>
        <p>Each token combines all 3 Value vectors weighted by its row in matrix <code>A</code>.</p>
        <div class="stage-matrices-flex">
          ${renderMatrix(res.weights, { label: "Weights A (3×3)", decimals: 2, rowLabels: tokens })}
          <div class="matrix-op">×</div>
          ${renderMatrix(res.V, { label: "V (3×3)", labelClass: "c-v", decimals: 1, rowLabels: tokens })}
          <div class="matrix-op">=</div>
          ${renderMatrix(res.output, { label: "Output (3×3)", decimals: 3, rowLabels: tokens })}
        </div>`;
    } else {
      bodyHtml = `
        <h3>${E2E_STAGES[6].title}</h3>
        <p>Each token now holds a brand-new contextual vector blending information from the whole sequence:</p>
        <div class="stage-matrices-flex">
          ${renderMatrix(res.weights, { label: "Attention Matrix A", decimals: 3, rowLabels: tokens, colLabels: tokens })}
          ${renderMatrix(res.output, { label: "Contextual Output Vectors", decimals: 3, rowLabels: tokens })}
        </div>
        <div class="dim-calc-line">
          ${tokens
            .map(
              (tok, i) =>
                `<strong>${tok}:</strong> [${res.output[i].map((v) => fmt(v, 3)).join(", ")}]`
            )
            .join(" &nbsp;|&nbsp; ")}
        </div>`;
    }

    if (showDetails) {
      const row0S = res.scaledScores[0].map((v) => fmt(v, 3)).join(", ");
      const row0A = res.weights[0].map((v) => fmt(v, 3)).join(", ");
      const row0Out = res.output[0].map((v) => fmt(v, 3)).join(", ");
      bodyHtml += `
        <div class="cell-math-breakdown">
          <strong>Detailed Trace for Token 1 (“${tokens[0]}”):</strong><br>
          1. <code>Q₁ = [${res.Q[0].join(", ")}]</code><br>
          2. <code>Raw dot products with K₁, K₂, K₃ = [${res.rawScores[0].join(", ")}]</code><br>
          3. <code>Scaled by √${res.dk}: [${row0S}]</code><br>
          4. <code>Softmax weights: [${row0A}]</code> (sum = ${fmt(res.weights[0].reduce((a, b) => a + b, 0), 3)})<br>
          5. <code>Weighted Value sum: [${row0Out}]</code>
        </div>`;
    }

    outEl.innerHTML = bodyHtml;
  }

  /* ========================================================================
     12. SECTION 6: INTERACTIVE ATTENTION HEATMAP
     ======================================================================== */

  const ILLUSTRATIVE_HEATMAP = {
    tokens: ["The", "cat", "sat"],
    weights: [
      [0.14, 0.43, 0.43],
      [0.0, 0.91, 0.09],
      [0.01, 0.75, 0.24],
    ],
    note: "Illustrative sharp-focus example (rows sum to 1.00).",
  };

  function renderHeatmapSection() {
    const gridEl = document.getElementById("hm-grid-container");
    const inspEl = document.getElementById("hm-inspector");
    if (!gridEl || !inspEl) return;

    const { X, W_Q, W_K, W_V, tokens } = appState.e2e;
    const live = calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: W_K[0].length });

    const isLive = appState.hmMode === "live";
    const matrix = isLive ? live.weights : ILLUSTRATIVE_HEATMAP.weights;
    const { row, col } = appState.hmSelectedCell;
    const selRow = appState.hmSelectedRow;

    gridEl.innerHTML = renderHeatmap(matrix, tokens, {
      selectedCell: { row, col },
      selectedRow: selRow,
      interactive: true,
      idPrefix: "hm",
    });

    const rowDistHtml = matrix[selRow]
      .map(
        (w, c) => `
      <div class="prob-bar-row">
        <span>→ ${tokens[c]}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(w * 100).toFixed(1)}%;background:var(--blue-q);"></div></div>
        <span>${fmt(w, 2)}</span>
      </div>`
      )
      .join("");

    inspEl.innerHTML = `
      <div style="margin-bottom:10px;">
        <strong>Selected Cell:</strong> <span class="c-q">${tokens[row]}</span> → <span class="c-k">${tokens[col]}</span>
        = <span class="mono-badge">${fmt(matrix[row][col], 3)}</span>
      </div>
      ${
        isLive
          ? `<div style="font-family:var(--font-mono);font-size:0.8rem;margin-bottom:12px;">
              <span class="c-q">Q_${tokens[row]}</span> = [${live.Q[row].join(", ")}]<br>
              <span class="c-k">K_${tokens[col]}</span> = [${live.K[col].join(", ")}]<br>
              Dot Product = ${live.rawScores[row][col]} | Scaled = ${fmt(live.scaledScores[row][col], 3)}
            </div>`
          : `<p class="sub-caption">${ILLUSTRATIVE_HEATMAP.note}</p>`
      }
      <hr style="border:none;border-top:1px solid var(--border-subtle);margin:10px 0;">
      <div style="margin-bottom:6px;"><strong>Row Distribution for Query “${tokens[selRow]}”:</strong></div>
      <div class="bars-container">${rowDistHtml}</div>
    `;
  }

  /* ========================================================================
     13. SECTION 7: SENTENCE-LEVEL ATTENTION VISUALIZATION
     ======================================================================== */

  function renderSection7() {
    const rowEl = document.getElementById("s7-token-row");
    const svgEl = document.getElementById("s7-arc-svg");
    const detailsEl = document.getElementById("s7-details-grid");
    const selectEl = document.getElementById("s7-token-select");
    if (!rowEl || !svgEl || !detailsEl) return;

    const qIdx = appState.s7SelectedToken;
    const profile = SENTENCE_PROFILES[qIdx] || {
      queryVec: [0.5, 0.5, 0.4, 0.3],
      weights: getM1WeightsForToken(qIdx),
      note: `Illustrative attention profile for token "${SENTENCE_TOKENS[qIdx]}".`,
    };

    if (selectEl && Array.from(selectEl.options).some((o) => Number(o.value) === qIdx)) {
      selectEl.value = String(qIdx);
    }

    rowEl.innerHTML = SENTENCE_TOKENS.map((tok, i) => {
      const isQuery = i === qIdx;
      const w = profile.weights[i];
      const isHigh = !isQuery && w >= 0.15;
      const cls = [
        "token-pill-btn",
        isQuery ? "is-query" : "",
        isHigh ? "is-target-high" : "",
      ]
        .filter(Boolean)
        .join(" ");
      return `
        <button type="button" class="${cls}" data-s7-idx="${i}" aria-pressed="${isQuery}">
          <span>${escapeHtml(tok)}</span>
          <span class="token-score-tag">${fmt(w, 2)}</span>
        </button>`;
    }).join("");

    drawAttentionArcs(svgEl, SENTENCE_TOKENS, qIdx, profile.weights);

    // Live JS calculation of weighted Value vector!
    const weightedValueOut = calculateWeightedSum(profile.weights, SENTENCE_VALUES);

    // Top 4 targets for live distribution bars
    const ranked = profile.weights
      .map((w, i) => ({ word: SENTENCE_TOKENS[i], w }))
      .sort((a, b) => b.w - a.w)
      .slice(0, 5);

    detailsEl.innerHTML = `
      <div class="s7-box">
        <strong class="c-q">Query Vector (Illustrative):</strong><br>
        <code>Q["${SENTENCE_TOKENS[qIdx]}"] = [${profile.queryVec.map((v) => fmt(v, 2)).join(", ")}]</code>
        <p style="margin-top:8px;margin-bottom:0;">${profile.note}</p>
      </div>
      <div class="s7-box">
        <strong>Top Attended Key Tokens:</strong>
        <div class="bars-container" style="margin-top:8px;">
          ${ranked
            .map(
              (item) => `
            <div class="prob-bar-row">
              <span>${escapeHtml(item.word)}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${(item.w * 100).toFixed(1)}%;background:var(--purple-k);"></div></div>
              <span>${(item.w * 100).toFixed(0)}%</span>
            </div>`
            )
            .join("")}
        </div>
      </div>
      <div class="s7-box">
        <strong class="c-v">Resulting Weighted Value Vector (Live JS):</strong><br>
        <code>Σ αᵢ·Vᵢ = [${weightedValueOut.map((v) => fmt(v, 2)).join(", ")}]</code>
        <div class="vec-bars" style="margin-top:8px;">
          ${weightedValueOut
            .map(
              (val, d) => `
            <div class="vec-dim-item">
              <div class="vec-dim-head"><span>Dim ${d + 1}</span><strong>${fmt(val, 2)}</strong></div>
              <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, val * 100).toFixed(0)}%;background:var(--orange-v);"></div></div>
            </div>`
            )
            .join("")}
        </div>
      </div>
    `;
  }

  /* ========================================================================
     14. SECTION 8: SELF VS CROSS-ATTENTION DEMO
     ======================================================================== */

  const CROSS_DEMO = {
    enc: ["The", "cat", "sat"],
    dec: ["Le", "chat", "s'est assis"],
    // Rows = decoder Queries, Cols = encoder Keys/Values (illustrative)
    weights: [
      [0.82, 0.12, 0.06], // Le -> The
      [0.10, 0.84, 0.06], // chat -> cat
      [0.05, 0.14, 0.81], // s'est assis -> sat
    ],
  };

  function renderCrossAttentionDemo() {
    const el = document.getElementById("s8-cross-demo");
    if (!el) return;
    const dIdx = appState.s8SelectedDecIdx;
    const weights = CROSS_DEMO.weights[dIdx];

    el.innerHTML = `
      <div class="cross-row">
        <strong class="c-q" style="min-width:145px;">Decoder Queries (Q):</strong>
        ${CROSS_DEMO.dec
          .map(
            (w, i) => `
          <button type="button" class="btn btn-sm ${i === dIdx ? "btn-primary" : "btn-outline"}" data-s8-dec="${i}">
            ${escapeHtml(w)}
          </button>`
          )
          .join("")}
      </div>
      <div class="bars-container">
        ${CROSS_DEMO.enc
          .map(
            (ew, j) => `
          <div class="prob-bar-row" style="grid-template-columns:130px 1fr 64px;">
            <span class="c-k">Enc "${escapeHtml(ew)}"</span>
            <div class="bar-track"><div class="bar-fill" style="width:${(weights[j] * 100).toFixed(0)}%;background:var(--purple-k);"></div></div>
            <span>${fmt(weights[j], 2)}</span>
          </div>`
          )
          .join("")}
      </div>
      <div class="dim-calc-line" style="margin:0;">
        Decoder token <strong class="c-q">“${escapeHtml(CROSS_DEMO.dec[dIdx])}”</strong> sends its Query to Encoder Keys and collects most of its Value from <strong class="c-v">“${CROSS_DEMO.enc[weights.indexOf(Math.max(...weights))]}”</strong>.
      </div>
    `;
  }

  /* ========================================================================
     15. SECTION 9: CAUSAL MASKING
     ======================================================================== */

  function renderCausalMasking() {
    const stageEl = document.getElementById("s9-mask-stage");
    const toggleBtn = document.getElementById("s9-mask-toggle");
    if (!stageEl || !toggleBtn) return;

    const { X, W_Q, W_K, W_V, tokens } = appState.e2e;
    const unmasked = calculateFullSelfAttention(X, W_Q, W_K, W_V, { causalMask: false });
    const masked = calculateFullSelfAttention(X, W_Q, W_K, W_V, { causalMask: true });

    toggleBtn.setAttribute("aria-pressed", String(appState.s9MaskEnabled));
    toggleBtn.innerHTML = appState.s9MaskEnabled
      ? `<i data-lucide="lock" aria-hidden="true"></i> Enable Causal Mask: ON`
      : `<i data-lucide="unlock" aria-hidden="true"></i> Enable Causal Mask: OFF (Bidirectional)`;

    const maskPatternHtml = `
      <table class="hm-table">
        <thead><tr><th class="hm-col-head">Q \\ K</th>${tokens.map((t) => `<th class="hm-col-head">${t}</th>`).join("")}</tr></thead>
        <tbody>
          ${tokens
            .map(
              (rt, r) => `
            <tr>
              <th class="hm-row-head">${rt}</th>
              ${tokens
                .map((_, c) => {
                  const blocked = appState.s9MaskEnabled && c > r;
                  return `<td><div class="hm-cell-btn ${blocked ? "mask-cell-blocked" : "mask-cell-allowed"}" style="display:grid;place-items:center;cursor:default;">${blocked ? "✗ (−∞)" : "✓ (0)"}</div></td>`;
                })
                .join("")}
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    const activeWeights = appState.s9MaskEnabled ? masked.weights : unmasked.weights;

    stageEl.innerHTML = `
      <div class="matrix-card">
        <h4>Mask Matrix M (${appState.s9MaskEnabled ? "Lower-Triangular" : "All Open"})</h4>
        ${maskPatternHtml}
      </div>
      <div class="matrix-card">
        <h4>${appState.s9MaskEnabled ? "Masked Attention Weights (Autoregressive)" : "Unmasked Attention Weights (Bidirectional)"}</h4>
        ${renderHeatmap(activeWeights, tokens, { interactive: false, maskedFuture: appState.s9MaskEnabled })}
      </div>
    `;
    if (window.lucide) window.lucide.createIcons();
  }

  /* ========================================================================
     16. SECTION 10: MULTI-HEAD ATTENTION
     ======================================================================== */

  // 4 illustrative heads operating on the 3-token Value matrix (3x3 -> 4 heads of 3x2 projected)
  const HEAD_DEFS = [
    {
      name: "Head 1: Local Focus",
      desc: "Illustrative pattern attending mainly to the token itself and immediate neighbor.",
      W_V_head: [
        [1, 0],
        [0, 1],
        [0.5, 0.5],
      ],
      scores: [
        [3.0, 1.5, 0.2],
        [1.4, 3.0, 1.4],
        [0.2, 1.5, 3.0],
      ],
    },
    {
      name: "Head 2: Concept Link",
      desc: "Illustrative pattern concentrating strongly on noun/entity token 'cat'.",
      W_V_head: [
        [0.5, 1],
        [1, 0],
        [0, 0.5],
      ],
      scores: [
        [0.4, 2.8, 0.6],
        [0.2, 3.4, 0.5],
        [0.3, 2.9, 0.9],
      ],
    },
    {
      name: "Head 3: Grammar Link",
      desc: "Illustrative pattern connecting determiner 'The' with action 'sat'.",
      W_V_head: [
        [0, 1],
        [0.5, 0.5],
        [1, 0],
      ],
      scores: [
        [1.2, 0.6, 2.6],
        [1.8, 1.2, 2.0],
        [2.4, 0.9, 1.5],
      ],
    },
    {
      name: "Head 4: Broad Context",
      desc: "Illustrative pattern distributing attention more evenly across all tokens.",
      W_V_head: [
        [0.6, 0.4],
        [0.4, 0.8],
        [0.8, 0.4],
      ],
      scores: [
        [1.1, 1.2, 1.0],
        [1.0, 1.3, 1.1],
        [1.1, 1.1, 1.2],
      ],
    },
  ];

  function renderMultiHead() {
    const tabsEl = document.getElementById("s10-head-tabs");
    const viewEl = document.getElementById("s10-head-view");
    const cmpBtn = document.getElementById("s10-compare-all-btn");
    if (!tabsEl || !viewEl) return;

    const tokens = appState.e2e.tokens;
    const V_base = matrixMultiply(appState.e2e.X, appState.e2e.W_V);

    const computedHeads = HEAD_DEFS.map((h) => {
      const weights = softmaxMatrix(h.scores);
      const V_h = matrixMultiply(V_base, h.W_V_head);
      const out_h = matrixMultiply(weights, V_h);
      return { ...h, weights, out_h };
    });

    if (cmpBtn) {
      cmpBtn.setAttribute("aria-pressed", String(appState.s10CompareAll));
      cmpBtn.textContent = appState.s10CompareAll ? "Single Head View" : "Compare All 4 Heads";
    }

    tabsEl.innerHTML = computedHeads
      .map(
        (h, i) => `
      <button type="button" role="tab" aria-selected="${!appState.s10CompareAll && appState.s10ActiveHead === i}" class="head-tab-btn ${!appState.s10CompareAll && appState.s10ActiveHead === i ? "active" : ""}" data-s10-head="${i}">
        ${h.name}
      </button>`
      )
      .join("");

    // Concatenate all 4 head outputs (each 3x2) -> 3x8
    const concatMatrix = tokens.map((_, r) =>
      computedHeads.flatMap((h) => h.out_h[r])
    );

    if (appState.s10CompareAll) {
      viewEl.innerHTML = `
        <div class="heads-compare-grid">
          ${computedHeads
            .map(
              (h) => `
            <div class="head-mini-card">
              <h4 style="font-size:0.86rem;">${h.name}</h4>
              <p style="font-size:0.78rem;color:var(--text-muted);">${h.desc}</p>
              ${renderHeatmap(h.weights, tokens, { interactive: false })}
            </div>`
            )
            .join("")}
        </div>
        <div class="cell-math-breakdown" style="margin-top:14px;">
          <strong>Concatenation Step:</strong> Combining 4 heads of shape <code>(3×2)</code> yields <code>Concat(h₁…h₄)</code> of shape <strong>(3×8)</strong>, which is multiplied by <code>W_O (8×4)</code> back to model width <code>(3×4)</code>.
        </div>`;
    } else {
      const active = computedHeads[appState.s10ActiveHead];
      viewEl.innerHTML = `
        <p class="sub-caption">${active.desc}</p>
        <div class="heatmap-layout">
          <div class="matrix-card">
            <h4>${active.name} — Attention Weights</h4>
            ${renderHeatmap(active.weights, tokens, { interactive: false })}
          </div>
          <div class="matrix-card">
            <h4>Head ${appState.s10ActiveHead + 1} Output (3×2) &amp; Concat Preview</h4>
            ${renderMatrix(active.out_h, { label: `head_${appState.s10ActiveHead + 1} (3×2)`, decimals: 2, rowLabels: tokens })}
            <div class="dim-calc-line" style="margin-top:10px;">
              <strong>Concat Row 1 (“${tokens[0]}”):</strong> [${concatMatrix[0].map((v) => fmt(v, 2)).join(", ")}] (8 dims)
            </div>
          </div>
        </div>`;
    }
  }

  /* ========================================================================
     17. KNOWLEDGE CHECK QUIZZES & MASTERY DASHBOARD
     ======================================================================== */

  const QUIZ_BANK = {
    "module-1": [
      {
        id: "q1",
        q: "What does self-attention allow each token to do?",
        opts: [
          "Delete irrelevant words permanently from memory",
          "Collect a weighted combination of information from other tokens",
          "Understand human emotions behind the text",
        ],
        ans: 1,
        why: "Self-attention computes numerical weights to blend contextual information from other tokens — it is a mathematical weighted combination, not human comprehension.",
      },
      {
        id: "q2",
        q: 'In "The cat sat on the mat because it was tired", why does "it" attend strongly to "cat"?',
        opts: [
          'Because "cat" provides useful context to resolve what "it" refers to',
          "Because Transformers always pick the second word in any sentence",
          "Because every noun has a fixed weight of 1.0",
        ],
        ans: 0,
        why: 'Pronouns like "it" depend on earlier context ("cat") to disambiguate meaning.',
      },
    ],
    "module-2": [
      {
        id: "q3",
        q: "How does a Transformer represent a token before running attention math?",
        opts: [
          "As raw ASCII letters only",
          "As a Token ID mapped to a numerical embedding vector",
          "As an image file",
        ],
        ans: 1,
        why: "Sentences are split into tokens, mapped to integer IDs, and looked up as embedding vectors of numbers.",
      },
    ],
    "module-3": [
      {
        id: "q4",
        q: "What does the Query (Q) vector represent?",
        opts: [
          "What information a token is looking for in other tokens",
          "The final output probability distribution",
          "The fixed vocabulary size of the tokenizer",
        ],
        ans: 0,
        why: "Think of the library analogy: Query is your search request ('what am I looking for?'), Key is the book label, and Value is the book content.",
      },
      {
        id: "q5",
        q: "What is the purpose of the Key (K) vector?",
        opts: [
          "To encrypt the sentence",
          "To advertise what information a token contains so Queries can match against it",
          "To replace the softmax function",
        ],
        ans: 1,
        why: "Keys are compared with Queries via dot products to determine relevance scores.",
      },
      {
        id: "q6",
        q: "What is the role of the Value (V) vector?",
        opts: [
          "It holds the actual content contributed to the weighted sum",
          "It stores the scaling constant √d_k",
          "It blocks future tokens",
        ],
        ans: 0,
        why: "Once attention weights are calculated from Q and K, those weights blend the Value vectors.",
      },
    ],
    "module-4": [
      {
        id: "q7",
        q: "What does a larger dot product between Q and K indicate?",
        opts: [
          "The Query and Key vectors are more strongly aligned numerically",
          "The two words are guaranteed to be grammatically identical",
          "The model has finished training",
        ],
        ans: 0,
        why: "Dot product measures vector alignment. High alignment means a higher score, though not necessarily human semantic truth.",
      },
    ],
    "module-5": [
      {
        id: "q8",
        q: "Why do we divide QKᵀ by √d_k?",
        opts: [
          "To convert negative numbers into positive ones",
          "To prevent large-dimension dot products from saturating softmax and shrinking gradients",
          "To double the sequence length",
        ],
        ans: 1,
        why: "Dot-product variance grows with d_k; dividing by √d_k keeps variance near 1 so softmax doesn't collapse into extreme peaks with tiny gradients.",
      },
    ],
    "module-6": [
      {
        id: "q9",
        q: "Why do we apply softmax to the scaled attention scores?",
        opts: [
          "To turn raw scores into positive normalized weights that sum to 1 (100%) per row",
          "To multiply matrices faster",
          "To transpose K into Kᵀ",
        ],
        ans: 0,
        why: "Softmax exponentiates and normalizes each row so weights lie in (0, 1) and add up to 1.00.",
      },
    ],
    "module-7": [
      {
        id: "q10",
        q: "Why does attention compute a weighted sum of Value vectors instead of picking only the top token?",
        opts: [
          "Because blending lets a token combine partial context from multiple relevant tokens smoothly",
          "Because JavaScript cannot find a maximum value",
          "Because weighted sums always return integers",
        ],
        ans: 0,
        why: "A weighted sum blends context from multiple tokens (and stays smooth/differentiable for learning).",
      },
      {
        id: "q11",
        q: "What does each row of an attention heatmap matrix represent?",
        opts: [
          "How strongly one Query token attends to every Key token in the sequence",
          "The raw Token IDs of the sentence",
          "The weight matrix W_Q",
        ],
        ans: 0,
        why: "Row i shows the normalized attention distribution from Query token i across all Key tokens j.",
      },
    ],
    "multi-head": [
      {
        id: "q12",
        q: "What does causal masking do in autoregressive language models?",
        opts: [
          "Prevents each token from attending to future tokens by setting future scores to −∞ before softmax",
          "Removes all punctuation tokens",
          "Forces every token to attend equally to all words",
        ],
        ans: 0,
        why: "Adding −∞ to future positions (j > i) causes exp(−∞) = 0 in softmax, ensuring zero information leakage from future tokens.",
      },
      {
        id: "q13",
        q: "In Multi-Head Attention with d_model = 512 and h = 8 equal heads, what is d_head?",
        opts: ["64", "512", "4096"],
        ans: 0,
        why: "Conventionally d_model = h × d_head, so 512 / 8 = 64.",
      },
    ],
    "chapter-11": [
      {
        id: "q14",
        q: "How does RoPE encode token position compared to sinusoidal positional encoding?",
        opts: [
          "RoPE rotates Q and K vectors by position-dependent angles rather than adding a vector to X",
          "RoPE deletes every even-indexed token",
          "RoPE sets all Value vectors to sine waves",
        ],
        ans: 0,
        why: "Rotating Q by mθ and K by nθ makes dot products depend on relative distance (m − n).",
      },
    ],
    "chapter-12": [
      {
        id: "q15",
        q: "Why does a Transformer block pair self-attention with a Feed-Forward Network (FFN) and residual connections?",
        opts: [
          "Attention mixes across tokens, the FFN transforms each token nonlinearly, and residuals preserve gradient flow",
          "FFNs replace softmax during inference",
          "Residual connections double sequence length",
        ],
        ans: 0,
        why: "Attention alone is a linear weighted blend of Values; FFNs add token-wise nonlinearity and residuals prevent vanishing gradients.",
      },
    ],
    "chapter-13": [
      {
        id: "q16",
        q: "What happens to the number of entries in a dense attention score matrix when sequence length n doubles?",
        opts: ["It grows 4× (quadratically, n²)", "It grows 2×", "It stays constant"],
        ans: 0,
        why: "The n × n matrix has n² entries, so (2n)² = 4n².",
      },
    ],
    "chapter-14": [
      {
        id: "q17",
        q: "What does a KV Cache store across autoregressive decoding steps?",
        opts: [
          "Past Key and Value tensors so only the new token's Q, K, V need computing",
          "Only future masked weights",
          "The entire training dataset",
        ],
        ans: 0,
        why: "Under causal masking, Keys and Values of past tokens remain unchanged as new tokens are generated.",
      },
    ],
    "chapter-15": [
      {
        id: "q18",
        q: "How does Grouped-Query Attention (GQA) save inference memory?",
        opts: [
          "Groups of Query heads share fewer Key and Value heads (1 < h_kv < h_q)",
          "It removes all Query projections",
          "It runs only 1 token at a time without embeddings",
        ],
        ans: 0,
        why: "Sharing KV heads across Query head groups reduces KV cache size proportionally to h_kv / h_q.",
      },
    ],
    "chapter-16": [
      {
        id: "q19",
        q: "How does FlashAttention reduce HBM memory usage while computing exact dense attention?",
        opts: [
          "By tiling Q, K, V into fast on-chip SRAM and updating softmax online without materializing the full n×n matrix in HBM",
          "By ignoring 50% of keys randomly",
          "By replacing dot products with addition",
        ],
        ans: 0,
        why: "FlashAttention fuses operations in SRAM tiles with online softmax rescaling.",
      },
    ],
  };

  function renderAllQuizzes() {
    document.querySelectorAll(".quiz-block[data-quiz-module]").forEach((container) => {
      const modId = container.dataset.quizModule;
      const questions = QUIZ_BANK[modId] || [];
      container.innerHTML = `
        <div class="quiz-header">
          <h4><i data-lucide="check-circle-2" aria-hidden="true"></i> Knowledge Check</h4>
          <span class="mono-badge">${questions.filter((q) => appState.quizAnswers[q.id]?.correct).length}/${questions.length} correct</span>
        </div>
        ${questions
          .map((item) => {
            const state = appState.quizAnswers[item.id];
            return `
              <div class="quiz-question-card">
                <div class="quiz-question-text">${escapeHtml(item.q)}</div>
                <div class="quiz-options">
                  ${item.opts
                    .map((opt, idx) => {
                      let cls = "quiz-opt-btn";
                      if (state) {
                        if (idx === item.ans) cls += " is-correct";
                        else if (idx === state.selectedIdx) cls += " is-wrong";
                      }
                      return `<button type="button" class="${cls}" data-quiz-q="${item.id}" data-quiz-opt="${idx}">${escapeHtml(opt)}</button>`;
                    })
                    .join("")}
                </div>
                ${
                  state
                    ? `<div class="quiz-feedback ${state.correct ? "ok" : "bad"}">
                        <strong>${state.correct ? "✓ Correct!" : "✗ Not quite."}</strong> ${escapeHtml(item.why)}
                      </div>`
                    : ""
                }
              </div>`;
          })
          .join("")}
      `;
    });

    renderQuizDashboard();
    if (window.lucide) window.lucide.createIcons();
  }

  function renderQuizDashboard() {
    const dash = document.getElementById("final-quiz-dashboard");
    const globalScoreEl = document.getElementById("global-quiz-score");
    const allQs = Object.values(QUIZ_BANK).flat();
    const answered = Object.keys(appState.quizAnswers).length;
    const correct = Object.values(appState.quizAnswers).filter((a) => a.correct).length;

    if (globalScoreEl) {
      globalScoreEl.textContent = `Quiz: ${correct}/${allQs.length}`;
    }
    if (!dash) return;

    const totalTrackable = document.querySelectorAll(".nav-link[data-section]").length || 13;
    const pct = allQs.length ? Math.round((correct / allQs.length) * 100) : 0;
    dash.innerHTML = `
      <div class="stat-card">
        <div class="stat-big">${correct} / ${allQs.length}</div>
        <div>Questions Answered Correctly (${pct}%)</div>
      </div>
      <div class="stat-card">
        <div class="stat-big">${answered} / ${allQs.length}</div>
        <div>Questions Attempted Across Modules</div>
      </div>
      <div class="stat-card">
        <div class="stat-big">${appState.completedSections.size} / ${totalTrackable}</div>
        <div>Learning Sections Marked Complete</div>
      </div>
    `;
    document.dispatchEvent(new CustomEvent("attentio:quiz-updated"));
  }

  /* ========================================================================
     18. SECTION 14: EXPLORE FURTHER (8 ADVANCED TOPICS)
     ======================================================================== */

  const ADVANCED_TOPICS = [
    {
      id: "pos",
      label: "1. Positional Encoding",
      title: "Why Token Order Matters: Positional Encoding",
      render: () => `
        <p>Pure self-attention treats tokens like a bag of words — without position information, <strong>“Dog bites man”</strong> and <strong>“Man bites dog”</strong> produce identical dot products!</p>
        <p>Transformers add a unique positional vector $PE_{(pos)}$ to each token embedding (originally using sine and cosine waves of different frequencies) so the model knows token order and relative distance.</p>
        <div class="dim-calc-line">pos=0 (“The”): [sin(0), cos(0), …] = [0.00, 1.00, 0.00, 1.00]</div>
        <div class="dim-calc-line">pos=1 (“cat”): [sin(1), cos(1), …] = [0.84, 0.54, 0.01, 1.00]</div>
        <div class="dim-calc-line">pos=2 (“sat”): [sin(2), cos(2), …] = [0.91, -0.42, 0.02, 1.00]</div>`,
    },
    {
      id: "rope",
      label: "2. RoPE",
      title: "Rotary Positional Embeddings (RoPE)",
      render: () => `
        <p>Instead of adding position vectors once at the input, modern LLMs (like Llama, Gemma, and Qwen) rotate each Query and Key pair in 2D planes by an angle proportional to token position $m\\theta$.</p>
        <p><strong>Why it’s clever:</strong> When you take the dot product $q_m \\cdot k_n$, the rotation angles subtract cleanly to depend only on relative distance $(m - n)$!</p>`,
    },
    {
      id: "on2",
      label: "3. O(n²) Scaling",
      title: "Attention Complexity & O(n²) Sequence Scaling",
      render: () => {
        const n = appState.s14SeqLen;
        const cells = n * n;
        const mb = ((cells * 4) / (1024 * 1024)).toFixed(2);
        return `
          <p>Because every token attends to every other token, the attention matrix has size <code>n × n</code>. Doubling sequence length quadruples memory and compute!</p>
          <div class="slider-control-row">
            <label for="s14-seq-slider">Sequence Length <strong>n</strong>: <span id="s14-seq-val" class="mono-badge">${n} tokens</span></label>
            <input id="s14-seq-slider" type="range" min="128" max="8192" step="128" value="${n}">
          </div>
          <div id="s14-seq-calc" class="dim-calc-line">Attention matrix cells (n²): <strong>${cells.toLocaleString()}</strong> (~<strong>${mb} MB</strong> per single head layer in fp32)</div>`;
      },
    },
    {
      id: "flash",
      label: "4. FlashAttention",
      title: "FlashAttention (Conceptual Tiling)",
      render: () => `
        <p>Standard attention materializes the huge <code>n × n</code> matrix in slow GPU main memory (HBM). <strong>FlashAttention</strong> computes exact attention in small tiles inside ultra-fast on-chip SRAM using online softmax rescaling — dramatically reducing memory reads/writes with zero approximation loss.</p>`,
    },
    {
      id: "kv",
      label: "5. KV Cache",
      title: "KV Cache During Autoregressive Generation",
      render: () => {
        const step = appState.s14KvStep;
        const toks = ["The", "cat", "sat", "on", "the", "mat"].slice(0, step);
        return `
          <p>When generating text one token at a time, Keys and Values for past tokens never change! Caching them avoids recomputing old $K$ and $V$ matrices at every step.</p>
          <div class="toolbar-actions" style="margin-bottom:10px;">
            <button type="button" id="s14-kv-step-btn" class="btn btn-primary btn-sm">Generate Next Token (${step}/6)</button>
            <button type="button" id="s14-kv-reset-btn" class="btn btn-ghost btn-sm">Reset</button>
          </div>
          <div class="dim-calc-line">
            <strong>Cached K, V:</strong> ${toks.slice(0, -1).map((t) => `[${t}]`).join(" ") || "(none yet)"} &nbsp;|&nbsp;
            <strong class="c-q">New Query Only:</strong> [${toks[toks.length - 1]}]
          </div>`;
      },
    },
    {
      id: "gqa",
      label: "6. GQA",
      title: "Grouped-Query Attention (GQA)",
      render: () => `
        <p>Instead of giving every Query head its own dedicated Key/Value head, <strong>GQA</strong> shares one Key/Value head across a small group of Query heads (e.g., 8 Query heads sharing 2 KV heads). This slashes KV-cache memory while keeping quality close to full multi-head attention.</p>`,
    },
    {
      id: "mqa",
      label: "7. MQA",
      title: "Multi-Query Attention (MQA)",
      render: () => `
        <p><strong>MQA</strong> is the extreme version of KV sharing: all Query heads share a <em>single</em> Key head and a <em>single</em> Value head. Inference memory drops dramatically, though sometimes with a slight quality tradeoff compared to GQA.</p>`,
    },
    {
      id: "block",
      label: "8. Full Transformer Block",
      title: "How Attention Fits Inside a Transformer Block",
      render: () => `
        <p>Self-attention is only half of a Transformer layer! A full layer combines:</p>
        <div class="pipeline-flow">
          <div class="pf-node"><strong>Input x</strong></div>
          <span class="pf-arrow">→</span>
          <div class="pf-node pf-highlight"><strong>Multi-Head Attention</strong><small>+ Residual &amp; Norm</small></div>
          <span class="pf-arrow">→</span>
          <div class="pf-node"><strong>Feed-Forward MLP</strong><small>+ Residual &amp; Norm</small></div>
          <span class="pf-arrow">→</span>
          <div class="pf-node"><strong>Next Layer</strong></div>
        </div>
        <p>Attention mixes information <em>across tokens</em>; the MLP transforms each token’s features <em>independently</em>.</p>`,
    },
  ];

  function renderAdvancedSection() {
    const tabsEl = document.getElementById("s14-tabs");
    const panelEl = document.getElementById("s14-panel");
    if (!tabsEl || !panelEl) return;

    tabsEl.innerHTML = ADVANCED_TOPICS.map(
      (t) => `
      <button type="button" role="tab" aria-selected="${t.id === appState.s14ActiveTopic}" class="adv-tab-btn ${t.id === appState.s14ActiveTopic ? "active" : ""}" data-s14-topic="${t.id}">
        ${t.label}
      </button>`
    ).join("");

    const active = ADVANCED_TOPICS.find((t) => t.id === appState.s14ActiveTopic) || ADVANCED_TOPICS[0];
    panelEl.innerHTML = `<h3>${active.title}</h3>${active.render()}`;
    typesetMath(panelEl);
  }

  /* ========================================================================
     19. GLOBAL PROGRESS, THEME, GLOSSARY, JS SANDBOX & EVENT WIRING
     ======================================================================== */

  const GLOSSARY = {
    vector: "A vector is simply an ordered list of numbers, like [0.7, 0.3, 0.9, 0.2]. Each position encodes a numerical feature.",
    matrix: "A matrix is a 2D table (rows × columns) of numbers. Stacking 3 vectors of length 4 creates a (3 × 4) matrix.",
    dot: "Multiply matching elements of two vectors and add them up: [1,0,2] · [1,2,0] = 1×1 + 0×2 + 2×0 = 1.",
    transpose: "Flipping a matrix over its diagonal so rows become columns and columns become rows (denoted Kᵀ).",
    exp: "eˣ (e ≈ 2.718) turns any real number — even negatives — into a positive number, and amplifies larger differences.",
    norm: "Dividing each positive item by the total sum so the whole list adds up to 1.00 (100%).",
  };

  function updateProgressUI() {
    const navItems = document.querySelectorAll(".nav-link[data-section]");
    const totalTrackable = navItems.length || 13;
    const count = appState.completedSections.size;
    const pct = Math.round((count / totalTrackable) * 100);

    const label = document.getElementById("global-progress-label");
    const bar = document.getElementById("global-progress-bar");
    const fill = document.getElementById("global-progress-fill");
    if (label) label.textContent = `${count} of ${totalTrackable} sections completed`;
    if (bar) bar.setAttribute("aria-valuenow", String(pct));
    if (fill) fill.style.width = `${pct}%`;

    navItems.forEach((link) => {
      const done = appState.completedSections.has(link.dataset.section);
      link.classList.toggle("completed", done);
    });

    document.querySelectorAll(".mark-complete-btn[data-complete-target]").forEach((btn) => {
      const done = appState.completedSections.has(btn.dataset.completeTarget);
      btn.classList.toggle("is-done", done);
      btn.innerHTML = done
        ? `<span class="check-icon">✓</span> Completed`
        : `<span class="check-icon">○</span> Mark Complete`;
    });

    renderQuizDashboard();
    document.dispatchEvent(new CustomEvent("attentio:progress-updated"));
  }

  function updateAttentionVisualization() {
    renderE2ECalculator();
    renderHeatmapSection();
    renderCausalMasking();
    renderMultiHead();
  }

  function runJsPipelineSelfTest() {
    const outEl = document.getElementById("js-live-output");
    const statusEl = document.getElementById("js-self-test-status");
    if (!outEl) return;

    const { X, W_Q, W_K, W_V } = appState.e2e;
    const res = calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: W_K[0].length });
    const rowSums = res.weights.map((r) => r.reduce((a, b) => a + b, 0));
    const allSumOne = rowSums.every((s) => Math.abs(s - 1) < 1e-6);

    if (statusEl) {
      statusEl.textContent = allSumOne ? "PASS · All rows sum to 1.000" : "CHECK FAILED";
    }

    outEl.textContent =
      `// Live execution of calculateFullSelfAttention(X, W_Q, W_K, W_V)\n` +
      `Q = ${JSON.stringify(res.Q)}\n` +
      `K = ${JSON.stringify(res.K)}\n` +
      `V = ${JSON.stringify(res.V)}\n` +
      `QK^T = ${JSON.stringify(res.rawScores)}\n` +
      `Scaled (÷ √${res.dk}) = ${JSON.stringify(res.scaledScores.map((r) => r.map((v) => Number(v.toFixed(3)))))}\n` +
      `Softmax Weights A = ${JSON.stringify(res.weights.map((r) => r.map((v) => Number(v.toFixed(3)))))}\n` +
      `Row Sums = [${rowSums.map((s) => s.toFixed(6)).join(", ")}]\n` +
      `Output (A × V) = ${JSON.stringify(res.output.map((r) => r.map((v) => Number(v.toFixed(3)))))}`;
  }

  function resetAll() {
    appState.completedSections.clear();
    appState.quizAnswers = {};
    appState.m1SelectedToken = null;
    appState.m2Sentence = "The cat sat";
    appState.m2SelectedTokenIdx = 1;
    appState.m3SelectedRole = "Q";
    appState.m3ProjMatrix = "Q";
    appState.m3TargetCell = { row: 0, col: 0 };
    appState.m4QueryIdx = 1;
    appState.m4KeyIdx = 1;
    appState.m4Q = cloneMatrix(DEFAULT_E2E_DATA.X.map((r) => r.slice(0, 3)));
    appState.m4K = cloneMatrix(DEFAULT_E2E_DATA.X.map((r) => r.slice(0, 3)));
    appState.m5Dk = 9;
    appState.m6Scores = [2, 4, 4];
    appState.m7Weights = [0.14, 0.43, 0.43];
    appState.m7AutoNormalize = true;
    appState.m7Values = [
      [1, 2, 3],
      [3, 5, 7],
      [2, 8, 1],
    ];
    appState.e2e.X = cloneMatrix(DEFAULT_E2E_DATA.X);
    appState.e2e.W_Q = cloneMatrix(DEFAULT_E2E_DATA.W_Q);
    appState.e2e.W_K = cloneMatrix(DEFAULT_E2E_DATA.W_K);
    appState.e2e.W_V = cloneMatrix(DEFAULT_E2E_DATA.W_V);
    appState.e2e.activeStage = 6;
    appState.e2e.revealedUpTo = 6;
    appState.e2e.showDetails = false;
    appState.hmMode = "live";
    appState.hmSelectedCell = { row: 0, col: 1 };
    appState.hmSelectedRow = 0;
    appState.s7SelectedToken = 7;
    appState.s8SelectedDecIdx = 1;
    appState.s9MaskEnabled = true;
    appState.s10ActiveHead = 0;
    appState.s10CompareAll = false;

    const m2Input = document.getElementById("m2-sentence-input");
    if (m2Input) m2Input.value = "The cat sat";
    const m5Slider = document.getElementById("m5-dk-slider");
    if (m5Slider) m5Slider.value = "9";

    renderAll();
  }

  function renderAll() {
    renderModule1();
    renderModule2();
    renderModule3();
    renderModule4();
    renderModule5();
    renderModule6();
    renderModule7();
    renderE2EInputs();
    updateAttentionVisualization();
    renderSection7();
    renderCrossAttentionDemo();
    renderAllQuizzes();
    renderAdvancedSection();
    updateProgressUI();
    typesetMath(document.body);
    if (window.lucide) window.lucide.createIcons();
  }

  function setupEventListeners() {
    // Global click delegation
    document.addEventListener("click", (e) => {
      const target = e.target;

      // Mark section complete
      const completeBtn = target.closest(".mark-complete-btn");
      if (completeBtn) {
        const sec = completeBtn.dataset.completeTarget;
        if (appState.completedSections.has(sec)) {
          appState.completedSections.delete(sec);
        } else {
          appState.completedSections.add(sec);
        }
        updateProgressUI();
        return;
      }

      // 3-Level Explainer tabs
      const levelTab = target.closest(".level-tab");
      if (levelTab) {
        const box = levelTab.closest(".three-level-box");
        const level = levelTab.dataset.level;
        box.querySelectorAll(".level-tab").forEach((b) => {
          const isAct = b === levelTab;
          b.classList.toggle("active", isAct);
          b.setAttribute("aria-selected", String(isAct));
        });
        box.querySelectorAll(".level-pane").forEach((p) => {
          p.classList.toggle("active", p.dataset.pane === level);
        });
        return;
      }

      // Module 1 token click
      const m1Btn = target.closest("[data-m1-idx]");
      if (m1Btn) {
        appState.m1SelectedToken = Number(m1Btn.dataset.m1Idx);
        renderModule1();
        return;
      }

      // Module 2 token card click & presets
      const m2Card = target.closest("[data-m2-idx]");
      if (m2Card) {
        appState.m2SelectedTokenIdx = Number(m2Card.dataset.m2Idx);
        renderModule2();
        return;
      }
      const m2Preset = target.closest(".m2-preset");
      if (m2Preset) {
        appState.m2Sentence = m2Preset.dataset.text;
        appState.m2SelectedTokenIdx = 0;
        const input = document.getElementById("m2-sentence-input");
        if (input) input.value = appState.m2Sentence;
        renderModule2();
        return;
      }

      // Module 3 Q/K/V role cards & projection switcher & matrix cell
      const qkvCard = target.closest("[data-qkv]");
      if (qkvCard) {
        appState.m3SelectedRole = qkvCard.dataset.qkv;
        document.querySelectorAll("[data-qkv]").forEach((btn) => {
          const act = btn === qkvCard;
          btn.classList.toggle("active", act);
          btn.setAttribute("aria-selected", String(act));
        });
        renderModule3();
        return;
      }
      const projBtn = target.closest("[data-proj]");
      if (projBtn) {
        appState.m3ProjMatrix = projBtn.dataset.proj;
        document.querySelectorAll("[data-proj]").forEach((b) =>
          b.classList.toggle("active", b === projBtn)
        );
        renderModule3();
        return;
      }
      const m3Cell = target.closest('[data-matrix-tag="m3-result"]');
      if (m3Cell) {
        appState.m3TargetCell = {
          row: Number(m3Cell.dataset.row),
          col: Number(m3Cell.dataset.col),
        };
        renderModule3();
        return;
      }

      // Module 6 presets
      const m6Preset = target.closest(".m6-preset");
      if (m6Preset) {
        appState.m6Scores = m6Preset.dataset.scores.split(",").map(Number);
        renderModule6();
        return;
      }

      // E2E stage selection
      const e2eStage = target.closest("[data-e2e-stage]");
      if (e2eStage) {
        const id = Number(e2eStage.dataset.e2eStage);
        appState.e2e.activeStage = id;
        appState.e2e.revealedUpTo = Math.max(appState.e2e.revealedUpTo, id);
        renderE2ECalculator();
        return;
      }

      // Heatmap mode, cell, and row clicks
      const hmModeBtn = target.closest("[data-hm-mode]");
      if (hmModeBtn) {
        appState.hmMode = hmModeBtn.dataset.hmMode;
        document.querySelectorAll("[data-hm-mode]").forEach((b) =>
          b.classList.toggle("active", b === hmModeBtn)
        );
        renderHeatmapSection();
        return;
      }
      const hmCell = target.closest("[data-hm-cell]");
      if (hmCell) {
        appState.hmSelectedCell = {
          row: Number(hmCell.dataset.row),
          col: Number(hmCell.dataset.col),
        };
        appState.hmSelectedRow = Number(hmCell.dataset.row);
        renderHeatmapSection();
        return;
      }
      const hmRow = target.closest("[data-hm-row]");
      if (hmRow) {
        appState.hmSelectedRow = Number(hmRow.dataset.hmRow);
        renderHeatmapSection();
        return;
      }

      // Section 7 token click
      const s7Btn = target.closest("[data-s7-idx]");
      if (s7Btn) {
        appState.s7SelectedToken = Number(s7Btn.dataset.s7Idx);
        renderSection7();
        return;
      }

      // Section 8 decoder token click
      const s8Btn = target.closest("[data-s8-dec]");
      if (s8Btn) {
        appState.s8SelectedDecIdx = Number(s8Btn.dataset.s8Dec);
        renderCrossAttentionDemo();
        return;
      }

      // Section 10 head tabs
      const s10Head = target.closest("[data-s10-head]");
      if (s10Head) {
        appState.s10ActiveHead = Number(s10Head.dataset.s10Head);
        appState.s10CompareAll = false;
        renderMultiHead();
        return;
      }

      // Quizzes
      const quizOpt = target.closest("[data-quiz-q]");
      if (quizOpt) {
        const qId = quizOpt.dataset.quizQ;
        const optIdx = Number(quizOpt.dataset.quizOpt);
        const allQs = Object.values(QUIZ_BANK).flat();
        const found = allQs.find((x) => x.id === qId);
        if (found) {
          appState.quizAnswers[qId] = {
            selectedIdx: optIdx,
            correct: optIdx === found.ans,
          };
          renderAllQuizzes();
        }
        return;
      }

      // Section 14 advanced tabs & KV buttons
      const s14Tab = target.closest("[data-s14-topic]");
      if (s14Tab) {
        appState.s14ActiveTopic = s14Tab.dataset.s14Topic;
        renderAdvancedSection();
        return;
      }
      if (target.closest("#s14-kv-step-btn")) {
        appState.s14KvStep = appState.s14KvStep < 6 ? appState.s14KvStep + 1 : 6;
        renderAdvancedSection();
        return;
      }
      if (target.closest("#s14-kv-reset-btn")) {
        appState.s14KvStep = 2;
        renderAdvancedSection();
        return;
      }

      // Glossary chips
      const chip = target.closest("[data-term]");
      if (chip) {
        document.querySelectorAll("[data-term]").forEach((c) => c.classList.toggle("active", c === chip));
        const defEl = document.getElementById("glossary-definition");
        if (defEl) defEl.textContent = GLOSSARY[chip.dataset.term] || "";
      }
    });

    // Dedicated button listeners
    document.getElementById("m1-show-btn")?.addEventListener("click", () => {
      appState.m1SelectedToken = 7; // "it"
      renderModule1();
    });
    document.getElementById("m1-reset-btn")?.addEventListener("click", () => {
      appState.m1SelectedToken = null;
      renderModule1();
    });

    document.getElementById("m2-tokenize-btn")?.addEventListener("click", () => {
      const val = document.getElementById("m2-sentence-input")?.value || "The cat sat";
      appState.m2Sentence = val;
      appState.m2SelectedTokenIdx = 0;
      renderModule2();
    });
    document.getElementById("m2-sentence-input")?.addEventListener("input", (e) => {
      appState.m2Sentence = e.target.value;
      renderModule2();
    });

    document.getElementById("m3-animate-btn")?.addEventListener("click", () => {
      const { row, col } = appState.m3TargetCell;
      const nextCol = (col + 1) % 3;
      const nextRow = nextCol === 0 ? (row + 1) % 3 : row;
      appState.m3TargetCell = { row: nextRow, col: nextCol };
      renderModule3();
    });

    // Module 4 selectors & sliders
    document.getElementById("m4-query-select")?.addEventListener("change", (e) => {
      appState.m4QueryIdx = Number(e.target.value);
      renderModule4(true);
    });
    document.getElementById("m4-key-select")?.addEventListener("change", (e) => {
      appState.m4KeyIdx = Number(e.target.value);
      renderModule4(true);
    });
    document.getElementById("m4-animate-dot-btn")?.addEventListener("click", () => {
      renderModule4(true);
    });

    // Module 5 d_k slider & sweep
    document.getElementById("m5-dk-slider")?.addEventListener("input", (e) => {
      appState.m5Dk = Number(e.target.value);
      renderModule5();
    });
    let sweepTimer = null;
    document.getElementById("m5-sweep-btn")?.addEventListener("click", () => {
      if (sweepTimer) clearInterval(sweepTimer);
      appState.m5Dk = 1;
      const slider = document.getElementById("m5-dk-slider");
      renderModule5();
      sweepTimer = setInterval(() => {
        appState.m5Dk += 3;
        if (appState.m5Dk >= 64) {
          appState.m5Dk = 64;
          clearInterval(sweepTimer);
        }
        if (slider) slider.value = String(appState.m5Dk);
        renderModule5();
      }, 90);
    });

    // Module 7 controls
    document.getElementById("m7-autonorm")?.addEventListener("change", (e) => {
      appState.m7AutoNormalize = e.target.checked;
      if (appState.m7AutoNormalize) {
        const s = appState.m7Weights.reduce((a, b) => a + b, 0) || 1;
        appState.m7Weights = appState.m7Weights.map((w) => w / s);
      }
      renderModule7();
    });
    document.getElementById("m7-reset-btn")?.addEventListener("click", () => {
      appState.m7Weights = [0.14, 0.43, 0.43];
      appState.m7Values = [
        [1, 2, 3],
        [3, 5, 7],
        [2, 8, 1],
      ];
      renderModule7();
    });

    // E2E controls
    document.getElementById("e2e-prev-btn")?.addEventListener("click", () => {
      appState.e2e.activeStage =
        (appState.e2e.activeStage - 1 + E2E_STAGES.length) % E2E_STAGES.length;
      renderE2ECalculator();
    });
    document.getElementById("e2e-next-btn")?.addEventListener("click", () => {
      appState.e2e.activeStage = (appState.e2e.activeStage + 1) % E2E_STAGES.length;
      appState.e2e.revealedUpTo = Math.max(appState.e2e.revealedUpTo, appState.e2e.activeStage);
      renderE2ECalculator();
    });
    let e2eReplayTimer = null;
    document.getElementById("e2e-replay-btn")?.addEventListener("click", () => {
      if (e2eReplayTimer) clearInterval(e2eReplayTimer);
      appState.e2e.activeStage = 0;
      appState.e2e.revealedUpTo = 0;
      renderE2ECalculator();
      e2eReplayTimer = setInterval(() => {
        if (appState.e2e.activeStage >= E2E_STAGES.length - 1) {
          clearInterval(e2eReplayTimer);
          e2eReplayTimer = null;
          return;
        }
        appState.e2e.activeStage += 1;
        appState.e2e.revealedUpTo = Math.max(appState.e2e.revealedUpTo, appState.e2e.activeStage);
        renderE2ECalculator();
      }, 900);
    });
    document.getElementById("e2e-all-btn")?.addEventListener("click", () => {
      appState.e2e.activeStage = 6;
      appState.e2e.revealedUpTo = 6;
      renderE2ECalculator();
    });
    document.getElementById("e2e-detail-btn")?.addEventListener("click", () => {
      appState.e2e.showDetails = !appState.e2e.showDetails;
      renderE2ECalculator();
    });
    document.getElementById("e2e-reset-btn")?.addEventListener("click", () => {
      if (e2eReplayTimer) clearInterval(e2eReplayTimer);
      appState.e2e.X = cloneMatrix(DEFAULT_E2E_DATA.X);
      appState.e2e.W_Q = cloneMatrix(DEFAULT_E2E_DATA.W_Q);
      appState.e2e.W_K = cloneMatrix(DEFAULT_E2E_DATA.W_K);
      appState.e2e.W_V = cloneMatrix(DEFAULT_E2E_DATA.W_V);
      appState.e2e.activeStage = 0;
      renderE2EInputs();
      updateAttentionVisualization();
    });

    // Section 7 dropdown
    document.getElementById("s7-token-select")?.addEventListener("change", (e) => {
      appState.s7SelectedToken = Number(e.target.value);
      renderSection7();
    });

    // Section 9 Causal Mask toggle
    document.getElementById("s9-mask-toggle")?.addEventListener("click", () => {
      appState.s9MaskEnabled = !appState.s9MaskEnabled;
      renderCausalMasking();
    });

    // Section 10 Compare All
    document.getElementById("s10-compare-all-btn")?.addEventListener("click", () => {
      appState.s10CompareAll = !appState.s10CompareAll;
      renderMultiHead();
    });

    // Quiz Reset & Global Reset
    document.getElementById("reset-quiz-btn")?.addEventListener("click", () => {
      appState.quizAnswers = {};
      renderAllQuizzes();
    });
    document.getElementById("reset-all-btn")?.addEventListener("click", resetAll);

    // Theme Toggle
    document.getElementById("theme-toggle")?.addEventListener("click", () => {
      const current = document.documentElement.dataset.theme === "light" ? "light" : "dark";
      const next = current === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      const meta = document.querySelector('meta[name="color-scheme"]');
      if (meta) meta.content = next;
      try {
        localStorage.setItem("attention-color-scheme", next);
      } catch (err) {
        // Ignore storage errors
      }
      const btn = document.getElementById("theme-toggle");
      if (btn) {
        btn.setAttribute("aria-label", next === "dark" ? "Switch to light theme" : "Switch to dark theme");
      }
    });

    // Inspector & Mobile Nav Drawers
    document.getElementById("inspector-toggle")?.addEventListener("click", (e) => {
      const shell = document.getElementById("app-shell");
      const collapsed = shell.classList.toggle("inspector-collapsed");
      e.currentTarget.setAttribute("aria-expanded", String(!collapsed));
    });
    document.getElementById("inspector-close")?.addEventListener("click", () => {
      document.getElementById("app-shell")?.classList.add("inspector-collapsed");
      document.getElementById("inspector-toggle")?.setAttribute("aria-expanded", "false");
    });

    const sidebar = document.getElementById("left-sidebar");
    document.getElementById("mobile-nav-toggle")?.addEventListener("click", (e) => {
      const open = sidebar?.classList.toggle("open");
      e.currentTarget.setAttribute("aria-expanded", String(Boolean(open)));
    });
    document.getElementById("mobile-nav-close")?.addEventListener("click", () => {
      sidebar?.classList.remove("open");
      document.getElementById("mobile-nav-toggle")?.setAttribute("aria-expanded", "false");
    });
    sidebar?.addEventListener("click", (e) => {
      if (e.target.closest(".nav-link") && window.innerWidth <= 920) {
        sidebar.classList.remove("open");
      }
    });

    // JS Math Engine Modal
    const jsDialog = document.getElementById("js-engine-dialog");
    document.getElementById("js-sandbox-open")?.addEventListener("click", () => {
      runJsPipelineSelfTest();
      jsDialog?.showModal();
    });
    document.getElementById("js-dialog-close")?.addEventListener("click", () => {
      jsDialog?.close();
    });
    document.getElementById("run-js-self-test")?.addEventListener("click", runJsPipelineSelfTest);

    // Delegated Input Listeners for Dynamic Sliders & Matrices
    document.addEventListener("input", (e) => {
      const t = e.target;

      // Module 4 Q/K vector sliders
      if (t.dataset.m4Vec) {
        const dim = Number(t.dataset.dim);
        const val = Number(t.value);
        if (t.dataset.m4Vec === "Q") {
          appState.m4Q[appState.m4QueryIdx][dim] = val;
        } else {
          appState.m4K[appState.m4KeyIdx][dim] = val;
        }
        renderModule4(false, false);
        return;
      }

      // Module 6 Softmax sliders / inputs
      if (t.dataset.m6Slider !== undefined || t.dataset.m6Input !== undefined) {
        const idx = Number(t.dataset.m6Slider ?? t.dataset.m6Input);
        const parsed = Number(t.value);
        if (Number.isFinite(parsed)) {
          appState.m6Scores[idx] = Math.max(-10, Math.min(15, parsed));
          renderModule6(false);
        }
        return;
      }

      // Module 7 weights & value inputs
      if (t.dataset.m7W !== undefined) {
        const idx = Number(t.dataset.m7W);
        const newW = Math.max(0, Math.min(1, Number(t.value)));
        if (appState.m7AutoNormalize) {
          const othersSum = appState.m7Weights.reduce((acc, w, i) => (i === idx ? acc : acc + w), 0);
          const rem = Math.max(0, 1 - newW);
          appState.m7Weights = appState.m7Weights.map((w, i) => {
            if (i === idx) return newW;
            return othersSum > 0 ? (w / othersSum) * rem : rem / 2;
          });
        } else {
          appState.m7Weights[idx] = newW;
        }
        renderModule7(false);
        return;
      }
      if (t.dataset.m7V !== undefined) {
        const i = Number(t.dataset.m7V);
        const d = Number(t.dataset.dim);
        const val = Number(t.value);
        if (Number.isFinite(val)) {
          appState.m7Values[i][d] = val;
          renderModule7(false);
        }
        return;
      }

      // End-to-End editable matrices
      if (t.dataset.e2eMat) {
        const matKey = t.dataset.e2eMat;
        const r = Number(t.dataset.r);
        const c = Number(t.dataset.c);
        const val = Number(t.value);
        if (Number.isFinite(val)) {
          appState.e2e[matKey][r][c] = val;
          updateAttentionVisualization();
        }
        return;
      }

      // Section 14 sequence length slider
      if (t.id === "s14-seq-slider") {
        appState.s14SeqLen = Number(t.value);
        const n = appState.s14SeqLen;
        const cells = n * n;
        const mb = ((cells * 4) / (1024 * 1024)).toFixed(2);
        const valEl = document.getElementById("s14-seq-val");
        const calcEl = document.getElementById("s14-seq-calc");
        if (valEl) valEl.textContent = `${n} tokens`;
        if (calcEl) {
          calcEl.innerHTML = `Attention matrix cells (n²): <strong>${cells.toLocaleString()}</strong> (~<strong>${mb} MB</strong> per single head layer in fp32)`;
        }
      }
    });

    const SECTION_GUIDES = {
      "module-1": ["Chapter 1: Foundations of Attention", "Every token gathers context from other tokens using mathematical compatibility scores, not human comprehension."],
      "module-2": ["Chapter 2: Words to Embeddings", "Text splits into tokens, maps to integer IDs, and looks up embedding vectors forming X ∈ ℝ^(n×d_model)."],
      "module-3": ["Chapter 3: Query, Key & Value", "Three learned projections split each embedding into search (Q), label (K), and payload (V)."],
      "module-4": ["Chapter 4: Dot-Product & Scores", "Dot products Q·Kᵀ measure pairwise vector alignment and scale by √d_k."],
      "module-5": ["Scaling Stability Lab", "Dividing by √d_k keeps score variance near 1 so softmax does not saturate."],
      "module-6": ["Chapter 5: Softmax Distributions", "Exponentials and normalization turn each score row into positive weights summing to 1.00."],
      "module-7": ["Chapter 6: Value Aggregation", "Output O = AV blends all Value vectors proportionally to their attention weights."],
      "e2e-calculator": ["Chapter 7: Full Self-Attention", "Step through all 7 pipeline stages or edit X, W_Q, W_K, W_V live."],
      "attention-heatmap-section": ["Attention Heatmap", "Each row shows how strongly one Query token attends across every Key token."],
      "sentence-viz-section": ["Sentence Attention", "Switch Query tokens to compare arc weights and the live weighted Value output."],
      "flow-and-comparison": ["Flow & Matrix Comparison", "Trace a token's 8-step journey and compare Raw, Scaled, Softmax, and Masked matrices side by side."],
      "self-vs-cross": ["Chapter 8: Self vs Cross-Attention", "Self-attention uses one sequence for Q, K, V; cross-attention takes Q from the decoder and K, V from the encoder."],
      "causal-masking": ["Chapter 9: Causal Masking", "Adding −∞ to future positions before softmax guarantees autoregressive models cannot peek ahead."],
      "multi-head": ["Chapter 10: Multi-Head Attention", "Multiple heads run in parallel subspaces, then concatenate before output projection W_O."],
      "chapter-11": ["Chapter 11: Positional Encoding & RoPE", "Sinusoidal waves and rotary Q/K rotations inject token order and relative distance."],
      "chapter-12": ["Chapter 12: Transformer Blocks", "Attention mixes across tokens while residuals, LayerNorm, and FFNs stabilize and transform features."],
      "chapter-13": ["Chapter 13: Attention Complexity", "Dense pairwise scoring scales quadratically O(n²) with sequence length n."],
      "chapter-14": ["Chapter 14: KV Cache", "Caching past Keys and Values turns autoregressive decoding from O(t²) recompute into O(t) per step."],
      "chapter-15": ["Chapter 15: MQA & GQA", "Sharing KV heads across Query head groups cuts KV cache memory without dropping Query heads."],
      "chapter-16": ["Chapter 16: FlashAttention", "SRAM tiling and online softmax compute exact dense attention without materializing n×n in HBM."],
      "chapter-17": ["Chapter 17: Limitations", "Attention weights reflect routing weights, not complete causal explanations of model predictions."],
      "chapter-18": ["Chapter 18: Applications", "Transformers generalize across text, vision patches, speech frames, and scientific sequences."],
      "real-vs-toy": ["Real vs Toy Transformer", "Compare editable educational math against an optional browser-loaded pretrained Transformer."],
      "break-transformer": ["Break the Transformer", "Predict what happens before modifying Keys, Queries, Values, masks, heads, or sequence length."],
      "follow-a-token": ["Follow a Token", "Trace a single token step by step from raw text through embeddings, Q/K/V, attention, and block output."],
      "attention-xray": ["Attention X-Ray", "Inspect multi-layer, multi-head attention heatmaps, connection graphs, and distributions."],
      "tensor-inspector": ["Tensor Inspector", "Audit tensor shapes, operations, dimension mismatches, and simulated FP32/FP16/BF16 precision."],
      "transformer-builder": ["Transformer Builder Studio", "Connect input, attention, residual, norm, and output blocks and validate dimensions."],
      "performance-lab": ["Performance Laboratory", "Estimate O(n²d_k) compute, memory scaling, sparse strategies, and FlashAttention tiling."],
      "my-experiments": ["My Experiments", "Save, rename, duplicate, restore, and safely import/export experiment configurations as JSON."],
      "research-corner": ["Attention Research Corner", "Explore seminal papers from Bahdanau (2014) to GQA (2023) along a chronological timeline."],
      "what-if-lab": ["What-If Experiments", "Trigger 9 guided modifications and inspect the mathematical and visual consequences."],
      "architecture-explorer": ["Architecture Explorer", "Click any layer of a Transformer Encoder or Decoder to inspect its role."],
      "formula-explorer": ["Formula Library", "Filter equations by topic and step through interactive equation derivations."],
      "glossary-section": ["Interactive Glossary", "Search 30 essential attention terms with beginner definitions, technical definitions, and math."],
      "challenges-section": ["Attention Challenges", "Practice Beginner, Intermediate, and Advanced numerical and conceptual problems."],
      "learning-dashboard": ["Learning Dashboard", "Track completed chapters, quizzes, challenges, bookmarks, and local study notes."],
      "explore-further": ["Part II: Beyond Basic Attention", "Explore Chapters 8–18 covering Transformer architectures and efficient attention."],
    };

    // Scrollspy for Sidebar Active Highlight + Context Guide Sync
    const sections = document.querySelectorAll(".lesson-section[data-module]");
    if ("IntersectionObserver" in window && sections.length > 0) {
      const observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              const id = entry.target.id;
              document.querySelectorAll(".nav-link[data-section]").forEach((link) => {
                link.classList.toggle("active", link.dataset.section === id);
              });
              const guide = SECTION_GUIDES[id];
              if (guide) {
                const tEl = document.getElementById("inspector-title");
                const sEl = document.getElementById("inspector-summary");
                if (tEl) tEl.textContent = guide[0];
                if (sEl) sEl.textContent = guide[1];
              }
            }
          });
        },
        { rootMargin: "-20% 0px -65% 0px" }
      );
      sections.forEach((sec) => observer.observe(sec));
    }
  }

  // Expose existing Attentio Math Engine, State, Helpers & Renderers for modular add-ons
  window.Attentio = {
    math: {
      assertMatrix,
      dotProduct,
      transposeMatrix,
      matrixMultiply,
      scaleScores,
      applyCausalMask,
      softmax,
      softmaxMatrix,
      calculateWeightedSum,
      calculateAttention,
      calculateFullSelfAttention,
    },
    state: appState,
    defaults: DEFAULT_E2E_DATA,
    helpers: {
      fmt,
      escapeHtml,
      cloneMatrix,
      typesetMath,
      updateInspector,
      renderMatrix,
      renderHeatmap,
      drawAttentionArcs,
      getM1WeightsForToken,
    },
    renderers: {
      renderModule1,
      renderModule2,
      renderModule3,
      renderModule4,
      renderModule5,
      renderModule6,
      renderModule7,
      renderE2EInputs,
      renderE2ECalculator,
      renderHeatmapSection,
      renderSection7,
      renderCrossAttentionDemo,
      renderCausalMasking,
      renderMultiHead,
      updateAttentionVisualization,
      updateProgressUI,
      renderAll,
    },
  };

  // Initialize once DOM is ready
  document.addEventListener("DOMContentLoaded", () => {
    setupEventListeners();
    renderAll();
  });

  window.addEventListener("load", () => {
    typesetMath(document.body);
    if (window.lucide) window.lucide.createIcons();
  });
})();
