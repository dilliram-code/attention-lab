/**
 * Attentio — Feature 2: Break the Transformer Laboratory (10 Experiments)
 * Uses window.Attentio.math exclusively. Tracks predictions, concepts understood,
 * and integrates directly with My Experiments local storage.
 */
(function () {
  "use strict";

  const A = () => window.Attentio;

  const btState = {
    activeExpId: 1,
    applied: false,
    stepStage: 2, // 0: Scores, 1: Softmax, 2: Output
    predictions: {}, // { expId: { choice, correct } }
    completed: new Set(),
    repeats: {},
    // Interactive parameters for experiments
    exp1TargetKey: 1, // 0..2
    exp1Zeroed: true,
    exp2EqualVal: 0,
    exp3PeakVal: 12,
    exp4ZeroValIdx: 1,
    exp5QueryBoost: 3,
    exp6KeyEdit: 3,
    exp6ValEdit: 5,
    exp7DisableMask: true,
    exp8DisabledHead: 1,
    exp9UsePos: false,
    exp10TokensCount: 5,
  };

  const EXPERIMENTS = [
    {
      id: 1,
      title: "1. Remove a Key Vector",
      chapter: "module-3",
      objective: "See what happens when a token's Key vector is zeroed out or altered.",
      initial: "K = [[1,0,2], [0,1,1], [1,1,0]]",
      changeDesc: "Set a chosen token's Key vector to [0, 0, 0].",
      question: "What do you think will happen when Key K₂ becomes [0, 0, 0]?",
      options: [
        "All Queries score 0 against Token 2, lowering its attention weight relative to positive-scoring Keys",
        "Token 2's attention weight automatically jumps to 100%",
        "Every Value vector becomes zero",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Zeroing K makes q · K = 0, so exp(0)=1 is smaller than positive scores exp(>0)—it does NOT jump to 100%.",
        "Keys affect score calculation, not the Value matrix entries directly.",
      ],
      mathExplain: "Since q_i · [0,0,0] = 0, column 2 of QKᵀ becomes all zeros. Positive dot products on other columns receive larger exp(score) weights.",
      conclusion: "A token's Key controls how visible or matchable it is to Queries across the sequence.",
      compute: () => {
        const { X, W_Q, W_K, W_V, tokens } = A().defaults;
        const base = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3 });
        const Kmod = base.K.map((r, i) => (i === btState.exp1TargetKey && btState.exp1Zeroed ? [0, 0, 0] : [...r]));
        const mod = A().math.calculateAttention(base.Q, Kmod, base.V, { dk: 3 });
        return { tokens, base, mod, label: `Zeroed Key K_${tokens[btState.exp1TargetKey]}` };
      },
    },
    {
      id: 2,
      title: "2. Uniform Attention",
      chapter: "module-6",
      objective: "Verify how equal-valued scores produce a uniform average across all tokens.",
      initial: "Scaled scores S₁ = [2.89, 1.15, 0.58]",
      changeDesc: "Force every score in S to the same constant c (e.g., [0, 0, 0] or [5, 5, 5]).",
      question: "What will softmax([c, c, c]) output for any equal constant c?",
      options: [
        "Uniform weights [0.333, 0.333, 0.333] regardless of c",
        "Larger constants c make weights exceed 1.0",
        "Weights [1, 0, 0] on the first token",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Softmax always normalizes by dividing by the row sum, so weights never exceed 1.0.",
        "Because all three scores are equal, softmax treats all positions identically.",
      ],
      mathExplain: "exp(c) / (exp(c) + exp(c) + exp(c)) = 1/3 ≈ 0.3333 for every token.",
      conclusion: "Equal scores remove selectivity and reduce attention to an unweighted mean of Value vectors.",
      compute: () => {
        const { X, W_Q, W_K, W_V, tokens } = A().defaults;
        const base = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3 });
        const c = btState.exp2EqualVal;
        const uniformS = Array.from({ length: 3 }, () => [c, c, c]);
        const weights = A().math.softmaxMatrix(uniformS);
        const output = A().math.matrixMultiply(weights, base.V);
        return { tokens, base, mod: { ...base, scaledScores: uniformS, weights, output }, label: `All scores = ${c}` };
      },
    },
    {
      id: 3,
      title: "3. Extreme Attention",
      chapter: "module-6",
      objective: "Observe softmax concentration and Value dominance when one score spikes.",
      initial: "Score vector S₁ = [1, 2, 3]",
      changeDesc: "Push Token 3's score from 3 up to 12 (or slider value).",
      question: "What happens when one score is significantly larger (e.g., [1, 2, 12])?",
      options: [
        "Softmax concentrates nearly 100% weight on Token 3, so Output approaches V₃",
        "All tokens still receive at least 20% weight",
        "The output becomes negative",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Because exp(12) ≈ 162,754 dwarfs exp(2) ≈ 7.39, the other tokens drop near 0.00%.",
        "Softmax outputs are always strictly positive.",
      ],
      mathExplain: "exp(12) / (exp(1) + exp(2) + exp(12)) ≈ 0.9999, turning O = AV almost purely into V₃.",
      conclusion: "Large score gaps make attention behave almost like hard selection—which is why √d_k scaling prevents premature saturation.",
      compute: () => {
        const { X, W_Q, W_K, W_V, tokens } = A().defaults;
        const base = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3 });
        const modS = base.scaledScores.map((r, i) => (i === 0 ? [1, 2, btState.exp3PeakVal] : [...r]));
        const weights = A().math.softmaxMatrix(modS);
        const output = A().math.matrixMultiply(weights, base.V);
        return { tokens, base, mod: { ...base, scaledScores: modS, weights, output }, label: `Row 1 scores = [1, 2, ${btState.exp3PeakVal}]` };
      },
    },
    {
      id: 4,
      title: "4. Remove Value Information",
      chapter: "module-7",
      objective: "Separate attention routing (Q, K) from payload content (V).",
      initial: "V = [[1,0,2], [0,1,1], [1,1,0]]",
      changeDesc: "Set one token's Value vector to [0, 0, 0] without touching Q or K.",
      question: "When Value V₂ = [0, 0, 0], what changes in the pipeline?",
      options: [
        "Attention weights A stay identical, while Output vectors lose Token 2's contribution",
        "Attention weights in column 2 drop to 0.00",
        "Both Q and K become zero",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Attention weights A depend only on Q and K, never on V.",
        "Zeroing V leaves Q and K completely untouched.",
      ],
      mathExplain: "A = softmax(QKᵀ/√d_k) is unchanged, while O_i = Σ A_{ij} V_j receives 0 from j = 2.",
      conclusion: "High attention weight does not guarantee output influence if the Value vector carries zero signal.",
      compute: () => {
        const { X, W_Q, W_K, W_V, tokens } = A().defaults;
        const base = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3 });
        const Vmod = base.V.map((r, i) => (i === btState.exp4ZeroValIdx ? [0, 0, 0] : [...r]));
        const mod = A().math.calculateAttention(base.Q, base.K, Vmod, { dk: 3 });
        return { tokens, base, mod, label: `Zeroed Value V_${tokens[btState.exp4ZeroValIdx]}` };
      },
    },
    {
      id: 5,
      title: "5. Change Query",
      chapter: "module-3",
      objective: "Modify one Query vector and observe that only its own row changes.",
      initial: "Q₂ = [0, 1, 1]",
      changeDesc: "Boost Q₂[0] to align strongly with K₁ = [1, 0, 2].",
      question: "If we modify ONLY Query vector Q₂, which rows of the attention heatmap change?",
      options: [
        "Only Row 2 changes; Rows 1 and 3 remain completely identical",
        "All three rows change equally",
        "Only Column 2 changes",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Row i of QKᵀ uses only Query Q_i, so changing Q₂ cannot affect Rows 1 or 3.",
        "Changing a Key changes a column; changing a Query changes a row.",
      ],
      mathExplain: "Row 2 computes Q₂·Kᵀ, so modifying Q₂ alters only Row 2's scores and softmax distribution.",
      conclusion: "Each Query row independently determines how that token gathers context from all Keys.",
      compute: () => {
        const { X, W_Q, W_K, W_V, tokens } = A().defaults;
        const base = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3 });
        const Qmod = base.Q.map((r, i) => (i === 1 ? [btState.exp5QueryBoost, r[1], r[2]] : [...r]));
        const mod = A().math.calculateAttention(Qmod, base.K, base.V, { dk: 3 });
        return { tokens, base, mod, label: `Modified Q_cat = [${btState.exp5QueryBoost}, 1, 1]` };
      },
    },
    {
      id: 6,
      title: "6. Change Key vs. Value Independently",
      chapter: "module-3",
      objective: "Run a controlled comparison between modifying Key versus modifying Value.",
      initial: "Baseline K₃=[1,1,0], V₃=[1,1,0]",
      changeDesc: "Boost K₃[0] (routing) vs. boost V₃[0] (payload).",
      question: "Which edit changes the attention heatmap weights A?",
      options: [
        "Changing Key K₃ changes weights A; changing Value V₃ leaves weights A unchanged and alters Output O",
        "Changing Value V₃ changes weights A",
        "Neither changes Output O",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Values only enter at the final O = AV multiplication, after softmax weights A are already computed.",
        "Both edits alter the final Output O, but via distinct paths.",
      ],
      mathExplain: "K modifies S = QKᵀ/√d_k and therefore A = softmax(S). V modifies O = AV while keeping A fixed.",
      conclusion: "Keys control routing weights; Values control the content transported along those weights.",
      compute: () => {
        const { X, W_Q, W_K, W_V, tokens } = A().defaults;
        const base = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3 });
        const Kmod = base.K.map((r, i) => (i === 2 ? [btState.exp6KeyEdit, r[1], r[2]] : [...r]));
        const Vmod = base.V.map((r, i) => (i === 2 ? [btState.exp6ValEdit, r[1], r[2]] : [...r]));
        const mod = A().math.calculateAttention(base.Q, Kmod, Vmod, { dk: 3 });
        return { tokens, base, mod, label: `K₃[0]=${btState.exp6KeyEdit}, V₃[0]=${btState.exp6ValEdit}` };
      },
    },
    {
      id: 7,
      title: "7. Disable Causal Masking",
      chapter: "causal-masking",
      objective: "See future-token leakage when causal masking is turned off in a decoder.",
      initial: "Causal Masked (Lower-Triangular) Weights",
      changeDesc: "Remove the −∞ mask M from upper-triangle positions (j > i).",
      question: "When causal masking is disabled on 'The cat sat', what happens to Row 1 ('The')?",
      options: [
        "Token 'The' begins attending to future tokens 'cat' and 'sat' (>0 weight)",
        "Row 1 stays [1.00, 0.00, 0.00]",
        "All weights become negative",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Without the −∞ mask, softmax assigns positive weights to future columns j = 2, 3.",
        "Softmax outputs remain in [0, 1].",
      ],
      mathExplain: "Removing M restores S₁ = [2.89, 1.15, 0.58], giving softmax weights [0.78, 0.14, 0.08] instead of [1.00, 0.00, 0.00].",
      conclusion: "Causal masking is essential during autoregressive training to block future information leakage.",
      compute: () => {
        const { X, W_Q, W_K, W_V, tokens } = A().defaults;
        const base = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3, causalMask: true });
        const mod = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3, causalMask: !btState.exp7DisableMask });
        return { tokens, base, mod, label: btState.exp7DisableMask ? "Causal Mask DISABLED" : "Causal Mask Active" };
      },
    },
    {
      id: 8,
      title: "8. Remove an Attention Head",
      chapter: "multi-head",
      objective: "Zero out one head in a multi-head concat + W_O projection.",
      initial: "2 Toy Heads (head₁, head₂) concatenated & projected by W_O",
      changeDesc: "Disable Head 1 or Head 2 and recompute Concat(h₁, h₂)·W_O.",
      question: "What happens in this toy simulator when one head's output is disabled?",
      options: [
        "Its slice in Concat becomes zero, shifting the final W_O projection output",
        "The remaining head automatically doubles its dimension",
        "Softmax stops summing to 1",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Disabling a head zeros its contribution in Concat; it does not resize other heads.",
        "Softmax in active heads still sums to 1.",
      ],
      mathExplain: "Concat(0, head₂)·W_O drops all terms multiplied by the first block of rows in W_O. (Note: toy pruning differs from trained model redundancy.)",
      conclusion: "Each head contributes an additive subspace slice via W_O; removing one in a toy demo drops its subspace contribution.",
      compute: () => {
        const { X, W_Q, W_K, W_V, tokens } = A().defaults;
        const base = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3 });
        // Two 2-dim toy heads concatenated -> (3x4) * W_O (4x3) -> (3x3)
        const W_O = [[1, 0, 0], [0, 1, 0], [0.5, 0, 1], [0, 0.5, 0.5]];
        const h1 = base.output.map((r) => [r[0], r[1]]);
        const h2 = base.output.map((r) => [r[1], r[2]]);
        const concatFull = h1.map((r, i) => [...r, ...h2[i]]);
        const concatPruned = h1.map((r, i) => [
          ...(btState.exp8DisabledHead === 1 ? [0, 0] : r),
          ...(btState.exp8DisabledHead === 2 ? [0, 0] : h2[i]),
        ]);
        const outFull = A().math.matrixMultiply(concatFull, W_O);
        const outPruned = A().math.matrixMultiply(concatPruned, W_O);
        return {
          tokens,
          base: { ...base, output: outFull },
          mod: { ...base, output: outPruned },
          label: `Disabled Head ${btState.exp8DisabledHead} (toy ablation only)`,
        };
      },
    },
    {
      id: 9,
      title: "9. Remove Positional Information",
      chapter: "chapter-11",
      objective: "Verify that permuting tokens without positional encoding yields identical pairwise scores.",
      initial: 'Sequence ["The", "cat", "sat"] vs. reversed ["sat", "cat", "The"]',
      changeDesc: "Compare self-attention without vs. with additive Positional Encoding.",
      question: "If we reverse ['The', 'cat', 'sat'] WITHOUT positional encoding, what happens to 'cat's output?",
      options: [
        "Token 'cat' receives the exact same output vector in both orders",
        "Token 'cat' becomes completely zero",
        "Token 'cat' switches to attend only to 'The'",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Self-attention without PE simply sums the same pairwise scores in a permuted order.",
        "Without PE, 'cat' has no way to tell whether 'The' was before or after it.",
      ],
      mathExplain: "Unmasked self-attention is permutation-equivariant: permuting rows of X only permutes rows of O without changing token values.",
      conclusion: "Positional encoding (or RoPE) is mandatory for attention to distinguish word order.",
      compute: () => {
        const { X, W_Q, W_K, W_V, tokens } = A().defaults;
        const pe = [[0.0, 1.0, 0.0, 1.0], [0.8, 0.5, 0.1, 1.0], [0.9, -0.4, 0.2, 1.0]];
        const Xseq = btState.exp9UsePos ? X.map((r, i) => r.map((v, d) => Number((v + pe[i][d]).toFixed(2)))) : X;
        const Xrev = btState.exp9UsePos
          ? [X[2], X[1], X[0]].map((r, i) => r.map((v, d) => Number((v + pe[i][d]).toFixed(2))))
          : [X[2], X[1], X[0]];
        const base = A().math.calculateFullSelfAttention(Xseq, W_Q, W_K, W_V, { dk: 3 });
        const mod = A().math.calculateFullSelfAttention(Xrev, W_Q, W_K, W_V, { dk: 3 });
        return { tokens, base, mod, label: btState.exp9UsePos ? "With Positional Encoding (Order Matters)" : "No Positional Encoding (Permutation Equivariant)" };
      },
    },
    {
      id: 10,
      title: "10. Change Sequence Length",
      chapter: "chapter-13",
      objective: "Grow or shrink sequence length n and watch matrix dimensions and n² entries scale.",
      initial: "n = 3 tokens → 3×3 matrix (9 entries)",
      changeDesc: "Adjust token count n from 2 up to 7 tokens.",
      question: "When you increase sequence length from 3 tokens to 6 tokens, how many cells are in the attention matrix?",
      options: [
        "36 cells (n² = 6², 4× more than 9)",
        "18 cells (2× more than 9)",
        "12 cells",
      ],
      correctIdx: 0,
      wrongReasons: [
        "",
        "Each of the 6 Queries scores against all 6 Keys: 6 × 6 = 36.",
        "Dense attention matrices are square (n × n), not linear.",
      ],
      mathExplain: "Input X has shape (n × 4), while score/weight matrices S and A have shape (n × n) containing n² pairwise entries.",
      conclusion: "Dense attention grows quadratically in sequence length n.",
      compute: () => {
        const pool = ["The", "cat", "sat", "on", "the", "soft", "mat"];
        const vecs = [[1,0,2,1],[0,1,1,2],[1,1,0,1],[0,2,1,0],[1,0,1,1],[2,1,0,1],[1,2,1,0]];
        const n = btState.exp10TokensCount;
        const tokens = pool.slice(0, n);
        const Xn = vecs.slice(0, n);
        const { W_Q, W_K, W_V } = A().defaults;
        const base = A().math.calculateFullSelfAttention(A().defaults.X, W_Q, W_K, W_V, { dk: 3 });
        const mod = A().math.calculateFullSelfAttention(Xn, W_Q, W_K, W_V, { dk: 3 });
        return { tokens, base, mod, label: `n = ${n} tokens → ${n}×${n} (${n * n} entries)` };
      },
    },
  ];

  function renderBreakLab() {
    const root = document.getElementById("break-transformer-root");
    if (!root || !A()) return;

    const exp = EXPERIMENTS.find((e) => e.id === btState.activeExpId) || EXPERIMENTS[0];
    const pred = btState.predictions[exp.id];
    const { base, mod, tokens, label } = exp.compute();
    const { fmt, renderMatrix, renderHeatmap } = A().helpers;

    const attemptedCount = Object.keys(btState.predictions).length;
    const correctPreds = Object.values(btState.predictions).filter((p) => p.correct).length;
    const totalRepeats = Object.values(btState.repeats).reduce((a, b) => a + b, 0);

    // Parameter controls per experiment
    let paramControls = "";
    if (exp.id === 1) {
      paramControls = `
        <label class="field-label">Select Token Key to Zero:
          <select id="bt-exp1-key" class="select-input select-sm">
            ${["The", "cat", "sat"].map((t, i) => `<option value="${i}" ${i === btState.exp1TargetKey ? "selected" : ""}>K_${t}</option>`).join("")}
          </select>
        </label>
        <label class="toggle-chip"><input type="checkbox" id="bt-exp1-zero" ${btState.exp1Zeroed ? "checked" : ""}><span>Set Key to [0, 0, 0]</span></label>`;
    } else if (exp.id === 2) {
      paramControls = `<label>Equal Score c = <strong id="bt-exp2-lbl">${btState.exp2EqualVal}</strong><input id="bt-exp2-slider" type="range" min="-4" max="8" step="1" value="${btState.exp2EqualVal}"></label>`;
    } else if (exp.id === 3) {
      paramControls = `<label>Token 3 Peak Score = <strong id="bt-exp3-lbl">${btState.exp3PeakVal}</strong><input id="bt-exp3-slider" type="range" min="2" max="15" step="1" value="${btState.exp3PeakVal}"></label>`;
    } else if (exp.id === 4) {
      paramControls = `<label class="field-label">Zero Value Vector:
        <select id="bt-exp4-val" class="select-input select-sm">
          ${["V_The", "V_cat", "V_sat"].map((t, i) => `<option value="${i}" ${i === btState.exp4ZeroValIdx ? "selected" : ""}>${t}</option>`).join("")}
        </select>
      </label>`;
    } else if (exp.id === 5) {
      paramControls = `<label>Q_cat[0] = <strong>${btState.exp5QueryBoost}</strong><input id="bt-exp5-slider" type="range" min="-2" max="5" step="1" value="${btState.exp5QueryBoost}"></label>`;
    } else if (exp.id === 6) {
      paramControls = `
        <label>K_sat[0] (Routing) = <strong>${btState.exp6KeyEdit}</strong><input id="bt-exp6-k" type="range" min="0" max="5" step="1" value="${btState.exp6KeyEdit}"></label>
        <label>V_sat[0] (Payload) = <strong>${btState.exp6ValEdit}</strong><input id="bt-exp6-v" type="range" min="0" max="8" step="1" value="${btState.exp6ValEdit}"></label>`;
    } else if (exp.id === 7) {
      paramControls = `<label class="toggle-chip"><input type="checkbox" id="bt-exp7-mask" ${btState.exp7DisableMask ? "checked" : ""}><span>Disable Causal Mask</span></label>`;
    } else if (exp.id === 8) {
      paramControls = `<label class="field-label">Disable Toy Head:
        <select id="bt-exp8-head" class="select-input select-sm">
          <option value="1" ${btState.exp8DisabledHead === 1 ? "selected" : ""}>Head 1</option>
          <option value="2" ${btState.exp8DisabledHead === 2 ? "selected" : ""}>Head 2</option>
        </select>
      </label>`;
    } else if (exp.id === 9) {
      paramControls = `<label class="toggle-chip"><input type="checkbox" id="bt-exp9-pos" ${btState.exp9UsePos ? "checked" : ""}><span>Include Positional Encoding</span></label>`;
    } else if (exp.id === 10) {
      paramControls = `<label>Tokens (n) = <strong>${btState.exp10TokensCount}</strong><input id="bt-exp10-n" type="range" min="2" max="7" step="1" value="${btState.exp10TokensCount}"></label>`;
    }

    const stageLabels = ["1. Scaled Scores (S)", "2. Softmax Weights (A)", "3. Final Output (O)"];
    const modMatrix =
      btState.stepStage === 0 ? mod.scaledScores : btState.stepStage === 1 ? mod.weights : mod.output;

    root.innerHTML = `
      <div class="interactive-panel">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="flask-conical" aria-hidden="true"></i> Scientific Experimentation Console</span>
          <div class="toolbar-actions">
            <span class="mono-badge">Attempted: ${attemptedCount}/10</span>
            <span class="mono-badge">Predictions Correct: ${correctPreds}/${attemptedCount || 0}</span>
            <span class="mono-badge">Repeated: ${totalRepeats}</span>
            <button type="button" id="bt-save-exp" class="btn btn-primary btn-sm">Save Experiment</button>
            <button type="button" id="bt-reset-exp" class="btn btn-outline btn-sm">Reset</button>
          </div>
        </div>

        <div class="lab-grid-2">
          <aside class="lab-sidebar-box">
            <strong>Choose Experiment (1–10)</strong>
            <div class="exp-nav-list">
              ${EXPERIMENTS.map(
                (item) => `
                <button type="button" class="exp-nav-btn ${item.id === exp.id ? "active" : ""} ${btState.completed.has(item.id) ? "done" : ""}" data-bt-exp="${item.id}">
                  <span>${item.title}</span>
                  <span>${btState.completed.has(item.id) ? "✓" : "→"}</span>
                </button>`
              ).join("")}
            </div>
            <hr style="border:none;border-top:1px solid var(--border-subtle);margin:4px 0;">
            <strong>Experiment Parameters</strong>
            ${paramControls}
            <a href="#${exp.chapter}" class="btn btn-ghost btn-sm" style="margin-top:6px;">Open Related Chapter →</a>
          </aside>

          <div>
            <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
              <h3 style="margin:0;">${exp.title}</h3>
              <span class="pill pill-cyan">${label}</span>
            </div>
            <p><strong>1. Objective:</strong> ${exp.objective}</p>
            <p><strong>2. Initial Configuration:</strong> <code>${exp.initial}</code><br><strong>3. What to Change:</strong> ${exp.changeDesc}</p>

            <!-- 4. Prediction Before Experimentation -->
            <div class="prediction-gate">
              <h4>4. Prediction Before Running: What do you think will happen?</h4>
              <p style="margin-bottom:8px;font-weight:600;">${exp.question}</p>
              <div class="quiz-options">
                ${exp.options
                  .map((opt, idx) => {
                    let cls = "quiz-opt-btn";
                    if (pred) {
                      if (idx === exp.correctIdx) cls += " is-correct";
                      else if (idx === pred.choice) cls += " is-wrong";
                    }
                    return `<button type="button" class="${cls}" data-bt-pred="${idx}">${opt}</button>`;
                  })
                  .join("")}
              </div>
              ${
                pred
                  ? `<div class="quiz-feedback ${pred.correct ? "ok" : "bad"}">
                      <strong>${pred.correct ? "✓ Spot-on prediction!" : "✗ Not quite:"}</strong>
                      ${pred.correct ? exp.mathExplain : exp.wrongReasons[pred.choice]}
                    </div>`
                  : ""
              }
            </div>

            <!-- 5. Live Execution & Stepper -->
            <div class="toolbar-actions" style="margin-bottom:10px;">
              <button type="button" id="bt-run-btn" class="btn btn-primary btn-sm">Run / Re-Run Experiment</button>
              <div class="segmented">
                ${stageLabels
                  .map(
                    (sl, i) =>
                      `<button type="button" class="seg-btn ${btState.stepStage === i ? "active" : ""}" data-bt-stage="${i}">${sl}</button>`
                  )
                  .join("")}
              </div>
            </div>

            <!-- 6. Before & After Results -->
            <div class="before-after-grid">
              <div class="ba-card">
                <strong>Before (Baseline Weights)</strong>
                <div style="overflow-x:auto;margin-top:6px;">
                  ${renderHeatmap(base.weights, exp.id === 10 ? ["The", "cat", "sat"] : tokens, { interactive: false })}
                </div>
                <div class="dim-calc-line" style="margin-top:6px;">Baseline Output[0]: [${base.output[0].map((v) => fmt(v, 2)).join(", ")}]</div>
              </div>
              <div class="ba-card ba-after">
                <strong>After (${stageLabels[btState.stepStage]})</strong>
                <div style="overflow-x:auto;margin-top:6px;">
                  ${
                    btState.stepStage === 1
                      ? renderHeatmap(mod.weights, tokens, { interactive: false })
                      : renderMatrix(modMatrix, { decimals: 2, rowLabels: tokens })
                  }
                </div>
                <div class="dim-calc-line" style="margin-top:6px;">Modified Output[0]: [${mod.output[0].map((v) => fmt(v, 2)).join(", ")}]</div>
              </div>
            </div>

            <!-- 7 & 8. Mathematical Explanation & Conclusion -->
            <div class="cell-math-breakdown">
              <strong>7. Mathematical Explanation:</strong> ${exp.mathExplain}<br>
              <strong>8. Learning Conclusion:</strong> ${exp.conclusion}
            </div>
          </div>
        </div>
      </div>`;
    if (window.lucide) window.lucide.createIcons();
  }

  function restoreBreakExperiment(savedExp) {
    if (savedExp.params?.expId) btState.activeExpId = savedExp.params.expId;
    if (savedExp.params?.btSnapshot) Object.assign(btState, savedExp.params.btSnapshot);
    renderBreakLab();
  }

  document.addEventListener("click", (e) => {
    const t = e.target;
    const expBtn = t.closest("[data-bt-exp]");
    if (expBtn) {
      btState.activeExpId = Number(expBtn.dataset.btExp);
      renderBreakLab();
      return;
    }
    const predBtn = t.closest("[data-bt-pred]");
    if (predBtn) {
      const choice = Number(predBtn.dataset.btPred);
      const exp = EXPERIMENTS.find((x) => x.id === btState.activeExpId);
      btState.predictions[exp.id] = { choice, correct: choice === exp.correctIdx };
      btState.completed.add(exp.id);
      renderBreakLab();
      return;
    }
    const stgBtn = t.closest("[data-bt-stage]");
    if (stgBtn) {
      btState.stepStage = Number(stgBtn.dataset.btStage);
      renderBreakLab();
      return;
    }
    if (t.closest("#bt-run-btn")) {
      btState.repeats[btState.activeExpId] = (btState.repeats[btState.activeExpId] || 0) + 1;
      btState.completed.add(btState.activeExpId);
      renderBreakLab();
      return;
    }
    if (t.closest("#bt-reset-exp")) {
      btState.exp1TargetKey = 1;
      btState.exp1Zeroed = true;
      btState.exp2EqualVal = 0;
      btState.exp3PeakVal = 12;
      btState.exp4ZeroValIdx = 1;
      btState.exp5QueryBoost = 3;
      btState.exp6KeyEdit = 3;
      btState.exp6ValEdit = 5;
      btState.exp7DisableMask = true;
      btState.exp8DisabledHead = 1;
      btState.exp9UsePos = false;
      btState.exp10TokensCount = 5;
      renderBreakLab();
      return;
    }
    if (t.closest("#bt-save-exp") && window.AttentioStorage) {
      const exp = EXPERIMENTS.find((x) => x.id === btState.activeExpId);
      const res = exp.compute();
      const pred = btState.predictions[exp.id];
      window.AttentioStorage.saveExperimentRecord({
        name: `Break Lab: ${exp.title}`,
        type: "break-transformer",
        sentence: res.tokens.join(" "),
        weights: res.mod.weights,
        params: { expId: exp.id, btSnapshot: { exp1TargetKey: btState.exp1TargetKey, exp1Zeroed: btState.exp1Zeroed, exp2EqualVal: btState.exp2EqualVal, exp3PeakVal: btState.exp3PeakVal, exp4ZeroValIdx: btState.exp4ZeroValIdx, exp5QueryBoost: btState.exp5QueryBoost, exp6KeyEdit: btState.exp6KeyEdit, exp6ValEdit: btState.exp6ValEdit, exp7DisableMask: btState.exp7DisableMask, exp8DisabledHead: btState.exp8DisabledHead, exp9UsePos: btState.exp9UsePos, exp10TokensCount: btState.exp10TokensCount } },
        description: res.label,
        prediction: pred ? exp.options[pred.choice] : "Not recorded",
        outcome: `Modified Output[0] = [${res.mod.output[0].map((v) => A().helpers.fmt(v, 2)).join(", ")}]`,
      });
      document.getElementById("my-experiments")?.scrollIntoView({ behavior: "smooth" });
    }
  });

  document.addEventListener("input", (e) => {
    const t = e.target;
    if (t.id === "bt-exp2-slider") { btState.exp2EqualVal = Number(t.value); renderBreakLab(); }
    else if (t.id === "bt-exp3-slider") { btState.exp3PeakVal = Number(t.value); renderBreakLab(); }
    else if (t.id === "bt-exp5-slider") { btState.exp5QueryBoost = Number(t.value); renderBreakLab(); }
    else if (t.id === "bt-exp6-k") { btState.exp6KeyEdit = Number(t.value); renderBreakLab(); }
    else if (t.id === "bt-exp6-v") { btState.exp6ValEdit = Number(t.value); renderBreakLab(); }
    else if (t.id === "bt-exp10-n") { btState.exp10TokensCount = Number(t.value); renderBreakLab(); }
  });

  document.addEventListener("change", (e) => {
    const t = e.target;
    if (t.id === "bt-exp1-key") { btState.exp1TargetKey = Number(t.value); renderBreakLab(); }
    else if (t.id === "bt-exp1-zero") { btState.exp1Zeroed = t.checked; renderBreakLab(); }
    else if (t.id === "bt-exp4-val") { btState.exp4ZeroValIdx = Number(t.value); renderBreakLab(); }
    else if (t.id === "bt-exp7-mask") { btState.exp7DisableMask = t.checked; renderBreakLab(); }
    else if (t.id === "bt-exp8-head") { btState.exp8DisabledHead = Number(t.value); renderBreakLab(); }
    else if (t.id === "bt-exp9-pos") { btState.exp9UsePos = t.checked; renderBreakLab(); }
  });

  window.restoreBreakExperiment = restoreBreakExperiment;
  document.addEventListener("DOMContentLoaded", renderBreakLab);
})();
