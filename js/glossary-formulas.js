/**
 * Attentio — Interactive Glossary (30+ Terms), Formula Explorer & Equation Derivations
 */
(function () {
  "use strict";

  const GLOSSARY_TERMS = [
    {
      id: "token",
      term: "Token",
      beginner: "A piece of text—often a word, subword, or punctuation mark—that a language model reads as one unit.",
      technical: "An atomic discrete symbol drawn from a finite tokenizer vocabulary V and mapped to an integer ID.",
      math: "w_t \\in V",
      example: '"Transformers" may be 1 token, while rare words split into ["trans", "form", "ers"].',
      chapter: "module-1",
    },
    {
      id: "tokenization",
      term: "Tokenization",
      beginner: "Splitting raw sentences into smaller token pieces and converting each piece into a number ID.",
      technical: "Deterministic segmentation algorithm (e.g., BPE, WordPiece, Unigram) converting character strings into integer ID sequences.",
      math: "T(\\text{text}) \\to [\\text{id}_1, \\dots, \\text{id}_n]",
      example: '"The cat sat" → ["The", "cat", "sat"] → [101, 205, 310] (illustrative).',
      chapter: "module-2",
    },
    {
      id: "embedding",
      term: "Embedding",
      beginner: "A list of numbers representing a token so the model can do math on it.",
      technical: "A dense continuous vector in ℝ^(d_model) obtained by indexing into a learned embedding matrix E ∈ ℝ^(|V| × d_model).",
      math: "x_i = E[\\text{id}_i] \\in \\mathbb{R}^{d_{\\text{model}}}",
      example: 'cat = [0.7, 0.3, 0.9, 0.2] (illustrative 4D vector).',
      chapter: "module-2",
    },
    {
      id: "contextual-embedding",
      term: "Contextual Embedding",
      beginner: "A token's updated number list after looking at neighboring words in the sentence.",
      technical: "Hidden representation produced after one or more attention + FFN layers, encoding both token identity and sequence context.",
      math: "h_i^{(L)} = f_{\\text{layer}}^{(L)}(\\dots X)",
      example: '"bank" gets a different contextual vector in "river bank" vs. "bank loan".',
      chapter: "module-2",
    },
    {
      id: "vector",
      term: "Vector",
      beginner: "An ordered list of numbers, like coordinates on a multi-dimensional map.",
      technical: "An element of ℝ^d representing direction and magnitude in a d-dimensional Euclidean space.",
      math: "v = [v_1, v_2, \\dots, v_d] \\in \\mathbb{R}^d",
      example: "[1, 0, 2] is a 3-dimensional vector.",
      chapter: "module-2",
    },
    {
      id: "matrix",
      term: "Matrix",
      beginner: "A rectangular grid of numbers arranged in rows and columns.",
      technical: "A 2D array of real numbers ℝ^(r × c) representing linear transformations or stacked token vectors.",
      math: "M \\in \\mathbb{R}^{r \\times c}",
      example: "Stacking 3 tokens of length 4 produces a (3 × 4) matrix X.",
      chapter: "module-3",
    },
    {
      id: "dot-product",
      term: "Dot Product",
      beginner: "Multiply matching numbers from two equal lists and add the results together.",
      technical: "Inner product summing elementwise products; equals ||q||·||k||·cos(θ), measuring alignment and scale.",
      math: "q \\cdot k = \\sum_{m=1}^{d_k} q_m k_m",
      example: "[1, 0, 2] · [1, 2, 0] = (1×1) + (0×2) + (2×0) = 1.",
      chapter: "module-4",
    },
    {
      id: "transpose",
      term: "Matrix Transpose",
      beginner: "Flipping a matrix diagonally so rows become columns and columns become rows.",
      technical: "Operator T mapping A ∈ ℝ^(r × c) to Aᵀ ∈ ℝ^(c × r) such that (Aᵀ)_{ji} = A_{ij}.",
      math: "(K^T)_{ji} = K_{ij}",
      example: "Transposing K (3×3) lets Q × Kᵀ compute every Query-Key pair at once.",
      chapter: "module-4",
    },
    {
      id: "linear-projection",
      term: "Linear Projection",
      beginner: "Multiplying an embedding by a learned weight grid to view it from a new specialized angle.",
      technical: "Matrix multiplication XW mapping vectors from ℝ^(d_model) into a subspace ℝ^(d_k) or ℝ^(d_v).",
      math: "Q = XW_Q",
      example: "X (3×4) multiplied by W_Q (4×3) yields Q (3×3).",
      chapter: "module-3",
    },
    {
      id: "query",
      term: "Query (Q)",
      beginner: "A token's search request: 'What information am I looking for?'",
      technical: "Projected vector q_i = x_i W_Q ∈ ℝ^(d_k) scored against all Key vectors to determine attention weights.",
      math: "Q = XW_Q \\in \\mathbb{R}^{n \\times d_k}",
      example: '"it" projects a Query seeking a tired animal or narrow street.',
      chapter: "module-3",
    },
    {
      id: "key",
      term: "Key (K)",
      beginner: "A token's label tag: 'What kind of information do I contain?'",
      technical: "Projected vector k_j = x_j W_K ∈ ℝ^(d_k) compared with Queries via dot products.",
      math: "K = XW_K \\in \\mathbb{R}^{n \\times d_k}",
      example: 'Like the subject tag printed on the spine of a library book.',
      chapter: "module-3",
    },
    {
      id: "value",
      term: "Value (V)",
      beginner: "A token's payload message: 'What information should I share if selected?'",
      technical: "Projected vector v_j = x_j W_V ∈ ℝ^(d_v) combined linearly using softmax attention weights.",
      math: "V = XW_V \\in \\mathbb{R}^{n \\times d_v}",
      example: 'Like the actual chapters inside a book read after matching its label.',
      chapter: "module-3",
    },
    {
      id: "attention-score",
      term: "Attention Score",
      beginner: "The raw compatibility number between one token's Query and another token's Key.",
      technical: "Unnormalized (or scaled) scalar alignment S_{ij} = (q_i · k_j) / √d_k prior to softmax.",
      math: "S = \\frac{QK^T}{\\sqrt{d_k}}",
      example: "Higher score means stronger vector alignment, not guaranteed semantic truth.",
      chapter: "module-4",
    },
    {
      id: "softmax",
      term: "Softmax",
      beginner: "A function that turns raw scores into positive percentages adding up to 100%.",
      technical: "Row-wise normalized exponential map exp(x_i - max) / Σ exp(x_j - max) projecting ℝ^n onto the probability simplex.",
      math: "\\text{softmax}(x_i) = \\frac{e^{x_i}}{\\sum_j e^{x_j}}",
      example: "softmax([2, 4, 4]) ≈ [0.063, 0.468, 0.468].",
      chapter: "module-6",
    },
    {
      id: "normalization",
      term: "Normalization",
      beginner: "Rescaling numbers so they follow a clean standard scale, such as summing to 1.00.",
      technical: "Dividing components by a total norm or sum (or centering mean/variance in LayerNorm) to stabilize numerical ranges.",
      math: "p_i = \\frac{a_i}{\\sum_j a_j}",
      example: "Dividing [7.39, 54.60, 54.60] by 116.59 yields weights summing to 1.000.",
      chapter: "module-6",
    },
    {
      id: "self-attention",
      term: "Self-Attention",
      beginner: "When tokens within the same sequence attend to one another to gather context.",
      technical: "Attention mechanism where Q, K, and V are all projected from the same input representation X.",
      math: "\\text{Attn}(XW_Q, XW_K, XW_V)",
      example: 'Every word in "The cat sat" attends to all words in "The cat sat".',
      chapter: "module-1",
    },
    {
      id: "cross-attention",
      term: "Cross-Attention",
      beginner: "When one sequence (like a French decoder) looks up information from another sequence (like an English encoder).",
      technical: "Attention where Q derives from target states Y while K and V derive from separate source encoder states X_enc.",
      math: "\\text{Attn}(YW_Q, X_{\\text{enc}}W_K, X_{\\text{enc}}W_V)",
      example: 'French decoder token "chat" attends strongly to English encoder token "cat".',
      chapter: "self-vs-cross",
    },
    {
      id: "causal-mask",
      term: "Causal Mask",
      beginner: "A shield hiding future words so a text generator cannot peek ahead while predicting.",
      technical: "Upper-triangular matrix M with M_{ij} = -∞ for j > i added before softmax to enforce autoregressive causality.",
      math: "M_{ij} = \\begin{cases} 0 & j \\le i \\\\ -\\infty & j > i \\end{cases}",
      example: "Token 1 ('The') gets 0.00 weight on 'cat' and 'sat'.",
      chapter: "causal-masking",
    },
    {
      id: "positional-encoding",
      term: "Positional Encoding",
      beginner: "Numerical order stamps added to embeddings so the model knows which word came 1st, 2nd, or 3rd.",
      technical: "Deterministic (sin/cos) or learned vectors added to token embeddings to break permutation equivariance.",
      math: "PE_{(pos, 2i)} = \\sin(pos / 10000^{2i/d_{\\text{model}}})",
      example: 'Distinguishes "Dog bites man" from "Man bites dog".',
      chapter: "chapter-11",
    },
    {
      id: "rope",
      term: "Rotary Positional Embedding (RoPE)",
      beginner: "Rotating Query and Key vectors by an angle based on token position so dot products reflect distance.",
      technical: "Block-diagonal 2D rotation applied to Q and K pairs by mθ, making q_m · k_n depend only on relative offset (m - n).",
      math: "q_m^T k_n = \\text{Re}\\big(\\sum q k^* e^{i(m-n)\\theta}\\big)",
      example: "Used in Llama, Mistral, Qwen, and Gemma for strong relative-distance handling.",
      chapter: "chapter-11",
    },
    {
      id: "attention-head",
      term: "Attention Head",
      beginner: "One individual attention computation with its own Q, K, V lenses.",
      technical: "Single projection subspace computing head_i = Attention(QW_{Q_i}, KW_{K_i}, VW_{V_i}) ∈ ℝ^(n × d_head).",
      math: "\\text{head}_i \\in \\mathbb{R}^{n \\times d_{\\text{head}}}",
      example: "A model with d_model=512 and 8 heads gives each head d_head=64.",
      chapter: "multi-head",
    },
    {
      id: "multi-head-attention",
      term: "Multi-Head Attention",
      beginner: "Running several attention heads in parallel so the model can track multiple patterns at once.",
      technical: "Parallel execution of h heads concatenated along feature dimension and linearly projected by W_O.",
      math: "\\text{Concat}(\\text{head}_1, \\dots, \\text{head}_h)W_O",
      example: "4 heads of width 2 concatenate to width 8 before multiplying by W_O.",
      chapter: "multi-head",
    },
    {
      id: "residual-connection",
      term: "Residual Connection",
      beginner: "A shortcut wire adding a layer's original input straight onto its output.",
      technical: "Skip pathway y = x + F(x) mitigating vanishing gradients and preserving the identity signal across deep layers.",
      math: "h = x + \\text{SubLayer}(x)",
      example: "If x = [1, 2] and attention update is [0.5, -0.5], output becomes [1.5, 1.5].",
      chapter: "chapter-12",
    },
    {
      id: "layer-normalization",
      term: "Layer Normalization",
      beginner: "Re-centering and scaling each token's numbers so values never drift too huge or tiny.",
      technical: "Per-token normalization across feature dimensions: γ · (x - μ) / √(σ² + ε) + β.",
      math: "\\text{LN}(x) = \\gamma \\frac{x - \\mu}{\\sigma} + \\beta",
      example: "Applied before sub-layers in Pre-Norm Transformers (or after in Post-Norm).",
      chapter: "chapter-12",
    },
    {
      id: "feed-forward-network",
      term: "Feed-Forward Network (FFN)",
      beginner: "A small two-layer neural network inside each Transformer block that processes each token individually.",
      technical: "Position-wise MLP expanding hidden width (e.g., 4× d_model) with nonlinear activation (GELU/SwiGLU) and projecting back.",
      math: "\\text{FFN}(z) = W_2\\,\\sigma(W_1 z + b_1) + b_2",
      example: "Attention shares notes between tokens; the FFN refines each token independently.",
      chapter: "chapter-12",
    },
    {
      id: "kv-cache",
      term: "KV Cache",
      beginner: "Saving past Keys and Values during text generation so they don't have to be recomputed for every new word.",
      technical: "Inference memory buffer storing K_{1:t-1}, V_{1:t-1} per layer so decoding step t computes only q_t, k_t, v_t.",
      math: "K_{1:t} = [K_{\\text{cache}}; k_t]",
      example: "Turns per-step token generation attention from O(t²) down to O(t) compute.",
      chapter: "chapter-14",
    },
    {
      id: "flash-attention",
      term: "FlashAttention",
      beginner: "A clever tiling method that computes exact attention in small fast GPU chunks without storing the huge n×n grid.",
      technical: "IO-aware exact attention algorithm fusing QKᵀ, online softmax rescaling, and AV inside GPU SRAM tiles.",
      math: "O(n) \\text{ HBM memory (exact dense output)}",
      example: "Speeds up long-context training while computing the same mathematical result.",
      chapter: "chapter-16",
    },
    {
      id: "gqa",
      term: "Grouped-Query Attention (GQA)",
      beginner: "Sharing one Key/Value head across a small group of Query heads to save memory.",
      technical: "Attention variant with 1 < h_kv < h_q where groups of h_q/h_kv Query heads share each KV head.",
      math: "\\text{KV factor} = h_{kv} / h_q",
      example: "8 Query heads sharing 2 KV heads cuts KV cache memory by 4×.",
      chapter: "chapter-15",
    },
    {
      id: "mqa",
      term: "Multi-Query Attention (MQA)",
      beginner: "All Query heads share just one single Key head and one single Value head for maximum speed.",
      technical: "Extreme KV-sharing limit where h_kv = 1 across all h_q Query heads.",
      math: "h_{kv} = 1",
      example: "Reduces KV cache by h_q× at a modest accuracy trade-off.",
      chapter: "chapter-15",
    },
    {
      id: "context-window",
      term: "Context Window",
      beginner: "The maximum number of tokens a model can look at simultaneously in one prompt.",
      technical: "Upper sequence length bound n_max constrained by KV cache memory, quadratic attention cost, and positional range.",
      math: "n \\le n_{\\max}",
      example: "A 128k context window processes up to 128,000 tokens at once.",
      chapter: "chapter-13",
    },
  ];

  const FORMULAS = [
    {
      id: "f-proj",
      topic: "projections",
      name: "Query, Key & Value Projections",
      latex: "$$Q = XW_Q, \\quad K = XW_K, \\quad V = XW_V$$",
      vars: "X: input embeddings; W_Q, W_K, W_V: learned weight matrices",
      inDim: "X: (n × d_model), W_Q/K: (d_model × d_k), W_V: (d_model × d_v)",
      outDim: "Q, K: (n × d_k), V: (n × d_v)",
      explain: "Projects each token into search (Q), label (K), and payload (V) spaces.",
      use: "First linear layer of every attention head.",
      example: "X (3×4) · W_Q (4×3) → Q (3×3).",
      playground: "module-3",
      derivation: null,
    },
    {
      id: "f-score",
      topic: "scoring",
      name: "Scaled Dot-Product Attention Scores",
      latex: "$$S = \\frac{QK^T}{\\sqrt{d_k}}$$",
      vars: "Q: Queries; Kᵀ: transposed Keys; d_k: Key vector width",
      inDim: "Q: (n × d_k), Kᵀ: (d_k × n)",
      outDim: "S: (n × n)",
      explain: "Computes all pairwise dot products and scales by √d_k to keep variance near 1.",
      use: "Measures Query-Key alignment before normalization.",
      example: "[1,0,2]·[1,2,0] / √3 = 1 / 1.732 ≈ 0.577.",
      playground: "module-4",
      derivation: null,
    },
    {
      id: "f-softmax",
      topic: "softmax",
      name: "Row-Wise Numerically Stable Softmax",
      latex: "$$A_{ij} = \\frac{e^{S_{ij} - m_i}}{\\sum_{k=1}^{n} e^{S_{ik} - m_i}}, \\quad m_i = \\max_k S_{ik}$$",
      vars: "S_{ij}: scaled score; m_i: row max; A_{ij}: normalized weight",
      inDim: "S: (n × n)",
      outDim: "A: (n × n), each row sums to 1.0",
      explain: "Exponentiates scores safely and normalizes each row into positive weights summing to 1.",
      use: "Turns raw scores into convex blending coefficients.",
      example: "softmax([2, 4, 4]) = [0.063, 0.468, 0.468].",
      playground: "module-6",
      derivation: null,
    },
    {
      id: "f-agg",
      topic: "aggregation",
      name: "Weighted Value Aggregation",
      latex: "$$O = AV$$",
      vars: "A: attention weight matrix; V: Value matrix; O: output vectors",
      inDim: "A: (n × n), V: (n × d_v)",
      outDim: "O: (n × d_v)",
      explain: "Mixes Value vectors proportionally according to each Query's attention weights.",
      use: "Produces the contextualized output representation for every token.",
      example: "0.2·[1,2,3] + 0.5·[4,1,2] + 0.3·[2,5,1] = [2.8, 2.4, 1.9].",
      playground: "module-7",
      derivation: null,
    },
    {
      id: "f-full",
      topic: "core",
      name: "Complete Scaled Dot-Product Attention",
      latex: "$$\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$",
      vars: "Q, K, V: projected matrices; d_k: Key dimension",
      inDim: "Q, K: (n × d_k), V: (n × d_v)",
      outDim: "Output: (n × d_v)",
      explain: "Full 4-step self-attention equation combining scoring, scaling, normalization, and mixing.",
      use: "Core computation inside every Transformer attention head.",
      example: "3-token live matrix pipeline in Chapter 7.",
      playground: "e2e-calculator",
      derivation: [
        { title: "Step 1: Compare Queries with Keys", math: "Q \\in \\mathbb{R}^{n \\times d_k},\\; K^T \\in \\mathbb{R}^{d_k \\times n}", plain: "Align each Query row with every Key column by transposing K." },
        { title: "Step 2: Compute Pairwise Similarity Scores", math: "QK^T \\in \\mathbb{R}^{n \\times n}", plain: "Multiply Q by Kᵀ so entry (i, j) equals the dot product q_i · k_j." },
        { title: "Step 3: Scale by √d_k", math: "S = \\frac{QK^T}{\\sqrt{d_k}}", plain: "Divide by √d_k so score variance stays near 1 as vector length grows." },
        { title: "Step 4: Normalize Each Row with Softmax", math: "A = \\text{softmax}(S)", plain: "Convert each row into positive weights between 0 and 1 that sum to 100%." },
        { title: "Step 5: Apply Weights to Values", math: "O = A \\cdot V", plain: "Compute the weighted sum of all Value vectors for each Query token." },
        { title: "Step 6: Output Contextual Representations", math: "O \\in \\mathbb{R}^{n \\times d_v}", plain: "Each token row now encodes a context-blended vector ready for the next layer." },
      ],
    },
    {
      id: "f-causal",
      topic: "architecture",
      name: "Masked (Causal) Attention",
      latex: "$$\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(\\frac{QK^T}{\\sqrt{d_k}} + M\\right)V$$",
      vars: "M: mask matrix (0 allowed, -∞ blocked)",
      inDim: "QKᵀ/√d_k: (n × n), M: (n × n)",
      outDim: "Output: (n × d_v)",
      explain: "Forces future or padding positions to zero weight after softmax without breaking row normalization.",
      use: "Autoregressive decoder models (GPT, Llama) and batched padding.",
      example: "Row 1 of a 3-token causal matrix yields [1.00, 0.00, 0.00].",
      playground: "causal-masking",
      derivation: null,
    },
    {
      id: "f-mha",
      topic: "architecture",
      name: "Multi-Head Attention",
      latex: "$$\\text{MultiHead}(Q,K,V) = \\text{Concat}(\\text{head}_1, \\dots, \\text{head}_h)W_O$$",
      vars: "h: head count; W_O: output projection matrix",
      inDim: "h heads of (n × d_head), W_O: (h·d_head × d_model)",
      outDim: "(n × d_model)",
      explain: "Runs h independent attention subspaces in parallel, concatenates them, and mixes via W_O.",
      use: "Standard attention layer in encoders and decoders.",
      example: "4 heads of (3×2) concat to (3×8), then project via W_O.",
      playground: "multi-head",
      derivation: null,
    },
    {
      id: "f-pe",
      topic: "efficiency",
      name: "Sinusoidal Positional Encoding",
      latex: "$$PE_{(pos, 2i)} = \\sin\\!\\left(\\frac{pos}{10000^{2i/d_{\\text{model}}}}\\right),\\; PE_{(pos, 2i+1)} = \\cos\\!\\left(\\frac{pos}{10000^{2i/d_{\\text{model}}}}\\right)$$",
      vars: "pos: token index; i: dimension pair; d_model: embedding width",
      inDim: "pos ∈ {0…n-1}, d_model",
      outDim: "PE: (n × d_model)",
      explain: "Encodes absolute and relative token order via multi-frequency sine and cosine waves.",
      use: "Added to input embeddings in classic Transformers.",
      example: "At pos=1, i=0: [sin(1), cos(1)] ≈ [0.841, 0.540].",
      playground: "chapter-11",
      derivation: null,
    },
  ];

  const gfState = {
    formulaTopic: "all",
    glossaryQuery: "",
    derivationStep: { "f-full": 2, "ch7-inline": 2 },
  };

  function renderFormulaExplorer() {
    const root = document.getElementById("formula-explorer-root");
    if (!root) return;

    const topics = [
      ["all", "All Formulas"],
      ["projections", "Projections"],
      ["scoring", "Scoring & Scaling"],
      ["softmax", "Softmax"],
      ["aggregation", "Aggregation"],
      ["core", "Full Attention"],
      ["architecture", "Masking & Multi-Head"],
      ["efficiency", "Positional"],
    ];

    const filtered = FORMULAS.filter(
      (f) => gfState.formulaTopic === "all" || f.topic === gfState.formulaTopic
    );

    root.innerHTML = `
      <div class="filter-bar">
        ${topics
          .map(
            ([id, label]) =>
              `<button type="button" class="adv-tab-btn ${gfState.formulaTopic === id ? "active" : ""}" data-formula-topic="${id}">${label}</button>`
          )
          .join("")}
      </div>
      <div class="formula-cards-grid">
        ${filtered
          .map((f) => {
            const shownCount = gfState.derivationStep[f.id] || 0;
            return `
              <article class="formula-card">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                  <h3 style="margin:0;font-size:1rem;">${f.name}</h3>
                  <span class="pill pill-cyan">${f.topic}</span>
                </div>
                <div class="math-block" style="background:var(--bg-dark);padding:10px;border-radius:8px;text-align:center;">${f.latex}</div>
                <div style="font-size:0.84rem;"><strong>Variables:</strong> ${f.vars}</div>
                <div style="font-size:0.84rem;"><strong>Inputs:</strong> <code>${f.inDim}</code></div>
                <div style="font-size:0.84rem;"><strong>Output:</strong> <code>${f.outDim}</code></div>
                <div style="font-size:0.86rem;color:var(--text-secondary);">${f.explain}</div>
                <div style="font-size:0.82rem;"><strong>Practical use:</strong> ${f.use}</div>
                <div style="font-size:0.82rem;"><strong>Example:</strong> <code>${f.example}</code></div>
                <div class="toolbar-actions" style="margin-top:auto;padding-top:6px;">
                  <button type="button" class="btn btn-primary btn-sm" data-open-playground="${f.playground}">Try Experiment →</button>
                  ${
                    f.derivation
                      ? `<button type="button" class="btn btn-secondary btn-sm" data-derive-formula="${f.id}">
                          ${shownCount > 0 ? `Next Derivation Step (${Math.min(shownCount, f.derivation.length)}/${f.derivation.length})` : "Derive This Equation"}
                         </button>`
                      : ""
                  }
                </div>
                ${
                  f.derivation && shownCount > 0
                    ? `<div class="derivation-box">
                        ${f.derivation
                          .slice(0, shownCount)
                          .map(
                            (st, idx) => `
                          <div class="derivation-step ${idx === shownCount - 1 ? "is-active" : ""}">
                            <strong>${st.title}</strong>
                            <div class="math-block">$$${st.math}$$</div>
                            <div style="font-size:0.84rem;color:var(--text-secondary);">${st.plain}</div>
                          </div>`
                          )
                          .join("")}
                      </div>`
                    : ""
                }
              </article>`;
          })
          .join("")}
      </div>`;

    window.Attentio?.helpers?.typesetMath(root);
  }

  function renderCh7Derivation() {
    const host = document.getElementById("ch7-inline-derivation");
    if (!host) return;
    const steps = FORMULAS.find((f) => f.id === "f-full").derivation;
    const count = gfState.derivationStep["ch7-inline"] || 1;
    host.innerHTML = `
      <div class="derivation-box">
        <div class="toolbar-actions" style="justify-content:space-between;">
          <strong>Step-by-Step Equation Derivation (${count}/${steps.length})</strong>
          <div class="toolbar-actions">
            <button type="button" class="btn btn-secondary btn-sm" data-ch7-derive="next">Derive Next Step</button>
            <button type="button" class="btn btn-ghost btn-sm" data-ch7-derive="all">Show All</button>
          </div>
        </div>
        ${steps
          .slice(0, count)
          .map(
            (st, idx) => `
          <div class="derivation-step ${idx === count - 1 ? "is-active" : ""}">
            <strong>${st.title}</strong>
            <div class="math-block">$$${st.math}$$</div>
            <div style="font-size:0.85rem;">${st.plain}</div>
          </div>`
          )
          .join("")}
      </div>`;
    window.Attentio?.helpers?.typesetMath(host);
  }

  function renderGlossarySection() {
    const root = document.getElementById("glossary-root");
    if (!root) return;
    const q = gfState.glossaryQuery.trim().toLowerCase();
    const matches = GLOSSARY_TERMS.filter(
      (g) =>
        !q ||
        g.term.toLowerCase().includes(q) ||
        g.beginner.toLowerCase().includes(q) ||
        g.technical.toLowerCase().includes(q)
    );

    // Keep existing input if present so typing never loses focus
    let grid = root.querySelector("#glossary-cards-grid");
    let countEl = root.querySelector("#glossary-match-count");
    if (!grid) {
      root.innerHTML = `
        <div class="filter-bar">
          <input type="search" id="glossary-search-input" placeholder="Filter 30 glossary terms (e.g., Softmax, RoPE, KV Cache, Transpose)…" value="${gfState.glossaryQuery.replace(/"/g, "&quot;")}" aria-label="Filter glossary terms">
          <span class="mono-badge" id="glossary-match-count">${matches.length} / ${GLOSSARY_TERMS.length} terms</span>
        </div>
        <div class="glossary-cards-grid" id="glossary-cards-grid"></div>`;
      grid = root.querySelector("#glossary-cards-grid");
      countEl = root.querySelector("#glossary-match-count");
    } else if (countEl) {
      countEl.textContent = `${matches.length} / ${GLOSSARY_TERMS.length} terms`;
    }

    grid.innerHTML =
      matches.length === 0
        ? `<p>No glossary terms matched “${gfState.glossaryQuery.replace(/</g, "&lt;")}”.</p>`
        : matches
            .map(
              (g) => `
            <article class="glossary-card" id="gloss-${g.id}">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                <h3 style="margin:0;font-size:1rem;color:var(--cyan);">${g.term}</h3>
                <a href="#${g.chapter}" class="btn btn-ghost btn-sm">Chapter →</a>
              </div>
              <div style="font-size:0.86rem;"><strong>Beginner:</strong> ${g.beginner}</div>
              <div style="font-size:0.84rem;color:var(--text-secondary);"><strong>Technical:</strong> ${g.technical}</div>
              <div style="font-size:0.84rem;"><strong>Math:</strong> <code>$${g.math}$</code></div>
              <div style="font-size:0.82rem;color:var(--text-muted);"><strong>Example:</strong> ${g.example}</div>
            </article>`
            )
            .join("");

    window.Attentio?.helpers?.typesetMath(grid);
  }

  function openGlossaryPopover(termId) {
    const item = GLOSSARY_TERMS.find((g) => g.id === termId);
    const dialog = document.getElementById("glossary-popover-dialog");
    const titleEl = document.getElementById("glossary-pop-title");
    const bodyEl = document.getElementById("glossary-pop-body");
    if (!item || !dialog || !titleEl || !bodyEl) return;

    titleEl.textContent = item.term;
    bodyEl.innerHTML = `
      <p><strong>Beginner Definition:</strong> ${item.beginner}</p>
      <p><strong>Technical Definition:</strong> ${item.technical}</p>
      <div class="math-block" style="background:var(--bg-card);padding:10px;border-radius:8px;text-align:center;">$$${item.math}$$</div>
      <p style="margin-top:10px;"><strong>Example:</strong> ${item.example}</p>
      <div class="toolbar-actions" style="margin-top:12px;">
        <a href="#${item.chapter}" class="btn btn-primary btn-sm" id="glossary-pop-jump">Go to Related Chapter →</a>
      </div>`;
    window.Attentio?.helpers?.typesetMath(bodyEl);
    dialog.showModal();
  }

  document.addEventListener("click", (e) => {
    const fBtn = e.target.closest("[data-formula-topic]");
    if (fBtn) {
      gfState.formulaTopic = fBtn.dataset.formulaTopic;
      renderFormulaExplorer();
      return;
    }

    const dBtn = e.target.closest("[data-derive-formula]");
    if (dBtn) {
      const fId = dBtn.dataset.deriveFormula;
      const f = FORMULAS.find((x) => x.id === fId);
      const cur = gfState.derivationStep[fId] || 0;
      gfState.derivationStep[fId] = cur >= f.derivation.length ? 1 : cur + 1;
      renderFormulaExplorer();
      return;
    }

    const ch7Derive = e.target.closest("[data-ch7-derive]");
    if (ch7Derive) {
      const steps = FORMULAS.find((f) => f.id === "f-full").derivation;
      if (ch7Derive.dataset.ch7Derive === "all") {
        gfState.derivationStep["ch7-inline"] = steps.length;
      } else {
        const cur = gfState.derivationStep["ch7-inline"] || 1;
        gfState.derivationStep["ch7-inline"] = cur >= steps.length ? 1 : cur + 1;
      }
      renderCh7Derivation();
      return;
    }

    const gTrigger = e.target.closest("[data-open-glossary]");
    if (gTrigger) {
      openGlossaryPopover(gTrigger.dataset.openGlossary);
      return;
    }

    if (e.target.closest("#glossary-pop-close") || e.target.closest("#glossary-pop-jump")) {
      document.getElementById("glossary-popover-dialog")?.close();
    }
  });

  document.addEventListener("input", (e) => {
    if (e.target.id === "glossary-search-input") {
      gfState.glossaryQuery = e.target.value;
      renderGlossarySection();
    }
  });

  window.ATTENTIO_GLOSSARY = GLOSSARY_TERMS;
  window.ATTENTIO_FORMULAS = FORMULAS;

  document.addEventListener("DOMContentLoaded", () => {
    renderFormulaExplorer();
    renderCh7Derivation();
    renderGlossarySection();
  });
})();
