/**
 * Attentio — Feature 9: Attention Research Corner
 * Verified foundational and modern papers + Chronological Evolution Timeline.
 */
(function () {
  "use strict";

  const PAPERS = [
    {
      id: "bahdanau2014",
      year: 2014,
      short: "2014 · Bahdanau Attention",
      title: "Neural Machine Translation by Jointly Learning to Align and Translate",
      authors: "Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio",
      venue: "ICLR 2015 (arXiv:1409.0473, 2014)",
      url: "https://arxiv.org/abs/1409.0473",
      problem: "Fixed-length encoder vectors in RNN seq2seq models lost information on long sentences.",
      method: "Introduced additive soft-alignment attention allowing the decoder to dynamically attend across all encoder hidden states.",
      equation: "$$e_{ij} = v_a^T \\tanh(W_a s_{i-1} + U_a h_j)$$",
      contrib: "Created the foundational alignment-and-aggregation idea behind neural attention.",
      limits: "Relied on sequential RNN recurrence, preventing parallelization across sequence positions.",
      attentioLink: "self-vs-cross",
      attentioLabel: "Explore Cross-Attention →",
    },
    {
      id: "vaswani2017",
      year: 2017,
      short: "2017 · Transformer & MHA",
      title: "Attention Is All You Need",
      authors: "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin",
      venue: "NeurIPS 2017 (arXiv:1706.03762)",
      url: "https://arxiv.org/abs/1706.03762",
      problem: "Sequential RNNs prevented parallel training over long contexts.",
      method: "Replaced recurrence with scaled dot-product multi-head self-attention, positional encoding, residuals, and feed-forward blocks.",
      equation: "$$\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$",
      contrib: "Introduced the Transformer encoder-decoder architecture, √d_k scaling, and Multi-Head Attention.",
      limits: "Dense self-attention scales quadratically O(n²) in sequence length.",
      attentioLink: "e2e-calculator",
      attentioLabel: "Open Full Self-Attention Lab →",
    },
    {
      id: "shaw2018",
      year: 2018,
      short: "2018 · Relative Position",
      title: "Self-Attention with Relative Position Representations",
      authors: "Peter Shaw, Jakob Uszkoreit, Ashish Vaswani",
      venue: "NAACL 2018 (arXiv:1803.02155)",
      url: "https://arxiv.org/abs/1803.02155",
      problem: "Absolute positional encodings only inject index positions at input rather than pairwise offsets.",
      method: "Added learned relative distance embeddings a_{ij}^K and a_{ij}^V inside self-attention calculations.",
      equation: "$$e_{ij} = \\frac{x_i W^Q (x_j W^K + a_{ij}^K)^T}{\\sqrt{d_k}}$$",
      contrib: "Demonstrated relative-offset representations improve translation and generalization.",
      limits: "Added extra matrix lookup overhead inside pairwise score computation.",
      attentioLink: "chapter-11",
      attentioLabel: "Open Positional Encoding →",
    },
    {
      id: "michel2019",
      year: 2019,
      short: "2019 · Multi-Head Analysis",
      title: "Are Sixteen Heads Really Better than One?",
      authors: "Paul Michel, Omer Levy, Graham Neubig",
      venue: "NeurIPS 2019 (arXiv:1905.10650)",
      url: "https://arxiv.org/abs/1905.10650",
      problem: "Multi-head attention runs many parallel heads, raising test-time compute and memory cost.",
      method: "Measured head importance and pruned large fractions of heads at inference time.",
      equation: "$$\\text{MHA}(Q,K,V) = \\sum_{i=1}^{h} \\xi_i\\,\\text{head}_i W_{O_i}$$",
      contrib: "Showed many heads are redundant at test time while multi-head capacity helps optimization during training.",
      limits: "Head importance varies by task and cannot be inferred from heatmap color alone.",
      attentioLink: "multi-head",
      attentioLabel: "Open Multi-Head Simulator →",
    },
    {
      id: "shazeer2019",
      year: 2019,
      short: "2019 · MQA",
      title: "Fast Transformer Decoding: One Write-Head is All You Need",
      authors: "Noam Shazeer",
      venue: "arXiv:1911.02150 (2019)",
      url: "https://arxiv.org/abs/1911.02150",
      problem: "Autoregressive decoding repeatedly loads large per-head K and V caches from memory.",
      method: "Shared a single Key head and a single Value head across all Query heads (Multi-Query Attention).",
      equation: "$$h_{kv} = 1 \\quad \\text{shared across } h_q \\text{ Query heads}$$",
      contrib: "Slashed KV-cache memory bandwidth during incremental decoding.",
      limits: "Can introduce slight quality degradation compared to full MHA.",
      attentioLink: "chapter-15",
      attentioLabel: "Open MQA / GQA Mapper →",
    },
    {
      id: "beltagy2020",
      year: 2020,
      short: "2020 · Efficient Sparse",
      title: "Longformer: The Long-Document Transformer",
      authors: "Iz Beltagy, Matthew E. Peters, Arman Cohan",
      venue: "arXiv:2004.05150 (2020)",
      url: "https://arxiv.org/abs/2004.05150",
      problem: "Standard O(n²) self-attention fails on multi-thousand-token documents.",
      method: "Combined linear-scaling local sliding-window attention with selected global attention tokens.",
      equation: "$$\\text{Complexity: } O(n \\cdot w) \\text{ instead of } O(n^2)$$",
      contrib: "Enabled efficient long-document Transformer encoders.",
      limits: "Sparse patterns trade away unrestricted all-to-all pairwise token access.",
      attentioLink: "performance-lab",
      attentioLabel: "Compare in Performance Lab →",
    },
    {
      id: "su2021",
      year: 2021,
      short: "2021 · RoPE",
      title: "RoFormer: Enhanced Transformer with Rotary Position Embedding",
      authors: "Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu",
      venue: "arXiv:2104.09864 (2021)",
      url: "https://arxiv.org/abs/2104.09864",
      problem: "Needed a clean relative position method compatible with linear/fast dot-product attention.",
      method: "Rotated 2D pairs of Query and Key vectors by position-dependent angles mθ.",
      equation: "$$(R_{\\Theta,m} q)^T (R_{\\Theta,n} k) = q^T R_{\\Theta, n-m} k$$",
      contrib: "Became the dominant positional mechanism in modern open-weight LLMs (distinct from additive sinusoidal PE).",
      limits: "Extrapolating beyond trained context length still requires base-frequency adjustments.",
      attentioLink: "chapter-11",
      attentioLabel: "Explore RoPE & Positional Encoding →",
    },
    {
      id: "dao2022",
      year: 2022,
      short: "2022 · FlashAttention",
      title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
      authors: "Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré",
      venue: "NeurIPS 2022 (arXiv:2205.14135)",
      url: "https://arxiv.org/abs/2205.14135",
      problem: "Writing/reading the O(n²) attention matrix to slow GPU HBM bottlenecked exact attention.",
      method: "Tiled Q, K, V blocks into fast on-chip SRAM with online softmax rescaling (later expanded in FlashAttention-2/3).",
      equation: "$$m_{\\text{new}} = \\max(m, m_{\\text{tile}}),\\; O(n) \\text{ HBM memory}$$",
      contrib: "Speeds up exact dense attention and drops HBM memory from O(n²) to O(n).",
      limits: "Still performs O(n² d_k) FLOPs; relies on specialized GPU kernels.",
      attentioLink: "chapter-16",
      attentioLabel: "Open FlashAttention Simulator →",
    },
    {
      id: "ainslie2023",
      year: 2023,
      short: "2023 · GQA",
      title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints",
      authors: "Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai",
      venue: "EMNLP 2023 (arXiv:2305.13245)",
      url: "https://arxiv.org/abs/2305.13245",
      problem: "MQA degraded quality slightly vs. MHA while full MHA suffered slow decoding.",
      method: "Grouped Query heads to share G intermediate KV heads (1 < G < H) and uptrained MHA checkpoints.",
      equation: "$$\\text{KV Cache Factor} = \\frac{h_{kv}}{h_q}$$",
      contrib: "Matched MHA quality closely while keeping near-MQA decoding speed.",
      limits: "Still requires KV cache sizing proportional to context length and batch size.",
      attentioLink: "chapter-15",
      attentioLabel: "Open GQA Simulator →",
    },
  ];

  let activeTimelineId = "vaswani2017";

  function renderResearchCorner() {
    const root = document.getElementById("research-corner-root");
    if (!root) return;
    const focused = PAPERS.find((p) => p.id === activeTimelineId) || PAPERS[1];

    root.innerHTML = `
      <div class="interactive-panel">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="clock" aria-hidden="true"></i> Chronological Evolution of Attention (2014 → 2023)</span>
          <span class="pill pill-purple">Verified Original Publications</span>
        </div>
        <div class="timeline-strip">
          ${PAPERS.map(
            (p) =>
              `<button type="button" class="timeline-pill ${p.id === activeTimelineId ? "active" : ""}" data-rc-id="${p.id}">${p.short}</button>`
          ).join("")}
        </div>
        <div class="cell-math-breakdown">
          <strong>${focused.year} — ${focused.title}</strong><br>
          <em>${focused.authors}</em> (${focused.venue})<br>
          <strong>Problem:</strong> ${focused.problem}<br>
          <strong>Method:</strong> ${focused.method}
          <div class="math-block" style="margin-block:6px;">${focused.equation}</div>
          <a href="${focused.url}" target="_blank" rel="noopener noreferrer" class="btn btn-outline btn-sm">Official Paper (arXiv) ↗</a>
          <a href="#${focused.attentioLink}" class="btn btn-primary btn-sm">${focused.attentioLabel}</a>
        </div>
      </div>

      <div class="papers-grid">
        ${PAPERS.map(
          (p) => `
          <article class="paper-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
              <span class="pill pill-cyan">${p.year}</span>
              <span style="font-size:0.76rem;color:var(--text-muted);">${p.venue}</span>
            </div>
            <h3 style="font-size:0.98rem;margin:0;">${p.title}</h3>
            <div style="font-size:0.8rem;color:var(--text-muted);">${p.authors}</div>
            <div><strong>Problem:</strong> ${p.problem}</div>
            <div><strong>Proposed Method:</strong> ${p.method}</div>
            <div class="math-block" style="background:var(--bg-dark);padding:8px;border-radius:6px;text-align:center;">${p.equation}</div>
            <div><strong>Contributions:</strong> ${p.contrib}</div>
            <div><strong>Limitations:</strong> ${p.limits}</div>
            <div class="toolbar-actions" style="margin-top:auto;padding-top:6px;">
              <a href="${p.url}" target="_blank" rel="noopener noreferrer" class="btn btn-outline btn-sm">Paper Link ↗</a>
              <a href="#${p.attentioLink}" class="btn btn-ghost btn-sm">${p.attentioLabel}</a>
            </div>
          </article>`
        ).join("")}
      </div>`;

    window.Attentio?.helpers?.typesetMath(root);
    if (window.lucide) window.lucide.createIcons();
  }

  document.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-rc-id]");
    if (btn) {
      activeTimelineId = btn.dataset.rcId;
      renderResearchCorner();
    }
  });

  document.addEventListener("DOMContentLoaded", renderResearchCorner);
})();
