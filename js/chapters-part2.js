/**
 * Attentio — Textbook Chapters Part 2 (Chapters 8–18: Beyond Basic Attention)
 * Plus the unified Chapter Reader renderer connecting Learn Mode, Playground Mode,
 * Bookmarks, Notes, and Inline Glossary Popovers.
 */
(function () {
  "use strict";

  const CHAPTERS_PART2 = [
    {
      id: "ch8",
      sectionId: "self-vs-cross",
      num: 8,
      group: "Transformer Architecture",
      title: "Self-Attention vs. Cross-Attention",
      readTime: "7 min read",
      difficulty: "Intermediate",
      prevId: "e2e-calculator",
      nextId: "causal-masking",
      playgroundTarget: "self-vs-cross",
      playgroundLabel: "Open Cross-Attention Demo",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Every attention layer uses the same mathematical equation, yet Transformers distinguish between [[self-attention|self-attention]] and [[cross-attention|cross-attention]]. The entire distinction comes down to <em>which sequence supplies Queries</em> and <em>which sequence supplies Keys and Values</em>.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Tasks like machine translation, image captioning, or audio transcription involve <strong>two</strong> streams of data: a source input (e.g., an English sentence or image patches) and a generated target output (e.g., French words). The decoder needs a bridge to look up information from the encoder’s representation.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>In self-attention, a group of students discusses ideas among themselves—everyone asks questions and answers within the same room. In cross-attention, a translator writing a French sentence asks questions (<strong>Queries</strong>) while looking across an English reference page holding the <strong>Keys</strong> and <strong>Values</strong>.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>In self-attention, $Q = XW_Q$, $K = XW_K$, and $V = XW_V$ all derive from the same sequence $X \\in \\mathbb{R}^{n \\times d_{\\text{model}}}$. In cross-attention within an encoder-decoder Transformer, decoder states $Y \\in \\mathbb{R}^{m \\times d_{\\text{model}}}$ produce $Q = YW_Q$, while encoder outputs $X_{\\text{enc}} \\in \\mathbb{R}^{n \\times d_{\\text{model}}}$ supply $K = X_{\\text{enc}}W_K$ and $V = X_{\\text{enc}}W_V$.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$\\text{CrossAttn}(Y, X_{\\text{enc}}) = \\text{softmax}\\!\\left(\\frac{(YW_Q)(X_{\\text{enc}}W_K)^T}{\\sqrt{d_k}}\\right)(X_{\\text{enc}}W_V)$$</div>
          <p>Notice the attention matrix shape becomes $m \\times n$ (decoder length $\\times$ encoder length), and the output has length $m$ matching the decoder sequence.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>French Decoder → English Encoder</h4>
            <p>Decoder token <code>"chat"</code> produces a Query aligning strongly with Encoder Key <code>"cat"</code> (illustrative weight <code>0.84</code>), weakly with <code>"The"</code> (<code>0.10</code>) and <code>"sat"</code> (<code>0.06</code>). Cross-attention returns a weighted blend dominated by the encoder’s representation of <code>"cat"</code>.</p>
          </div>`
        },
        { letter: "G", title: "Interactive Experiment", html: `<p>Click each French decoder token in the Cross-Attention Playground to observe how attention weights shift across the English encoder tokens.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>Used in sequence-to-sequence models (T5, Whisper speech-to-text, original Transformer translation) and multimodal vision-language models where text Queries attend to image patch Keys/Values.</p>` },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn"><p><strong>Misconception:</strong> “Cross-attention replaces self-attention in decoders.” <strong>Reality:</strong> Decoders run causal self-attention on target tokens first, then cross-attention to encoder outputs.</p></div>`
        },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>Decoder-only LLMs (like GPT) omit cross-attention entirely to simplify scaling, feeding both context and prompt into one unified causal self-attention stream.</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>Self-attention: Q, K, V from one sequence.</li><li>Cross-attention: Q from decoder, K and V from encoder.</li><li>Attention matrix shape is $m \\times n$ when sequences differ in length.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Compare self-attention vs. cross-attention in the Challenges section.</p>` }
      ]
    },

    {
      id: "ch9",
      sectionId: "causal-masking",
      num: 9,
      group: "Transformer Architecture",
      title: "Causal Attention and Masking",
      readTime: "8 min read",
      difficulty: "Intermediate",
      prevId: "self-vs-cross",
      nextId: "multi-head",
      playgroundTarget: "causal-masking",
      playgroundLabel: "Open Causal & Padding Mask Lab",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Autoregressive language models generate text one token at a time from left to right. During parallel training on a complete sentence, how do we prevent token 1 from peeking ahead at token 2 or token 3? The answer is the [[causal-mask|causal mask]].</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>During training, we want to compute next-token predictions for every position in a sentence simultaneously rather than looping one token at a time. Without a mask, position 1 could simply read the answer at position 2 through attention, yielding 0% training loss and zero real learning.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Picture taking a fill-in-the-blank exam where all answers are printed further down the page. A causal mask places an opaque shield over every word to the right of your current pen position so you can only consult words already written.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>Before softmax, we add a mask matrix $M$ containing $0$ for allowed positions and $-\\infty$ (or a huge negative number like $-10^9$ in finite precision) for disallowed positions. There are two primary masks: a <strong>causal mask</strong> blocking future tokens ($j > i$), and a <strong>padding mask</strong> blocking dummy <code>&lt;PAD&gt;</code> tokens added to make batch sequences equal length. They can be combined element-wise so both future tokens and pad tokens receive $-\\infty$.</p>
          <p>By contrast, BERT-style bidirectional encoders allow tokens to attend across both past and future positions, subject only to their padding masks (or masked-token training objectives), rather than using causal masking.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(\\frac{QK^T}{\\sqrt{d_k}} + M\\right)V, \\quad M_{ij} = \\begin{cases} 0 & j \\le i \\\\ -\\infty & j > i \\end{cases}$$</div>
          <p>Because $e^{-\\infty} = 0$, softmax assigns exact weight $0$ to masked positions and redistributes $100\\%$ across allowed positions.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Row 1 &amp; Row 2 of Our 3-Token Matrix Under Causal Masking</h4>
            <p>Scaled Row 1: <code>[2.887, 1.155, 0.577]</code> → masked: <code>[2.887, -∞, -∞]</code> → softmax: <code>[1.000, 0.000, 0.000]</code>.<br>
            Scaled Row 2: <code>[1.155, 1.155, 0.577]</code> → masked: <code>[1.155, 1.155, -∞]</code> → softmax: <code>[0.500, 0.500, 0.000]</code>.</p>
          </div>`
        },
        { letter: "G", title: "Interactive Experiment", html: `<p>Toggle causal masking ON/OFF and customize individual cells in the <strong>Interactive Causal &amp; Padding Mask Editor</strong> in Playground Mode.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>Used in every causal decoder LLM (GPT, Llama, Claude, Gemma) during both pretraining and KV-cached decoding.</p>` },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn"><p><strong>Misconception:</strong> “We zero out weights <em>after</em> softmax.” <strong>Reality:</strong> Zeroing after softmax breaks the sum-to-1 invariant; masking <strong>must</strong> happen via $-\\infty$ <em>before</em> softmax.</p></div>`
        },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>Causal masking prevents a token from using right-side context that might help understanding tasks (e.g., classification or retrieval), which is why bidirectional encoders exist.</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>Causal masks set future positions ($j > i$) to $-\\infty$ before softmax.</li><li>Padding masks block unused batch padding tokens.</li><li>Bidirectional encoders (like BERT) omit causal masks so left and right context mix freely.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Answer the causal masking question in Chapter 10’s quiz block below.</p>` }
      ]
    },

    {
      id: "ch10",
      sectionId: "multi-head",
      num: 10,
      group: "Transformer Architecture",
      title: "Multi-Head Attention",
      readTime: "9 min read",
      difficulty: "Intermediate",
      prevId: "causal-masking",
      nextId: "chapter-11",
      playgroundTarget: "multi-head",
      playgroundLabel: "Open Multi-Head Simulator",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>One attention matrix averages all relationships into a single set of weights. [[multi-head-attention|Multi-head attention]] runs several smaller attention mechanisms in parallel—each with its own learned projections—so the model can attend to multiple subspaces at once.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>In a complex sentence, a token might simultaneously need information from an adjacent adjective, a distant subject noun, and a punctuation boundary. Averaging all three in one head blurs distinct signals together.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Imagine four specialists reading the same legal contract in parallel: one checks dates, one checks names, one checks financial clauses, and one checks cross-references. Afterward, they place their summaries side-by-side (<strong>concatenation</strong>) and write one unified briefing (<strong>output projection $W_O$</strong>).</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>With $h$ parallel [[attention-head|attention heads]], each head $i$ has its own projection matrices $W_{Q_i}, W_{K_i}, W_{V_i}$ mapping $d_{\\text{model}}$ down to $d_{\\text{head}}$. Under the conventional equal-split setup, $d_{\\text{model}} = h \\times d_{\\text{head}}$ (for example, $d_{\\text{model}} = 512$ split across $h = 8$ heads with $d_{\\text{head}} = 64$). That means multi-head attention has roughly the same total compute as one large full-width head, while gaining $h$ independent attention distributions! Finally, concatenating the $h$ outputs restores width $h \\cdot d_{\\text{head}} = d_{\\text{model}}$, and multiplying by $W_O$ mixes information across heads.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$\\text{head}_i = \\text{Attention}(QW_{Q_i}, KW_{K_i}, VW_{V_i}), \\quad \\text{MultiHead}(Q,K,V) = \\text{Concat}(\\text{head}_1, \\dots, \\text{head}_h)W_O$$</div>
          <p>Dimensions: each $\\text{head}_i \\in \\mathbb{R}^{n \\times d_{\\text{head}}}$, $\\text{Concat}(\\dots) \\in \\mathbb{R}^{n \\times (h\\cdot d_{\\text{head}})}$, and $W_O \\in \\mathbb{R}^{(h\\cdot d_{\\text{head}}) \\times d_{\\text{model}}}$.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Dimension Check for $n=3, d_{\\text{model}}=8, h=4$</h4>
            <p>Each head uses $d_{\\text{head}} = 8 / 4 = 2$, producing shape <code>(3 × 2)</code>. Concatenating 4 heads along columns yields <code>(3 × 8)</code>. Multiplying by $W_O$ of shape <code>(8 × 8)</code> produces the final output <code>(3 × 8)</code>.</p>
          </div>`
        },
        { letter: "G", title: "Interactive Experiment", html: `<p>Switch between Heads 1–4, click <strong>Compare All 4 Heads</strong>, or adjust head count $h$ in the Multi-Head Simulator below.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>GPT-3 (96 heads), Llama-3 8B (32 query heads), and Vision Transformers all rely on multi-head projections at every layer.</p>` },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn"><p><strong>Misconception:</strong> “Head 1 always learns grammar and Head 2 always learns semantics.” <strong>Reality:</strong> Roles like “Local” or “Grammar” in tutorials are illustrative examples; learned heads often mix overlapping or redundant patterns unless empirically analyzed.</p></div>`
        },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>More heads fragment $d_{\\text{head}}$ if $d_{\\text{model}}$ stays fixed, and storing separate $K_i, V_i$ caches for every head increases inference memory (leading to MQA/GQA in Chapter 15).</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>Multi-head attention computes $h$ independent attention subspaces in parallel.</li><li>Conventionally $d_{\\text{model}} = h \\times d_{\\text{head}}$.</li><li>Concatenation plus $W_O$ fuses all head outputs back to $d_{\\text{model}}$.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Answer the Multi-Head &amp; Masking knowledge check below.</p>` }
      ]
    },

    {
      id: "ch11",
      sectionId: "chapter-11",
      num: 11,
      group: "Transformer Architecture",
      title: "Positional Encoding & RoPE",
      readTime: "9 min read",
      difficulty: "Intermediate–Advanced",
      prevId: "multi-head",
      nextId: "chapter-12",
      playgroundTarget: "chapter-11",
      playgroundLabel: "Open Sinusoidal & RoPE Visualizer",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Without order information, self-attention treats a sentence like a shuffled bag of tokens: <em>“Dog bites man”</em> and <em>“Man bites dog”</em> have identical token embeddings and therefore identical unmasked dot products! [[positional-encoding|Positional encoding]] injects sequence order into the Transformer.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Unlike recurrent networks that step sequentially, self-attention processes all tokens in parallel and is inherently <strong>permutation-equivariant</strong> (permuting rows of $X$ simply permutes rows of $O$ without changing any pairwise score). Models need explicit positional signals to distinguish word order and distance.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Think of stamping every token with a multi-hand clock signature: fast-spinning hands track immediate neighbors (position 1 vs 2), while slow-spinning hands distinguish faraway chapters (position 50 vs 500). In [[rope|RoPE (Rotary Positional Embeddings)]], instead of stamping the clock onto the input once, we rotate the Query and Key needles directly by an angle proportional to their position!</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>Approaches fall into three families: (1) <strong>Absolute learned embeddings</strong> (a lookup table for positions $0 \dots L-1$); (2) <strong>Sinusoidal positional encoding</strong> (fixed sine/cosine waves added to token embeddings); and (3) <strong>Relative / Rotary encodings (RoPE)</strong>, which rotate 2D sub-planes of $Q$ and $K$ inside every attention layer. Because rotating vector $q$ by $m\\theta$ and $k$ by $n\\theta$ gives dot product depending only on $(m - n)\\theta$, RoPE naturally encodes relative token distance without modifying $V$.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$PE_{(pos, 2i)} = \\sin\\!\\left(\\frac{pos}{10000^{2i/d_{\\text{model}}}}\\right), \\qquad PE_{(pos, 2i+1)} = \\cos\\!\\left(\\frac{pos}{10000^{2i/d_{\\text{model}}}}\\right)$$</div>
          <p>Here $pos$ is the token index ($0, 1, 2, \\dots$), $i$ is the dimension-pair index ($0 \\le 2i < d_{\\text{model}}$), and $10000^{2i/d_{\\text{model}}}$ sets wavelengths ranging geometrically from $2\\pi$ up to $10000 \\cdot 2\\pi$.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Sinusoidal Encoding for $d_{\\text{model}}=4, i=0$</h4>
            <p>For $i=0$, $10000^0 = 1$, so dims 0 and 1 are simply $\\sin(pos)$ and $\\cos(pos)$:<br>
            • <code>pos = 0</code>: <code>[sin(0), cos(0)] = [0.000, 1.000]</code><br>
            • <code>pos = 1</code>: <code>[sin(1), cos(1)] = [0.841, 0.540]</code><br>
            • <code>pos = 2</code>: <code>[sin(2), cos(2)] = [0.909, -0.416]</code></p>
          </div>`
        },
        { letter: "G", title: "Interactive Experiment", html: `<p>Use the Sinusoidal &amp; RoPE Simulator below to scrub token position <code>pos</code>, adjust $d_{\\text{model}}$, and watch wave values and RoPE angle differences update live.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>Original Transformers and sinusoidal ViTs use additive $PE$; modern open-weight LLMs (Llama, Mistral, Qwen, Gemma) predominantly use RoPE.</p>` },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn"><p><strong>Misconception:</strong> “RoPE is added to $X$ just like sinusoidal encoding.” <strong>Reality:</strong> RoPE multiplies $Q$ and $K$ by position-dependent rotation matrices inside attention, leaving $V$ unrotated.</p></div>`
        },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>Models trained with a fixed maximum position window often degrade when tested at longer contexts unless frequency-base scaling (e.g., NTK/YaRN RoPE scaling) is applied.</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>Pure self-attention ignores token order without positional signals.</li><li>Sinusoidal encodings add multi-frequency sine/cosine waves to $X$.</li><li>RoPE rotates $Q$ and $K$ so dot products depend on relative distance $(m - n)$.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Test your positional encoding knowledge in the quiz below.</p>` }
      ]
    },

    {
      id: "ch12",
      sectionId: "chapter-12",
      num: 12,
      group: "Transformer Architecture",
      title: "Residual Connections, Layer Normalization, and Feed-Forward Networks",
      readTime: "8 min read",
      difficulty: "Intermediate",
      prevId: "chapter-11",
      nextId: "chapter-13",
      playgroundTarget: "chapter-12",
      playgroundLabel: "Explore the Transformer Block",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Self-attention is only half of a Transformer layer! A complete encoder or decoder block pairs multi-head attention with [[residual-connection|residual connections]], [[layer-normalization|layer normalization]], and a position-wise [[feed-forward-network|feed-forward network (FFN)]].</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Stacking dozens of attention layers alone creates two issues: (1) attention is a linear weighted average of Values, lacking nonlinear feature transformations; and (2) deep stacks suffer from vanishing gradients and shifting activation scales without residual highways and normalization.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>If attention is the team meeting where tokens swap notes across positions, the <strong>Feed-Forward Network</strong> is each token going back to its own desk to digest those notes privately using nonlinear thinking. Meanwhile, <strong>Residual Connections</strong> keep a clean copy of the original document alongside the edits, and <strong>Layer Normalization</strong> keeps volume levels steady.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>A standard block runs: <code>Input → Multi-Head Attention → Residual + LayerNorm → Feed-Forward Network → Residual + LayerNorm → Output</code>. Modern LLMs commonly use <strong>Pre-Norm</strong> (applying LayerNorm or RMSNorm <em>before</em> attention and FFN) for smoother gradient flow in very deep networks, whereas the original 2017 Transformer used <strong>Post-Norm</strong> (normalizing <em>after</em> the residual addition). Inside the FFN, two linear layers expand width (typically $4\\times d_{\\text{model}}$) around an activation like GELU or SwiGLU. Decoders insert a cross-attention sub-layer between causal self-attention and the FFN when paired with an encoder.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$h = x + \\text{MHA}(\\text{LN}(x)), \\qquad y = h + \\text{FFN}(\\text{LN}(h))$$</div>
          <p>where $\\text{FFN}(z) = W_2\\,\\sigma(W_1 z + b_1) + b_2$ operates independently on each token row.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Residual Addition &amp; LayerNorm Step</h4>
            <p>If input token vector $x = [1.0, 2.0, 3.0]$ and attention update is $\\Delta = [0.5, -0.5, 0.0]$, the residual stream becomes $x + \\Delta = [1.5, 1.5, 3.0]$ (preserving the original signal directly). LayerNorm subtracts mean $2.0$ and divides by standard deviation $\\approx 0.707$, yielding normalized values $[-0.71, -0.71, 1.41]$ before learned scale/shift parameters.</p>
          </div>`
        },
        { letter: "G", title: "Interactive Experiment", html: `<p>Toggle Pre-Norm vs. Post-Norm and inspect every Transformer block stage interactively below.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>Actually, roughly two-thirds of parameters in a standard Transformer sit inside the Feed-Forward / MLP layers rather than the attention projections!</p>` },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn"><p><strong>Misconception:</strong> “Attention alone is the Transformer.” <strong>Reality:</strong> Without residual skips, normalization, and nonlinear FFNs, deep attention stacks cannot train stably or compute rich token-wise transformations.</p></div>`
        },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>Wide FFN expansion ($4\\times$ or SwiGLU $8/3\\times$) consumes most model FLOPs and parameter memory, motivating Mixture-of-Experts (MoE) sparse FFNs in ultra-large models.</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>Attention mixes across tokens; FFNs transform each token independently with nonlinear activations.</li><li>Residual connections ($x + f(x)$) preserve gradient highways.</li><li>Pre-Norm vs. Post-Norm varies across architectures.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Complete the Transformer block quiz below.</p>` }
      ]
    },

    {
      id: "ch13",
      sectionId: "chapter-13",
      num: 13,
      group: "Efficient Attention",
      title: "Attention Complexity & Quadratic Scaling",
      readTime: "7 min read",
      difficulty: "Intermediate–Advanced",
      prevId: "chapter-12",
      nextId: "chapter-14",
      playgroundTarget: "chapter-13",
      playgroundLabel: "Open Complexity Explorer",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Why do long prompts become dramatically slower and more memory-hungry in standard Transformers? Because dense attention compares every token against every other token, leading to quadratic $O(n^2)$ scaling with [[context-window|sequence length]] $n$.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Understanding complexity separates toy 10-token examples from real 128k-token engineering. When sequence length grows $10\\times$, dense attention matrices grow $100\\times$.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>If 10 people at a party shake hands with everyone else, there are $10 \\times 10 = 100$ entries in the handshake table. Invite 1,000 people and that table balloons to $1,000,000$ entries!</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>For $n$ tokens, $h$ heads, and per-head dimension $d_k$: computing $QK^T$ takes roughly $O(h \\cdot n^2 d_k)$ multiply-adds (and $O(n^2 d_k)$ per head), while $AV$ takes $O(h \\cdot n^2 d_v)$. In addition, projecting $Q, K, V$ and $W_O$ costs $O(n d_{\\text{model}}^2)$. At short $n$, linear projections dominate; once $n$ exceeds $d_{\\text{model}}$, the $n^2$ score matrix dominates both time and memory.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$\\text{Score Matrix Entries} = h \\cdot n^2, \\qquad \\text{Score Compute} \\approx O(h \\cdot n^2 d_k) = O(n^2 d_{\\text{model}})$$</div>
          <p>Illustrative memory for materialized score matrices in FP16 (2 bytes/value) or FP32 (4 bytes/value) equals $h \\times n^2 \\times \\text{bytes\_per\_element}$ per layer.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Comparing $n = 1{,}024$ vs. $n = 8{,}192$ ($h = 32$, FP16 = 2 bytes)</h4>
            <p>• At $n = 1{,}024$: $32 \\times 1{,}024^2 \\times 2\\text{ B} \\approx 67.1\\text{ MB}$ per layer.<br>
            • At $n = 8{,}192$ ($8\\times$ longer): $32 \\times 8{,}192^2 \\times 2\\text{ B} \\approx 4{,}295\\text{ MB}$ ($\\mathbf{64\\times}$ larger!).</p>
          </div>`
        },
        { letter: "G", title: "Interactive Experiment", html: `<p>Adjust sequence length $n$, head count $h$, and precision (FP16/FP32) in the Complexity Explorer below.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>This quadratic bottleneck directly motivated FlashAttention (Chapter 16), KV caching (Chapter 14), MQA/GQA (Chapter 15), and sliding-window/sparse attention variants.</p>` },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn"><p><strong>Misconception:</strong> “Attention is always $O(n^2)$ slower than FFNs.” <strong>Reality:</strong> For short prompts ($n \\ll d_{\\text{model}}$), projections and FFN matrix multiplies actually dominate total FLOPs.</p></div>`
        },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>Exact dense attention cannot escape $O(n^2)$ compute, though FlashAttention reduces its memory footprint from $O(n^2)$ down to $O(n)$.</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>Pairwise score matrices contain $n^2$ entries per head.</li><li>Score computation scales as $O(n^2 d_k)$ per head, alongside $O(n d_{\\text{model}}^2)$ projections.</li><li>Long contexts make explicit $n \\times n$ materialization prohibitive.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Test complexity scaling in the quiz below.</p>` }
      ]
    },

    {
      id: "ch14",
      sectionId: "chapter-14",
      num: 14,
      group: "Efficient Attention",
      title: "KV Cache",
      readTime: "8 min read",
      difficulty: "Intermediate–Advanced",
      prevId: "chapter-13",
      nextId: "chapter-15",
      playgroundTarget: "chapter-14",
      playgroundLabel: "Open KV Cache Simulator",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>During autoregressive text generation, an LLM produces one new token per step. Without a [[kv-cache|KV cache]], generating a 1,000-token reply would recompute Keys and Values for all previous tokens 1,000 separate times!</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Because causal masking guarantees earlier tokens cannot attend to future tokens, the Key and Value vectors for tokens $1 \\dots t-1$ never change when token $t$ arrives. Recomputing them from scratch wastes massive compute.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Imagine writing a long book where each new sentence checks past chapters. Instead of re-reading and re-indexing Chapters 1–9 from scratch for every single new word, you keep a sticky-note index (Keys) and summary cards (Values) already filed on your desk and only create a new Query for the latest word.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>At decoding step $t$, the model computes only $q_t, k_t, v_t$ for the single new token. It appends $k_t$ and $v_t$ to the stored $K_{\\text{cache}}$ and $V_{\\text{cache}}$ tensors of shape $(t \\times d_k)$ and $(t \\times d_v)$, then computes attention for just that 1 Query against all $t$ cached Keys and Values—turning step-$t$ work from $O(t^2)$ down to $O(t)$!</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$K_{1:t} = \\text{Concat}(K_{\\text{cache}}, k_t), \\quad V_{1:t} = \\text{Concat}(V_{\\text{cache}}, v_t), \\quad o_t = \\text{softmax}\\!\\left(\\frac{q_t K_{1:t}^T}{\\sqrt{d_k}}\\right)V_{1:t}$$</div>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Step-by-Step Token Generation</h4>
            <p>Generating 5 tokens sequentially: without cache, total K/V projections = $1+2+3+4+5 = 15$. With KV cache, total K/V projections = $1+1+1+1+1 = 5$ (saving 67% even on 5 tokens, and >99% on 1,000 tokens!).</p>
          </div>`
        },
        { letter: "G", title: "Interactive Experiment", html: `<p>Step through token-by-token generation in the KV Cache Simulator below to watch cached Keys/Values grow while only one Query is computed per step.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>Every production LLM inference engine (vLLM, TensorRT-LLM, llama.cpp) relies on KV caching, often using paged memory allocation (PagedAttention) to avoid fragmentation.</p>` },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn"><p><strong>Misconception:</strong> “We also cache Queries $Q$.” <strong>Reality:</strong> Only Keys and Values of past tokens are needed by future tokens; past Queries are never queried again.</p></div>`
        },
        {
          letter: "J",
          title: "Limitations & Trade-Offs",
          html: `<p>KV caching trades <strong>compute for GPU memory</strong>: cache size grows linearly with sequence length, batch size, layer count, and KV head count—becoming the main bottleneck during long-context serving.</p>`
        },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>Past Keys and Values stay invariant under causal attention and can be reused.</li><li>Only the newest token computes $q_t, k_t, v_t$.</li><li>KV cache grows linearly with context length, motivating MQA and GQA.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Test KV caching below.</p>` }
      ]
    },

    {
      id: "ch15",
      sectionId: "chapter-15",
      num: 15,
      group: "Efficient Attention",
      title: "Multi-Query Attention (MQA) & Grouped-Query Attention (GQA)",
      readTime: "8 min read",
      difficulty: "Advanced",
      prevId: "chapter-14",
      nextId: "chapter-16",
      playgroundTarget: "chapter-15",
      playgroundLabel: "Open MQA / GQA Head Mapper",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>When serving large language models to many concurrent users, reading the huge KV cache from GPU memory dominates latency. [[mqa|Multi-Query Attention (MQA)]] and [[gqa|Grouped-Query Attention (GQA)]] are architectural designs that shrink KV cache size by sharing Key and Value heads across Query heads.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>In standard Multi-Head Attention (MHA), 32 Query heads require 32 separate Key heads and 32 separate Value heads in the KV cache. Fetching all 32 KV heads for every single generated token saturates GPU memory bandwidth.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Suppose 8 analysts (<strong>Query heads</strong>) need to check reference binders (<strong>Key/Value heads</strong>). In MHA, every analyst gets their own private binder set (8 binders). In MQA, all 8 share 1 master binder set. In GQA, analysts form 2 teams of 4, and each team shares 1 binder set—getting nearly the quality of MHA at a fraction of the shelf space.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>Let $h_q$ be the number of Query heads and $h_{kv}$ be the number of Key/Value heads:<br>
          • <strong>MHA:</strong> $h_{kv} = h_q$ (1:1 ratio)<br>
          • <strong>MQA:</strong> $h_{kv} = 1$ (all Query heads share one K and one V head)<br>
          • <strong>GQA:</strong> $1 < h_{kv} < h_q$ where $h_q$ is divisible by $h_{kv}$ (each group of $h_q / h_{kv}$ Query heads shares one K/V head).</p>
          <p>Crucially, MQA and GQA are architectural choices trained into the model weights—not merely post-hoc visualization tricks.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$\\text{KV Cache Memory Factor} = \\frac{h_{kv}}{h_q}$$</div>
          <p>With $h_q = 32$ and $h_{kv} = 8$ (GQA-4), KV cache size and KV memory bandwidth drop by $4\\times$ ($75\\%$ reduction).</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Head Grouping for $h_q = 8$ Query Heads</h4>
            <p>• <strong>MHA ($h_{kv}=8$):</strong> 8 KV heads → <code>100%</code> KV cache.<br>
            • <strong>GQA ($h_{kv}=2$):</strong> Query heads 1–4 share KV₁, 5–8 share KV₂ → <code>25%</code> KV cache.<br>
            • <strong>MQA ($h_{kv}=1$):</strong> All 8 Query heads share KV₁ → <code>12.5%</code> KV cache.</p>
          </div>`
        },
        { letter: "G", title: "Interactive Experiment", html: `<p>Adjust $h_q$ and $h_{kv}$ sliders in the MQA/GQA Head Mapper below to inspect group wiring and KV cache savings live.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>GQA is standard across Llama-2 70B, Llama-3, Mistral, Gemma, and Qwen models because it matches MHA quality closely while enabling much longer contexts and larger batch sizes.</p>` },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn"><p><strong>Misconception:</strong> “GQA reduces the number of Query heads too.” <strong>Reality:</strong> All $h_q$ Query heads remain distinct; only Key and Value heads are shared.</p></div>`
        },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>Extreme sharing (MQA, $h_{kv}=1$) can slightly degrade model quality compared to MHA; GQA sits in the sweet spot between MQA speed and MHA expressiveness.</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>MHA uses $h_{kv}=h_q$; MQA uses $h_{kv}=1$; GQA uses $1 < h_{kv} < h_q$.</li><li>KV cache memory shrinks proportionally to $h_{kv}/h_q$.</li><li>MQA/GQA are architectural designs for faster, leaner inference.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Complete the MQA/GQA quiz below.</p>` }
      ]
    },

    {
      id: "ch16",
      sectionId: "chapter-16",
      num: 16,
      group: "Efficient Attention",
      title: "FlashAttention",
      readTime: "8 min read",
      difficulty: "Advanced",
      prevId: "chapter-15",
      nextId: "chapter-17",
      playgroundTarget: "chapter-16",
      playgroundLabel: "Open FlashAttention Tiling Visualizer",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>[[flash-attention|FlashAttention]] revolutionized long-context Transformers not by approximating attention, but by making <strong>exact dense attention</strong> drastically faster and far more memory-efficient through GPU memory-hierarchy awareness.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Even though $QK^T$ and $AV$ look fast in FLOPs, standard implementations write the entire $n \\times n$ score matrix and softmax matrix out to slow GPU main memory (HBM) and read them back repeatedly. On modern GPUs, moving bytes between HBM and fast on-chip SRAM often takes longer than doing the math itself!</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Imagine baking cookies when your pantry (<strong>HBM</strong>) is down the hall and your small kitchen counter (<strong>SRAM</strong>) is right next to the oven. Standard attention carries every single ingredient back and forth down the hall three times. FlashAttention brings small batches (<strong>tiles</strong>) onto the kitchen counter, finishes each tile’s softmax update right there using running totals, and never stores the giant intermediate spreadsheet in the pantry.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>FlashAttention splits $Q$, $K$, and $V$ into small blocks (tiles) that fit inside fast on-chip GPU SRAM. To compute exact softmax without knowing the full row’s $\\max$ and sum upfront, it uses <strong>online softmax</strong>: keeping a running maximum $m(x)$ and running normalization factor $\\ell(x)$ per row, and rescaling partial outputs whenever a new tile reveals a larger maximum. As a result, the full $n \\times n$ matrix is never written to HBM—reducing HBM memory from $O(n^2)$ down to $O(n)$ while computing mathematically exact attention (up to floating-point rounding differences).</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$m_{\\text{new}} = \\max(m_{\\text{old}}, m_{\\text{tile}}), \\quad \\ell_{\\text{new}} = e^{m_{\\text{old}}-m_{\\text{new}}}\\ell_{\\text{old}} + e^{m_{\\text{tile}}-m_{\\text{new}}}\\ell_{\\text{tile}}$$</div>
          <p>Online rescaling guarantees every tile’s partial output $O_{\\text{tile}}$ merges cleanly into the exact final weighted sum.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>HBM Memory Traffic Savings (Conceptual)</h4>
            <p>For $n = 4{,}096$ tokens, a single head’s materialized $n \\times n$ matrix holds $16.7$ million floats. Standard attention writes and reads $QK^T$ and $A$ in HBM; FlashAttention keeps only small $128 \\times 128$ tiles in SRAM and writes only the $(4096 \\times d_v)$ output to HBM.</p>
          </div>`
        },
        { letter: "G", title: "Interactive Experiment", html: `<p>Step through tiled SRAM computation in the conceptual FlashAttention Tiling Visualizer below (note: this browser simulation illustrates tile scheduling conceptually and does not measure real GPU hardware performance).</p>` },
        { letter: "H", title: "Practical Application", html: `<p>FlashAttention-2 and FlashAttention-3 power nearly all modern LLM training and long-context inference frameworks.</p>` },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn"><p><strong>Misconception:</strong> “FlashAttention is an approximate sparse attention method.” <strong>Reality:</strong> It computes <strong>exact</strong> dense scaled dot-product attention (within normal floating-point precision), unlike sparse or low-rank approximations.</p></div>`
        },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>FLOP count remains $O(n^2 d_k)$ (in fact, recomputing tiles during backward pass does slightly more FLOPs to save massive HBM traffic), and custom GPU kernels are required.</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>FlashAttention is IO-aware: it minimizes slow HBM reads/writes by tiling inside fast SRAM.</li><li>Online softmax lets tiles combine into exact dense attention without storing the $n \\times n$ matrix.</li><li>Attention memory drops from $O(n^2)$ to $O(n)$.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Test your FlashAttention understanding below.</p>` }
      ]
    },

    {
      id: "ch17",
      sectionId: "chapter-17",
      num: 17,
      group: "Advanced Exploration",
      title: "Limitations of Attention",
      readTime: "7 min read",
      difficulty: "All Levels",
      prevId: "chapter-16",
      nextId: "chapter-18",
      playgroundTarget: "what-if-lab",
      playgroundLabel: "Explore What-If Edge Cases",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Attention made modern AI possible, yet it is not magic. Knowing what attention <em>cannot</em> do—and what its visualizations do <em>not</em> prove—is essential for critical thinking in machine learning.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Popular blog posts often treat attention heatmaps like X-rays of a model’s mind. Research has repeatedly shown that this interpretation is far too simplistic.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Suppose a detective checks ten witnesses in a room. Knowing how long the detective looked at Witness #3 does not prove Witness #3 caused the final verdict—maybe Witness #3 simply repeated something already known, or the final decision happened later in private reasoning.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation & Key Limitations",
          html: `<div class="chapter-callout callout-green"><strong>Core Principle:</strong> “Attention weights show how information is weighted during a computation. They do not automatically provide a complete explanation of why the model made a prediction.”</div>
          <ul class="takeaways-list" style="margin-top:10px;">
            <li><strong>Attention ≠ Causal Explanation:</strong> Downstream FFN layers, residual bypasses, and Value vector norms ($\|\\alpha_{ij} v_j\\|$ vs $\\alpha_{ij}$ alone) can override or ignore high-weight tokens. Multiple different attention maps can even yield nearly identical outputs.</li>
            <li><strong>Quadratic Scaling:</strong> Exact all-to-all attention remains $O(n^2)$ compute, capping practical [[context-window|context windows]].</li>
            <li><strong>Information Bottlenecks &amp; Dilution:</strong> Across huge sequences, softmax normalization forces weights to compete, sometimes diluting key needles inside massive haystacks (“lost in the middle”).</li>
            <li><strong>Position Extrapolation Limits:</strong> Sequences much longer than training length can suffer degraded attention distributions.</li>
          </ul>`
        },
        { letter: "E", title: "Mathematical Perspective", html: `<p>Because output $o_i = \\sum_j \\alpha_{ij} v_j$, if $v_j \\approx \\mathbf{0}$ then even $\\alpha_{ij} = 0.95$ contributes almost nothing! Conversely, a tiny $\\alpha_{ij}$ paired with a huge $\\|v_j\\|$ can strongly influence $o_i$.</p>` },
        { letter: "F", title: "Worked Illustration", html: `<div class="chapter-worked-box"><p>Test Experiment #7 in the What-If Lab: set $V_2 = [0, 0, 0]$ while keeping $\\alpha_2 = 0.90$. Despite 90% “attention”, token 2 contributes <code>[0, 0, 0]</code> to the final vector!</p></div>` },
        { letter: "G", title: "Interactive Experiment", html: `<p>Try What-If Experiments #7 and #8 to observe zero-Value dilution and quadratic scaling firsthand.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>Rigorous interpretability uses gradient attribution, activation patching, and sparse autoencoders rather than inspecting raw attention maps alone.</p>` },
        { letter: "I", title: "Common Misconceptions", html: `<p>Never treat a single layer’s attention heatmap as proof of model reasoning or fairness.</p>` },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>Hybrid architectures (combining attention with state-space/recurrent layers or sliding windows) are active research areas to overcome quadratic limits.</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>Attention weights reflect computation routing, not rigorous causal interpretability.</li><li>Value norms, residual streams, and FFNs all shape final predictions.</li><li>Quadratic compute and finite context windows remain core bottlenecks.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Challenge your critical intuition in the Challenges section.</p>` }
      ]
    },

    {
      id: "ch18",
      sectionId: "chapter-18",
      num: 18,
      group: "Advanced Exploration",
      title: "Where Attention Is Used",
      readTime: "7 min read",
      difficulty: "All Levels",
      prevId: "chapter-17",
      nextId: "what-if-lab",
      playgroundTarget: "architecture-explorer",
      playgroundLabel: "Open Transformer Architecture Explorer",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Although attention was popularized for machine translation and text chatbots, the same mathematical mechanism operates on images, audio, molecules, and multi-sensory streams whenever inputs can be tokenized into sequences of vectors.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Different modalities (pixels, sound frames, protein residues) have very different grid layouts, yet converting any domain into token vectors allows one unified attention engine to model long-range relationships across the entire input.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Once you turn a photo into 16×16 puzzle-piece patches or an audio clip into 20-millisecond slices, self-attention works on those slices in exactly the same way it works on words.</p>`
        },
        {
          letter: "D",
          title: "Domain Applications & Differences from Text",
          html: `<ul class="takeaways-list">
            <li><strong>Language Modeling (GPT, Llama):</strong> Causal self-attention over subword tokens predicting the next token.</li>
            <li><strong>Machine Translation:</strong> Encoder bidirectional self-attention + decoder causal self-attention + cross-attention.</li>
            <li><strong>Document Understanding:</strong> Long-context attention combining text tokens with 2D layout bounding-box positions.</li>
            <li><strong>Image Transformers (ViT):</strong> Splits images into fixed patches (e.g., 16×16 pixels) with 2D positional embeddings and <em>bidirectional</em> (unmasked) self-attention.</li>
            <li><strong>Vision-Language Models (VLMs):</strong> Projects image patch embeddings into the same space as text tokens or connects them via cross-attention.</li>
            <li><strong>Speech Processing (Whisper):</strong> Spectrogram audio frames compressed by convolutions, followed by encoder self-attention and decoder cross-attention.</li>
            <li><strong>Scientific ML (e.g., AlphaFold / protein models):</strong> Attention over amino-acid sequences and pairwise residue graphs without causal masking, capturing 3D spatial contacts.</li>
          </ul>`
        },
        { letter: "E", title: "Mathematical Unification", html: `<p>Across all these domains, the core kernel remains identical: $\\text{Attention}(Q,K,V) = \\text{softmax}(QK^T/\\sqrt{d_k} + M)V$, changing only how tokens are created, how positional signals are encoded (1D, 2D, or graph-based), and which mask $M$ is applied.</p>` },
        { letter: "F", title: "Worked Comparison", html: `<div class="chapter-worked-box"><p>A 224×224 image split into 16×16 patches becomes $(224/16)^2 = 196$ visual tokens (plus 1 class token = 197 tokens), producing a $197 \\times 197$ unmasked attention matrix.</p></div>` },
        { letter: "G", title: "Interactive Experiment", html: `<p>Inspect how Encoder and Decoder blocks connect across modalities in the Architecture Explorer below.</p>` },
        { letter: "H", title: "Practical Application", html: `<p>Unified multimodal Transformers now process text, images, audio, and video natively inside one attention backbone.</p>` },
        { letter: "I", title: "Common Misconceptions", html: `<p>Not all attention models use causal masks—vision, protein, and encoder models routinely attend bidirectionally across the entire input.</p>` },
        { letter: "J", title: "Limitations & Trade-Offs", html: `<p>High-resolution images and video generate thousands of patch tokens quickly, amplifying $O(n^2)$ cost unless patches are pooled or windowed.</p>` },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list"><li>Any data convertible to token vectors can use attention.</li><li>Modalities differ primarily in tokenization, positional encoding, and masking.</li><li>Self-attention and cross-attention form a universal building block across modern AI.</li></ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Head down to the What-If Lab, Architecture Explorer, and Challenges to put everything together!</p>` }
      ]
    }
  ];

  /* ========================================================================
     CHAPTER READER RENDERER & INLINE GLOSSARY TOKENIZER
     ======================================================================== */

  function linkifyGlossaryTags(html) {
    return html.replace(/\[\[([a-z0-9-]+)\|([^\]]+)\]\]/gi, (_, termId, label) => {
      return `<button type="button" class="glossary-term-btn" data-open-glossary="${termId}" title="Click for definition of ${label}">${label}</button>`;
    });
  }

  function renderAllChapters() {
    const allChapters = [
      ...(window.ATTENTIO_CHAPTERS_PART1 || []),
      ...CHAPTERS_PART2,
    ];
    window.ATTENTIO_ALL_CHAPTERS = allChapters;

    let bookmarks = new Set();
    let notes = {};
    try {
      bookmarks = new Set(JSON.parse(localStorage.getItem("attentio-bookmarks") || "[]"));
      notes = JSON.parse(localStorage.getItem("attentio-notes") || "{}");
    } catch (e) {
      // ignore storage errors
    }

    allChapters.forEach((ch) => {
      const container = document.querySelector(`.chapter-reader[data-chapter="${ch.id}"]`);
      if (!container) return;

      const isBookmarked = bookmarks.has(ch.sectionId);
      const savedNote = notes[ch.sectionId] || "";

      const tocHtml = ch.blocks
        .map(
          (b) =>
            `<li><a href="#${ch.id}-blk-${b.letter}">${b.letter}. ${b.title}</a></li>`
        )
        .join("");

      const blocksHtml = ch.blocks
        .map(
          (b) => `
        <article class="chapter-block" id="${ch.id}-blk-${b.letter}">
          <h3><span class="block-letter">${b.letter}</span> ${b.title}</h3>
          ${linkifyGlossaryTags(b.html)}
        </article>`
        )
        .join("");

      container.innerHTML = `
        <div class="chapter-meta-bar">
          <div class="chapter-badges">
            <span class="pill pill-cyan">Chapter ${ch.num}</span>
            <span class="pill pill-purple">${ch.difficulty}</span>
            <span class="pill pill-green">${ch.readTime}</span>
          </div>
          <div class="chapter-actions">
            <button type="button" class="bookmark-btn ${isBookmarked ? "is-bookmarked" : ""}" data-bookmark-section="${ch.sectionId}" aria-pressed="${isBookmarked}">
              <span>${isBookmarked ? "★ Bookmarked" : "☆ Bookmark"}</span>
            </button>
            ${
              ch.playgroundTarget
                ? `<button type="button" class="btn btn-primary btn-sm" data-open-playground="${ch.playgroundTarget}">
                    ${ch.playgroundLabel || "Try in Playground"} →
                   </button>`
                : ""
            }
          </div>
        </div>

        <details class="chapter-toc-details">
          <summary>Chapter ${ch.num} Table of Contents (12 Sections: A–L)</summary>
          <ol class="chapter-toc-list">${tocHtml}</ol>
        </details>

        <div class="chapter-prose">${blocksHtml}</div>

        <div class="chapter-notes-box">
          <label for="note-input-${ch.sectionId}"><strong>Personal Study Notes (Saved Locally):</strong></label>
          <textarea id="note-input-${ch.sectionId}" data-chapter-note="${ch.sectionId}" placeholder="Write key insights, questions, or reminders for Chapter ${ch.num}…">${savedNote.replace(/</g, "&lt;")}</textarea>
        </div>

        <div class="chapter-nav-footer">
          ${
            ch.prevId
              ? `<a href="#${ch.prevId}" class="btn btn-outline btn-sm">← Previous Chapter</a>`
              : `<span></span>`
          }
          ${
            ch.nextId
              ? `<a href="#${ch.nextId}" class="btn btn-secondary btn-sm">Next Chapter →</a>`
              : `<span></span>`
          }
        </div>
      `;
    });

    if (window.Attentio?.helpers?.typesetMath) {
      window.Attentio.helpers.typesetMath(document.body);
    }
  }

  window.ATTENTIO_CHAPTERS_PART2 = CHAPTERS_PART2;
  window.renderAttentioChapters = renderAllChapters;

  document.addEventListener("DOMContentLoaded", renderAllChapters);
})();
