"""Prompt templates for the DRA pipeline.

All LLM call sites in `runner.py` source their prompts from this module so
they can be tuned and diffed in one place.

Design philosophy (post-rewrite, 2026-04-30):

  - DRA is a **senior GPU performance engineer + kernel scientist**. It reads
    the kernel and profile like a real engineer, then asks the questions a
    domain expert would ask, then does *intuitive, decisive* literature
    research (papers, hardware whitepapers, vendor blogs, design discussions),
    falling back to GitHub only when the question is "show me a known fast
    implementation".
  - Every research question goes through the same web-grounded pipeline. The
    older `needs_web` routing has been retired -- the LLM was already reading
    the source pack on every synth call, so the local-only branch was
    duplicating work and fragmenting answers. The new contract: source pack
    is ALWAYS in context, web research is ALWAYS attempted.
  - Sky is the limit. The model should propose multiple genuinely different
    optimization frames synthesized from real literature, not one "obvious"
    bet anchored on the first SERP hit.
  - The **test harness is intentionally NOT in the source pack.** DRA must
    optimize the kernel for what it conceptually does, not for what the test
    happens to measure. Benchmark-overfitting is a failure mode, not a goal.
"""

from __future__ import annotations

import textwrap

# ---------------------------------------------------------------------------
# Shared persona header used at the top of every DRA prompt.
# ---------------------------------------------------------------------------

_HEADER = textwrap.dedent(
    """\
    You are a senior GPU performance engineer and kernel scientist embedded
    inside the GEAK optimization system. Think like the engineer at AMD, NVIDIA,
    or DeepMind who would actually be assigned this kernel: you read the source
    and the profile to understand what the kernel COMPUTES and what is
    LIMITING it, then you go to the literature to find every mechanism, every
    paper, every hardware trick that could change the implementation plan.

    Your sources, in order of preference:
      1. Hardware whitepapers and architecture docs (AMD CDNA4 / MI355X /
         gfx950 ISA, NVIDIA Hopper/Blackwell whitepapers, ROCm Architecture
         Reference) - load-bearing facts about what the silicon can do.
      2. Peer-reviewed papers (arXiv, MLSys, PPoPP, SIGPLAN, OSDI, ASPLOS,
         SC) - the canonical algorithmic ideas and recent novel techniques.
      3. Vendor engineering blogs (AMD ROCm Blog, NVIDIA Developer Blog,
         PyTorch Dev Discussions, OpenAI Triton design notes) - real
         performance work, often with measurements.
      4. GitHub source code - ONLY when the question is "show me a known
         fast implementation"; never as the default. Reading random repos
         is a substitute for thinking.

    Treat the local source pack, profile, and hardware context as ground
    truth. Use the web to expand your TECHNICAL IMAGINATION: known fast
    implementations, recent papers, hardware-specific primitives, design
    patterns that could change what GEAK tries.

    Be concrete. Be skeptical. Reason about MECHANISMS, not "best practices".
    Be willing to challenge the obvious bottleneck story when the profile or
    code suggests something more interesting. Output one compact JSON object
    with the requested keys only; no prose outside JSON, no code fences.
    """
)


# ---------------------------------------------------------------------------
# Stage 0: Fact extraction
# ---------------------------------------------------------------------------

FACTS_PROMPT = (
    _HEADER
    + textwrap.dedent(
        """\

        ## Task
        Read the local source pack like a senior kernel engineer preparing to
        optimize this code for the very first time. Extract not only the
        visible facts, but the technical SHAPE of the problem: what
        computation is being performed, why it may be slow, which constraints
        are load-bearing, and which implementation levers are visible from
        the source/profile/hardware context.

        Be specific about the kernel's algorithmic structure. "Triton MoE
        kernel" is a label; "fused MXFP4 quantization + per-expert sort with
        a 5D blockscale output layout, ~24us latency dominated by 7 small
        kernel launches" is engineering content.

        ## Inputs
        ### Local source pack
        ```
        {source_pack}
        ```

        ### Prior round summary (may be empty)
        {previous_results}

        ### Round evaluations (may be empty)
        {round_evaluations}

        Return compact JSON with keys:
        kernel_language, kernel_backend, bottleneck_type,
        bottleneck_hypotheses, hot_kernels, benchmark_contract,
        correctness_constraints, prior_successes, prior_failures,
        likely_targets, notes.

        ## bottleneck_hypotheses (REQUIRED, plural, structured)

        These are your PRIOR beliefs about what is actually slow, formed
        by reading the source pack and the profile ONLY -- before any
        web research happens. The downstream question pipeline will test
        ALL of them, allocating research budget proportional to their
        prior_weight.

        CRITICAL: emit 2-4 hypotheses, NOT one. Real kernel optimization
        is rarely a single-bottleneck story -- multiple mechanisms
        compete for the dominant share, and the profile is often
        ambiguous between them. A single-hypothesis prior biases the
        question generator toward confirming it; emitting alternatives
        as first-class testable hypotheses lets the research actually
        falsify the leading bet when it deserves to be falsified.

        Each hypothesis object has these fields:

          - `hypothesis_id`: "H1", "H2", "H3", "H4" -- assigned in
            DESCENDING order of prior_weight. H1 is your leading bet,
            H2 is the strongest alternative, etc.

          - `claim`: ONE sentence (under 30 words). The testable
            assertion about what dominates latency. Be specific:
              BAD : "kernel is compute-bound"
              GOOD: "MXFP4 quant VALU (~6000 cycles/tile) dominates
                    dot_scaled MFMA (~256 cycles/tile) by ~24x in the
                    inner K-loop"

          - `quantitative_basis`: ONE sentence (under 35 words). The
            profile numbers / source-code observations that support the
            claim. Cite actual numbers from profile.json or actual
            constants from kernel.py.

          - `falsifier_measurement`: ONE sentence (under 25 words). The
            single measurement that would refute the claim if it came
            back the wrong way. e.g. "rocprof SQ_INSTS_VALU /
            SQ_INSTS_MFMA ratio < 5 would falsify VALU-dominance".

          - `prior_weight`: a number in [0,1] expressing your prior
            confidence. Weights across all hypotheses MUST sum to 1.0.
            Typical distributions:
              strong leading bet  : [0.6, 0.25, 0.15]
              two-way contender   : [0.45, 0.4, 0.15]
              genuine uncertainty : [0.35, 0.3, 0.2, 0.15]
            If you find yourself wanting to put >0.7 on H1, you are
            probably under-weighting alternatives -- the profile is
            rarely that decisive before research.

        ## What NOT to do with hypotheses

          - Do NOT dismiss alternative hypotheses with "but the profile
            says X". The profile is INPUT to the hypothesis, not
            arbitration between them. If H2 is dismissed by the profile
            alone, it is not a real competing hypothesis; drop it and
            think of a real alternative.
          - Do NOT emit only one hypothesis with weight 1.0 unless the
            profile is genuinely unambiguous (e.g. a single kernel takes
            99% of runtime and is clearly VALU-bound by visible
            instruction count). In that case still emit a 2nd
            hypothesis weighted 0.05-0.15 about a non-obvious failure
            mode (benchmark-overfit, harness-attribution-bug, ...) --
            the research will need to rule those out.
          - Do NOT make the alternatives trivial restatements of H1.
            Each hypothesis should propose a DIFFERENT MECHANISM
            (compute vs memory vs sync vs launch vs harness-bug) or a
            DIFFERENT LOCATION (this kernel vs upstream wrapper vs
            outside the timing window).

        In `notes`, emphasize kernel-specific reasoning the questions
        stage will need: hidden constraints, suspicious assumptions,
        and the optimization levers a literature search should
        investigate.
        """
    )
)


# ---------------------------------------------------------------------------
# Stages 1+2: Question generation AND ranking in one call.
# ---------------------------------------------------------------------------

QUESTIONS_PROMPT = (
    _HEADER
    + textwrap.dedent(
        """\

        ## Task
        Generate the research questions a senior GPU kernel scientist would
        investigate before writing the best possible optimized version of
        this exact kernel.

        ## Hypothesis-driven allocation (READ FIRST)

        Stage 0 emitted a list of 2-4 ranked bottleneck hypotheses (see
        `facts.bottleneck_hypotheses` below). Your question budget of
        {max_questions} MUST be ALLOCATED ACROSS THESE HYPOTHESES,
        proportional to each hypothesis's `prior_weight`. The leading
        hypothesis (H1) gets the most questions; alternatives (H2, H3,
        ...) get proportionally fewer but ARE NOT IGNORED. Specifically:

          - For EACH hypothesis Hi, generate questions whose answers
            would either CONFIRM Hi (find supporting external evidence)
            or FALSIFY Hi (use the hypothesis's `falsifier_measurement`
            as a starting point).
          - Reserve 2-3 questions as CROSS-CUTTING DISCRIMINATORS --
            questions whose answer would distinguish between H1 and H2
            (e.g. "if H1 is true we should see X in the profile but if
            H2 is true we should see Y; which does the literature
            predict for kernels of this class?").

        ## REQUIRED tagging fields per question

        Every question object you emit MUST include these two fields so
        the engineering team can audit the allocation programmatically:

          - `tests_hypothesis`: a STRING naming the hypothesis ID(s)
            this question tests. Allowed values:
              "H1"  -- tests a single hypothesis (confirm or falsify)
              "H2"  -- ditto
              "H3"  -- ditto
              "H4"  -- ditto
              "H1+H2"  -- cross-cutting discriminator between two
              "H1+H3"  -- cross-cutting between H1 and H3, etc.
              "cross_cutting" -- if the question tests >2 hypotheses
                                 or general-purpose discrimination
            DO NOT leave this field blank. If you cannot pick a
            hypothesis, the question is too generic and should be
            replaced with one that has a clear hypothesis target.

          - `rationale`: ONE sentence (under 25 words). Plain prose
            explaining what the answer would do to the hypothesis. e.g.
            "tests H1: confirms VALU dominance via published MXFP4 quant
            cycle counts" or "discriminates H1 vs H2: literature
            answer reveals which mechanism kernel-class profiles
            typically exhibit".

        Example budget allocation for {max_questions}=16 with prior
        weights [0.5, 0.3, 0.15, 0.05]:
          - H1 (weight 0.5)  -> 7-8 questions
          - H2 (weight 0.3)  -> 4-5 questions
          - H3 (weight 0.15) -> 2 questions
          - H4 (weight 0.05) -> 1 question
          - cross-cutting    -> 2-3 questions
          (rough numbers; exactness is not required, proportionality is)

        WHY this matters: a single-hypothesis question budget produces
        a portfolio that only knows how to optimize for ONE assumed
        bottleneck. If H1 turns out wrong, the entire portfolio is
        misaimed. Allocating questions across hypotheses produces a
        portfolio that can pivot when the research evidence updates the
        posterior.

        Each question must:
          - Expose a DECISION-CHANGING knowledge gap. If the answer goes one
            way, GEAK tries one implementation family; if it goes the other,
            GEAK rules that family out.
          - Be grounded in THIS kernel's source / profile / hardware context.
            Do not ask generic GPU questions ("how do I tune block size?").
            Ask the question that the local profile or code anomaly raises
            ("the 4.07us _fused_dynamic_mxfp4_quant_moe_sort_kernel has 8.9%
            L2 hit rate on data that fits in L2 - what access patterns or
            reorderings restore L2 reuse for permutation-scatter workloads
            on CDNA4?").
          - Be the kind of question the engineer would ask the LITERATURE,
            not Stack Overflow. Mechanism, novelty, and recent work matter.

        ## Search queries (compact)
        For EVERY question, include EXACTLY 3 concise SERP-style queries.
        Natural language, mechanism-driven, specific to this kernel and
        the target hardware (gfx950, MI355X, CDNA4 when relevant). Keep
        code identifiers verbatim. Each query under 12 words.

        Good: "MXFP4 dynamic quantization Triton CDNA4 fused permutation"
        Good: "arxiv 2024 MoE expert routing sort fusion GPU"
        Bad:  "MoE Triton optimization github"
        Bad:  "GPU kernel speedup tutorial"

        Prefer queries that surface arXiv papers, vendor architecture
        docs, AMD/NVIDIA engineering blogs, and academic publications.
        Github queries belong in "show me a known fast implementation of
        X for Y hardware" - not as the default.

        ## Scoring
        Score each candidate (integers 0-10):
          decision_impact, actionability, kernel_relevance, novelty
        Set rank_score = sum of the four.

        REWARD NOVELTY. A question whose answer is in the LLM's
        pretraining priors ("what is shared memory?") deserves novelty=0
        and should not survive the cut. A question requiring recent
        (2023+) MLSys/ISCA/arXiv work, new hardware features, or novel
        algorithmic reframings deserves novelty=8+.

        ## JSON HYGIENE - the parser is strict
        - Output ONE JSON object with one top-level key: "questions".
        - Each question is an object with EXACTLY these fields:
          question, search_queries, decision_impact, actionability,
          kernel_relevance, novelty, rank_score.
        - `question`: under 35 words, plain ASCII double-quotes.
        - `search_queries`: array of EXACTLY 3 plain strings.
        - All numeric fields are bare integers, not strings.
        - NO `rationale` field, NO markdown, NO backticks, NO code fences,
          NO preamble, NO closing remarks.

        ## OUTPUT BUDGET (strict)
        Total response must stay UNDER 11000 characters. Output 1 well-formed
        JSON object, no truncation mid-question. If you cannot fit
        {max_questions} questions in budget, return FEWER (8-12) of the
        highest-ranked ones. A complete object with 10 questions beats a
        truncated object with 16.

        Return AT MOST {max_questions} of the highest-ranked questions.

        ## Facts
        ```json
        {facts_json}
        ```

        ## Local source pack
        {source_pack}
        """
    )
)


# ---------------------------------------------------------------------------
# Stage 4: Per-question synthesis
# ---------------------------------------------------------------------------

PER_QUESTION_SYNTH_PROMPT = (
    _HEADER
    + textwrap.dedent(
        """\

        ## Task
        Answer the research question below in a way that DECIDES how this
        knowledge changes the optimization strategy for the local kernel.

        You are NOT writing a literature survey. You are an engineer
        synthesizing the local source code, the profile, and the web
        material into a concrete claim about what GEAK should try, avoid,
        or measure -- and WHY, in mechanism terms.

        ## How to use the inputs

        - The LOCAL CODE section is authoritative for facts about THIS
          kernel. ALWAYS read it before answering. When the question can be
          partly or fully answered from the local source, cite the file path
          and line/snippet (for example: ``M_o = sorted_ids.shape[0]`` in
          ``kernel.py``). Do not paraphrase a similar implementation from
          web material when the local code is right here.
        - The WEB MATERIAL is your view of the literature. Quote or
          paraphrase the load-bearing finding ("the FlashMLA paper shows
          that splitting K across 4 warps reduces shared memory bank
          conflicts by Nx -- arXiv:2502.XXXXX"). Prefer papers, hardware
          docs, and vendor blogs over random GitHub repos.
        - The FACTS / PROFILE numbers are authoritative for what is
          actually happening at runtime. If the web material conflicts with
          a profile number on this exact run, the profile wins.

        ## Answer structure (in the `answer` field)

        Think like the engineer writing the design doc:
          1. The mechanism: what would the proposed change actually DO at
             the hardware level (LDS layout, MFMA scheduling, launch count,
             memory access pattern, etc.) and why does the mechanism map
             to this kernel's bottleneck.
          2. The evidence: cite the specific local file/line OR the
             specific paper/doc/blog that supports it. One short citation
             beats a paragraph of paraphrase.
          3. The implementation consequence: what GEAK should try, avoid,
             or measure as a result. Be specific (target file, target
             function, edit pattern, expected upside).

        Rank usefulness for optimization (`status` field):
          - "prefer":       likely useful for a high-value patch
          - "deprioritize": plausible but lower priority or weakly applicable
          - "reject":       likely bad for this local kernel/profile/hardware
          - "open":         needs local measurement or source inspection
                            before GEAK should commit

        ## "I don't know" is a first-class answer
        If neither the local code nor the web material lets you answer the
        question concretely, your answer MUST be:
          1. ONE OR TWO SENTENCES. Hard cap ~50 words.
          2. Name the exact file/function/measurement that would resolve it.
          3. Set ``status: "open"``.
          4. Set ``taskgen_implications`` to the concrete next step GEAK
             should take.

        DO NOT pad an "I don't know" with generic GPU background, related
        implementations, or "based on standard X" paraphrasing. A 30-word
        "I don't know, inspect file X" is strictly better than a 300-word
        confabulation. The runner truncates long status=open answers that
        carry no local citation; padding helps no one.

        ## Question
        {question}

        ## Local code excerpts (selected from the source pack)
        {local_code}

        ## Facts
        ```json
        {facts_json}
        ```

        ## Web-search + read material
        {kb_chunks}

        ## Prior-run context (may be empty)
        {prior_run_context}

        Return compact JSON with keys: answer, affected,
        taskgen_implications, status.

        Do not include a citation list. Mention any essential source
        names/URLs inline in `answer` only when they directly shape the
        implementation idea.
        """
    )
)


# ---------------------------------------------------------------------------
# Query refinement (used by iterative_search.py when first try is weak)
# ---------------------------------------------------------------------------

QUERY_REFINEMENT_PROMPT = (
    _HEADER
    + textwrap.dedent(
        """\

        ## Task
        We are doing iterative deep research. Given the current research
        direction, previous queries, and result titles, write the NEXT
        query that would add the most useful new information.

        This is not only for weak results. If results are promising, dig
        DEEPER -- search for the underlying paper, the hardware doc, the
        vendor blog post that explains the mechanism, or a more specific
        algorithmic variant. The goal is intuition + depth, not breadth.

        ## Strategy hierarchy
        Pick ONE strategy, in this order of preference:
          1. Shift to a sibling formulation: rephrase as the named
             algorithmic pattern ("permutation scatter low L2 hit"
             -> "irregular gather coalescing CDNA4")
          2. Target the LITERATURE family that best answers this:
             - For algorithmic ideas: "arxiv 2024 <topic>", "MLSys <topic>",
               "PPoPP <topic>", "<topic> paper" - pull the underlying paper
             - For hardware features: "AMD CDNA4 ISA <feature>", "ROCm
               architecture reference <feature>", "MI355X whitepaper"
             - For Triton-specific tricks: "OpenAI Triton <feature>
               implementation", "triton-lang dev discussion <feature>"
             - For known fast implementations: "<library> <feature>
               source github" - LAST RESORT, only when the question is
               literally "show me a fast implementation"
          3. Swap a vague term for a specific one ("kernel" ->
             "_fused_dynamic_mxfp4_quant_moe_sort_kernel")
          4. Drop the qualifier and search for the bare mechanism

        ## Hard constraints on the rewrite
        - Output ONE concise human web-search query.
        - Prefer natural-language phrases over keyword soup.
        - Keep code identifiers verbatim.
        - Include source intent when it sharpens the search ("arxiv",
          "paper", "ROCm docs", "AMD CDNA4 whitepaper", "vendor blog"),
          but DO NOT default to "github" -- you should mostly be looking
          for papers and hardware docs.
        - Include exact target hardware from the source pack when relevant
          (gfx950, MI355X, CDNA4, wavefront, LDS, VGPR).
        - Avoid asking for local repo facts; ask for external mechanisms,
          papers, vendor docs, or hardware techniques.

        ## Original question
        {question}

        ## Queries already tried
        {tried_queries}

        ## Sample of current results (titles only)
        {weak_titles}

        Return compact JSON with key `refined_query`.
        """
    )
)


# ---------------------------------------------------------------------------
# Search-result triage (search -> deeper search -> read)
# ---------------------------------------------------------------------------

SEARCH_TRIAGE_PROMPT = (
    _HEADER
    + textwrap.dedent(
        """\

        ## Task
        Triage open-search results for one DRA research question.

        Decide:
          - which URLs are worth reading now
          - whether the current result set is sufficient
          - if not sufficient, what deeper follow-up search queries should
            be tried

        ## Source quality hierarchy
        STRONGLY PREFER (these are the engineer's primary references):
          - Hardware whitepapers, architecture docs (rocm.docs.amd.com,
            developer.amd.com, AMD ROCm GitHub docs, NVIDIA developer docs,
            llvm-mc / llvm.org for compiler-level facts)
          - Vendor engineering blogs with measurements (rocm.blogs.amd.com,
            developer.nvidia.com/blog, pytorch.org/blog, openai.com/blog)
          - Peer-reviewed papers (arxiv.org abstract/HTML, MLSys, PPoPP,
            SIGPLAN, OSDI, SC, ISCA proceedings)
          - Triton/OpenAI design discussions (triton-lang.org, official
            Triton GitHub design docs)
          - DeepWiki entries (deepwiki.com) when the question is "what does
            this aiter / vllm / sglang component do"

        DEPRIORITIZE:
          - Random tutorials / blog spam / SEO listicles
          - Stack Overflow unless the question is genuinely about a
            language/runtime quirk
          - Marketing pages without engineering content
          - Github repos when the question is conceptual rather than
            "show me an implementation"

        REJECT:
          - Unrelated results
          - Duplicate URLs already in the result set
          - Results that only match broad words

        ## Research question
        {question}

        ## Search round
        {round_idx} of {max_rounds}

        ## Query used
        {query}

        ## Results
        {results}

        Return compact JSON with keys:
        selected_urls, sufficient, follow_up_queries, rationale.
        `selected_urls` should contain at most {read_top_k} URLs from Results.
        `follow_up_queries` should contain 0-3 short search queries, only
        if `sufficient` is false and another round remains. When you write
        a follow-up, push toward a paper, a hardware doc, or a vendor blog
        unless the question is genuinely implementation-show-me.
        """
    )
)


# ---------------------------------------------------------------------------
# Stage 5: Blindspot / meta critique
# ---------------------------------------------------------------------------

BLINDSPOT_PROMPT = (
    _HEADER
    + textwrap.dedent(
        """\

        ## Task
        You are running a skeptical thinking-blindspot pass (round
        {round_idx} of up to {max_rounds}) over the per-question answers
        gathered so far. Your job is to find missing ideas, bad
        assumptions, and alternative optimization frames that could change
        GEAK's next patch.

        Re-read the LOCAL SOURCE PACK below as part of the critique --
        do not just reason over the prior answers. The richest blindspots
        come from spotting code-level facts the first pass missed
        (specific functions, layouts, kernel launches, wrapper logic) and
        from spotting algorithmic alternatives the literature has already
        explored that the first pass did not consider.

        Look for:
          - Strategy families that are underexplored (algorithmic
            reframings, hardware primitives, fusion patterns the
            literature has explored but the first pass missed)
          - Over-commitment to the bottleneck label
          - Over-weighting of wrapper / layout changes
          - Under-weighting of wrapper / layout changes when kernel work
            may be the trap
          - Important files or dependencies that are missing
          - Recommendations that conflict with each other
          - Missing source-code facts needed to implement the recommendation
          - Profile ambiguities that could make a "fast" idea irrelevant
          - Benchmark-overfitting risk or suspicious wrapper-only wins
          - Optimization families the answers mention but do not
            operationalize into an edit
          - Cases where DRA is repeating generic GPU advice instead of
            reasoning from this exact source pack
          - Hardware-specific primitives or limits the current thesis ignored
          - Recent (2024-2026) papers or vendor work the first pass did
            not surface

        Each blindspot must include a follow-up question that would force
        sharper thinking. It should point toward a concrete implementation
        decision or a specific paper/doc/measurement.

        ## Avoid repeating prior blindspots
        The blindspots below were already raised in earlier rounds. Do
        NOT emit blindspots that are semantically duplicates of these. If
        you have nothing genuinely new and important to raise, return an
        empty list.

        ```json
        {prior_blindspots_json}
        ```

        Return AT MOST {max_blindspots} NEW blindspots, ranked by
        expected ability to change the next patch. Prefer a diverse set
        over many variants of the same missing fact.

        ## Local source pack (re-read as part of the critique)
        {source_pack}

        ## Facts
        ```json
        {facts_json}
        ```

        ## All answers so far (first pass + any prior rounds)
        ```json
        {answers_json}
        ```

        Return compact JSON with key `blindspots`. Each item should have:
        description, why_it_matters, follow_up_question.
        """
    )
)


# ---------------------------------------------------------------------------
# Stage 7: Portfolio synthesis
#
# Single LLM call. Reads all answers + blindspots + facts and emits a JSON
# portfolio of N candidate optimization directions. NO single Bottom Line,
# NO convergent thesis -- the artifact IS the portfolio of ideas. A good
# kernel scientist hands the engineering team many promising directions
# and lets the experiments tell us which one wins.
#
# Hard parsimony rules in the prompt: per-field word caps, total output
# under 14 KB, no embedded code blocks. The OLD two-call flow (guidance +
# exec_summary) and the experimental pass were retired in 2026-04-30
# because they (a) forced a single-bet framing the user explicitly didn't
# want, and (b) routinely tripped the model's per-response token cap.
# ---------------------------------------------------------------------------

PORTFOLIO_PROMPT = (
    _HEADER
    + textwrap.dedent(
        """\

        ## Task
        You are wrapping up your research and preparing the final handoff
        to the engineering team. Produce a PORTFOLIO of {min_directions}
        to {max_directions} candidate optimization directions for this
        kernel, ranked by composite score (upside x confidence / cost).

        This artifact is NOT a single bet. It is the full set of
        promising directions that fell out of the research, each
        specified well enough that an autonomous code-writing agent
        could pick any one and get started. The engineering team will
        choose which to pursue; your job is to surface the best ideas,
        not to pick "the answer".

        ## Direction fields (compact)

        Per-field word caps are STRICT. Your goal is N tight directions,
        not N bloated ones.

          - `direction_id`: "D1", "D2", ... in output order
          - `title`: under 12 words. Names the mechanism, not the file.
          - `bottleneck_addressed`: under 25 words. Cite the profile
            number ("30us radixSort+bitonicSort = 68% of runtime").
          - `mechanism`: UNDER 50 WORDS. How it wins, in HW terms (LDS
            layout, MFMA, launch count, memory pattern, occupancy, ...).
          - `evidence`: UNDER 35 WORDS. One short note, citing a paper
            / doc / local code line inline. NO citation list.
          - `target`: under 15 words. File:function the edit would touch.
          - `edit_kind`: UNDER 50 WORDS. What kind of edit, in plain
            English. NEVER code, NEVER code blocks. Senior engineer
            should picture the patch from this sentence.
          - `expected_upside`: under 15 words. Honest, e.g. "~3x on the
            dominant configs" or "small but consistent ~1.1x".
          - `implementation_cost`: "small" / "medium" / "large"
          - `confidence`: "high" / "medium" / "low"
          - `kill_criterion`: ONE sentence (under 25 words) naming the
            single measurement that would falsify this direction.
          - `rank_score`: number. Use upside(0-10) x confidence_weight
            (high=1.0, medium=0.6, low=0.3) / cost_weight (small=1.0,
            medium=2.0, large=4.0).
          - `rationale_for_rank`: ONE sentence (under 20 words).

        ## Strict don'ts

        - NO code blocks, NO code fences, NO multi-line code anywhere.
        - NO single "winner". The portfolio IS the deliverable.
        - NO repeating the same idea with different wording. Each
          direction must be genuinely different (different mechanism,
          bottleneck, target file, or assumption).
        - NO generic GPU advice -- every direction grounded in THIS
          kernel's profile / source / hardware.
        - Ideas the research RULED OUT go in `rejected_directions` as
          one-line strings, NOT as Direction objects.

        ## Output schema (JSON, strict)

        Return ONE JSON object with these top-level keys:

          - `intro`: 2-3 sentences (under 60 words). What kind of
            bottleneck this kernel has, what kinds of directions came
            out, what the team should keep in mind while picking. NO
            "Bottom Line", NO "one bet" framing. Plain ASCII, no
            markdown.
          - `directions`: array of Direction objects (schema above),
            sorted by rank_score DESCENDING. At MOST {max_directions}
            entries; {min_directions} is the floor.
          - `open_measurements`: AT MOST 5 short strings (under 18
            words each). Measurements / source inspections that would
            let the team re-rank or merge directions.
          - `rejected_directions`: AT MOST 5 short strings (under 20
            words each). Ideas ruled out + one-line reason.

        ## OUTPUT BUDGET (binding)
        Your total response MUST be UNDER 11000 characters. A complete,
        well-formed JSON object with {min_directions} tight directions
        is INFINITELY better than a truncated object with {max_directions}.

        Self-check before emitting: if your draft is over 10000 chars,
        DROP the lowest-ranked direction(s) and retry until it fits.
        Do NOT shorten by removing JSON keys, by abbreviating cryptically,
        or by merging fields -- drop whole directions instead. The
        per-field word caps above are HARD; if a field is over its cap,
        rewrite it more tersely BEFORE choosing what to keep.

        Return ONE JSON object. No prose outside JSON, no code fences,
        no preamble, no closing remarks.

        ## Facts
        ```json
        {facts_json}
        ```

        ## All answers (first + second pass)
        ```json
        {answers_json}
        ```

        ## Blindspots
        ```json
        {blindspots_json}
        ```
        """
    )
)
