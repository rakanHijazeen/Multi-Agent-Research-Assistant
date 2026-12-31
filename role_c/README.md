# Multi-Agent Research Assistant

# Role C — Writing and Visual Agents

## 1. Overview

Role C is responsible for turning retrieved research sources into a final,
illustrated academic report. It owns four agents, wired together with
LangGraph:

- Analyzer Agent — builds a report outline from retrieved sources
- Writer Agent — writes the academic draft with inline citations
- Critic Agent — reviews the draft and runs the revision loop
- Illustration Agent — generates a figure and assembles the final report

## 2. Status

This is a working skeleton built against **mock data that matches Role A's
real output shape** (see `mock_data.py`), so it can be developed and tested
in parallel while Role A and Role B finish their parts. Swapping mock data
for the live pipeline/state requires no changes to the agents themselves —
only to how `GraphState` is populated before `analyzer` runs.

**Shared State: now imported directly from `orchestration/state.py`
(Role B / Aya).** Every Role C file that used to do
`from role_c.state import GraphState` (`agents/analyzer.py`,
`agents/writer.py`, `agents/critic.py`, `agents/illustration.py`,
`graph.py`, `mock_data.py`) now does
`from orchestration.state import GraphState`. The old local copy,
`role_c/state.py`, has been deleted — one Shared State, not two. Field
names match exactly: `query`, per-chunk `classification` inside
`retrieved_documents`, `relevance`, `critic_scores` (the same four keys,
0–100), `critic_feedback`, `critic_verdict`, `revision_count` (owned by
the Writer — `orchestration/state.py`'s own comment confirms this), and
`figures` keyed as `image_url`. **Requires `orchestration/` to be present
in the project (e.g. from `git pull` of Role B's branch/main) for Role C's
imports to resolve** — it is not bundled inside this zip.

**Integration verified against Role B at commit `569819e`:** all tests in
`role_c/tests/test_pipeline.py` (now 26, up from 12 as the grounding-prompt
and no-duplicate-References-section tests below were added) pass unchanged
against the real `orchestration.state.GraphState` — no Role C code had to
change, only the import. Running the integrated graph end-to-end on mock data gives
`critic_verdict = APPROVE` with `revision_count = 0` (the mock draft is
clean on the first pass); a separate run with a critic forced to always
return `REVISE` confirms the loop stops after exactly `MAX_REVISIONS = 3`
revisions, with `critic_verdict` still honestly `REVISE` (see §5).

**`orchestration/graph.py` is the team's Main Graph** — the one the
real pipeline runs end-to-end, wiring Role A → Role B's orchestration →
Role C → Role D together. **`role_c/graph.py` is for Role C's own
standalone testing** (see §9): it lets the Analyzer → Writer → Critic →
Illustration loop be built and tested in isolation, without needing the
rest of the team's nodes wired in. The two are not alternatives to each
other — Role C's graph is a development/test harness, not a replacement
for the Main Graph.

**Both previously-pending integration items are now done:**
- Real LLM integration — **done**. Agents accept any `prompt -> text`
  callable (`llm=`), so wiring in Role B's
  `orchestration.llm_factory.make_llm()` needed no Role C code change.
  Both chosen Groq models are confirmed live and wired into
  `orchestration/llm_config.py` (Aya's commit `bfbe411` now contains both
  model configurations): `qwen/qwen3.8-27b` (Dense) and
  `openai/gpt-oss-120b` (MoE). Each agent still falls back to its
  deterministic stub when no `llm=` is passed, so the test suite stays
  offline with no API key.
- Real diffusion-model API integration for Illustration — **done**, see
  §6a. `image_generator=` still accepts any `prompt -> image_url`/path
  callable, so this needed no change to `illustration.py` itself.
  Cloudflare FLUX has now been tested successfully through both the
  Illustration Agent directly and the full standalone Role C graph (see
  the Dense vs. MoE results below — "Real illustration: Success" on both).

**Still pending:** the official five-topic benchmark (Solar Energy,
Electric Vehicles, Water Pollution, AI in Education, Cybersecurity and
Data Protection) and full integration with Role A's and Role D's real
code — the results below are live integration tests on mock solar-energy
sources only, run with a temporary 900-token-per-call cap, not the
official benchmark run. Also still pending, in Role B: production wiring
of the real agents into the team's Main Graph, automatic cost tracking,
and centralized rate-limit handling — none of that is Role C's to build.
The Dense run included 65 seconds of rate-limit waiting through a
temporary retry wrapper in the local smoke test, rather than in the
shared LLM factory.

**Latest confirmed live results — Dense vs. MoE (mock solar-energy
sources, real Groq LLMs, real Cloudflare FLUX image, all four agents,
900-token max per call):**

| Metric | Dense (`qwen/qwen3.8-27b`) | MoE (`openai/gpt-oss-120b`) |
|---|:---:|:---:|
| Relevance | 85 | 95 |
| Citation accuracy | 100 | 100 |
| Completeness | 80 | 95 |
| Writing quality | 95 | 90 |
| Revisions | 3 | 0 |
| Total tokens | 6,485 | 2,766 |
| Execution time (s) | 72.22 (incl. 65s rate-limit waiting) | 4.80 |
| Verdict | REVISE | APPROVE |
| Real illustration | Success | Success |

Both runs now score `citation_accuracy: 100/100` — up from an earlier
single Dense run that scored 60/100 before the grounding-prompt hardening
below was applied; the Critic correctly caught the earlier failure
(a citation attached to a sentence covering claims the excerpt didn't
fully support), and the fix held up on retest. The Dense model still hit
`MAX_REVISIONS = 3` and shipped an honest `REVISE` verdict rather than a
forced approval (see §5) — a real difference between the two models on
this run, not a bug. Note that in each run the Critic's scores were
produced by that same run's own model (Dense critiques the Dense draft,
MoE critiques the MoE draft) — there is no shared, independent evaluator
model scoring both runs on common ground, so the two score columns above
reflect each model's self-consistency, not a head-to-head judged by a
neutral third party.

**Grounding + validation hardening (in response to that run):**
- The Analyzer and Writer prompts now explicitly require every theme/claim
  to be something the excerpts actually say, not an inference or a point
  that's merely plausible for the topic; the Writer's revision-feedback
  block now tells it to **remove** an unsupported claim entirely rather
  than leave it in and attach a citation to it (see §3/§4). This is a
  prompt-wording change only — the Critic's own scoring, its two
  independently-verified checks, and `MAX_REVISIONS = 3` are unchanged
  (see §5); REVISE is never forced into APPROVE.
- Image validation (§6a) now **actually decodes** downloaded/decoded bytes
  with Pillow (new dependency, see §10), not just a header sniff, so a
  truncated or corrupted file that still starts with a valid-looking
  header is caught too. The saved file's **extension always matches the
  format Pillow detected** rather than a URL's suffix or a hardcoded
  guess — catching a format mismatch that used to go unnoticed (e.g. AI
  Horde's R2 URLs don't reliably end in a suffix that matches what they
  actually serve).
- An invalid timeout configuration (non-numeric, zero, negative, or
  `AI_HORDE_TIMEOUT_SECONDS`/`CLOUDFLARE_TIMEOUT_SECONDS` set to garbage)
  is now treated as a configuration failure routed through the same
  fallback path as any other failure — logged, reported via `on_failure`,
  and a local placeholder written — instead of raising out of the
  function and crashing the run.

## 3. Analyzer Agent

Input: `query`, `retrieved_documents` (Role A's shape: `content`,
`citation_title`, etc.)
Output: `outline` — markdown with Introduction / Themes / Conclusion.

The prompt explicitly tells the LLM to base every theme strictly on what
the excerpts actually say and to leave a theme out rather than infer or
generalize one the sources don't support, just because it would plausibly
belong to the topic.

## 4. Writer Agent

Input: `outline`, `retrieved_documents`, and `critic_feedback` when revising.
Output: `draft` (markdown, inline `[n]` citations), `citations` (a
numbered reference list built from Role A's `citation` / `citation_title`
fields), and `revision_count` (incremented only when this call is a
revision, i.e. `critic_feedback` is present — the first draft doesn't
count as a revision). The offline stub draft is sized to the actual
number of sources passed in, so it never produces a dangling citation
like `[2]` when only one relevant source remains.

The prompt requires every claim to be something the cited excerpt
actually says, not merely true of the topic in general — an unsupported
claim with a citation attached is treated as worse than no claim, since it
misrepresents what the source says. On a revision, the feedback block
built from `critic_feedback` tells the Writer to **remove** a claim the
Critic flagged as unsupported, rather than leave it in the draft and just
attach a (still-unsupported) citation number to it.

**No duplicate References section.** `WRITER_PROMPT` now explicitly tells
the LLM to write the report body with inline `[n]` citations only, and
never to add its own "References"/"Bibliography" heading or list — the
Illustration Agent (see §6) is the single authoritative place that
appends the report's one References section, built from
`state["citations"]`. LLMs don't always follow that instruction
reliably, so `writer.py` also has a deterministic backstop,
`_strip_trailing_references_section`, that strips a **trailing**
References/Bibliography section (or a run of several, e.g. a separate
`## References` and `## Bibliography` back to back) if the LLM appends
one anyway.

What it recognizes as a References/Bibliography heading: `## References`,
a closing-hash style like `## References ##`, a fully bold
`**References**` line, or a bare `References`/`References:` line with no
markup, case-insensitively — and the same for `Bibliography`. CRLF line
endings (`\r\n`) are handled explicitly and the output preserves whichever
line-ending style the draft already used. Ordinary prose that happens to
use the word "references" or "bibliography" is never touched, since only
a heading-style line on its own counts.

**It only ever strips a run of such headings that reaches all the way to
the end of the draft.** If a References heading is followed by a genuine
further section — written as another ATX heading (`## Conclusion`) or a
fully bold one (`**Conclusion**`) — nothing is stripped at all, so that
real content is never accidentally deleted; the (unusual) embedded
References section is left as it is in that case rather than guessed at.
The one known gap, documented rather than silently assumed away: a
further section written as a *plain, unmarked* line (no `#`, no `**`)
right after a References heading cannot be told apart from reference-list
text, so it would not be protected — in practice this doesn't arise, since
`WRITER_PROMPT` requires markdown headings (`##`) for every section
throughout the rest of the prompt, including in the offline stub.

So: the final report is **guaranteed** to contain exactly one References
section whenever the LLM's own References/Bibliography section (if any)
is genuinely trailing — the common case, and the one actually observed
in the real pipeline run that prompted this fix. It is **not** guaranteed
in the rarer case of a non-trailing, embedded References section, where
the backstop deliberately does nothing rather than risk deleting real
content; see the regression tests in `tests/test_pipeline.py`
(`test_writer_prompt_instructs_no_references_section`,
`test_writer_strips_references_section_if_llm_adds_one_anyway`,
`test_writer_leaves_draft_unchanged_when_llm_adds_no_references_section`,
`test_strip_trailing_references_section_does_not_touch_inline_mentions`,
`test_final_report_contains_exactly_one_references_section`,
`test_strip_trailing_references_section_handles_crlf_line_endings`,
`test_strip_trailing_references_section_removes_multiple_trailing_sections`,
`test_strip_trailing_references_section_handles_closing_hash_heading_style`,
`test_strip_trailing_references_section_preserves_real_section_after_atx_heading`,
`test_strip_trailing_references_section_preserves_real_section_after_bold_heading`,
`test_strip_trailing_references_section_handles_closing_hashes_with_crlf`).

Both the Analyzer and the Writer (and the Critic — see §5) filter
`retrieved_documents` through `retrieval_utils.filter_relevant` before
building the outline, the sources shown to the LLM, or the citation list.
**The filter is strict**: it keeps only a document whose
`relevance.label` is exactly `"relevant"`. An explicit `"irrelevant"`, an
empty `relevance`, and a missing `relevance`/`label` altogether are all
excluded the same way — nothing defaults to "relevant" (agreed with
Role B/Aya). An irrelevant or unclassified chunk is never allowed to
shape or be cited in the report.

## 5. Critic Agent and Revision Loop

Input: `query`, `outline`, `draft`, `citations`, and `retrieved_documents`
(filtered the same way the Writer filters them) — the Critic sees the
research question, the outline, the citation list, **and each source's
actual excerpt text**, not just the draft. That last part matters: without
the real source content, the Critic can only check that a citation number
*exists*, not that the source actually *says* what the draft claims it
does.
Output: `critic_scores` (0–100 on `relevance`, `citation_accuracy`,
`completeness`, `writing_quality` — matches the rubric's "scores,
APPROVE/REVISE" requirement), `critic_verdict` (`APPROVE` / `REVISE`), and
`critic_feedback`.

Three checks are never left to the LLM alone:
- **An APPROVE missing any of the four scores is downgraded to REVISE** —
  a malformed critic response is never accepted at face value.
- **Citation numbers are verified independently**: if the draft cites
  `[n]` and there's no source `n` in `citations`, the Critic forces
  `REVISE` and zeroes `citation_accuracy`, regardless of what the model said.
- **A draft with zero inline citations is rejected** when sources were
  actually available, instead of letting an APPROVE through just because
  the model didn't flag the omission itself.

(What's still *not* independently checked, and genuinely needs a real LLM
rather than a rule: whether a citation's content *semantically supports*
the specific claim next to it. The prompt now gives the Critic the
excerpt to judge that — the deterministic offline stub can't, since it
has no real language understanding — so this becomes meaningful once the
team's LLM is wired in.)

The LangGraph conditional edge (`route_after_critic` in `agents/critic.py`)
sends `REVISE` back to the Writer and `APPROVE` on to Illustration. A hard
cap of `MAX_REVISIONS = 3` guarantees the loop terminates. `revision_count`
is incremented by the **Writer** (`agents/writer.py`), only on a call made
in response to `critic_feedback` — so it always equals the number of
revisions actually written, not the number of times the Critic said
REVISE (an earlier version conflated the two, which silently cut off the
last allowed revision before the Writer ever acted on it). Hitting the cap
does **not** fake an approval: `critic_verdict` stays `REVISE` so the
final report can say so honestly — the pipeline is only forced to stop
looping, not to pretend the draft passed review.

## 6. Illustration Agent

Input: `draft`, `research_topic`, `critic_verdict`, `revision_count`.
Output: `figures` (one figure: `image_url`, `caption`, `section`, `prompt`)
and `final_report` — the draft with the figure and reference list appended,
ready for Role D's UI. The image prompt is built from the first ~300
characters of the actual draft (not just the topic label), so the figure
reflects what the report says. If the draft shipped at the revision cap
without approval, `final_report` includes a visible
`⚠️ This draft reached the 3-revision limit...` note with the outstanding
feedback, instead of silently presenting it as finished.

## 6a. Diffusion API — Cloudflare FLUX (preferred) and AI Horde (alternative)

Two interchangeable real generators exist, both saving locally to
`figures/` and returning each file's **relative path** (e.g.
`figures/3e9f2a1b....jpg`), not a URL. `image_url` stays the field name
in `GraphState.Figure` either way (Role B's schema comment already says
this — "Role C's name (was 'path')" — so no schema change was needed).

**Cloudflare FLUX is the preferred provider** — chosen after real testing
of AI Horde's free anonymous tier timed out twice (300s, then 900s with
`AlbedoBase XL (SDXL)` explicitly). AI Horde's own cancellation and local
fallback worked correctly in both cases — the queue itself was just too
unpredictable under anonymous-key priority to rely on for a graded demo.
AI Horde's code is kept, unmodified in behavior, as an optional
alternative (e.g. if Cloudflare's free quota is ever exhausted mid-session).

### Cloudflare FLUX — `role_c/diffusion/cloudflare_flux.py`

`generate_image_cloudflare_flux(prompt, output_dir="figures", ...)` calls
`@cf/black-forest-labs/flux-1-schnell` on Cloudflare Workers AI.

- **One synchronous HTTP call** — no polling or cancellation needed, unlike
  AI Horde; it normally finishes in a few seconds.
- **Free, no credit card**: 10,000 Neurons/day; one 512×512, 4-step image
  costs ≈ 4.80 + 4×9.60 = 43.2 Neurons, so ≈ 230 free images/day — far more
  than a 5-topic report needs. `flux-1-schnell` is not on Cloudflare's
  list of models that require a paid billing method.
- **Architecture note** (for the design doc, if asked): Cloudflare
  documents FLUX.1 [schnell] as "a 12 billion parameter rectified flow
  transformer," not a classic DDPM. This is the same family as Stable
  Diffusion 3/3.5, which made the identical architectural change, and the
  literature commonly treats rectified-flow image models as part of the
  diffusion-model family rather than a separate one (e.g. one paper notes
  researchers "may refer to rectified flow models as diffusion models for
  convenience"). Worth one sentence in the design doc for honesty, not a
  concern for the implementation.
- **Setup** (free Cloudflare account, no card needed):
  1. Sign up at https://dash.cloudflare.com/sign-up.
  2. Your **Account ID** is on the right-hand sidebar of the dashboard's
     Overview page (any zone, or Workers & Pages).
  3. Create an API token: **My Profile → API Tokens → Create Token →
     Custom Token**, with the **Workers AI: Edit** permission.
  4. Put both in `.env` (never in code or chat):
     ```
     CLOUDFLARE_ACCOUNT_ID=your_account_id
     CLOUDFLARE_API_TOKEN=your_api_token
     ```
- **Timeout**: default 60s (a generous margin for a call that's normally
  a few seconds, not a queue-wait allowance like AI Horde needs); override
  with `timeout=...` or `CLOUDFLARE_TIMEOUT_SECONDS` in `.env`. An invalid
  value (non-numeric, zero, negative, or not-a-number) is treated as a
  configuration failure and falls back the same as any other failure —
  it's resolved inside the same try/except as the HTTP call itself, so it
  can never crash the run.
- **A failure is never counted as a success** — the same rule as AI Horde,
  checked independently of whatever Cloudflare's HTTP status claims:
  missing credentials, a non-200 response, an HTTP-200-but-`success:
  false` envelope (Cloudflare does this), a response with no `image`
  field, invalid base64, or a decoded payload that isn't actually image
  data — every one of these logs a warning, calls `on_failure(reason)` if
  given, and is never returned as if it worked.
- **Image validation actually decodes the content, not just a magic-byte
  sniff**: the shared `role_c/diffusion/_common.py` helper
  (`validate_image_bytes`) opens the content with **Pillow** (see §10
  Dependencies) and fully decodes it (`Image.load()`), so a response that
  merely *starts* with a valid-looking header but is corrupted or
  truncated is still rejected — the same failure mode a real viewer (or
  Streamlit's `st.image()`) would hit. The saved file's **extension
  always matches the format Pillow actually identified**, never a
  hardcoded guess (Cloudflare's docs say FLUX returns JPEG, but the code
  checks rather than assumes).
- **Local storage holds even on failure** — same shared fallback as AI
  Horde (`role_c/diffusion/_common.py`): a small stdlib-built placeholder
  PNG is written under `output_dir`, filename prefixed `fallback_`, so
  `Path(image_url).name.startswith("fallback_")` tells a real generation
  from a fallback one for either provider.

### AI Horde (SDXL) — `role_c/diffusion/ai_horde.py`, kept as the alternative

Unchanged behavior from before: async submit → poll → download, 5-minute
default timeout (`AI_HORDE_TIMEOUT_SECONDS` to override), best-effort
server-side cancellation on timeout, the same never-report-fallback-as-
success rule, and the same shared local-fallback/image-validation helpers
as Cloudflare now uses too (factored into `_common.py` so both providers
fail exactly the same honest way — no duplicated logic between them).
Two things did change along with that shared validation: the downloaded
file's extension now comes from what the bytes actually decode as, not
from the result URL's own suffix (AI Horde's R2 URLs don't reliably end
in a suffix that matches what they serve); and an invalid
`AI_HORDE_TIMEOUT_SECONDS`/`timeout` value now falls back the same way
any other failure does, instead of raising out of the function.

### Picking a provider — not wired in by default

`IllustrationAgent()` still uses its own built-in stub unless a generator
is passed explicitly:
```python
from role_c.diffusion import get_default_image_generator
illustration = IllustrationAgent(image_generator=get_default_image_generator())
```
`get_default_image_generator()` picks automatically:
1. **Cloudflare FLUX**, whenever `CLOUDFLARE_ACCOUNT_ID` and
   `CLOUDFLARE_API_TOKEN` are both set in `.env` — their presence *is*
   "configured," so no separate on/off flag is needed for Cloudflare.
2. **AI Horde**, if `USE_AI_HORDE=1` is set and Cloudflare isn't
   configured (AI Horde needs no credentials at all, so it keeps its own
   explicit opt-in flag).
3. **`None`** otherwise — `IllustrationAgent` falls back to its own stub
   exactly as before.

This keeps every real call opt-in and keeps `role_c/graph.py`'s and the
test suite's default runs fully offline.

### Wiring this into the Main Graph (for Aya)

This is documentation only — nothing in `orchestration/` was changed here,
so the shared schema and Role B's files stay exactly as they are, and
nothing from `orchestration/llm_factory.py` or `orchestration/metrics.py`
is duplicated here (this is image generation, not LLM calls). The one
line to add in `orchestration/graph.py`'s `build_graph()` is unchanged
from before — the provider-preference logic lives entirely inside
`get_default_image_generator()`, so this line doesn't need to change
again if the team switches providers later:
```python
from role_c.diffusion import get_default_image_generator

def build_graph(analyzer=None, writer=None, critic=None, illustration=None, usage=None):
    ...
    illustration = illustration or IllustrationAgent(
        image_generator=get_default_image_generator()
    )
```
With nothing configured, `get_default_image_generator()` returns `None`
and behavior is identical to today (the built-in stub) — safe to merge at
any time, independently of when the team turns a real provider on.

### `.gitignore`

Generated figures are build output, not source — add this line to the
project's root `.gitignore` (not modified here, since it's a shared file
outside Role C):
```
figures/
```

### Live-testing before the demo/report run

**Cloudflare FLUX is now confirmed working** — tested successfully through
both the Illustration Agent directly and the full standalone Role C graph
(see the Dense vs. MoE results above, both rows: "Real illustration:
Success"). The script below is still worth keeping as a quick standalone
regression check (e.g. after rotating a token, or before a demo) — save it
as `test_diffusion_live.py` in the project root (same folder as `.env` and
`role_c/`):
```python
from pathlib import Path

from dotenv import load_dotenv
from role_c.diffusion import get_default_image_generator

load_dotenv()

generator = get_default_image_generator()
if generator is None:
    raise SystemExit(
        "No provider configured -- set CLOUDFLARE_ACCOUNT_ID + "
        "CLOUDFLARE_API_TOKEN (or USE_AI_HORDE=1) in .env first."
    )

print(f"Using: {generator.__name__}")
path = generator("a solar panel on a rooftop, flat illustration, no text")
print(f"Result path: {path}")

is_fallback = Path(path).name.startswith("fallback_")
if is_fallback:
    print("FALLBACK was used -- this was NOT a real generation. Check the "
          "logged warning above for why.")
else:
    print("Real image generated and saved -- open the file above to confirm "
          "it actually looks like the requested illustration.")
```
Then, in PowerShell, with your venv active and from the project root:
```powershell
pip install python-dotenv requests
python test_diffusion_live.py
```
Treat this as passed only once the script prints "Real image generated"
**and** you've opened the file and it looks right — a `fallback_...` path
means the real call failed, not succeeded.

## 7. Shared State

See `orchestration/state.py` (Role B / Aya) for the full `GraphState`
TypedDict — the single Shared State all four roles import from. The input
fields (`classification`, `entities`, `retrieved_documents`) are copied directly
from Role A's confirmed `ResearchPipeline.process_document()` output
shape, plus two additions agreed in the latest sync with Aya:
- Each item in `retrieved_documents` now also carries its own per-chunk
  `classification` (same shape as the document-level one), not just the
  document-level classification.
- Each `entities` item carries `canonical_id` (from Role A's
  `EntityRegistry`; may be an empty string for now until real entity
  resolution is wired in).

`citation_year` is always `int` or `None`, never a string.

## 8. Testing

```bash
python -m pytest role_c/tests -v
```

**All 71 automated tests pass locally in under 1 second** (last confirmed
run), covering `test_pipeline.py` (26, up from 15 — 11 new tests cover
the no-duplicate-References-section fix below, including its hardening
against CRLF, multiple trailing sections, and closing-hash headings),
`test_ai_horde_client.py` (11), `test_cloudflare_flux_client.py` (15), and
`test_common_image_validation.py` (19).

`tests/test_pipeline.py` covers:
- `filter_relevant` accepting `"relevant"` and rejecting `"irrelevant"`,
  an empty `relevance`, and a missing `relevance`/`label` altogether
- the happy path end-to-end (outline → draft → citations → scores →
  figure → final report)
- the Writer excluding a source marked irrelevant (and not leaving a
  dangling citation for it)
- the Critic rejecting an APPROVE with no scores
- the Critic catching a citation number with no matching source
- the Critic rejecting a draft with zero inline citations
- the Critic's prompt actually containing each source's real excerpt text
  (not just the formatted citation string)
- `revision_count` matching the number of drafts the Writer actually wrote
- a 2-round REVISE → APPROVE loop (using a scripted fake LLM)
- hitting the `MAX_REVISIONS` cap with a critic that always says REVISE,
  confirming the pipeline still terminates *and* `critic_verdict` is not
  silently overwritten with a fake APPROVE
- the Analyzer prompt telling the LLM not to infer a theme the sources
  don't support
- the Writer prompt requiring every claim to be something the cited
  excerpt actually says, and its revision-feedback block telling the
  Writer to remove an unsupported claim rather than just attach a
  citation to it
- the Writer prompt instructing the LLM not to add its own
  References/Bibliography section
- the deterministic backstop stripping a trailing References/Bibliography
  section if the LLM adds one anyway, while leaving the draft's body and
  inline citations untouched
- the draft being left completely unchanged when the LLM correctly omits
  a References section
- the stripping helper not being fooled by the word "references" appearing
  in ordinary prose rather than as a standalone heading
- the full pipeline producing a final report with **exactly one**
  References section even when the Writer's LLM appends its own
- the stripping helper working on CRLF-terminated drafts and preserving
  CRLF in what it returns
- removing **multiple** trailing sections back to back (a separate
  `## References` and `## Bibliography`), not just a single one
- recognizing the closing-hash heading style (`## References ##`)
- **never** stripping anything when a References heading is followed by a
  genuine further section, whether that section is written as another ATX
  heading or as a fully bold heading line — protecting real content takes
  priority over removing a misplaced References section
- closing-hash heading style composing correctly with CRLF line endings

`tests/test_ai_horde_client.py` (11 tests) covers the AI Horde client
(§6a) with the HTTP layer mocked:
- a successful submit → poll → download → save run, with the saved
  extension matching the real downloaded content rather than a URL's
  suffix (a dedicated test covers the case where they actively disagree)
- a rejected submission, a timeout, a faulted job, and a downloaded file
  that isn't actually image data — all four fall back to a local
  placeholder PNG instead of raising, and none is ever returned as if it
  were a real generation
- a timeout triggers the best-effort server-side job cancellation
- the timeout is honored when set via `AI_HORDE_TIMEOUT_SECONDS` instead
  of the function argument
- an invalid timeout (non-numeric env var, zero, negative) falls back to
  a local placeholder instead of crashing the call
- `USE_AI_HORDE` gating `get_default_image_generator()` when Cloudflare
  isn't configured
- `IllustrationAgent` accepting the AI Horde generator with no interface
  change

`tests/test_cloudflare_flux_client.py` (15 tests) covers the Cloudflare
FLUX client (§6a) with the HTTP layer mocked:
- a successful single-call generation (checks the account ID and model
  name land in the URL, and the token is sent as a bearer header, never
  in the URL or body), with the saved extension matching the real
  decoded content rather than a hardcoded `.jpg`
- missing credentials (no request is even attempted), a rejected request,
  an HTTP-200-but-`success: false` response, a response with no `image`
  field, and invalid base64 — all fall back to a local placeholder PNG,
  none is ever reported as a success
- the timeout is honored via the function argument and via
  `CLOUDFLARE_TIMEOUT_SECONDS`, with the argument taking priority
- an invalid timeout (non-numeric env var, zero, negative) falls back to
  a local placeholder instead of crashing the call
- `IllustrationAgent` accepting the Cloudflare generator with no interface
  change
- `TestProviderSelection`: Cloudflare is preferred whenever it's
  configured (with or without `USE_AI_HORDE` also set), AI Horde is used
  only when enabled and Cloudflare isn't configured, and neither returns
  `None`

`tests/test_common_image_validation.py` (19 tests) covers the shared
validation/saving helpers both providers use (`_common.py`) directly, with
genuinely Pillow-encoded fixtures (not hand-rolled magic bytes):
- a valid PNG/JPEG/GIF/WEBP (each actually produced by Pillow) each pass
  full validation
- for each format, content that still has an intact, identifiable header
  but was corrupted or truncated in its body afterwards fails Pillow's
  real decode and is correctly rejected — proving the check is a true
  decode, not a sniff that a doctored header could fool
- an HTML error page and empty content are never mistaken for an image
- `save_validated_image` picks the file's extension from the real
  detected format, and raises (writing nothing) for invalid or
  structurally-broken content

No API key or network access is required — everything above runs offline
against mock data, stub/fake LLM callables, and a mocked HTTP session.

## 9. Project Structure

```text
orchestration/          # Role B / Aya — owns GraphState and the Main Graph
    state.py             # Shared State, imported by Role C (not owned here)
    graph.py              # the Main Graph — full pipeline, all four roles wired together
role_c/
    mock_data.py
    retrieval_utils.py
    graph.py              # Role C's own graph — standalone test harness only,
                           # not a substitute for orchestration/graph.py
    agents/
        analyzer.py
        writer.py
        critic.py
        illustration.py
    diffusion/
        __init__.py          # get_default_image_generator() — picks the provider
        cloudflare_flux.py   # preferred real generator — see §6a
        ai_horde.py          # alternative real generator — see §6a
        _common.py           # shared fallback-PNG + image-validation helpers
    tests/
        test_pipeline.py
        test_ai_horde_client.py
        test_cloudflare_flux_client.py
        test_common_image_validation.py
```

## 10. Dependencies

```bash
pip install langgraph langchain-core pytest requests Pillow
```

`Pillow` is used by `role_c/diffusion/_common.py` to actually decode a
downloaded/decoded image (AI Horde, Cloudflare FLUX) before trusting it as
a real generation — not just to sniff its header — and to determine the
real format for the saved file's extension. It is not needed to build the
local fallback placeholder PNG itself (`build_placeholder_png` uses only
`struct`/`zlib` from the standard library for that), only to validate real
downloads.

(Add `langchain-openai` / `langchain-anthropic` once the team picks an LLM —
though note real LLM calls now go through Role B's
`orchestration.llm_factory.make_llm()`, which uses the `openai` package
against Groq's OpenAI-compatible endpoint, not `langchain-openai`.)
