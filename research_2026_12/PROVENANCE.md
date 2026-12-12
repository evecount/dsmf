# Legacy preservation and provenance

- Repository: `evecount/dsmf`
- Preserved base commit: `b635714171071976be1a16b7b52092f1a8e15c1d`
  (main, 2026-05-07T20:44:19Z, verified before this branch was created)
- This branch adds only `research_2026_12/`. No May file was modified,
  moved, deleted, or rewritten, and no history was rewritten.

## Gwen's intended idea, in her words (13 December 2026)

> How I envision that was that it gives the sigmoid curve granularity
> over certain or multi-vari functions within the sigmoid

## What is original and what is December formalisation

The May code implemented a one-input nested sigmoid with additional
rotational and scaled-slope terms in `forward`; its recursion setting was
not used by that forward pass. It did **not** implement the granular,
multivariate, context-controlled idea above.

In December 2026, Gwen clarified the intent; Muse and Codex critiqued the
legacy curve and formalised the separate DSMF-N and granular-mixture tests
in this directory. Those formalisations must not be read back into the May
work as though it always contained them. Agreement between Muse and Codex
on the design is not empirical evidence.
