# `doors/agent/`: LangSlice's own agent

The ADK driver of `langslice linear run FOLDER`. The tools, their descriptions
and the job statement are in `tools/`; the job is in `job/`. This note holds
the rules the driver and its environment keep.

## One environment, not a pipeline

One run is one `Stack`, one toolbox, one job statement and one ADK session that
ends at `submit`. A single section is a stack of one. There is no node graph, no
per-step agent, no single-section agent and no sub-session: looking at the whole
stack once yields the information for every task, and splitting it re-pays for
that reading.

## Lean harness

Tools return data, no interpretation in any payload. The job statement carries
what a good registration is and how a person judges it (every visible structure
of a section on its atlas region, judged by looking at the atlas borders over
the section), the job, a short "How to work" that holds for every run, the
facts no tool call shows sooner, and the rules `submit` enforces. "How to work"
says, after Nash (2026-12-03): looking is the only test of correctness; a
distinct structure the section shows and the atlas at its place does not means
the position or the cutting angle is wrong, to be fixed before fitting further;
care on positions and angles first pays off, since changing them clears the
fits on top; methods that cannot handle missing tissue need it marked with
`mark_damage`. Which tools to use, in what order, is the model's choice. Still
out of the statement: tool lists and descriptions, rules of thumb and region
names (the same text runs against every atlas, species and plane). Each tool's
description is the only place it is described.
`position.playbook` (`--position-playbook`) adds a step-by-step positioning
method; it is guidance, not enforcement.

## Not negotiable

- Gates are constraints, not coaching: a refusal states the numbers that caused
  it; a failed `submit` neither writes nor ends the run.
- One transform representation: every stored transform and fit payload carries
  `physical` (the knobs `interactive_transform` takes) next to the six
  normalized numbers, so a fit's numbers hand straight to the manual controls.
  A value left out keeps the current one.
- Corrections are data: positions, flips, rotations, angles and transforms are
  proposals on the state; the user's image files are never modified.
- The order follows the positions: `position_sections` numbers the stack by
  position after every call, so there is no ordering tool and no order gate.
- Every write is one undo step; a batch undoes as one; a landed piece of
  background work is a step of its own.
- Spend is the operator's: warnings go to the log and the trace, NEVER into a
  message or a tool reply (`spend.py`). No budget stops a run.

## Pictures and context

The OAuth lane resends the whole history on every call. A cached input token
costs about 0.13 of an uncached one, so an unchanged prefix is nearly free and
new images are most of a run's cost. Therefore:

- Images stay (`adk_plugins.WorkingSetImages`): every tool image is kept until
  500 are live, then the oldest media-bearing calls are cut in one batch to 250.
  The agent chooses later steps from earlier pictures, and a cut breaks the
  cache at the cut point, so a normal run never reaches it. A dropped picture
  can be drawn again: `zoom` takes its number.
- A tool's images ride inside its `function_call_output`; a separate user
  message would open a new turn.
- Several tool calls per model turn: one call's history cost instead of one per
  tool; they run together, the job held as each needs it (the tool pipeline's
  `_hold_job`). One `prompt_cache_key` per session.
- Rows are compact (`core.stack.status.compact_rows`): null and empty fields are
  absent from every payload.
- Prefix caching is not content addressing: a byte-identical picture appended
  later is new input. Never budget a re-sent picture as a cache hit.
