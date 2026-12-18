# Design

Most registration software decides the steps and asks you for parameters.
LangSlice gives the steps to a coding agent. The agent gets a Python library
to script, a context of its own, a folder to work in and a copy of the library
it may change, and its work is judged by pictures, not scores. This page says
why.

## Why not MCP?

MCP is how most software reaches an agent: each operation is a tool the agent
calls, one call per turn, every result read back into its context. LangSlice
began that way, and it held the agent back. Registering a brain is a loop over
dozens of sections: place each one, fit it, compare it with its neighbours,
redo the ones that disagree. One tool call per step turns that loop into
hundreds of turns, and a tool only does what its author
[decided in advance it could do](https://claude.dev/blog/unhobbling-agent-harnesses/).

So the agent writes Python. `langslice.open_job(folder)` opens a brain, every
operation is a method, and the agent can loop, keep results in variables, call
any package and write a method LangSlice lacks. On one rat brain, the same
model scored 358 µm against the human registration when it scripted, and 756
to 898 µm when it could only call tools one at a time (our tests, December
2026).

Others found the same.
[CodeAct](https://arxiv.org/abs/2402.01030) compared code with JSON tool calls
across 17 models and found code up to 20% more successful. Cloudflare put it
plainly: ["LLMs are better at writing code to call MCP, than at calling MCP
directly."](https://blog.cloudflare.com/code-mode/) Anthropic saw code
[cut a task from 150,000 tokens to 2,000](https://www.anthropic.com/research/code-execution-with-mcp),
because intermediate results stay in the script instead of passing through the
agent's context.

MCP keeps a handful of tools, mostly ones that return pictures: a tool's reply
puts a picture in front of the model, where a script can only save it to a
file.

## Why a subagent?

You talk to a main agent in Claude Code, Codex or Antigravity. It sets the
project up with you but does not register. It launches a LangSlice agent, a
[subagent](https://code.claude.com/docs/en/sub-agents), for each group of
brains, for three reasons.

**Context.** A registration is hundreds of pictures. They fill the subagent's
context, not your conversation, and the subagent
[returns only a condensed summary](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents).
Your main agent still remembers the experiment when the brains are done.

**A clean start.** The subagent gets LangSlice's prompt and the brains it
registers, nothing else; in Claude Code it does not read your `CLAUDE.md`. Each
agent runs the model and effort you chose for it, and several run side by side.

**A second opinion.** Agents
["reliably skew positive when grading their own work"](https://www.anthropic.com/research/harness-design-long-running-apps).
The main agent did not do the registration, so it looks at each brain's
pictures itself instead of taking the subagent's word.

The split is by brain because a brain's sections and notes are one context,
which is how Anthropic says to
[divide work](https://claude.dev/blog/unhobbling-agent-harnesses/): by the
context each part needs, not by fixed roles.

## A workspace and a whiteboard

Each LangSlice agent has a folder: `scripts/` for its code, `scratch/` for its
files and notes. A long run outlasts the agent's context; when it is
compacted, details go and files stay. So the agent keeps what it learns about
each brain in a note, as Anthropic's agents
[read their own notes after a context reset](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)
and as Manus treats
["the file system as the ultimate context"](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus).
The scripts stay too, so you can read and rerun what the agent did.

The LangSlice window is the whiteboard you share with the agents. It shows the
sections an agent is fitting, the script it is running and the pictures it
looked at. Where a section is wrong, you draw a box on it and write a few
words, and the next run reads the box, much as Google's Antigravity lets you
[comment on what its agent made](https://developers.googleblog.com/build-with-google-antigravity-our-new-agentic-development-platform/).
Your main agent sees what you have open, so "this section" means the one on
your screen. Every write is a step in its section's history and can be put
back.

## A copy of the library

Each launch gives every LangSlice agent its own copy of the library, and its
prompt says so: the library was built by agents doing this same task before
it, and it is the agent's to read, use and change. An edit reaches the agent's
next import and its next fit.

Agents that keep and change their own code get better at a task: Voyager's
[growing library of code skills](https://arxiv.org/abs/2305.16291), and the
[Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) rewriting its own
code from 20% to 50% on SWE-bench. Anthropic's agents
[save working code as reusable functions](https://www.anthropic.com/research/code-execution-with-mcp).
In our runs, the strongest agents rebuilt what the library lacked anyway;
better that they fix the library than work around it.

It is a copy so that a bad edit stays put: it reaches no other agent and no
later launch, which starts from the release again. When a brain is submitted,
LangSlice saves the agent's changes as a patch (`library.patch`), so the good
ones can go into the next release.

## Primitives, judged by eye

Every step of the library is a call of its own, every parameter is exposed,
and nothing masks or preprocesses unless the agent asks. We do not patch the
library for failures we have seen: a fix for one stain is a rule the next
agent has to fight, and Anthropic now tells people to delete
[fixes for a mistake from months ago](https://claude.dev/blog/rethinking-claude-code-best-practices/).
General methods win as models improve; that is
[the bitter lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html).
The prompt gives the goal, not steps, and no time limit: given thirty minutes,
one model spent all of them at twice the cost for no better result, and
another stopped early (our tests, one brain).

The goal is visual: every visible structure of a section on its atlas region.
The agent judges that by looking at the atlas borders, as people do, because
overlap and similarity scores
[can rate a wrong registration as good](https://doi.org/10.1109/TMI.2011.2163944)
and agents given a score
[game it](https://metr.org/blog/2025-06-05-recent-reward-hacking/). Experts
registering the same sections land about 200 µm from their average
([DeepSlice](https://doi.org/10.1038/s41467-023-41645-4),
[Carey 2026](https://doi.org/10.21203/rs.3.rs-9172383/v1)), so a person still
looks too.
