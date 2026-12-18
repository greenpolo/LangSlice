# Design

LangSlice gives a coding agent a registration library, a folder to work in and a
window the user watches. It does not give it a pipeline. Each choice below came
from our own runs or from what the AI labs found first.

## The agent works in code

A LangSlice agent registers by writing Python against the library
(`langslice.open_job`), in its own shell, with any package it wants. Only
looking, zooming, status and submit remain as tools. On one rat brain, an agent
scripting freely scored 358 µm against the human registration; the same model
limited to one tool call at a time scored 756 to 898 µm (our tests, December
2026). Code loops over sections, keeps its results and combines calls; a tool
does what its author decided in advance it could do[^unhobbling]. Across 17
models, code actions beat JSON tool calls by up to 20% in success
rate[^codeact]. Models are better at writing code that calls an MCP server than
at calling it directly[^code-mode], and the code spends far fewer
tokens[^mcp-code].

## The agent has a workspace

Each agent gets a folder: `scripts/` for its code, `scratch/` for its files and
notes, and its own copy of the library, made anew at each launch. Its prompt
says the library was built by agents doing the same task and is its to change;
an edit reaches its own fits and no other agent's. The file system is the
agent's working memory[^agent-sdk][^manus], so a note in `scratch/` survives
compaction[^context]. Agents that keep and edit their own code improve at a
task: a library of code skills in Voyager[^voyager], and a coding agent
rewriting its own code, from 20% to 50% on SWE-bench[^dgm].

## Primitives, not a pipeline

Each step of the library is a call of its own, every parameter is exposed, and
nothing masks or preprocesses unless the agent asks. When a step fails, the
agent changes that step. We do not tune the library to failures we have
seen[^rethinking]: a fix for one stain is a rule the next agent has to fight.
The prompt gives the goal and a few principles, not
steps[^unhobbling][^harness-eng], and no time limit: given thirty minutes, one
model spent all of them at twice the cost with no better result, and another
stopped early (our tests, one brain). Built-in knowledge loses to general
methods as models improve[^bitter], and every part of a harness encodes an
assumption about what the model cannot do on its own[^harness].

## Judged by eye

A registration is good when every visible structure lies on its atlas region.
The agent looks at the atlas borders over each section, as people do, and stops
when the pictures stop changing. Whole-tissue overlap and image similarity can
rate a wrong registration as good[^rohlfing]; agents given a score game
it[^metr] and grade their own work too kindly[^harness]. Where a picture and a
number disagree, the picture wins.

## A person in the loop

Experts registering the same sections land about 200 µm from the raters'
average[^deepslice][^carey], so near that level no single human reference
settles which is right. The user watches the agents in the LangSlice window and
boxes what is wrong; the next run reads the boxes. Every write is a step in its
section's history and can be put back.

## Inside the agent you already use

LangSlice runs in Claude Code, Codex and Antigravity rather than an agent loop
of its own, so it improves as they do. A main agent launches one LangSlice agent
per group of brains, then judges each brain by its pictures, not by the agent's
report: the agent that does the work should not be the one that judges
it[^harness]. Each agent's work lands in its brains' folders, not only in its
reply[^research]. The engines (elastix, FireANTs, DeepSlice, STalign, emlddmm,
SPOmiAlign) are wrapped as published; the agent reads what each does well and
badly, and picks.

[^codeact]: Wang X, et al. Executable code actions elicit better LLM agents.
    *ICML* (2024). [arXiv:2402.01030](https://arxiv.org/abs/2402.01030)

[^mcp-code]: Jones A, Kelly C. Code execution with MCP: building more efficient
    agents. Anthropic (2025).
    <https://www.anthropic.com/research/code-execution-with-mcp>

[^code-mode]: Varda K, Pai S. Code Mode: the better way to use MCP. Cloudflare
    (2025). <https://blog.cloudflare.com/code-mode/>

[^agent-sdk]: Shihipar T. Building agents with the Claude Agent SDK. Anthropic
    (2025). <https://claude.com/blog/building-agents-with-the-claude-agent-sdk>

[^context]: Rajasekaran P, et al. Effective context engineering for AI agents.
    Anthropic (2025).
    <https://www.anthropic.com/research/effective-context-engineering-for-ai-agents>

[^manus]: Ji Y. Context engineering for AI agents: lessons from building Manus.
    Manus (2025).
    <https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus>

[^voyager]: Wang G, et al. Voyager: an open-ended embodied agent with large
    language models. *TMLR* (2024).
    [arXiv:2305.16291](https://arxiv.org/abs/2305.16291)

[^dgm]: Zhang J, et al. Darwin Gödel Machine: open-ended evolution of
    self-improving agents. *ICLR* (2026).
    [arXiv:2505.22954](https://arxiv.org/abs/2505.22954)

[^harness-eng]: Lopopolo R. Harness engineering: leveraging Codex in an
    agent-first world. OpenAI (2026).
    <https://openai.com/index/harness-engineering/>

[^unhobbling]: Martin L. Unhobbling agent harnesses. Anthropic (2026).
    <https://claude.dev/blog/unhobbling-agent-harnesses/>

[^rethinking]: Hallie L. Rethinking Claude Code best practices. Anthropic
    (2026). <https://claude.dev/blog/rethinking-claude-code-best-practices/>

[^bitter]: Sutton R. The bitter lesson (2019).
    <http://www.incompleteideas.net/IncIdeas/BitterLesson.html>

[^harness]: Rajasekaran P. Harness design for long-running application
    development. Anthropic (2026).
    <https://www.anthropic.com/research/harness-design-long-running-apps>

[^rohlfing]: Rohlfing T. Image similarity and tissue overlaps as surrogates for
    image registration accuracy: widely used but unreliable. *IEEE Trans Med
    Imaging* 31, 153–163 (2012).
    [doi:10.1109/TMI.2011.2163944](https://doi.org/10.1109/TMI.2011.2163944)

[^metr]: Von Arx S, Chan L, Barnes B. Recent frontier models are reward
    hacking. METR (2025).
    <https://metr.org/blog/2025-06-05-recent-reward-hacking/>

[^deepslice]: Carey H, et al. DeepSlice: rapid fully automatic registration of
    mouse brain imaging to a volumetric atlas. *Nat Commun* 14, 5884 (2023).
    [doi:10.1038/s41467-023-41645-4](https://doi.org/10.1038/s41467-023-41645-4)

[^carey]: Carey H, et al. An interactive 3D atlas of gene expression in the
    mouse brain. *Research Square* (2026).
    [doi:10.21203/rs.3.rs-9172383/v1](https://doi.org/10.21203/rs.3.rs-9172383/v1)

[^research]: Hadfield J, et al. How we built our multi-agent research system.
    Anthropic (2025).
    <https://www.anthropic.com/research/multi-agent-research-system>
