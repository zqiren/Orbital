<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/screenshots/orbital-logo.png" alt="Orbital" width="80">
</p>

<h1 align="center">Orbital</h1>
<h3 align="center">Context is yours. Agents are replaceable.</h3>
<p align="center"><strong>Open-source context steward · Agent workbench</strong><br>Turns the context scattered across agents into your personal asset.</p>

<p align="center">
  <a href="https://github.com/zqiren/Orbital/releases/latest/download/Orbital-Setup.exe"><img src="https://img.shields.io/badge/Windows-Download_.exe-0078D6?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0iI2ZmZiIgZD0iTTMgNC42bDcuNi0xLjA1djcuMzVIM3ptOC41LTEuMkwyMSAyLjF2OC44aC05LjV6TTMgMTIuMWg3LjZ2Ny4zNUwzIDE4LjR6bTguNSAwSDIxdjguOGwtOS41LTEuM3oiLz48L3N2Zz4=" alt="Download the Windows installer (.exe)"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/zqiren/Orbital/releases/latest/download/Orbital-macOS.dmg"><img src="https://img.shields.io/badge/macOS-Download_.dmg-000000?style=for-the-badge&logo=apple&logoColor=white" alt="Download the macOS installer (.dmg)"></a>
</p>

<p align="center">Visualization of your growing context asset, funded by every token you spend</p>

<p align="center"><img src="docs/screenshots/project-tree.png" alt="An Orbital project page in the Tree view, light mode: a token total of 3.85B and the sessions each agent ran, above a tree standing on four roots labelled Goals, Now, Decisions and Lessons, with a branch for each folder and a leaf for each file, coloured by the agent that wrote it" width="100%"></p>
<p align="center"><strong>Not one token wasted.</strong><br>Every token settles into context you can reuse.</p>

<p align="center"><img src="docs/screenshots/project-orbit.png" alt="The same project in the Orbit view, dark mode: a galaxy of points, one per file, coloured by agent and gathered into named clusters by folder" width="100%"></p>
<p align="center"><strong>However much context there is, a new session reads only what matters most.</strong><br>Kept current against the project's goals. No re-reading the project. Pick it up any time.</p>

Every token you spend with an agent leaves context behind: a decision, a lesson, a file. Normally that stays locked inside each agent's sessions and cloud memory. Orbital hands it back to you and keeps it growing and in order, as a context asset that is yours alone.

## Your context, organised and managed, ready for any agent to take over

### 1. Use any agent you already have

Orbital runs the agents already installed and signed in on your computer, on the plans you already pay for: Claude Code, Codex, Cursor, Antigravity, Kimi Code, MiniMax Code, Pi and other CLI agents. You can also add an API key and let Orbital's own agent manage the context and hand work to the others.

<p align="center"><img src="docs/screenshots/agent-picker.png" alt="The agent picker open in a conversation: Orbital, Antigravity, Claude Code with 76% of its week left, Codex with 91% of its 5-hour window left and a card with its plan's usage bars, Cursor, DeepSeek Harness, MiniMax Code marked limit reached, and Pi" width="100%"></p>

### 2. Any agent can pick up from any other

Out of usage? A newer model? Another agent better at this kind of work? Switch in the same conversation and carry straight on.

<p align="center"><img src="docs/screenshots/agent-switch.gif" alt="In one Orbital conversation MiniMax Code stops with a usage limit; the user opens the agent picker, switches to Codex and says keep going, and Codex writes the release note from the project's saved decisions" width="100%"></p>

### 3. Any agent can call other agents for help

Tell Claude Code to have Codex review its fix. It hands the task over itself, Codex starts from the same project context, and the review comes back into the same conversation. You stop being the clipboard between them.

<p align="center"><img src="docs/screenshots/agent-call.gif" alt="In one Orbital conversation the user types one line asking Claude Code to draft a release note and have Codex review it; Claude Code writes the note, a card with the Codex logo appears as it hands the review over, and Claude Code reports the result" width="100%"></p>

### 4. What every agent learns and makes, any agent can reuse

Never reinvent the wheel. Every token adds up to an asset you can reuse.

After every round of work Orbital records what changed into plain files in the project folder: goals, where things stand (`PROJECT_STATE.md`), decisions (`DECISIONS.md`), lessons (`LESSONS.md`), and everything the agents made. It replaces what went stale and archives what got old, so the memory keeps growing but stays short enough for an agent to read in full. You never tidy it.

<p align="center"><img src="docs/screenshots/project-orbit-folder.png" alt="The Orbit view with one folder chosen: its stars stay lit and a list of the folder's files slides up, each with the agents that wrote it" width="100%"></p>

## Interoperable context, on your own computer

The [Interoperable Context letter](https://interoperable-context.org/letter) (Notion, OpenAI, Microsoft and Nvidia, December 2026) says people should be able to choose new AI tools without losing the context they have built. Orbital already does this for the agents on your computer, with plain files in the project folder:

| Context | In Orbital |
|---|---|
| Instructions | `orbital/instructions/`, plus an `AGENTS.md` at the project root for agents you open outside Orbital |
| Skills | `SKILL.md` folders from the project and from `~/.claude/skills`, `~/.codex/skills` and `~/.agents/skills`, in one list you can hand to any agent |
| A shared knowledge base | `PROJECT_STATE.md`, `DECISIONS.md`, `LESSONS.md` and `INDEX.md`, updated after every round of work |
| Documents and artifacts | Saved in the project folder and indexed, one line per path |
| Tools | A connector you sign in to once is served to your agents through one MCP server |
| Memory and conversation history, which the letter leaves out | Every session is kept in full in `orbital/sessions/`. Switch agents in mid-conversation and the next one gets a recap plus the paths of the full logs |

More at [orbital.top/en/interoperable-context](https://orbital.top/en/interoperable-context/). Orbital is an independent project, not affiliated with the working group.

## Start in three steps

1. **Download and open.** macOS (Apple Silicon, 13 or later, signed and notarized) or Windows 10/11.
2. **Orbital finds your agents** and imports the projects you already did with them.
3. **Keep working** in whichever agent you like, or send any task from the Workbench and let Orbital pick the project and the agent.

<p align="center"><img src="docs/screenshots/workbench.png" alt="The Workbench: one box to send any task, with project and agent set to Auto, above a list of cards from Claude Code, MiniMax Code, Orbital and Codex across two projects, one of them a question with four one-tap answers" width="100%"></p>

Also:

1. Scheduled tasks
2. Task routing
3. Orbital is an agent itself: bring any API key

Feature by feature: the [user guide](https://orbital.top/en/guide/). Architecture, comparison and development: [under the hood](docs/UNDER-THE-HOOD.md).

On Windows the installer isn't code-signed yet, so SmartScreen asks once: **More info → Run anyway**. Agent commands run under a separate low-privilege account, [explained here](docs/UNDER-THE-HOOD.md#the-agentos-worker-account-windows).

<details>
<summary>Run from source</summary>

```bash
git clone https://github.com/zqiren/Orbital.git && cd Orbital
pip install -e ".[desktop]"                 # Python 3.11+
cd web && npm install && cd ..              # Node.js 18+
python -m uvicorn agent_os.api.app:create_app --factory --port 8000
cd web && npx vite --host 127.0.0.1 --port 5173   # second terminal
```

Open `http://localhost:5173`.
</details>

## Community

<p align="center">
  <a href="https://discord.gg/57v7dku8JU"><img src="https://img.shields.io/badge/Discord-Join_the_community-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join the Orbital Discord"></a>
</p>
<p align="center">
  <img src="docs/screenshots/wechat-qr.png" alt="WeChat QR code: add the author and get pulled into the Orbital user group" width="150"><br>
  <em>WeChat: scan to add me, I'll pull you into the user group</em>
</p>

## Sponsors

<p align="center">
  <a href="https://watcha.cn"><img src="docs/screenshots/watcha-logo.png" alt="Watcha (观猹)" width="96"></a>
</p>

Sponsored by **[Watcha (观猹)](https://watcha.cn)**, the team behind **[TokenDance (词元跳动)](https://tokendance.space)**. New users in mainland China can sign in to TokenDance with one tap during setup and start on free tokens.

## Telemetry

One anonymous aggregate per day: counters only, never prompts, files or paths. See exactly what is sent, and turn it off, in **Settings → Data & privacy**. Schema: [docs/TELEMETRY.md](docs/TELEMETRY.md).

## License

[GPL-3.0](LICENSE)
