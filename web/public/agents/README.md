# Agent avatar assets

Vendor marks served at `/agents/<slug>.svg` and referenced from
`web/src/utils/agentIcons.ts` (`AgentIcon.src`). `MessageAvatar` prefers these
images and falls back to the brand-coloured monogram badge if one fails to load,
so a missing or broken file degrades rather than breaking the row.

## Source

Every file comes from **[lobehub/lobe-icons](https://github.com/lobehub/lobe-icons)**,
`packages/static-svg/icons/`, fetched from `raw.githubusercontent.com` at the
`master` tip on 2026-08-11. That repository is **MIT licensed** (© 2023 LobeHub).

| File | Upstream file | Mark |
|---|---|---|
| `claude-code.svg` | `claude.svg` | Anthropic / Claude |
| `codex.svg` | `openai.svg` | OpenAI |
| `cursor.svg` | `cursor.svg` | Cursor |
| `gemini.svg` | `gemini.svg` | Google Gemini |
| `grok.svg` | `grok.svg` | xAI / Grok |
| `dsh.svg` | `deepseek.svg` | DeepSeek (Harness) — fetched 2026-08-14; upstream ships `currentColor`/`1em`, normalized here to the baked brand fill `#4D6BFE` + 24px box to match the older vendored files |
| `codebuddy.svg` | `codebuddy.svg` | Tencent CodeBuddy — fetched 2026-09-13; upstream ships `currentColor`/`1em`, normalized here to Tencent blue `#0052D9` + 24px box |
| `pi.svg` | `pi.svg` | Earendil Pi — fetched 2026-09-16; upstream ships `currentColor`/`1em`, normalized here to pi.dev's mark colour `#111111` + 24px box. lobe-icons titles it "Pi Agent" with description `https://pi.dev`, and its geometry matches pi.dev's own `favicon.svg` scaled into the 24px box — this is Earendil's Pi, not Inflection's |
| `kimi.svg` | `kimi.svg` | Moonshot Kimi (Kimi Code) — fetched 2026-10-11; upstream ships `currentColor`/`1em`, normalized here to black `#000000` (Kimi's own mark is black) + 24px box |
| `minimax.svg` | `minimax.svg` | MiniMax (MiniMax Code) — fetched 2026-10-11; upstream ships `currentColor`/`1em`, normalized here to MiniMax magenta `#E2167E` (the leading stop of the vendor's brand gradient) + 24px box |
| `copilot.svg` | `githubcopilot.svg` | GitHub Copilot (GitHub Copilot CLI) — fetched 2026-12-03; upstream ships `currentColor`/`1em`, normalized here to black `#000000` (GitHub's own mark is black) + 24px box |
| `opencode.svg` | `opencode.svg` | OpenCode — fetched 2026-12-03; upstream ships `currentColor`/`1em`, normalized here to black `#000000` (OpenCode's own mark is black) + 24px box |
| `cline.svg` | `cline.svg` | Cline — fetched 2026-12-03; `currentColor`/`1em` normalized to black `#000000` + 24px box |
| `devin.svg` | `devin.svg` | Cognition Devin — fetched 2026-12-03; `currentColor`/`1em` normalized to black `#000000` + 24px box |
| `goose.svg` | `goose.svg` | Block Goose — fetched 2026-12-03; `currentColor`/`1em` normalized to black `#000000` + 24px box |
| `kiro.svg` | `kiro.svg` | Kiro — fetched 2026-12-03; `currentColor`/`1em` normalized to Kiro purple `#9046FF` (the fill of upstream `kiro-color.svg`) + 24px box |
| `qwen.svg` | `qwen.svg` | Qwen (Qwen Code) — fetched 2026-12-03; `currentColor`/`1em` normalized to `#082DFF` (the fill of upstream `qwen-color.svg`) + 24px box |

Grok Build reuses `grok.svg`. lobe-icons has no mark for Factory Droid,
Augment Auggie or oh-my-pi (checked 2026-12-03), so those three show grey
letters pinned in `agentIcons.ts` (AU, DR, OM).

## Local modifications

Each file was edited in exactly two mechanical ways; the path geometry is
untouched.

1. The root `fill="currentColor"` was pinned to a literal colour. **`currentColor`
   does not inherit through an `<img>` tag** — an SVG loaded as an image is an
   independent document with no access to the host page's CSS, so the keyword
   would resolve against the UA's initial `color` rather than ours. Pinning makes
   the render deterministic. Colours used: Claude `#D97757`, Gemini `#4285F4`,
   and `#000000` for Codex/Cursor/Grok (each vendor's own mark is black).
2. `width`/`height` changed from `1em` to `24` to match the `viewBox`, giving the
   `<img>` a sane intrinsic size.

Every file was validated on import: starts with `<svg`, contains no `<script>`,
no `onload`/`javascript:` attributes, and is under 50 KB.

## Trademark note

These are third-party trademarks used nominatively to identify which vendor's
agent a chat row belongs to. They are not Orbital marks and imply no endorsement.
If a vendor's brand guidelines require removal, delete the file — the monogram
fallback in `agentIcons.ts` takes over automatically with no code change.

Orbital's own management agent does not use this directory; it reuses the app
icon at `/icon-192.png`.

## Upstream licence (reproduced per the MIT notice requirement)

This file ships inside the built SPA alongside the assets it covers, which is
what satisfies "included in all copies or substantial portions of the Software".

```
MIT License

Copyright (c) 2023 LobeHub

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
