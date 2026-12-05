# ORACLE

A local, multi-strategy reasoning engine in Python. Every question is routed through a
panel of exact solvers; whichever can *prove* an answer wins. Open-ended questions fall
through to a local LLM (via [Ollama](https://ollama.com)) using chain-of-thought with
self-consistency voting. Everything runs on your own machine.

## Install
```bash
pip install -e .            # the `oracle` command
```
That's all. **ORACLE fetches whatever else it needs by itself**, with progress shown:

| Missing | What ORACLE does |
|---|---|
| Python packages (SymPy, pywebview, a Linux window backend) | installs them with pip |
| Ollama (the local model runtime) | downloads a portable copy into ORACLE's own data folder; no installer or admin rights |
| Ollama not running | starts it in the background, and stops it again when ORACLE closes |
| A reasoning model | pulls one sized to your memory: `llama3.2:3b` (<12 GB RAM), `llama3.1:8b` (12–30 GB), `qwen2.5:14b` (30 GB+) |
| Microsoft WebView2 (older Windows) | installs it silently for the desktop window |
| A native window can't open at all | opens in your browser instead of failing |

The desktop app starts fetching at launch, so it's usually ready by your first open question.
From the terminal it happens on your first open question, or all at once with `oracle setup`.
The model download is large (about 2–9 GB) and happens once. If a step fails, ORACLE says why,
offers **Retry**, and keeps answering math, logic and deduction meanwhile.

Already have Ollama? ORACLE uses it, and any model you choose with `-m` or `ORACLE_MODEL`.
To turn off all automatic fetching, set `ORACLE_NO_AUTO_SETUP=1`.

## Desktop app
```bash
oracle app                # opens ORACLE in its own window
```
### Double-clickable app (no terminal)
Download **ORACLE-Setup.exe** (Windows) or **ORACLE-macOS.zip** from the repository's
[Releases](../../releases) page, unzip, and open:

- **macOS:** drag `ORACLE.app` to Applications. The app is unsigned, so the first time
  right-click it → **Open** → **Open**.
- **Windows:** run `ORACLE-Setup.exe`. It installs for your user without admin rights, adds
  Start menu and desktop shortcuts, launches ORACLE, and registers an uninstaller under
  *Settings → Apps*. The installer is unsigned, so if SmartScreen warns choose **More info → Run anyway**.

If ORACLE ever fails to start it shows a message, and the details are in its log:
`%LOCALAPPDATA%\ORACLE\oracle.log` (Windows) or `~/Library/Logs/ORACLE/oracle.log` (macOS).

- **CachyOS / Arch Linux:** download `oracle-engine-<version>-1-x86_64.pkg.tar.zst` and run
  `sudo pacman -U oracle-engine-*.pkg.tar.zst`. pacman installs what it needs (WebKitGTK for the
  window, GStreamer for playback, ffmpeg, Vulkan loader). ORACLE appears in the app menu, and
  `oracle` works in a terminal (`oracle "question"`, `oracle` for interactive, `oracle app`,
  `oracle setup`). Remove with `sudo pacman -R oracle-engine`; your models and history in
  `~/.local/share/oracle` are kept.

**AMD GPUs on Linux** (e.g. a Radeon RX 7900 XTX) are used automatically: Ollama's ROCm build for
the language, coding and vision models, the Vulkan build of stable-diffusion.cpp for images and
video (install `vulkan-radeon`; CachyOS has it by default), and PyTorch's ROCm build for songs.
ORACLE picks the card with the most video memory, so integrated graphics are ignored. If you
already run Ollama from pacman (`ollama-rocm`), ORACLE uses it.

To build it yourself: `pip install ".[app]" pyinstaller && pyinstaller packaging/oracle.spec`
(the result is in `dist/`).

Prefer a browser tab? `oracle serve` opens the same interface at http://127.0.0.1:7777.
One question box docked at the bottom, answers marked **PROVEN** (exact solver),
**TESTED** (code that passed its tests) or **LIKELY** (local model), a confidence bar,
folding step-by-step reasoning, readable math (x², √π, ∞), the model's reasoning streamed
live, hints showing which engine will handle your question, and saved history.

**Appearance** (⚙, top right), remembered between launches:
- **Themes:** Nebula (starlit violet and gold), Obsidian (minimal black), Aurora (moving
  teal light), Parchment (warm light, serif), Daylight (clean light), Phosphor (green
  terminal with scanlines), or Match system (light or dark with your OS)
- **Text size** 80–160%: slider, `Ctrl` `+`/`−`/`0`, or `Ctrl` + mouse wheel. Everything
  also scales with the window, so large monitors get larger text
- **Reading width** (comfortable, wide, full), **reading font** (serif, sans, mono),
  **spacing** (comfortable, compact) and **motion** (full, calm, still)

The desktop window remembers its size and position. Shortcuts: `Enter` ask,
`Shift`+`Enter` new line, `↑` recall last question, `Ctrl`+`K` focus the box, `Esc` close panels.
It only listens on your own machine and needs no extra packages.

![ORACLE](docs/answers.png)

## Terminal
In interactive mode (`oracle` with no question), use `:why`, `:silent`, `:brief`,
`:history`, `:help`, `:quit`. Set `NO_COLOR=1` to turn off colors.

## Use
```bash
oracle "solve x^2 - 5x + 6 = 0"
oracle -s "Is 1000003 prime?"          # silent mode: answer only
oracle --no-llm "p -> q, p entails q"  # symbolic solvers only
oracle -m qwen2.5 -n 5 "Why is the sky blue?"
oracle                                  # interactive
```
Environment: `ORACLE_MODEL`, `ORACLE_CODE_MODEL`, `OLLAMA_HOST`, `ORACLE_NO_WEB`, `ORACLE_NO_AUTO_SETUP`.

## Reasoning engines
| Engine | Method | Examples |
|---|---|---|
| arithmetic | safe AST evaluation, exact rationals, plain-English operators | `What is 2^10 + 1/3?`, `15% of 200`, `7 times 6`, `10 choose 3`, `5 factorial` |
| number-theory | Miller-Rabin, Pollard's rho, Euclid | `factor 360`, `gcd of 48 and 180`, `100th fibonacci` |
| symbolic-algebra | SymPy | `solve x + y = 10, x - y = 2`, `derivative of sin(x^2)`, `integrate x^2 from 0 to 1`, `limit of sin(x)/x as x -> 0`, `factor x^2-1` |
| propositional-logic | full truth-table model checking | `Is (p -> q) \| (q -> p) a tautology?`, `p -> q, q entails p` |
| categorical-deduction | forward chaining, transitivity, modus tollens | `All men are mortal. Socrates is a man. Is Socrates mortal?` |
| unit-conversion | length, mass, time, volume, speed, data, temperature | `convert 5 km to miles`, `how many feet in a mile`, `100 F to C` |
| constraint-search | backtracking CSP with pruning | `find x, y between 1 and 20 such that x + y = 15 and x * y = 56` |
| code | coding model writes code and tests, runs them in a sandbox, repairs until they pass | `write a python function that returns the nth prime`, `fix this code: …`, `implement binary search in Rust` |
| design | page/interface/graphic as self-contained HTML, live preview, visual + accessibility checks, repair | `design a landing page for a coffee subscription`, `make a login form`, `create a logo for ORACLE` |
| image | prompt writing + SDXL-Lightning on your GPU | `paint a lighthouse at dusk, oil painting` |
| video | Wan 2.2 text/image-to-video, or painted-shot slideshows | `make a video of waves at sunset`, `make a slideshow of a cozy autumn cabin` |
| music | ACE-Step songs with vocals, or composed pieces (MIDI arranger + SoundFont) | `make a song about summer love`, `compose a calm piano piece` |
| local-llm | CoT + self-consistency majority vote | anything else |

Each answer reports its solver, confidence, and reasoning trace.

## Images
Ask for a picture ("paint a lighthouse at dusk, oil painting", "generate a phone wallpaper of
the northern lights") and ORACLE paints it on your own GPU:

- The language model first expands your request into a detailed image prompt (subject,
  composition, lighting, palette, medium) and picks the shape: square, portrait,
  landscape or wide.
- The image engine is [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp);
  the model is **SDXL-Lightning** (1024-px images in 4 steps). Both download automatically
  the first time (about 7.5 GB, resumable), with progress shown.
- Before painting, language models are unloaded from the GPU so an 8 GB card has room.
- In the window: live step-by-step progress, click to view full size, **2 variations**
  (same prompt, new seeds), **save** to `Pictures/ORACLE`, **copy prompt**. Pictures are
  kept in history. In the terminal the image is saved and its path printed.

Speed: on an NVIDIA RTX 30-series card expect a few seconds per image. Apple Silicon is
slower but usable; a computer without a supported GPU paints on the CPU, which takes
minutes per image. Logos and icons still come from the design engine as crisp SVG.

## Video
Three ways to get a clip, all on your own GPU:

| Ask | What happens | Time on an RTX 3070-class card |
|---|---|---|
| "make a video of a slow drone shot over a misty forest" | **Text to video** with Wan 2.2 TI2V-5B: one continuous ~2–3 s shot (832×480 at 24 fps; portrait and square too). The language model rewrites your request as a motion-aware prompt. | several minutes |
| **▶ animate** on any painted picture | **Image to video**: the same model brings that picture to life, keeping its composition | several minutes |
| "make a slideshow of a cozy autumn cabin" | **Slideshow**: the language model plans 4 shots, the image engine paints them, and they're joined with slow pans, zooms and crossfades into a ~12 s 1280×720 MP4. Not real motion, but fast and sharp. | under a minute |

- Ask for "short" or "longer" clips, or "vertical"/"for TikTok" for portrait.
- The video model (~11 GB: model, decoder and text encoder) downloads automatically the
  first time; memory-saving options (CPU offload, text encoder on CPU, flash attention,
  tiled decoding) keep a 5B model within an 8 GB card.
- Clips play in the answer card (seekable), **↻ another take** re-films with a new seed,
  **save** copies to `Videos/ORACLE`. ffmpeg ships inside ORACLE.
- If a model download address ever changes, put a corrected `video-model.json` in
  ORACLE's data folder (`image/video-model.json`) without waiting for a new release.

Expect short clips with simple motion: local video models are weak at hands, faces in
motion, text and complex action, so a few takes are normal.

## Music
Two engines, both local:

| Ask | Engine | Result |
|---|---|---|
| "make a song about summer love with female vocals", "write a lo-fi hip-hop track about late-night coding" | **ACE-Step** (Apache 2.0) | A produced song, sung from lyrics the language model writes (or yours: "…with lyrics: …"), or instrumental. Roughly 20–60 s to render a minute on an RTX 3070-class card. |
| "compose a calm piano piece", "generate an 8-bit chiptune", "compose a melody in D minor" | **ORACLE's composer** | The language model plans tempo, key, sections, chord progressions and instruments; a built-in arranger writes drums, bass, chords and melody that always fit. Played through a General MIDI SoundFont in seconds. Sounds like a keyboard/game score rather than a studio recording, but you also get the **MIDI** file to edit in any DAW. |

In the answer card: play, click the waveform to seek, **↻ another take**, edit the lyrics
and **re-render**, turn a composed piece into a full song, and save MP3/WAV/MIDI to
`Music/ORACLE`. Pieces are levelled to −14 LUFS.

First use: the composer downloads its instrument sounds (MuseScore General, ~200 MB). The
song engine builds a private Python environment inside ORACLE's data folder (portable
Python, PyTorch for your GPU, ACE-Step) and fetches its model, several GB in total, once,
with progress shown; nothing else on your computer is touched. Download locations can be
corrected without a new release via `music/song-engine.json`.

## Attachments
Add photos, videos and files to a question with **📎**, by dragging them onto the window,
or by pasting (Ctrl+V). Each shows as a chip you can remove before asking.

| Attach | Ask | ORACLE |
|---|---|---|
| a photo or screenshot | "what does this say?", "what's wrong with this chart?" | looks at it with a local vision model (Qwen2.5-VL, fetched on first use) |
| a photo | "turn this into a watercolor painting", "make it cyberpunk" | restyles it with the image engine, keeping its composition ("subtle" or "completely" change how far) |
| a photo | "animate this" | turns it into a short video |
| a screenshot | "design a page like this" | describes it with the vision model, then builds it with the design engine |
| a video | "what happens in this video?" | samples 6 frames across the clip for the vision model |
| PDF, Word, text, CSV, JSON, code… | "summarise this", "what changed in Q2?" | reads them and answers with citations (file, page) |
| code files | "fix the bug", "refactor this" | the coding engine works on them and tests the result |

Audio isn't understood yet (it's flagged and skipped). Files up to 512 MB; up to ~120,000
characters of document text are read per question. From the terminal: `oracle -a report.pdf
"summarise this"` (repeat `-a` for more files).

## Conversations
Every question continues the current conversation, so follow-ups build on what came before:

| After… | Say | ORACLE |
|---|---|---|
| a painted image | "make it darker", "add a moon" / "another one" | restyles that image / paints a fresh one |
| a design | "make the header blue" | revises that page and re-runs the design checks |
| code | "add type hints", "now make it async" | changes that code and re-tests it |
| a song | "make it faster", "change the chorus" | re-renders it, keeping what you didn't ask to change |
| any answer | "why?", "tell me more", "explain point 2" | answers with the conversation in mind |
| math | "now integrate it" | rewrites it as "integrate x² − 5x + 6" and solves it exactly |
| an attached PDF | "what about page 3?" | still has the file |

The language model rewrites each follow-up into a self-contained request (shown under *show
reasoning*). **↪ reply** on any answer aims your next question at that one. Conversations are
saved and listed in the side panel (☰); click one to reopen and continue it. **✎** or
`Ctrl`+`Shift`+`O` starts a new one. In the terminal's interactive mode the conversation is
remembered too (`:new` starts over).

## Stopping
While ORACLE works, the send button becomes **■ Stop** (or press **Esc**). Stopping kills
whatever is running (image, video and song engines, the code sandbox, downloads) and cuts
off the model mid-answer; the card keeps what had been written so far.

## Web search
Open questions search the web first, so answers can cover recent events and specifics a
local model doesn't know. ORACLE searches DuckDuckGo (falling back to Wikipedia; neither
needs an account or key), reads the top three pages, strips menus, ads and cookie banners,
and hands the model the article text together with today's date. The answer cites its
sources inline as [1], [2]…, which are clickable, and lists them under the answer. An
answer that cites them is labelled **SOURCED**; one that doesn't is plain **LIKELY**.

- Math, logic, deduction, code and designs never search, nor do creative requests
  ("write a poem…", "translate…").
- Turn it off with the **🌐 web search** switch under the question box (or in ⚙
  Appearance), `oracle --no-web`, or `ORACLE_NO_WEB=1`. While it's off, nothing leaves
  your computer except the one-time model download.
- Only your question is sent to the search provider. Offline, or if both providers
  refuse, ORACLE says so and answers from the model's own knowledge.
- Web pages can be wrong; the model is told to prefer reputable sources and to say when
  they disagree, and you can always open the sources yourself.

## Coding
Ask for code in plain words, or paste code with a question. ORACLE switches to a
coding model (`qwen2.5-coder`, sized to your memory and fetched automatically the
first time; override with `ORACLE_CODE_MODEL`), then for **Python**:

1. writes the solution (you watch it appear)
2. writes independent tests for it
3. runs both in a sandbox, reporting each test
4. sends any failures or crashes back to the model to fix, up to 3 rounds

Answers are labelled **TESTED · 5/5** only when every test passes, **FAILING TESTS**
if they still fail after 3 rounds, and **UNTESTED** for other languages, which ORACLE
writes but does not run. Expand *show reasoning* to see the tests and each round.

The sandbox is a separate process in an empty temporary folder with a 10-second limit,
memory and CPU limits (Linux/macOS), and blocks network access, starting programs,
`ctypes`, and writing or deleting files outside its folder. It is a strong safety net for
model-written code, not a guarantee against deliberately malicious code.

## Design (UI/UX, pages, graphics)
Ask for a page, screen, component, logo or icon. The design engine has the coding model
build one self-contained HTML document to a design brief: spacing and type scales as
CSS variables, a restrained palette, responsive layout from 360 to 1440 px, semantic
and accessible markup, hover/focus/active states, and no outside resources.

In the ORACLE window the result appears as a **live preview** (phone, tablet and desktop
sizes, full screen, and a code tab), and is **checked automatically at 375, 768 and
1280 px** for: sideways scrolling, script errors, outside resources, WCAG AA text
contrast, text under 12 px, tap targets under 24 px, images without alt text,
unlabelled form fields, unnamed buttons/links, and page basics (viewport, lang, title,
one h1). Problems are sent back to the model with exact details (e.g. *"at 375px the
page scrolls sideways by 905px; widest element: div.wrap"*) for up to two repairs.
The badge reads **DESIGN CHECKED · 10/10** only when every check passes, otherwise
**NEEDS REVIEW** with the remaining problems listed.

**Save** writes the page to `Documents/ORACLE Designs/`; **open in browser** saves it
and opens it. Previews run in a sandboxed frame that blocks all network access. In the
terminal, designs are saved to that folder and marked UNCHECKED, since a terminal
can't render them.

The checks catch measurable problems, not taste: whether a design is *beautiful* is
still yours to judge, and a local model's sense of style is good but not a senior
designer's.

## Honest limits
Exact solvers are certain within their domain. LLM answers are only as good as the local
model you run and can be wrong; ORACLE reports its agreement-based confidence rather than
claiming omniscience. If the local model can't be set up, it says so instead of guessing.

## Tests
```bash
pytest -q
```

## Your own image models and the image studio

ORACLE paints with SDXL-Lightning out of the box. To add another model (for example **WAI-Illustrious**, NoobAI, Pony, any SDXL or SD 1.5 checkpoint, or LoRAs):

1. Open ⚙ Settings → **Image models**.
2. Paste a Civitai or Hugging Face link and press **Add**, or use **Add file…** with a `.safetensors` you already have (or drop files into the models folder via **Open folder** and press **Rescan**).
3. Pick it as the default with the radio button. ORACLE detects the family and uses matching settings (Illustrious: Danbooru-tag prompts, 28 steps, CFG 6, Euler a, CLIP skip 2); change the preset from the drop-down if needed.

Some Civitai downloads need an API key (civitai.com → Account settings → API keys). Paste it into the key field; it is stored only on your computer.

**Control before painting:** set *Pictures → Show the studio first*. Image requests then open a studio card with the written prompt, negative prompt, model, size, steps, CFG, sampler, CLIP skip, seed, batch, LoRAs (with weights) and restyle strength; edit anything and press 🎨 Paint. On any finished picture, **⚙ adjust** reopens the studio with that picture's exact settings and seed. Variations and follow-ups keep the picture's model and settings.

## Video models, the video studio and export

⚙ Settings → **Video models** picks the default:

| Model | Best for | Memory |
|---|---|---|
| Wan 2.1 1.3B | quick drafts (text only) | ~6 GB |
| Wan 2.2 TI2V-5B | all-rounder, text or a starting photo | 8 GB |
| Wan 2.2 A14B | best motion and detail (text or photo) | 16 GB+ (e.g. Radeon 7900 XTX), slow |

With *Show the studio first* on, video requests open a studio card: model, length, frame rate, steps, CFG, flow shift, size, seed, prompt and negative prompt, then 🎬 Film. Finished clips have **⚙ adjust** (reopen with the same settings and seed) and **save as…**: MP4 H.264, MP4 H.265, WebM (VP9), GIF, or a zip of PNG frames.

## Editing existing photos

Attach a photo and say what to change ("change the background to a snowy forest", "put her in a red leather jacket"), or press **✎ edit** on any picture or attached photo:

- **Describe the change** uses FLUX.1 Kontext (downloaded on first use; a smaller version on 8 GB cards). It keeps the face, pose and lighting and changes only what you ask. Follow-ups like "now make the jacket blue" keep editing the result.
- **Paint the area** lets you brush over what to change, or select it automatically (**Select background**, or type what to select: "jacket", "hair"). Only that area is repainted, with any of your image models. Automatic selection uses CLIPSeg in ORACLE's private Python (PyTorch is installed once, shared with the song engine).

## Instant, Think, All in

Under the question box, choose how hard ORACLE works (also **Alt+1 / 2 / 3**, or `--effort` / `:instant` `:think` `:allin` in the terminal). The level picks the model for ordinary answers and how big the reasoning methods run.

| | Instant | Think (default) | All in |
|---|---|---|---|
| Model | small and fast (qwen2.5:3b) | your main model | the biggest that fits (qwen2.5:32b on a 24 GB card such as the 7900 XTX; otherwise the main model) |
| Reasoning methods (`/sc`, `/tot`, `/oracle` …) | smallest settings | normal | largest (more samples, deeper trees, more debate rounds) |
| Web | 2 pages read | 3 pages | 6 pages |
| Code | written, not run | tested, up to 3 repair rounds | up to 5 repair rounds |
| Designs | 1 check | up to 2 repair rounds | up to 3 |

Answers show **▲ think harder** / **☄ go all in** to re-ask at the next level. Extra models download the first time they're used.

## Thumbnails, posters and other graphics with text

Ask for a *YouTube thumbnail*, *poster*, *album/podcast cover*, *banner*, *Instagram post* or *story* (or any picture "that says …"). Image models can't spell, so ORACLE paints the picture **without** text, leaving room on one side, then sets the type itself:

- the right canvas: 1280×720 thumbnails, 1080×1080 posts, 1080×1920 stories, 2:3 posters, 3:1 banners, square covers;
- a short, punchy headline (your exact words if you quote them) as large as the space allows, on balanced lines;
- placed on the calm side of the picture, away from the subject and out of YouTube's timestamp corner;
- a style that fits the topic: bold condensed (classic), punchy yellow, boxed highlight, clean, comic, gaming neon, horror, elegant serif, retro script, marker. Each has an outline, shadow or glow and a soft darkening behind the text so it reads on anything;
- one accent word, an optional badge ("NEW", "PART 2") and a second line.

**Aa edit text** on the result changes the words, style, position, size and darkening instantly, without repainting. Follow-ups work too ("make the text bigger", "say SECRET REVEALED instead"). Attach a photo and ask for a thumbnail to use your own picture. **save** also writes a JPG under YouTube's 2 MB limit.

Fonts are bundled (SIL Open Font License / Apache 2.0; licences in `oracle/fonts/`).

### Text that matches the topic

The type adapts to what the graphic is about. Name a game and ORACLE uses its look: over 60 franchises are built in (Assassin's Creed, No Man's Sky, Helldivers 2, Elden Ring, Halo, Cyberpunk 2077, Fallout, Fortnite, Minecraft, Valorant, Red Dead, Zelda, Pokémon, Diablo, Warcraft…). Official logo fonts are licensed, so ORACLE recreates each look with free look-alike fonts, colours and effects. If you own a game's real font (or a fan-made one), add it in ⚙ Settings → **Fonts**; ORACLE then uses it for that game. For anything else, the language model designs a theme for the topic from a catalogue of about 150 free display fonts (fantasy, sci-fi, military, horror, pixel, western, script…), downloaded the first time each is used. Any font installed on your computer can be used by name in **Aa edit text**, along with text and accent colours.

## Updates

ORACLE keeps itself and its models current (⚙ Settings → **Updates**), checking shortly after it starts and every few hours:

- **ORACLE itself**: a new release is downloaded in the background and installed when you close ORACLE, or right away with **Restart now**. Windows runs the installer silently; CachyOS/Arch installs the package with pacman after your password prompt; macOS replaces the app. (The portable zip and source installs are told about new releases but not changed.)
- **Models & engines**: newer builds of your language models (only changed parts download) and of the image/video engine. A new engine must pass a self-test before it replaces the old one, which is kept for **Roll back engine**.
- **Your image models**: new versions of models you added from Civitai are offered, never installed without your OK.

Each can be *Automatic*, *Ask me first* or *Off*. **Only when idle** waits until ORACLE isn't working and the graphics card is quiet, so updates don't slow a game or a stream. Nothing interrupts a running job. **Roll back ORACLE** reinstalls the previous version; the update log lists everything that changed.

## Conversations

Conversations work like ChatGPT, Claude or Gemini: every message continues the current conversation, and ORACLE answers with the whole conversation in view (its own earlier replies included), so "when was he born?" or "make it shorter" just work. Replies are full Markdown answers; the step-by-step thinking is under **show reasoning**. Pictures, songs, videos and pages from earlier in the conversation are part of it too ("now make the jacket blue"). **New conversation** (✎, Ctrl+Shift+O) starts a fresh, independent one; earlier conversations stay in the side panel, and opening one continues it. Very long conversations keep the most recent ~28,000 characters in view.

## The creativity engine

Before a design is built, ORACLE sets a creative direction the way an art director would:

1. **Understands the brief**: what it is, who it's for, the goal, the tone, constraints, and the assumptions it had to make (shown, so you can correct them).
2. **Explores concepts**: genuinely different directions, each with an idea, a reason it fits, a mood, a palette, a type pairing, a layout, imagery, signature details and real copy.
3. **Critiques and chooses**: scores every concept on relevance, clarity, audience fit, originality and feasibility, and picks the strongest; with **All in** the winner is refined using the critique.
4. **Guarantees the basics**: colours are adjusted until text meets WCAG contrast, and the chosen fonts (from the ~150-font catalogue) are embedded in the page so it renders exactly as intended, offline.

Instant goes straight to one direction, Think explores three, All in explores five. Every design card has a **Creative direction** panel with the brief, each concept's palette, fonts and scores, and **Design this concept** to build any of the alternatives.

## HTML5: tested pages, games and projects

- **JavaScript is tested, not just looked at.** Every page is opened at phone, tablet and desktop widths. At desktop width ORACLE then uses it like a person: clicks every button, changes every select, fills in and submits every form, and drives any canvas with arrow keys, WASD, space, enter and the mouse. Script errors, buttons that do nothing, forms no script handles, blank or frozen canvases, games that ignore input, and low frame rates are reported and sent back to the model to fix.
- **Project mode** (games, 3D, charts, or ask for a "multi-file project"): several files (index.html, CSS, JS modules, JSON) with a Files tab, saved as a folder or a zip that runs offline. Bundled libraries, so nothing comes from the internet: **Three.js** r187 (with OrbitControls and PointerLockControls), **Phaser 3.90** and **Chart.js 4.6** (MIT licences in `oracle/vendor/`). Follow-ups and repairs change only the files that need it, and earlier versions are kept.

## Connections: GitHub and Google

⚙ Settings → **Connections**.

- **GitHub** (a fine-grained personal access token): publish a design or project as a repository, optionally as a live website with **GitHub Pages** (⇪ GitHub on the card); publish code from an answer as a **gist**. The same token lets ORACLE read its own private releases for updates.
- **Google** (your own OAuth client of type *Desktop app*, signed in through your browser): save pictures, videos, songs, designs and projects to an **ORACLE** folder in **Google Drive**, and answers as **Google Docs** (⇪ Drive / ⇪ Docs). ORACLE asks only for the `drive.file` permission, so it can see nothing but the files it creates.

Tokens stay on your computer (in ORACLE's data folder, readable only by you). Nothing is sent unless you press one of those buttons, and only ORACLE's own window can trigger them.

## Remote access (phone, tablet, laptop)

⚙ Settings → **Remote access**: set a password and turn on **Allow other devices to use ORACLE**. ORACLE then also listens on port **47778** for other devices and shows QR codes:

- **At home**: scan the *Wi-Fi* code with your phone, sign in, and use "Add to Home Screen" to get an ORACLE app icon.
- **Away from home**: install **Tailscale** (free) on this computer and your phone, signed in to the same account. ORACLE shows its Tailscale address and QR code; the connection is private and encrypted, and nothing is opened to the internet. (Plain Wi-Fi isn't encrypted, so don't use the Wi-Fi address on networks you don't trust.)

Every request from another device must be signed in (devices stay signed in for 30 days; **Sign out all devices** or changing the password ends every session). Wrong passwords lock that device out for 10 minutes after five tries. Updates, connecting accounts and remote-access settings can only be changed on the computer itself. Jobs from all devices share one queue, so the GPU never runs two at once. Remote access works while ORACLE is open on the computer; for an always-on machine, `oracle serve --no-browser` runs it without a window.

## Web answers that reason

When ORACLE searches the web it works out what kind of answer you need:

- **Recommendations** ("best restaurant in Seattle", "which laptop should I buy"): it weighs what recurs across independent sources, how credible and recent each is, and what you most likely mean by "best", then **commits to a pick** with the reasons, strong alternatives for different needs, and how sure it is.
- **Instructions** ("step-by-step instructions to install X on Linux"): it keeps researching until it has the whole procedure, then writes numbered steps with **every command in its own copy-ready box** (copy never includes a `$` prompt), using the commands for the computer it runs on (e.g. `pacman` on CachyOS) unless you name another system, plus a "check it worked" step and fixes for likely problems.
- **Everything else**: a direct answer, reasoned from the sources and cited.

Research goes deeper with effort: Think does up to two extra rounds of searching to fill gaps, All in up to three.

## Slash commands

Type **/** in the question box for a scrollable menu of everything ORACLE can do; keep typing to filter, use ↑↓ and Enter/Tab, or tap one. The command goes straight to its engine:

| | |
|---|---|
| Create | `/image` `/studio` `/edit` `/thumbnail` `/poster` `/cover` `/video` `/slideshow` `/animate` `/song` `/music` |
| Build | `/design` `/game` `/code` |
| Think | `/search` `/noweb` `/instant` `/think` `/allin` (effort for just that message) |
| ORACLE | `/new` `/attach` `/settings` `/help` |

`/edit` and `/animate` use an attached photo, or the latest picture in the conversation.

## Default behaviour and reasoning methods

By default ORACLE is a normal assistant: it answers with the language model, following the conversation, with no particular reasoning method imposed (pictures, video, music, designs, code and web lookups still work automatically). When you want structured reasoning, ask for it with a slash command; each one runs its real procedure, and the steps are under **show reasoning**:

| Command | Method |
|---|---|
| `/cot` | Chain-of-Thought: numbered step-by-step reasoning |
| `/sc` | Self-Consistency: several independent chains, majority vote |
| `/tot` | Tree of Thoughts: propose approaches, score them, expand the best (beam search) |
| `/got` | Graph of Thoughts: independent partial solutions merged and refined |
| `/react` | ReAct: reason and act with tools (web search, exact calculator, Python) |
| `/pal` | Program-Aided / Program of Thoughts: write a program, run it in the sandbox, answer from its output |
| `/l2m` | Least-to-Most: sub-problems from easiest, each building on the last |
| `/plan` | Plan-and-Solve: plan first, then carry it out |
| `/stepback` | Step-Back: find the governing principle, then apply it |
| `/selfask` | Self-Ask: follow-up questions answered (with search) before the final answer |
| `/refine` | Self-Refine: draft, critique, revise |
| `/cove` | Chain-of-Verification: draft, check each claim independently, correct |
| `/debate` | Multi-agent Debate: agents answer, critique each other, a judge decides |
| `/analogy` | Analogical reasoning: recall similar solved problems first |
| `/sot` | Skeleton-of-Thought: outline, then expand each point |
| `/socratic` | Socratic questioning: definitions, assumptions, evidence, viewpoints, implications |
| `/deductive` | Formal deduction: numbered premises, named inference rules, validity check |
| `/abductive` | Abductive reasoning: competing explanations, weighed, with tests to confirm |
| `/exact` | ORACLE's exact engines: symbolic math, logic, number theory, units, constraint search |
| `/oracle` | **All of them together**: frame the problem (step-back, analogies, decomposition), attack it with self-consistent chains of thought plus program-aided computation, search and Tree of Thoughts where they fit, cross-examine the candidates like a debate panel, then verify the result |

## Editing a question

Press **✎** on any question you've sent to change it and resubmit (Enter to resubmit, Esc to cancel). If ORACLE is still answering it, it stops first. The old answer, and anything after it in that conversation, is replaced, as in ChatGPT and Claude. Attachments on that question are sent again. To fix something before sending, just edit the text in the box; **↑** in an empty box brings back your last question.

## Storage

Models are big: an image model is about 7 GB, the photo editor 10–17 GB, video models 10–30 GB, language models 2–20 GB each. ORACLE checks free space before each big download and tells you what's needed instead of failing halfway; an interrupted download resumes next time. On cards with plenty of memory the photo editor uses its larger model, falling back to the smaller one when the drive is short of space.

⚙ Settings → **Storage** shows free space, what's using it, unfinished downloads, and every model file and language model, each removable. To use a bigger drive, enter a folder on it and press **Move**: ORACLE moves its image/video models, engine, pictures, videos, song engine and the language models it manages, and uses the new place from then on. (From another device, Storage can be viewed but not changed.)

## Creative writing, songwriting and deep research

- **Creative writing** (`/write`, or "write a poem/story/speech…"): ORACLE sets a brief (form, genre, tone,
  audience, point of view, length), plans the structure, drafts, then an editor critiques the draft against
  the craft and the form's rules (haiku syllables, sonnet and limerick line counts and rhymes are also
  counted) and the piece is revised: once on Think, twice on All in. Follow-ups revise the piece.
- **Songwriting** (`/lyrics`, or "write song lyrics…"): lyrics with [Verse]/[Chorus]/[Bridge] sections, a
  hook that repeats word for word, verses with matching line lengths, a rhyme scheme, and the key, tempo
  and chords. **🎤 Sing it** has the song engine perform the lyrics.
- **Deep research** (`/research`, or "deep research on…"): plans sub-questions, searches in rounds, finds
  the gaps and searches again, takes notes on each source and writes a report (summary, findings with
  confidence, disagreements, open questions) with every claim cited. Instant reads ~8 sources, Think ~16,
  All in ~30.

## Fixing faces and upscaling

- **Fix faces**: small faces come out with smeared or mismatched eyes. ORACLE finds each face (OpenCV
  YuNet), repaints it up close at the model's full size with a gentle strength and a prompt for clear,
  matching eyes, then blends it back in. It's automatic when the prompt has people in it (Studio → Fix
  faces: Auto / On / Off), and every picture has a **☺ fix faces** button.
- **Upscale**: Real-ESRGAN enlarges pictures 2× or 4× with real detail (Studio → Upscale, or **⤢ upscale**
  on any picture). It works in tiles, so it fits small graphics cards. It installs once (about 64 MB, plus
  PyTorch if automatic selection isn't installed yet).
- **Studio without a prompt**: type `/studio` on its own to open an empty studio and write the prompt there.

## Reading files

Attach files with 📎 (or drag them in) and ask about them. ORACLE reads:

- **PDF**, including scanned PDFs: the vision model reads the page pictures (first 6 pages)
- **Word** (.docx, and old .doc), **OpenDocument** (.odt, .ods, .odp)
- **Spreadsheets**: Excel .xlsx/.xlsm and old .xls, every sheet as a table
- **PowerPoint** (.pptx), slide by slide with speaker notes
- **E-books** (.epub), **emails** (.eml, with headers and the list of attachments)
- **Zip archives**: the list of files, and the text of the readable files inside
- **Text, code and data** of any kind, including unknown extensions that turn out to be text
- **Photos and videos** through the vision model

Long documents (a 300-page PDF, a big spreadsheet) don't get cut off at the start: ORACLE keeps the
beginning and picks the passages that best match your question. Audio files can't be listened to yet.

## Graphics card or processor

Settings → Processing chooses, for each kind of work, whether it runs on the graphics card (the default)
or the processor: the language model, pictures/video/photo edits, music, and upscaling. The processor is
useful when the graphics card is old, small or unsupported but the processor is strong; it's slower
(a picture takes minutes, music and video much longer). The processor build of the image engine is
downloaded once into its own folder, so switching back and forth costs nothing.

## Combining several photos

Attach two to four photos and say what you want ("put her on the beach from the second photo", "make a
group photo of us at this café", "merge these into one poster scene"), or use `/edit` with several photos:

1. the vision model studies each photo (people, setting, light, camera angle, style);
2. an art-director step plans the picture: what to take from each photo, composition and scale, one light
   direction and colour grade, and what must stay the same (faces, identity, clothing, logos);
3. FLUX Kontext paints one seamless picture from the photos laid side by side;
4. the vision model checks that everything planned is there, and ORACLE tries once more if not.

Asking for a **collage**, **grid**, **side by side** or **before and after** lays the photos out cleanly
(justified rows, even gutters, soft shadows, an optional title: `collage titled "Summer 2026"`) without
repainting them.

## Qwen-Image (optional picture model)

Settings → Image models lists **Qwen-Image**, a 20-billion-parameter model that follows long, detailed
prompts closely and writes text in pictures accurately (signs, posters, labels). Make it the default there,
or pick it per picture in the studio. It downloads on first use (about 17 GB: the 4-bit model, its
Qwen2.5-VL text encoder and its decoder), and a picture takes a minute or more. A 12 GB+ graphics card is
recommended; on smaller cards part of it runs from system memory, which is slower. LoRAs don't apply to it.
If a download address has moved, put the files in the image models folder yourself (Settings → Image
models → Open folder): `qwen-image-*.gguf`, `Qwen2.5-VL-7B-Instruct-*.gguf` and `qwen_image_vae.safetensors`.

## FLUX.1 (optional picture models)

Settings → Image models also lists **FLUX.1 schnell** (fast, 4 steps, Apache 2.0) and **FLUX.1 dev** (the
best FLUX quality, about 20 steps; non-commercial licence). Both are excellent at photo-realism and follow
prompts well. Each downloads on first use (~7 GB for the main model in 4-bit form); they share their text
encoders and decoder with the photo editor, so those are downloaded only once. A 10 GB+ graphics card is
recommended. LoRAs and negative prompts don't apply. Files can be placed by hand in the image models folder
(`flux1-schnell-*.gguf`, `flux1-dev-*.gguf`, plus `clip_l`, `t5xxl` and `ae`).

## Language model memory (context)

Settings → Processing → Language model memory sets the most text the language model takes in at once:
**32k tokens** (the default; about 24,000 words), 64k or 128k. It's only used when a request needs it
(short chats stay at 8k, which is fastest), and never more than the model itself supports. Long documents,
long conversations and research reports use the room: documents get what's left after the question and
the conversation. When ORACLE runs Ollama itself, it turns on flash attention and an 8-bit cache, which
halve the memory long contexts need. Very long requests can still spill into system memory and run slower.

## Really large documents (retrieval)

When attached documents are bigger than the language model's memory (a 1,000-page book, a folder of
reports in a zip, a huge spreadsheet), ORACLE searches them instead of cutting them off:

- each document is split into overlapping passages tagged with their page, slide or sheet, and indexed by
  meaning with a small embedding model (`nomic-embed-text`, ~270 MB, fetched on first use) and by keywords.
  The index is saved, so a book is only read once (Settings → Storage shows its size).
- for a question, the passages that match best by meaning and keywords, plus each document's opening, fill
  the model's memory, each marked with its source so the answer can cite pages.
- questions about the whole thing ("summarise this book", "list every character") are answered by reading
  it section by section, taking notes on each, and answering from the notes.
- follow-up questions keep using the same documents without attaching them again.

## Memory across conversations, the library, and long conversations

- **Memory:** ORACLE keeps a copy of your conversations on this computer and, unless you turn it off
  (Settings → Library & memory), uses them in other conversations: each question is checked against your
  earlier conversations and your library, and only passages that clearly bear on it are used. They're
  listed under the answer ("From your memory"). Mark a conversation **🔒 private** (the button under the
  question box) and it's never used anywhere else.
- **Library:** put documents ORACLE should always be able to draw on (notes, manuals, books, code,
  spreadsheets, PDFs; sub-folders too) in the library folder (Settings → Library & memory → Open folder),
  then Rescan. Indexing runs in the background. Ask "in my library…", "what did we decide about…" or use
  `/library` to search it directly.
- **Long conversations:** the language model holds about 32k tokens. When a conversation reaches 80% of
  what ORACLE can keep, a bar above the question box says so; when it's full, ORACLE has started forgetting
  the beginning. **Continue in a new conversation** writes a hand-off summary (goal, facts, decisions, work
  produced, where you left off, next steps) that becomes the first message of a new conversation, with the
  same attachments, so the work carries straight on. The old conversation stays in your history.

## Thumbnails from several screenshots

Attach several screenshots (from a game, a stream, anything) and ask for a thumbnail, e.g.
`/thumbnail Helldivers 2 boss fight "LIBERTY CALLS"` or "make a YouTube thumbnail from these titled BOSS DOWN":

1. the screenshots are studied and combined into **one new shot** with FLUX Kontext, directed for a thumbnail:
   16:9, one big focal subject, dramatic high-contrast lighting, the game's own look kept, one side left
   calmer for the title, and no text, logos or game UI painted in;
2. **themed lettering** is set on top (fonts and colours chosen for the game or topic), placed on the calmer
   side and clear of YouTube's timestamp corner.

**Aa edit text** under the result changes the words, style and placement without repainting. Posters and
covers work the same way (`/poster`, `/cover`).

## Search: ORACLE's own meta search engine

ORACLE runs **SearXNG** (free software) privately on this computer: each search asks Google, Bing, Brave,
DuckDuckGo, Startpage, Qwant, Yahoo and Wikipedia at once, merges the results and ranks them by how many engines
agree. When one engine shows an "are you human?" check, SearXNG rests it and the others carry on. It installs
itself in the background the first time you search (a minute or two; DuckDuckGo answers meanwhile), listens
only on 127.0.0.1, stops when ORACLE closes, and refreshes itself every two weeks to keep up with the engines.
Settings → Web search can turn it off or use a SearXNG you already run elsewhere. If it's unavailable, ORACLE
uses DuckDuckGo (asked at most every 1.5 s, rested for 15 minutes after a human check) and then Wikipedia.
Searches are remembered for an hour and pages for a day. No accounts or keys are needed.

## Pro YouTube thumbnails (layered)

YouTube thumbnails are built in layers, like a designer would in Photoshop: a colour-graded, sharpened,
vignetted background; your saved logo top-left; a glowing red **LIVE** pill (for streams); banner tags with an
emblem top-right (e.g. MAJOR ORDER); a huge slanted two-colour title with a heavy outline, worn grunge texture
and shadow; an accent slash; and a subtitle pill with an icon (e.g. a planet + ALAIRT III). All lettering is
drawn by ORACLE, so it's crisp and spelled right.

Say it naturally: `Helldivers 2 live thumbnail, title "THE FINAL PUSH", subtitle "ALAIRT III", tag "MAJOR ORDER"`.
**Logos:** attach a PNG (transparent background works best) and say "save this as the Helldivers 2 logo"; any
thumbnail that mentions Helldivers 2 then uses it. **Aa edit text** changes the title, accent words, subtitle,
corner tags and logo without repainting. Posters and covers keep the classic layout.

**You in the thumbnail:** attach a photo of yourself (plus screenshots for the background, if you like) and say
"me", e.g. `Helldivers 2 live thumbnail of me in Helldiver armour, title "THE FINAL PUSH"`. ORACLE picks the
photo with the biggest face as you, optionally dresses you in the gear with the photo editor (same face, beard,
glasses and expression), cuts you out (rembg; ~170 MB model, downloaded once, runs on the processor), and places
you big in the middle with a rim light in the scene's colours, a shadow and a colour match. The other pictures
become the background (combined into one shot if there are several); with none, the background is painted.

**Epic backgrounds:** a thumbnail's background is game key art made of two contrasting scenes, e.g.
`… a burning jungle battle on the left and an Illuminate invasion on the right` (or the planner picks two from
the game's world). Each side is painted as its own scene, in warm fire light on the left and cold purple light on
the right, then the two are blended through the middle (your cut-out covers the seam; without one, a light
repaint pass joins them). The best installed picture model is used (FLUX dev, then Qwen-Image, then FLUX
schnell, then the default); nothing is downloaded by surprise.

## ORACLE Code (the coding agent)

The **</>** button opens a second column for coding, like Claude Code or Codex. Open one of your GitHub
repositories (Settings → Connections → GitHub), a folder on this computer, or a new project, then tell the agent
what to do in the question box ("add a dark mode toggle", "why does login fail?", "write tests for utils.py").

It works step by step, shown live: listing folders, reading files, searching the code, editing files (exact
replacements) and writing new ones, and running commands such as tests and builds. Commands ask first
(**Allow / Deny / Always allow in this project**; change it under the Run tab). Before the agent first changes a
file, the original is kept: the **Changes** tab shows each file's diff with **Keep** and **Undo** (or all at once),
and the **Run** tab shows every command and its output. It can't read, write or run anything outside the
project or inside git's own files. Stop works at any step, and like every job it keeps running if a phone looks
away. It uses the strongest coding model your computer can run (Qwen2.5-Coder: 32B on 24 GB graphics cards,
14B on 12 GB, 7B otherwise).

**Shipping to GitHub:** the top of the Changes tab lists the files to commit (build output and caches such as
`__pycache__`, `node_modules` and `.pyc` are always left out). **✨ Write it for me** drafts the branch name,
commit message and pull request from the diff; **Commit & push** commits to its own branch (never straight to
the main branch) and can open a pull request. With git installed it's a normal commit and push (your token is
sent only for that command, never stored); without git, the commit is built through GitHub's API. Folders on
this computer get a local commit. **Issues** lists a repository's open issues: pick one to start a task from it,
and the pull request says "Closes #n". Your GitHub token needs read and write access to the repository's
contents and pull requests (and read access to issues).

**Temporary conversations:** the ⏳ button in the top bar starts a conversation that isn't saved to your history,
isn't copied to the computer's memory, and doesn't draw on your library or other conversations. It's gone when
you start a new conversation, open another one, or close ORACLE; press ⏳ again to leave it.

## Browse a website

Ask ORACLE to go to a site and find something, naming it any way you like: a known site, an address, a link to start from, or just its name (`look up the Wacom website and find the cheapest drawing tablet`, `look up ArtStation and browse it`: ORACLE finds the official site first; with nothing specific to find, it gives an overview of the site with links). Examples: `go to Civitai and find a good model for comic book characters`,
`on Hugging Face, find a small speech-to-text model`, or `/browse store.steampowered.com co-op horror games under
$20`. Civitai, Hugging Face, GitHub, Reddit and Steam are searched through their public search services (with
several phrasings), which returns real listings with their numbers (downloads, ratings, base model, stars, price);
Civitai searches have safe-search on. Any other site is browsed like a person would: its search page and the
web's results for that site are read and the most promising links followed, never leaving the site; pages that
only appear after scripts run are opened in a hidden browser (installed the first time, ~150 MB). The answer gives
the best picks with direct links (only links that were really found), why they fit, and their numbers.

**Building from a prompt:** with the Code column open and **＋ New project** selected (or nothing open), just
describe what you want ("a browser snake game", "a Discord bot that posts Helldivers major orders", "a Python script
that renames my photos by date"). ORACLE creates a project named after it and builds it like a developer starting
from scratch: a plan, complete files one at a time, a README and dependency list, a check that it runs (fixing what
fails), and a summary of how it fits together. Web projects (an index.html) run live in the **Preview** tab, in a
sealed-off frame that can't reach ORACLE. Ask follow-ups in the same project to change or extend it.
