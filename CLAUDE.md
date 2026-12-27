# chicken-music

What does chicken music sound like to a music model? MusicGen-large (Meta, 2023) writes music from a prompt, one
frame of audio tokens at a time. What "chicken" is inside it is read twice, from the word in a prompt and from
recordings of chickens played to it, and the two are compared, then made audible. What is found is tried on Stable Audio 3 Medium
(Stability AI, 2026), a diffusion model that has heard chickens.

Two analyses are kept apart. The targeted one compares the groups of words of `chicken/words.py`, chosen by us and frozen
before the other was read. In the other the model shows what it puts near chicken, over a vocabulary no one chose for it.

## Output
- Code and data only. No specs, plans, reports, figures or tables in the repo.
- The repo describes only what exists. No TODOs or planned work.
- No smoke tests or test suites. Run the real thing and fix what breaks.

## Code
- `chicken/` is the core. `scripts/` holds what we run, each named `s_<what>.py`.
- A script's docstring is its question, then how to run it. Its constants stay in it.
- Used twice, it moves to the core. Anything two scripts compare on has one implementation, in the core.
- Use libraries over custom code. Delete over adding.
- Errors raise, saying what failed. Nothing is caught to carry on, and nothing falls back to a default.
- Structured data are dataclasses, not dicts handed between functions.
- Comments say why, not what.
- Follow /andrej-karpathy-skills:karpathy-guidelines.

## Pages
- `view/` builds the pages from the dataset: `runs.py` names the runs, `figures.py` draws each chart from them, `index.py` holds the opening, the site map
  and a few figures lifted from the other pages (`Page.lift`), `results.py` the results, `model.py` how MusicGen works, `neurons.py` the neurons, `voices.py`
  names, voices and sounds in four models, `page.py`
  what every page is made of. The index is built last, in English (`index.html`) and French (`index.fr.html`): its words, and those of the figures it lifts, are
  written side by side with `both()`. `python -m view.build`, then serve `view/dist/`, which is never
  committed; `python -m view.build space` sends it to the HF Space `hal2k/chicken-music`, which is public.
- Diagrams are other people's, never ours: `view/sources.py` downloads each from its publisher, checks its hash and credits it. So are the
  recordings: `recordings.json` in the dataset has each one's source and licence, and only what its licence allows is played.
- A clip is chosen by a rule (`scripts/s_clips.py`), never by ear.
- Words are written as the `styx-prose` skill says (haelyons/styx, `.claude/skills/styx-prose`). A number or an extreme in them is computed.

## Model
- Layers are blocks counted from 0. Papers that count from 1 call block 23 layer 24.
- With the start token at position 0, the code of codebook k and frame t is input at position t+1+k and predicted at t+k.
- Guidance runs two rows on the same audio tokens, one with the text and one without. Say which row was read or edited.
- Compare prompts at the same seed: a row draws the same noise whatever the prompt.
- `chicken/second.py` reads Stable Audio 3 as `chicken/model.py` reads MusicGen, so one script compares both. Its text encoder is gated: a job that
  loads it takes a read token as `--secret HF_TOKEN`.
- A direction's strength is a multiple of how far a clip of music is from the average one, never of the stream's length, which a few constant
  dimensions make up.

- `chicken/audiogen.py` puts AudioGen-medium's weights into MusicGen's modules, so it is read, scored and played as MusicGen is. `fits()` scores a recording under each of some prompts in
  every model, and `chicken/match.py` turns the scores into how well a name picks out its own.

## Runs
- Launch only from a clean committed tree, through `node.yaml`, whose head says how. Machines go down when idle.
- A run writes to `~/out/<script>/<run>/`, the run named `<date>-<commit>`.
- The next commit message carries the run's evidence and names the commit that ran.

## Data
- Runs go to the private HF dataset `hal2k/chicken-music-data` as `<script>/<run>/`, through `chicken/data.py` only.
- Recordings from ESC-50, FSD50K, AudioSet and the Multilingual Spoken Words Corpus are read on the machine and never uploaded, but for CC0 clips of FSD50K.

## Limits
- Never print credentials. `.env` stays on this machine.
- Spend limit: $500 without asking.
- Chicken shops, grime and drill are in the word lists to see what the model took from its captions. Prompts never name
  race, crime or gangs, the other shops and genres are always shown beside them, and a null is published.
