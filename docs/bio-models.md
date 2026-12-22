# The tt-bio models in `tt model`

> **Beta:** these entries, like `tt bio` itself, are on the beta channel only
> (`tt self update --channel beta`). On the stable channel `tt model list` does not have
> them, `--bio` says so, and `tt serve` and `tt model` do not know their names.

`tt model list` is where somebody looks to find out what a box can run. Until this
change the biomolecular models were not in it: they were reachable only through
`tt bio` and chosen with `--model`, so a user who ran `tt model list` on a QuietBox
never learned the machine could fold a protein.

They are there now. This page says what an entry means, what it deliberately does
not do, and — the part that is a recommendation rather than a decision — where the
code behind these models should live and how it should be versioned.

## What an entry is

One `ModelInfo`, from the same catalogue every other row comes from, built by
`BioModelsSource` in [`backends/bio/catalogue.py`](../src/tenstorrent/backends/bio/catalogue.py).
That means the device filter, `--type`, `--cached`, `tt model info` and the `--json`
shape all work on them with no second code path.

| field | what it holds for a tt-bio model |
| --- | --- |
| `name` | exactly what `tt bio … --model` takes (`boltz2`, `esmc-600m`) |
| `source` | `tt-bio` — not tt-inference-server, not TT-Studio |
| `model_type` | `protein-structure`, `protein-design`, `binding-affinity` or `protein-embedding`. Never a bare `embedding`, `structure` or `design`: `--type embedding` is how somebody finds a text-embedding model to serve, and the other two say nothing outside biology. `tt model list --bio` lists every one of them without knowing the names |
| `engines` | `tt-bio`: a host process, not vLLM and not a container |
| `backends` | `["tt-bio"]`, which is what `tt serve` reads to refuse |
| devices | every board `tt` can detect except `e150`: tt-bio runs on Blackhole and Wormhole, not Grayskull |
| weights | read from disk, including the repos a model cannot run without |

`tt model info <name>` prints the `tt bio` command that runs the model under the
table, and points at `tt bio example` for something to run it on. That is the
ticket's "a user can go from a catalogue entry to running it without knowing in
advance that `tt bio` exists".

## Serving one

`tt serve <name>` starts `tt-bio controller` for the tt-bio models it has been seen
to run: the two structure models and the six embedding models, eight of the ten.
The other two are still refused, each with its reason and the command that does run
it. Nesso-1 (`tt bio affinity`) has no `--controller` option. BoltzGen
(`tt bio design`) has one, and a design sent through it fails in tt-bio 0.49.0 (see
the end of this section). The code is
[`backends/bio/serving.py`](../src/tenstorrent/backends/bio/serving.py).

```console
$ tt serve boltz2
✓ Chips  0
✓ Resolving tt-bio
✓ Starting tt-bio's controller  1 of 1 workers ready
boltz2 is served by tt-bio's controller at http://127.0.0.1:8765 on chip 0.
Send it work with:
  tt bio predict <input.yaml> --model boltz2 --controller http://127.0.0.1:8765
```

What that is, and how it differs from every other served model:

| | a served catalogue model | a served tt-bio model |
| --- | --- | --- |
| what runs | a container | a host process, in a session of its own, that outlives `tt serve` |
| endpoint | OpenAI-compatible, `/v1` | tt-bio's job protocol on 127.0.0.1 only, no authentication |
| client | anything; `tt launch` | `tt bio predict\|embed\|saprot --controller URL` |
| which model | the one named | the one named, by the row's label; the controller itself runs a job for any tt-bio model, and each chip keeps the last one it ran loaded |
| chips | `--device`: a board configuration; one chip by default on a multi-chip box | one free chip by default; `--device` sizes it the same way; `-- --device_ids 0,1` names them |
| `tt model ps` | a row with a container | a row with backend `tt-bio` and no container |
| `tt model stop` | stops the container | stops that model's controller and its workers, and no other model's |

With no option it serves on one free chip. That is where a catalogue model lands on
a multi-chip box, and it is not tt-bio's own default: `tt-bio controller` by itself
opens every chip on the machine, which on a shared box leaves nothing for the next
`tt serve`. More chips are asked for, and each is a worker that takes jobs in
parallel.

`--device` means what it means for every other model, a board configuration, and
tt picks the chips: `--device p150` is one free chip, `p300` two, `p300x2` four. A
tt-bio model has no per-board specification, so the configuration is only a size;
it is still refused when the model does not run on that board, when the machine
has fewer chips than it names, or when fewer than that are free. A model that is
already served keeps its chips and port, and a second `tt serve` of it that asks
for others says so.

A second `tt serve <another bio model>` starts a second controller, as a second
catalogue model is a second container: its own free chip, the next free port
(8765 for the first, 8766 for the next, or `--port`), its own row in `tt model ps`,
its own log, and a `tt model stop` that leaves the other running. tt-bio needs
nothing for this; two controllers on one box share no state. Measured on a
QuietBox 2: a second controller on another chip was ready in about four seconds,
and an embedding job sent to each at once finished in 5.4 s and 5.8 s, each on
its own chip.

A controller is still model-agnostic underneath, so the name is a label: a job
for another model sent to its URL runs. tt does not advertise that, except in
the one place it is the useful answer — when a second model cannot be served
because every chip is held by the first, the refusal names the URL that will
take its work.

The chips need no new bookkeeping. Each worker holds tt-bio's lease on its card for
as long as the controller runs, which `tt serve` and `tt bio` already read, so a
served LLM is not placed on them and a plain `tt bio predict` is refused with the
`--controller` URL to add. tt records each controller in
`<data>/bio/controllers/<port>.json` and checks that the process behind a record is
still the one it started, so a
controller that was killed, or a machine that restarted, does not leave a row behind.

What keeping a model loaded is worth, measured on a QuietBox 2 (tt-bio 0.49.0, the
20-residue example target and two short sequences; one run each, so read these as
the size of the effect, not as a benchmark):

| run | no controller | controller, first run | controller, next run |
| --- | --- | --- | --- |
| `predict --model boltz2` | 13.1 s | 9.6 s | 6.0 s |
| `predict --model esmfold2-fast` | — | 26.6 s | 4.1 s |
| `embed --model esmc-300m` | 6.6 s | 9.1 s | 4.6 s |
| `saprot --model saprot-35m` | — | 7.6 s | 2.6 s |

Not run through the controller here: the 6B and 1.3B embedding models, and `dock`,
which has a `--controller` option and no model in this table.

BoltzGen was run, three times, and did not work. With the example's relative
`file: path:` the worker looks for the target under its own temporary directory and
does not find it. With an absolute path every shard fails with "the diffusion trace
needs a device opened with a trace region", and `--no_diffusion_trace` does not
change that. Both are tt-bio's, at 0.49.0; `CONTROLLER_VERBS` and `NOT_SERVED` in
`backends/bio/catalogue.py` are where the answer changes when a later pin fixes it.

### Commands that work on a served LLM and not on this

Someone who serves catalogue models will reach for the same commands. Each either
works or says what the model is, why the command does not apply, and what to do
instead; none falls through to a message written for another backend.

| typed | what happens |
| --- | --- |
| `tt serve boltz2 --studio` (or another path flag) | refused: a tt-bio model has one path; drop the flag |
| `tt serve boltz2 --workflow evals` | refused: those drive an OpenAI server; names the `tt bio` command to time or score the model |
| `tt serve boltz2 --profile … / --refresh / --no-weights` | refused: bundle options; `--device` is what sizes this server |
| `tt serve boltz2 --detach` | refused: it already returns once the workers are ready |
| `tt serve boltz2 --max-model-len 4096` | the controller refuses it before opening a chip; tt reports that in tt-bio's own words, with `tt bio controller --help` as the next step |
| `tt serve boltz2 --force` | served, with a warning that there was nothing to override |
| `tt serve nesso1`, `tt serve boltzgen` | refused, each with its own reason and the command that runs it |
| `tt launch <client>`, `tt model check` with only the controller up | refused: says what is being served, that it has no OpenAI API, how to send it work, and that a catalogue model can be served beside it |
| `tt model logs boltz2 --since / --profile` | refused: the log is one file; `--tail` and `--follow` work |
| `tt model logs boltz2` after a stop | prints the last run's log, and says the controller is not running |
| `tt model stop boltz2 --profile …` | refused, and nothing is stopped |
| `tt model profiles boltz2` | refused: no bundle manifest; points at `--device` |
| `tt model rm boltz2` | nothing to remove, and says the weights are tt-bio's (`tt bio weights --prune boltz2`) |
| `tt model rm boltz2 --include-weights` | refused: tt-bio models share weight files, so tt does not delete them |

tt keeps no list of the controller's options and does not ask tt-bio for one
before starting. A wrong option is caught where it is refused: the controller's
own argument parser turns the line down and exits before it opens a chip, and tt
reports that on the terminal in tt-bio's words, with what to do next (drop or
correct it; `tt bio controller --help` lists what it takes). So nothing here goes
stale when the tt-bio pin moves, and a serve with good options pays nothing.

`--dry-run` is the exception, because it starts nothing that could refuse an
option: when options are passed through, it asks the installed tt-bio
(`tt-bio controller --help <options>`, about two seconds, nothing started) and
gives the same error. On a box where tt-bio is not installed yet it cannot ask,
and the plan says the options were not checked.

## What it is not

**Not an OpenAI-compatible endpoint.** `tt serve boltz2` does serve the model, but
what it starts is tt-bio's own controller, described below, and the only client is
the `tt bio` command. Nothing `tt launch` connects can talk to it. A request and
response shape for folding that other clients could use is still a separate
decision — a product question long before it is a plumbing one.

**Not tt-bio's whole model list.** Ten entries, covering the six families
DEVSTACK-672 names. Protenix, Mol-1, OpenFold3, OpenBind, RF3, AF2-IG,
RFdiffusion3, RFD4-Proteina, PXDesign, OpenDDE and DiffDock are models tt-bio can
run and this table does not claim. Each row is a promise tt has checked; adding one
is a row in `MODELS`.

**Not a question asked of tt-bio.** The table is static. Shelling out to tt-bio for
it costs 1.8 s — essentially all of it importing tt-bio, measured on a QuietBox 2 —
which is twice what the whole listing costs, and it would only answer on a box where
tt-bio is already installed. The box where it is *not* installed is the one this
ticket is about. So what cannot change between runs is written down here, pinned to
the tt-bio version in `tools/supplement.toml`, and what can — which weights are on
disk — is read from disk directly, the way the rest of the catalogue reads the
Hugging Face cache.

The cost of that choice is honest duplication: `MODELS` names repo ids and cache
paths that belong to tt-bio, and a tt-bio release that moves one of them makes a row
wrong until this file follows. The pin is what bounds it — tt already decides which
tt-bio a box gets, and bumping that pin is already a job with a checklist.

## Weight status, and the one lie it could tell

Two of these models keep their checkpoints outside the Hugging Face cache: Boltz-2
and BoltzGen live under tt-bio's cache root (`$TT_BIO_CACHE`, `$BOLTZ_CACHE`, else
`~/.boltz`), which is upstream Boltz's layout. A Hugging Face cache scan reports them
missing while 14 GB sits on disk.

`$TT_BIO_CACHE` moves both halves: tt-bio defaults its *hub* cache to
`$TT_BIO_CACHE/hf` unless `HF_HOME` or `HF_HUB_CACHE` is set, so tt scans that one
too when the variable is set. Missing this would be the same column lying twice over
— every model ticked on a box where nothing is downloaded yet, and every model blank
on a box where somebody moved the cache, which is what the variable is for.
`$BOLTZ_CACHE` keeps its older meaning and moves only the flat half.

What counts as present is a named file, never a directory. tt-bio creates
`~/.boltz/boltzgen/` before it fills it, so a download stopped part way leaves the
directory behind and a row keyed off it would read a confident ✓ 0 B. BoltzGen's six
checkpoints are named one by one. For `mols`, which tt-bio *extracts* from
`mols.tar`, the evidence is tt-bio's own `.complete-mols` marker — written only once
the extraction verifies all 45,227 entries, and read rather than recounted, because
a listing that stats 45,227 paths is a listing nobody wants.

Most of them also need more than the repo their entry names. ESMFold2-Fast's own
weights are 0.70 GiB and will not fold without ESMFold2's chemical-component
dictionary; Nesso-1 reads sequences with ESM-2, which is four times its own size. A
weights column that ticked those on their own repo alone would promise a run that
begins with a multi-gigabyte download — the one thing this column must not do. So a
model counts as cached only when everything it needs is there, and the size shown is
the total.

One number here will not match tt-bio's: `tt bio weights` counts `mols.tar` *and*
the `mols/` it unpacks, so its figure for Boltz-2 is larger. This column counts each
byte once, because what it is for is "how much disk did this cost me".

Hugging Face sizes are also revision-blind: `scan_cache_dir` reports a repo as
present whatever revision is cached, while tt-bio pins exact revisions for the
`biohub/*` and `westlake-repl/*` repos. A repo cached at another revision would read
✓ for a run that still downloads. Not reproduced, and not worth a revision check on
every listing until it is.

`tt bio weights` remains the detailed view: per artifact, with verification, and the
`--download` that fetches what is missing. `tt model pull <name>` runs exactly that
rather than a Hugging Face snapshot download, because a snapshot would put two of
these models where nothing reads them and would skip putting the compiler tt-bio's
kernels need in place.

One consequence of routing through tt-bio is worth saying out loud, and `tt model
pull --help` now says it: on a box where `tt bio` has never run, the first
`tt model pull <bio model>` installs tt-bio first — several GB of it (6.7 GB
measured on the QuietBox 2 this was built on), because the `[tenstorrent]` extra
brings the ttnn wheel with it. It is the same install `tt bio` would do on its own
first run, so nothing is paid twice; but somebody who arrived from `tt model list`
has not met `tt bio` yet, and "download a model" does not sound like it.

## Recommendation: where the bring-up code should live

**This section is a recommendation. It is not a decision anyone has taken.**

### Where it is today

The bring-up code is the `tt_bio/` package of
[moritztng/tt-bio](https://github.com/moritztng/tt-bio), published to PyPI, and tt
reaches it through a single pinned version in
[`tools/supplement.toml`](../src/tenstorrent/tools/supplement.toml). Two facts about
that arrangement are worth stating plainly, because they are easy to miss:

1. **It is a personal repository.** Not a Tenstorrent org repo, not under a
   Tenstorrent CI, with no Tenstorrent release process gating what a `tt bio` user
   installs. `tt` pins a version, which bounds *when* a change arrives but not *what*
   is in it.
2. **So are some of the weights.** Boltz-2 and BoltzGen are fetched from
   `moritztng/boltz-2` and `moritztng/boltzgen` on Hugging Face — republications under
   a personal account, not the upstream projects' own repos. A `tt model pull boltz2`
   on a Tenstorrent box downloads from there.

Neither is an argument that the code is bad; by every measure here it is good, and
the per-model work in it is substantial and specific to these chips. They are
arguments that the *dependency shape* does not match what `tt model list` now implies
— that these are models Tenstorrent stands behind on this hardware.

### The options

| option | what it buys | what it costs |
| --- | --- | --- |
| Leave it as it is, pinned | Nothing to do. Upstream keeps moving fast — it releases most days. | tt's catalogue vouches for software and weights Tenstorrent neither builds nor hosts. A pin bump is the only review gate, and it is a human one. |
| Fork into a Tenstorrent org repo | Control of the release, CI on real boards, a weights mirror Tenstorrent hosts. | A fork that is not merged back is a second codebase within months, at this release rate. Somebody has to own it. |
| Upstream it: move the repo (or mirror it) into the Tenstorrent org, with its author continuing to maintain it | The same control, without the divergence. | Needs the author's agreement, and a maintainer arrangement nobody has yet proposed. |
| Vendor the parts tt depends on | tt stops depending on an outside release for its own behaviour. | Only addresses tt's coupling, not the models or the weights. The coupling is thin already. |

### What I would do

**Pursue the third, and do the cheap half of the second now.** Concretely:

- Open the conversation about moving or mirroring `tt-bio` into the Tenstorrent org
  with its author. This is the only option that fixes the dependency shape without
  creating a fork to maintain, and the longer `tt model list` lists these models the
  more it is worth having.
- Independently of that, **mirror the weights.** `moritztng/boltz-2` and
  `moritztng/boltzgen` are a single point of failure for two of the six families, and
  mirroring them under a Tenstorrent Hugging Face org is a day of work that does not
  need anyone's agreement about the code. Point `MODELS` at the mirror when it exists.
- Do not fork the code pre-emptively. At this release cadence a fork diverges faster
  than it pays for itself, and the pin already bounds what reaches a user.

### Version policy

Today: one `golden_version` in `supplement.toml`, bumped by hand, with the bio
workloads re-run on a QuietBox 2 each time. The comment there explains why it is by
hand — `tt bio` depends on how each tt-bio command spells its chip flags and on what
it prints, so a release can break tt without changing any API.

The recommendation is to keep it by hand and write the checklist down, because
"re-run the workloads" is currently knowledge rather than a document. A bump should
be gated on, at minimum: every model in `MODELS` still accepted by the `--model` it
belongs to; `tt bio weights` still parses into the same artifact→model shape;
`tt bio status`, `tt bio preflight` and a one-target fold still behave; and the ttnn
version in the new release's `tenstorrent` extra still matching a compiler tt knows
how to fetch (`backends/bio/compiler.py` reads that from the wheel, so a surprise
there is caught rather than guessed).

Two automatable pieces are worth having before the catalogue grows: a test that every
`name` in `MODELS` appears in the corresponding `--model` enum of the installed
tt-bio, and one that every `hf_repo` resolves. Both need tt-bio present, so they
belong in the hardware suite (`tests/hardware/`), not the fake one.
