# Quick start: `tt robotics`

> **Beta:** `tt robotics` is on the beta channel only. Join it with
> `tt self update --channel beta`; `tt self update --channel stable` goes back.

## What it is

`tt robotics` gives robotics developers one place to serve robot policies on Tenstorrent
chips, check and benchmark them, train, simulate, and run a reference app. It is built on
[TT-Robotics](https://github.com/jashansinghTT/tacit/blob/v2.1.0b3/docs/robotics/GUIDE.md)
and is for a developer connecting a real robot or a simulator to a policy on a
QuietBox 2.

Why use it:

- **From a policy name to a served endpoint in one command.** `tt` installs TT-Robotics
  on first use (about 3 GB), so there is nothing to clone or build.
- **Know what a policy expects before you wire up a robot.** `spec` shows the cameras,
  state and actions it takes and returns, `check` sends it a test request, and `bench`
  measures the latency and the control rate it can sustain.
- **One tool for the whole loop.** Serve, integrate, train, simulate and validate your
  data with the same command, in the terminal or the web UI.

## A typical journey

1. **Look around.** `tt robotics` alone shows what is running on each chip, where the web
   app is, and three commands to try next.

   ```bash
   tt robotics
   tt robotics list        # the policies and perception models you can serve here
   ```

2. **Serve a policy.** It runs on one free chip. `--dry-run` shows the chip and port it
   would use, or what holds them, without starting anything.

   ```bash
   tt robotics serve changh95/xvla-base-p150 --dry-run
   tt robotics serve changh95/xvla-base-p150
   ```

3. **Integrate it.** See what the policy takes and returns, send it one checked request,
   then measure it.

   ```bash
   tt robotics spec
   tt robotics check
   tt robotics bench -n 20
   ```

4. **Go further.** Train a task on a chip, drive a simulated arm with a policy the scene
   can feed (X-VLA's base checkpoint is refused), or check your recordings against the policy.

   ```bash
   tt robotics train --help
   tt robotics sim --help
   tt robotics dataset --help
   ```

5. **See it all together.** Open the web UI, or start the reference app, which serves
   several models on chips 0 to 2. Those chips must be free (serve the policy in step 2
   with `--chips 3` to leave them), and its first start downloads about 98 GB.

   ```bash
   tt robotics ui
   tt robotics demo up
   ```

6. **Clean up.**

   ```bash
   tt robotics status
   tt robotics stop xvla-base-p150
   tt robotics demo down
   ```

## Commands

`tt robotics --help` lists every command, and each command has its own `--help`.

| Stage | Command | What it does |
| --- | --- | --- |
| Run | `tt robotics list` | Robot policies and perception models you can serve on this machine |
| | `tt robotics serve MODEL` | Serve one on a chip (`--stack FILE` serves several from one file) |
| | `tt robotics status`, `stop`, `logs` | What runs on the box with its chip, endpoint and health; stop it; read its log |
| Integrate | `tt robotics spec` | What a served policy expects and returns |
| | `tt robotics check` | Send one test request and check the answer |
| | `tt robotics bench` | Latency and the control rate the policy sustains |
| Train | `tt robotics train TASK` | Train a reinforcement-learning task on a chip (or the CPU) and keep a checkpoint |
| Simulate | `tt robotics sim` | Drive a simulated arm with a served policy, or play a trained checkpoint |
| Adapt | `tt robotics dataset validate`, `convert` | Check a LeRobot dataset or ROS 2 bag against a policy's spec; convert between them |
| | `tt robotics finetune` | What fine-tuning a policy would need (not available on Tenstorrent hardware yet) |
| Reference app | `tt robotics demo up`, `down`, `status` | Start, stop and look at the reference app |
| | `tt robotics ui` | The web UI's address (with an `ssh -L` line when you are on SSH) |

`tt self remove-tool tt-robotics` removes TT-Robotics and frees its disk space. `tt`
installs it again when a command needs it.

More detail: [the TT-Robotics guide](https://github.com/jashansinghTT/tacit/blob/v2.1.0b3/docs/robotics/GUIDE.md)
and its walkthroughs.
