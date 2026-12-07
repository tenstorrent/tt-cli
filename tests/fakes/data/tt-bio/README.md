# What tt-bio printed

Output of real `tt-bio` 0.49.0 runs that failed, for the tests of how `tt bio`
reports a failure (`tests/unit/test_bio_failures.py`, `test_bio_screen.py`,
`tests/cli/test_bio_failures_cmd.py`). Each file is stderr as tt-bio wrote it
with its output piped, captured on a QuietBox 2. The user name, host name and
directories were replaced; nothing else was edited, with the one exception
noted under the table.

| File | The run |
| --- | --- |
| `compiler-mismatch.txt` | A fold with the system SFPI 7.71.0 in place of the 7.35.3 the ttnn wheel was built with. Exit 1. |
| `contended.txt` | A fold on a chip another tt-bio run held, with `TT_BIO_LEASE_TIMEOUT=3`. Exit 75. |
| `no-such-device.txt` | `--devices 7` on a machine with chips 0 to 3. Exit 1. |
| `weights-unreachable.txt` | A Boltz-2 fold with the weights missing and Hugging Face unreachable. Exit 1. |
| `controller-unreachable.txt` | A fold whose own local controller would not answer (`HTTP_PROXY` pointed at a closed port, with no `NO_PROXY`, so tt-bio's request to its own `localhost` controller was refused). Exit 1. Three tracebacks: a worker interrupted part-way through `import multiprocessing`, then the chained pair that ended the run. |
| `open-stuck.txt` | A fold on a chip a served model held (`tt serve distil-large-v3`, with Docker made to refuse tt's query so the fold was not kept off it): ten minutes at 0%, then tt-bio's watchdog. Exit 1. |

`open-stuck.txt` was run through `tt bio` on a terminal, and is the end of the log
tt saved: the last two frames of tt-bio's live display, as plain text, and all
that followed them. The ten minutes of frames before those were left out.

One file is not a capture. `weights-refused.txt` is `weights-unreachable.txt`
with the network error replaced by the message `huggingface_hub` 1.33.0 raises
for a gated repository (`utils/_http.py`), because a real one needs an account
that has been refused.

When tt's pin of tt-bio moves, run the failures again and replace these: the
tests are only as good as the match between these files and what the pinned
release prints.
