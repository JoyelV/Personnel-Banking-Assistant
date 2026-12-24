# Testing and CI

The tests need no Gemini key and no network. `tests/conftest.py` installs a dummy
key, fails any test that opens a connection outside this machine, and creates a
new JWT key pair for every run.

## Run the CI checks locally

Use Python 3.13 and run from the project root.

Linux or macOS:

```
python3.13 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then, on any system, the same commands CI runs:

```
python scripts/check_secrets.py
python -m pip install --only-binary :all: -r requirements-dev.txt
python -m pip check
python -m pytest -ra --tb=short --show-capture=no
```

Leave out `--show-capture=no` to see the logs of a failed test.

`check_secrets.py` checks commits, not uncommitted files, so run it after
committing and before pushing.

## What CI does

`.github/workflows/ci.yml` runs on every pull request, on every push to `main`,
and on demand. It uses Ubuntu 24.04, Python 3.13 and a clean install of the
pinned dependencies.

- **Results:** the run's summary page shows the counts and names each failed
  test. The full JUnit report is attached for 14 days.
- **Secrets:** the workflow uses no repository secrets and has a read-only token.
  `check_secrets.py` fails the run if a key, a token or a private file such as
  `.env` appears anywhere in the history. It prints the location, never the
  value. It knows common formats only, so also turn on GitHub's secret scanning
  and push protection in the repository settings.
- **Hanging tests:** pytest prints every thread's stack after 60 seconds, and
  the job stops after 10 minutes.

CI does not call Gemini, lint, check types or deploy.
