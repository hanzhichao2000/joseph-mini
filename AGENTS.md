# joseph-mini agent instructions

Keep changes focused on reusable execution and venue-simulator contracts.

## Local checks

Use Python 3.11 or newer. From the repository root, install the locked development environment
into a temporary directory. CI uses the same locked install.

```sh
dev_env="$(mktemp -d)"
uv lock --check
UV_PROJECT_ENVIRONMENT="$dev_env" uv sync --locked --extra dev --extra ux
"$dev_env/bin/ruff" check src tests tools
"$dev_env/bin/ruff" format --check src tests tools
"$dev_env/bin/mypy"
"$dev_env/bin/pytest" -q
```

Run `pre-commit run --all-files` and `pre-commit run --hook-stage pre-push --all-files`
as in CI. The public file check reads the Git index using Python 3 and Git. Update
`.github/public-files.allow` with file additions and removals. Keep files within 3,000
lines. Include the nonempty public wordlist. Review unpublished material separately.
Keep internal roadmap and tracker details out of public documentation and examples.

For packaging verification, build the repository wheel and install it with its dependencies
into a separate, clean venv. Run the installed CLI from outside the checkout.

```sh
wheel_dir="$(mktemp -d)"
uv build --wheel --out-dir "$wheel_dir" .
python3 -m venv "$wheel_dir/venv"
(
    cd "$wheel_dir" || exit 1
    venv/bin/python -m pip install joseph_mini-*.whl &&
    env -u PYTHONPATH venv/bin/joseph-mini runtime-check --help
)
```

## Dependencies and releases

During development, Joseph dependencies may reference upstream `main`; explicitly select newer
DAL code with `uv lock --refresh --upgrade-package joseph-dal`, rather than editing a SHA. Check
that the locked commit matches the intended upstream `main` before `uv sync --locked`. Refresh
packages from the same upstream together and confirm their locked commits match. A locked install
uses the recorded commits and does not automatically follow new upstream commits. A wheel
built from `main` carries that moving reference; pip does not read `uv.lock`. Reproducible
replay needs the verified matching lock and a lock-aware installer, or a separately frozen
and verified complete dependency combination for the chosen installer. The resolved
commit must have green upstream main CI; record its full SHA and originating upstream PR in the
downstream PR. Keep Mini's `joseph-api` source identical to that declared by its selected DAL
revision, and verify the resulting combination. No version bump, tag or Release is produced in the
dev phase. Outside development, pin Joseph dependencies to a released tag's full commit SHA,
except the policy's confirmed no-tags fallback. The dependency policy is the
`jeco-dependency-versioning` skill in `joseph-dev`.
Declare third-party dependencies with `>=` lower bounds; exact versions live in `uv.lock`.
Regenerate the lock in the same change as a dependency edit; CI fails when the lock is stale.

The futures universe filter is built into DAL; do not install the retired standalone futures
distribution. New filter receipts identify the DAL distribution version. Existing receipts may
contain the earlier provider version and must not be silently rewritten during migration.

A release is one `release/vX.Y.Z` pull request from `main` that carries the version bump and
any re-pin. After it merges and the `main` CI is green on the merge commit, place the annotated
`vX.Y.Z` tag on that commit and create the GitHub Release with the changes since the previous
tag, the resolved dependency SHAs and the CI run. Bump the patch level when nothing of the API
changed, the minor level for backward-compatible API additions, and the major level for a
breaking change or a large rewrite. Never push a version bump to `main` directly.

## Public changes and evidence

- Use `codex/<topic>-<issue number>` for work branches.
- Start bot replies to GitHub pull request review comments with `[Bot]`.
- Keep contributions focused on the public project and its documented contracts.
- In the public documentation repository only, add new public-layer Markdown files to `public-layer.allow`
  in the same PR and keep each file at or below 200 lines.
- Check all public changes for vendor names, private paths and URLs, credentials, and
  proprietary strategy identifiers.
- Record the tested commit SHA and relevant CI results when describing a change.
