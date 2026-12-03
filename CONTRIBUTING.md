# Contributing

Thanks for helping with Autofit. Bug reports, ideas and pull requests are welcome.

## Issues

Open an [issue](https://github.com/PriorLabs/autofit/issues) with what you did,
what you expected and what happened, plus the output of `/af doctor` (or
`autofit doctor`). The feedback zip (`/af feedback`) holds the conversations,
including rows of your data. Before you share it, publicly or privately, make
sure it holds nothing you are not comfortable sharing.

Report security problems privately, as [SECURITY.md](SECURITY.md) describes.

## Pull requests

For anything larger than a small fix, open an issue first so we can agree on the
approach.

Setup and the layout of the repository are in the Development section of
[docs/reference.md](docs/reference.md). Before you open a pull request:

```bash
uv run ruff check .
uv run ruff format .
uv run pytest -n 4 tests
claude plugin test .        # when you change hooks/register.ts
claude plugin validate .    # when you change the plugin's manifests
uv run --only-group zizmor zizmor .github  # when you change .github/
```

CI runs the same checks. Without `GH_TOKEN`, zizmor skips its online audits
(for example, that each pinned SHA belongs to its action's repository); CI runs
them with its read-only token. The tests fake Claude and the TabPFN API, so they need
no keys. `/autofit-qa` runs Autofit for real and costs money; it is optional
(see `qa/README.md`).

Leave `uv.lock` alone unless your change needs a new dependency; maintainers
update the lock.

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
