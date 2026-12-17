# Contributing

Thank you for helping protect photographers' and artists' work.

## Developer Certificate of Origin

Contributions are accepted under the
[Developer Certificate of Origin 1.1](https://developercertificate.org/). By
signing off a commit you certify that you wrote the change, or otherwise have
the right to submit it under this project's license (AGPL-3.0-or-later).

Sign off every commit:

```sh
git commit -s
```

This adds a line like `Signed-off-by: Your Name <you@example.com>` to the commit
message.

## Guidelines

- Every source file starts with the SPDX header:
  ```python
  # SPDX-FileCopyrightText: <year> <name>
  # SPDX-License-Identifier: AGPL-3.0-or-later
  ```
- Do not copy code from other projects unless its license is compatible with
  AGPL-3.0, and say where it comes from. Implementing a method from a paper is
  preferred.
- Do not commit photos you do not have the rights to. Tests generate their own
  images.
- Run `uv run pytest`, `uv run ruff check src tests` and `uv run ty check`
  before opening a pull request.
