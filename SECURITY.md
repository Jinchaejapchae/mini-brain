# Security policy

## Reporting a vulnerability

Please do **not** open a public issue for a security problem. Use GitHub's private vulnerability reporting instead:
on the repository page open the **Security** tab and choose **Report a vulnerability**. Include what you found, how to
reproduce it, and the affected version (`python -c "import minibrain; print(minibrain.__file__)"` shows which copy you are running, and the `version` in pyproject.toml of that checkout is the version; the `minibrain` project on PyPI is not this project).

You should get an answer within a few days; this is a volunteer-run project, so please be patient. Fixes are released
as a new version and credited in the release notes unless you prefer otherwise.

## Scope

In scope: the `minibrain` package and the scripts in this repository, for example unsafe handling of checkpoints,
files or paths, or secrets leaking into logs or exports.

Note on checkpoints: MiniBrain loads them with `torch.load(..., weights_only=True)`, which refuses arbitrary pickled code,
but you should still only load checkpoints you trust or trained yourself.

Out of scope: third-party packages (PyTorch, NumPy, Hugging Face libraries), models and datasets downloaded at run time,
and the separate private add-on package.
