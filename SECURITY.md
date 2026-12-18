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

Note on the local server (`minibrain-rs serve`, started by the desktop launcher): it binds to `127.0.0.1` and refuses
requests whose `Host` header is not the server itself (DNS rebinding) and requests from any web page other than its
own chat page (foreign `Origin`, `Sec-Fetch-Site: cross-site|same-site`). The chat page receives a random token on
each launch and sends it with every API call; browser requests without it are refused. CLI clients and agent peers
that send no `Origin`/`Sec-Fetch-*` headers work as before. Starting the server with `--allow-remote` exposes it to
your network; only do that on a network you trust.
Server fixes only apply once the binary is rebuilt and the server restarted: the launchers rebuild
`minibrain-rs` whenever the Rust sources are newer than the binary (e.g. after `git pull`), and the macOS/Linux
launcher also restarts a server that is still running from an older build.
