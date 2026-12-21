"""Names the checkout a program runs from. Copy it into a repo and import it.

The house deploys by ``git pull`` (installed scripts are symlinks into the
checkout), so the only honest version is what git says about the working
tree at run time. Every entry point logs it first, so a log can always be
matched to the code that wrote it, including an unmerged branch left
checked out or local edits (``-dirty``). The line goes to the program's log
or to stderr, never to stdout, which belongs to the program's output. A hook
is the exception: it logs the version to a log file only and never to
stderr, because a PreToolUse hook's stderr is the block reason Claude sees.

Releases are annotated tags vX.Y.Z (README, "Releasing"), so
``repo_version()`` returns ``v1.2.0-0-gabc1234`` on a release,
``v1.2.0-3-gdef5678`` three commits past it, ``abc1234`` before the first
tag, with ``-dirty`` appended when tracked files have local changes, or
``unknown`` when git cannot answer (no git, not a repository, a timeout,
or a ``git status`` that fails, so an unchecked tree never reads as clean).
git runs without the caller's GIT_* variables and never writes the index
(#124).

Copying it: put the file beside the program's modules (``lib/``, ``ci/``, a
package) and import it as a module. Here it lives one directory below the
repo root; edit REPO_ROOT when the copy lives at the root or deeper. Then:

    import version
    ...
    logging.info('<repo> %s', version.repo_version())  # the first line

REPO_VERSION, when set in the environment, is returned as is; tests pin it
so their transcripts stay stable.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

# The checkout: this file resolved through symlinks, then up one level. Add
# a `.parent` per extra directory when the copy lives deeper.
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TIMEOUT_SECONDS = 60


def find_git(platform: str = sys.platform) -> str:
    """The git to run on this platform.

    Absolute on macOS and Linux: launchd and cron give jobs a minimal PATH,
    and /usr/bin/git on the Mac resolves through a full Xcode, so no install
    dialog hangs a job. Windows has no /usr/bin, so there it is whatever git
    PATH finds (Git for Windows puts one there), else the bare name, which
    fails to start and so reads as 'unknown'.
    """
    if platform == 'win32':
        return shutil.which('git') or 'git'
    return '/usr/bin/git'


GIT = find_git()


def repo_version() -> str:
    """The version of the checkout this file lives in.

    Returns:
        REPO_VERSION when set, else the git describe string, else 'unknown'.
    """
    pinned = os.environ.get('REPO_VERSION')
    if pinned:
        return pinned
    text = run_git('describe', '--tags', '--long', '--always')
    if not text:
        return 'unknown'
    # -dirty from status, not `describe --dirty`, which rewrites the index.
    # A failing status (a corrupt index, say) is 'unknown', not clean.
    status = run_git('status', '--porcelain', '--untracked-files=no')
    if status is None:
        return 'unknown'
    if status:
        text += '-dirty'
    return text


def run_git(*args: str) -> str | None:
    """The stripped stdout of git run on REPO_ROOT, or None when it fails.

    None of the caller's GIT_* variables reach it (a GIT_DIR there would
    name another repository, a GIT_WORK_TREE another tree), and optional
    locks are off, so a read never rewrites the index (#124).
    """
    argv = [GIT, '--no-optional-locks', '-C', str(REPO_ROOT), *args]
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        result = subprocess.run(  # noqa: S603 (fixed argv, no shell)
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_SECONDS,
            check=False,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode:
        return None
    return result.stdout.strip()
