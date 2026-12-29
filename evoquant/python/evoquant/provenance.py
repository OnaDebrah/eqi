"""Record which version of the code produced a result."""
import subprocess
from pathlib import Path


def git(*arguments: str) -> str:
    """Output of a Git command run in this repository, or "not available".

    Git may be missing, and a copy downloaded as a zip file has no history.
    """
    try:
        done = subprocess.run(["git", *arguments], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True)
    except OSError:
        return "not available"
    return done.stdout.strip() if done.returncode == 0 else "not available"
