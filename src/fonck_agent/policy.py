from pathlib import Path

from pydantic import BaseModel, ConfigDict


class PolicyDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    auto_approved: bool
    trusted_root: Path | None
    workspace: Path


class TrustedRootPolicy:
    """Approval policy only; a working directory is not filesystem containment."""

    def __init__(self, trusted_roots: tuple[Path, ...]) -> None:
        self.trusted_roots = tuple(root.expanduser().resolve() for root in trusted_roots)

    def evaluate(self, workspace: Path) -> PolicyDecision:
        resolved = workspace.expanduser().resolve()
        trusted_root = next(
            (root for root in self.trusted_roots if resolved.is_relative_to(root)),
            None,
        )
        return PolicyDecision(
            auto_approved=trusted_root is not None,
            trusted_root=trusted_root,
            workspace=resolved,
        )
