"""Basic constraint (p, S) and its composition on a kinematic chain."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1),
                        torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def point_jacobian(p, R, J, r_tool):
    """Position and Jacobian of a point fixed in the tool frame.
    p (B,3), R (B,3,3), J (B,6,n) geometric Jacobian of the tool frame,
    r_tool (3,) or (B,3) point in the tool frame -> x (B,3), Jx (B,3,n)."""
    r = r_tool.expand(p.shape[0], 3) if r_tool.dim() == 1 else r_tool
    rw = (R @ r.unsqueeze(-1)).squeeze(-1)
    x = p + rw
    Jx = J[:, :3] - skew(rw) @ J[:, 3:]
    return x, Jx


@dataclass
class PointOn:
    """Tool point `r_tool` (tool frame) must lie on / inside the set `S`."""
    r_tool: torch.Tensor
    S: object
    name: str = ''

    def rows(self, p, R, J):
        """Equality rows A (B,k,n) and residual (B,k); margin rows and
        margins for a region (None when the set has no inequality part)."""
        x, Jx = point_jacobian(p, R, J, self.r_tool)
        A = res = Am = m = None
        if getattr(self.S, 'kind', 'eq') in ('eq', 'mixed'):
            N = self.S.normals(x)                              # (B,k,3)
            A = N @ Jx
            res = self.S.residual(x)
        if hasattr(self.S, 'margin'):
            Nm = self.S.margin_normals(x)
            Am = Nm @ Jx
            m = self.S.margin(x)
        return A, res, Am, m


@dataclass
class Composite:
    parts: list = field(default_factory=list)

    def rows(self, p, R, J):
        A, res, Am, m = [], [], [], []
        for c in self.parts:
            a, r, am, mm = c.rows(p, R, J)
            if a is not None:
                A.append(a); res.append(r)
            if am is not None:
                Am.append(am); m.append(mm)
        A = torch.cat(A, 1) if A else None
        res = torch.cat(res, 1) if res else None
        Am = torch.cat(Am, 1) if Am else None
        m = torch.cat(m, 1) if m else None
        return A, res, Am, m

    @property
    def n_eq(self):
        return sum(getattr(c.S, 'codim', 0) for c in self.parts)

    def analyse(self, p, R, J, tol=1e-6):
        """Row count, numerical rank of the equality rows, and the dimension
        of the admissible motion (null space) per batch element."""
        A, res, Am, m = self.rows(p, R, J)
        n = J.shape[-1]
        if A is None:
            return dict(rows=0, rank=torch.zeros(p.shape[0], dtype=torch.long), free=torch.full((p.shape[0],), n),
                        active_margins=None if m is None else (m <= 0).sum(1))
        s = torch.linalg.svdvals(A)
        rank = (s > tol * s[:, :1].clamp_min(1e-12)).sum(1)
        return dict(rows=A.shape[1], rank=rank, free=n - rank, sv=s,
                    active_margins=None if m is None else (m <= 0).sum(1))
