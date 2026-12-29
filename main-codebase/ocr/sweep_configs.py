"""
MoE experiment grid (paper Tables 2-4).

ARCH_GRID holds the nine K x dff runs of Table 3 and the k=2 run of Table 4.
BASELINE is standard Tesseract 5 trained the same way (Table 2).
"""
from dataclasses import dataclass
from typing import List, Tuple

_BACKBONE = "[1,48,0,1 Ct3,3,16 Mp3,3 Lfys64 Lfx96 Lrx96 Lfx512 "
_CHARSET = 114  # outputs of the Hindi recoder; only used for parameter counts


@dataclass(frozen=True)
class MoEArch:
    K: int              # experts; 0 means no MoE layer
    dff: int            # hidden width of each expert
    top_k: int = 1
    d: int = 512        # must match Lfx512

    @property
    def name(self) -> str:
        if self.K == 0:
            return "tess5_baseline"
        suffix = "" if self.top_k == 1 else f"_top{self.top_k}"
        return f"moe_K{self.K}_dff{self.dff}{suffix}"

    def vgsl(self) -> str:
        moe = f"Xe{self.K},{self.d},{self.dff},{self.top_k} " if self.K else ""
        return f"{_BACKBONE}{moe}O1c###]"

    def approx_params(self) -> int:
        """Trainable parameters after the backbone."""
        out = (self.d + 1) * _CHARSET
        if self.K == 0:
            return out
        router = 2 * (self.d + 1) * self.K  # logits and noise scale
        experts = self.K * ((self.d + 1) * self.dff + (self.dff + 1) * self.d)
        return router + experts + out


@dataclass(frozen=True)
class HPOverride:
    pretrain_lr: float = 0.002
    finetune_lr: float = 0.00001
    pretrain_iters: int = 200_000
    finetune_iters: int = 100_000
    moe_balance_alpha: float = 0.01
    moe_dropout: float = 0.1     # not given in the paper

    @property
    def tag(self) -> str:
        tag = (f"pl{self.pretrain_lr:g}_fl{self.finetune_lr:.0e}"
               f"_pi{self.pretrain_iters}_fi{self.finetune_iters}")
        # Non-default MoE settings get their own folder.
        if self.moe_balance_alpha != 0.01:
            tag += f"_alpha{self.moe_balance_alpha:g}"
        if self.moe_dropout != 0.1:
            tag += f"_drop{self.moe_dropout:g}"
        return tag.replace(".", "p")


ARCH_GRID: List[MoEArch] = [
    MoEArch(K=K, dff=dff) for K in (2, 4, 8) for dff in (128, 256, 384)
] + [MoEArch(K=4, dff=128, top_k=2)]

BASELINE = MoEArch(K=0, dff=0)

HP_GRID: List[HPOverride] = [HPOverride()]


def iter_combinations(archs: List[MoEArch] = ARCH_GRID) -> List[Tuple[MoEArch, HPOverride]]:
    return [(a, h) for a in archs for h in HP_GRID]
