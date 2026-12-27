from .loss import Loss
from .loss_lpips import LossLpips, LossLpipsCfgWrapper
from .loss_mse import LossMse, LossMseCfgWrapper
from .loss_offset import LossOffset, LossOffsetCfgWrapper
from .loss_projection import LossProjection, LossProjectionCfgWrapper
from .loss_voronoi import LossVoronoi, LossVoronoiCfgWrapper

LOSSES = {
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
    LossOffsetCfgWrapper: LossOffset,
    LossProjectionCfgWrapper: LossProjection,
    LossVoronoiCfgWrapper: LossVoronoi,
}

LossCfgWrapper = (
    LossLpipsCfgWrapper
    | LossMseCfgWrapper
    | LossOffsetCfgWrapper
    | LossProjectionCfgWrapper
    | LossVoronoiCfgWrapper
)


def get_losses(cfgs: list[LossCfgWrapper]) -> list[Loss]:
    return [LOSSES[type(cfg)](cfg) for cfg in cfgs]
