from .encoder import Encoder
from .encoder_rlsplat import EncoderRLSplat, EncoderRLSplatCfg

ENCODERS = {
    "rlsplat": EncoderRLSplat,
}

EncoderCfg = EncoderRLSplatCfg


def get_encoder(cfg: EncoderCfg) -> Encoder:
    return ENCODERS[cfg.name](cfg)
