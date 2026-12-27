from .decoder import Decoder, DecoderSplattingCUDACfg

DecoderCfg = DecoderSplattingCUDACfg


def get_decoder(decoder_cfg: DecoderCfg) -> Decoder:
    if decoder_cfg.name != "splatting_cuda":
        raise ValueError(f"Unknown decoder: {decoder_cfg.name}")

    # Keep CUDA extension compilation out of config composition and --cfg jobs.
    from .decoder_splatting_cuda import DecoderSplattingCUDA

    return DecoderSplattingCUDA(decoder_cfg)
