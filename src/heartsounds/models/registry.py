"""Explicit registry mapping `ModelConfig.name` to PyTorch architectures."""

from __future__ import annotations

import torch.nn as nn

from heartsounds.config import ModelConfig
from heartsounds.models.domain_wildcards_mil import (
    CardioPHONMILNet,
    MERTRhythmMILNet,
    PaPaGeiEnvelopeMILNet,
)
from heartsounds.models.spec_tempogram_mil import SpecTempogramMILNet
from heartsounds.models.ssl_transformer_mil import SSLTransformerMILNet
from heartsounds.models.waveform_mil import WaveformMILNet


def build_model(cfg: ModelConfig) -> nn.Module:
    """Instantiate a neural model architecture from its typed configuration."""
    if cfg.name == "waveform_mil":
        return WaveformMILNet(cfg)
    if cfg.name == "spec_tempogram_mil":
        return SpecTempogramMILNet(cfg)
    if cfg.name == "ssl_transformer_mil":
        return SSLTransformerMILNet(cfg)
    if cfg.name == "cardiophon_mil":
        return CardioPHONMILNet(cfg)
    if cfg.name == "papagei_envelope_mil":
        return PaPaGeiEnvelopeMILNet(cfg)
    if cfg.name == "mert_rhythm_mil":
        return MERTRhythmMILNet(cfg)
    raise ValueError(
        f"Unknown model.name={cfg.name!r}; expected one of "
        "('waveform_mil', 'spec_tempogram_mil', 'ssl_transformer_mil', "
        "'cardiophon_mil', 'papagei_envelope_mil', 'mert_rhythm_mil')"
    )
