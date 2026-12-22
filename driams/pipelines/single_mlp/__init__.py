"""Single MLP pipeline."""

from .inference import predict
from .training import train

__all__ = ["train", "predict"]
