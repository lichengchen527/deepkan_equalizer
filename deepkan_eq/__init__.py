from . import data, trunk, model, equalizer, deploy
from .model import DeepKAN
from .equalizer import train, test, predict

__all__ = ["data", "trunk", "model", "equalizer", "deploy", "DeepKAN", "train", "test", "predict"]
