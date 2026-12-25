import pathlib
from unittest import mock

import torch

TEST_DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "testdata"


class _GenerateOutputDataStub:
    def __init__(self, text: str) -> None:
        self._text = text

    def generate_txt_output(self) -> str:
        return self._text


def _torch_model_stub(*, predict_return_value=None):
    model = mock.create_autospec(torch.nn.Module, instance=True)
    if predict_return_value is not None:
        model.return_value = predict_return_value
    return model
