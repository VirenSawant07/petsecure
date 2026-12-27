"""The audio front-end must always give the model a 128 x 128 spectrogram; uploads of the wrong type are refused."""
import io

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

from inference import SAMPLE_RATE, load_audio, load_photo, log_mel


@pytest.mark.parametrize("seconds", [0.5, 3.0, 10.0])
def test_log_mel_shape_is_fixed(seconds):
    y = np.random.default_rng(0).normal(size=int(seconds * SAMPLE_RATE)).astype("float32")
    spec = log_mel(y)
    assert spec.shape == (128, 128)
    assert np.isfinite(spec).all() and spec.max() == pytest.approx(0.0)   # decibels relative to the loudest point


def test_rejects_wrong_file_types():
    with pytest.raises(RuntimeError):   # soundfile.LibsndfileError: format not recognised
        load_audio(io.BytesIO(b"this is not audio"))
    gif = io.BytesIO()   # a valid image, but not a JPG or PNG, whatever its file name says
    Image.new("RGB", (8, 8)).save(gif, "GIF")
    gif.seek(0)
    with pytest.raises(UnidentifiedImageError):
        load_photo(gif)
