from pathlib import Path

import numpy as np
from PIL import Image

from src.predict import predict, preprocess, CLASS_NAMES, pretty

SAMPLES = sorted((Path(__file__).parent.parent / "sample_images").glob("*.*"))


def test_preprocess_shape():
    img = Image.fromarray(np.zeros((300, 200, 3), dtype=np.uint8))
    assert preprocess(img).shape == (1, 224, 224, 3)


def test_prediction_output_is_valid():
    img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    top, confident = predict(img)
    probs = [p for _, p in top]
    assert len(top) == 3
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert probs == sorted(probs, reverse=True)
    assert isinstance(confident, bool)


def test_grayscale_and_png_inputs_work():
    img = Image.fromarray(np.full((128, 128), 120, dtype=np.uint8))   # 1-channel image
    top, _ = predict(img)
    assert len(top) == 3


def test_sample_images_mostly_correct():
    assert SAMPLES, "put the sample images in sample_images/"
    names = {pretty(c) for c in CLASS_NAMES}
    correct = sum(predict(Image.open(f))[0][0][0] == pretty(f.stem) for f in SAMPLES)
    assert all(pretty(f.stem) in names for f in SAMPLES)
    assert correct >= 0.7 * len(SAMPLES)