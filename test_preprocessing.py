from PIL import Image
import numpy as np
from improved_app import preprocess_pil as preprocess_pil_alias, preprocess_pil as preprocess_pil  # alias handling

def test_preprocess_shape():
    img = Image.new('RGB', (200,200), color=(255,0,0))
    arr = preprocess_pil(img, target_size=(150,150))
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (1,150,150,3)
    assert arr.max() <= 1.0 and arr.min() >= 0.0
