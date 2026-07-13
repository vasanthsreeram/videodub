import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from pipeline import LANGUAGE_CHOICES, PipelineConfig
from gradio_app import build_app


def test_config_defaults():
    assert 'Chinese' in LANGUAGE_CHOICES
    assert str(PipelineConfig().voice_reference).endswith('assets/vas_reference.wav')


def test_build_app():
    app = build_app()
    assert app is not None
