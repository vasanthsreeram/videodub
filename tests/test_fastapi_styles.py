"""Tests for FastAPI style controls and prefix construction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.fastapi_app import app, build_style_prefix, HIGGS_V3_TOKENS


client = TestClient(app)


class TestBuildStylePrefix:
    """Test the build_style_prefix function."""

    def test_empty_prefix(self):
        result = build_style_prefix(
            emotion="none",
            prosody_expressive="none",
            prosody_speed="none",
            prosody_pitch="none",
            freeform_tokens="",
            style="none",
        )
        assert result == ""

    def test_emotion_only(self):
        result = build_style_prefix(
            emotion="elation",
            prosody_expressive="none",
            prosody_speed="none",
            prosody_pitch="none",
            freeform_tokens="",
            style="none",
        )
        assert result == "<|emotion:elation|>"

    def test_style_singing(self):
        result = build_style_prefix(
            emotion="none",
            prosody_expressive="none",
            prosody_speed="none",
            prosody_pitch="none",
            freeform_tokens="",
            style="singing",
        )
        assert result == "<|style:singing|>"

    def test_style_shouting(self):
        result = build_style_prefix(
            emotion="none",
            prosody_expressive="none",
            prosody_speed="none",
            prosody_pitch="none",
            freeform_tokens="",
            style="shouting",
        )
        assert result == "<|style:shouting|>"

    def test_style_whispering(self):
        result = build_style_prefix(
            emotion="none",
            prosody_expressive="none",
            prosody_speed="none",
            prosody_pitch="none",
            freeform_tokens="",
            style="whispering",
        )
        assert result == "<|style:whispering|>"

    def test_emotion_and_style_combined(self):
        result = build_style_prefix(
            emotion="elation",
            prosody_expressive="none",
            prosody_speed="none",
            prosody_pitch="none",
            freeform_tokens="",
            style="singing",
        )
        assert "<|emotion:elation|>" in result
        assert "<|style:singing|>" in result

    def test_full_v8_prefix(self):
        result = build_style_prefix(
            emotion="elation",
            prosody_expressive="expressive_high",
            prosody_speed="speed_fast",
            prosody_pitch="none",
            freeform_tokens="",
            style="none",
        )
        assert "<|emotion:elation|>" in result
        assert "<|prosody:expressive_high|>" in result
        assert "<|prosody:speed_fast|>" in result

    def test_all_tokens_combined(self):
        result = build_style_prefix(
            emotion="enthusiasm",
            prosody_expressive="expressive_high",
            prosody_speed="speed_fast",
            prosody_pitch="pitch_high",
            freeform_tokens="<|custom:token|>",
            style="shouting",
        )
        assert "<|emotion:enthusiasm|>" in result
        assert "<|style:shouting|>" in result
        assert "<|prosody:expressive_high|>" in result
        assert "<|prosody:speed_fast|>" in result
        assert "<|prosody:pitch_high|>" in result
        assert "<|custom:token|>" in result


class TestIndexEndpoint:
    """Test that the index page contains the clean profile/settings UI."""

    def test_index_returns_html(self):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_index_contains_profile_ui(self):
        response = client.get("/")
        html = response.text
        assert "Voice profile" in html
        assert "Profile settings" in html
        assert "Apply profile" in html

    def test_index_contains_style_dropdown_options(self):
        response = client.get("/")
        html = response.text
        assert "Singing" in html
        assert "Shouting" in html
        assert "Whispering" in html
        assert 'x-model="speech.style"' in html

    def test_index_contains_advanced_delivery_collapsed(self):
        response = client.get("/")
        html = response.text
        assert "Advanced delivery tags" in html
        assert "Sound effects" in html
        assert "Inline pauses" in html

    def test_index_removes_old_branding(self):
        response = client.get("/")
        html = response.text
        assert "Higgs-only voice lab" not in html
        assert "Generate A/B/C with Higgs" not in html
        assert "Generate voice" in html


class TestHealthEndpoint:
    """Test the health check endpoint."""

    def test_health_returns_ok(self):
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data


class TestHiggsTokensEndpoint:
    """Test the Higgs tokens endpoint."""

    def test_higgs_tokens_returns_styles(self):
        response = client.get("/api/higgs/tokens")
        assert response.status_code == 200
        data = response.json()
        assert "tokens" in data
        assert "styles" in data["tokens"]

    def test_higgs_tokens_styles_content(self):
        response = client.get("/api/higgs/tokens")
        data = response.json()
        styles = data["tokens"]["styles"]["tokens"]
        style_values = [s["value"] for s in styles]
        assert "singing" in style_values
        assert "shouting" in style_values
        assert "whispering" in style_values


class TestSpeechGenerateEndpoint:
    """Test the speech generate endpoint accepts style parameter."""

    @patch("app.fastapi_app.generate_single_candidate")
    def test_speech_generate_accepts_style(self, mock_gen):
        mock_gen.return_value = {
            "candidate_id": "A",
            "temperature": 0.55,
            "prefix": "<|style:singing|>",
            "full_text": "<|style:singing|>Test",
            "success": True,
            "elapsed_s": 1.0,
            "wav_url": None,
            "mp3_url": None,
            "error": None,
            "logs": [],
        }

        response = client.post(
            "/api/speech/generate",
            data={
                "script": "Test script",
                "emotion": "none",
                "prosody_expressive": "none",
                "prosody_speed": "none",
                "prosody_pitch": "none",
                "freeform_tokens": "",
                "style": "singing",
                "temperature": 0.55,
                "max_new_tokens": 2048,
                "candidate_count": 1,
                "preset": "custom",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "<|style:singing|>" in data["configured_prefix"]

    @patch("app.fastapi_app.generate_single_candidate")
    def test_speech_generate_style_in_model_input(self, mock_gen):
        mock_gen.return_value = {
            "candidate_id": "A",
            "temperature": 0.55,
            "prefix": "<|style:whispering|>",
            "full_text": "<|style:whispering|>Test",
            "success": True,
            "elapsed_s": 1.0,
            "wav_url": None,
            "mp3_url": None,
            "error": None,
            "logs": [],
        }

        response = client.post(
            "/api/speech/generate",
            data={
                "script": "Test script",
                "style": "whispering",
                "emotion": "none",
                "prosody_expressive": "none",
                "prosody_speed": "none",
                "prosody_pitch": "none",
                "freeform_tokens": "",
                "temperature": 0.55,
                "max_new_tokens": 2048,
                "candidate_count": 1,
                "preset": "custom",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "<|style:whispering|>" in data["model_input"]

    @patch("app.fastapi_app.generate_single_candidate")
    def test_final_prompt_override_bypasses_prefix(self, mock_gen):
        mock_gen.return_value = {
            "candidate_id": "A",
            "temperature": 0.55,
            "prefix": "",
            "full_text": "Custom final prompt here",
            "success": True,
            "elapsed_s": 1.0,
            "wav_url": None,
            "mp3_url": None,
            "error": None,
            "logs": [],
        }

        response = client.post(
            "/api/speech/generate",
            data={
                "script": "Original script",
                "style": "singing",
                "emotion": "elation",
                "prosody_expressive": "expressive_high",
                "prosody_speed": "none",
                "prosody_pitch": "none",
                "freeform_tokens": "",
                "temperature": 0.55,
                "max_new_tokens": 2048,
                "candidate_count": 1,
                "preset": "custom",
                "use_final_prompt_override": "1",
                "final_prompt": "Custom final prompt here",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["final_prompt_override"] is True
        assert data["model_input"] == "Custom final prompt here"


class TestDubGenerateEndpoint:
    """Test the dub generate endpoint accepts style parameter."""

    @patch("app.fastapi_app.generate_single_candidate")
    def test_dub_generate_accepts_style(self, mock_gen):
        # First create a mock job directory
        from app.fastapi_app import RUNS_DIR
        import json

        job_id = "test-dub-job"
        job_dir = RUNS_DIR / "dubbing" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "metadata.json").write_text(json.dumps({"job_id": job_id}))

        mock_gen.return_value = {
            "candidate_id": "dub",
            "temperature": 0.55,
            "prefix": "<|style:shouting|>",
            "full_text": "<|style:shouting|>Test dub",
            "success": True,
            "elapsed_s": 1.0,
            "wav_url": None,
            "mp3_url": None,
            "error": None,
            "logs": [],
        }

        response = client.post(
            "/api/dub/generate",
            data={
                "job_id": job_id,
                "target_script": "Test dub script",
                "style": "shouting",
                "emotion": "none",
                "prosody_expressive": "none",
                "prosody_speed": "none",
                "prosody_pitch": "none",
                "freeform_tokens": "",
                "temperature": 0.55,
                "max_new_tokens": 2048,
            },
        )

        assert response.status_code == 200

        # Cleanup
        import shutil
        shutil.rmtree(job_dir, ignore_errors=True)


class TestHiggsV3TokensDefinition:
    """Verify the HIGGS_V3_TOKENS contains styles."""

    def test_styles_defined(self):
        assert "styles" in HIGGS_V3_TOKENS
        assert "tokens" in HIGGS_V3_TOKENS["styles"]

    def test_styles_values(self):
        styles = HIGGS_V3_TOKENS["styles"]["tokens"]
        values = [s["value"] for s in styles]
        assert "singing" in values
        assert "shouting" in values
        assert "whispering" in values

    def test_styles_category(self):
        assert HIGGS_V3_TOKENS["styles"]["category"] == "style"
