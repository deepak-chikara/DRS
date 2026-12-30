"""Prompt tests for the current LBW review rules."""

from drs.services.advisory.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt


def test_prompt_version_is_current():
    assert PROMPT_VERSION == "2.0"


def test_prompt_says_bat_first_is_not_out():
    text = SYSTEM_PROMPT.lower()
    assert "bat first is not out" in text
    assert 'contact_kind is "bat"' in SYSTEM_PROMPT


def test_prompt_keeps_unclear_bat_or_pad_as_review():
    text = SYSTEM_PROMPT.lower()
    assert "unclear" in text
    assert "stays review" in text
    assert 'contact_kind is "review"' in SYSTEM_PROMPT


def test_prompt_allows_confirm_or_review_only():
    text = SYSTEM_PROMPT.lower()
    assert "confirm the cv verdict, or return review" in text
    assert "if the cv verdict is review, keep review" in text
    assert "do not upgrade review to out or not out" in text


def test_prompt_forbids_inventing_a_hit():
    text = SYSTEM_PROMPT.lower()
    assert "do not invent a hit the detectors did not see" in text
    assert "pad_sighted means the pad was seen" in text
    assert "pad_contact / pad_detected means the ball hit the pad" in text


def test_prompt_says_file_playback_is_not_live():
    text = SYSTEM_PROMPT.lower()
    assert "file playback is not live" in text
    assert "live_analysis is true only for a live camera" in text


def test_user_prompt_includes_evidence_json():
    prompt = build_user_prompt('{"cv_verdict": "REVIEW"}')
    assert "LBW delivery evidence" in prompt
    assert '{"cv_verdict": "REVIEW"}' in prompt
    assert "JSON only" in prompt
