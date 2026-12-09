"""Guards how SentenceSegmenter cuts streamed agent text into sentences for TTS."""

from voxchain.core.text import SentenceSegmenter, to_speakable


def stream(text: str) -> tuple[list[str], list[str]]:
    """Push ``text`` word by word. Return the sentences from the stream and from the flush."""
    segmenter = SentenceSegmenter()
    streamed = [sentence for word in text.split(" ") for sentence in segmenter.push(f"{word} ")]
    return streamed, segmenter.flush()


def test_english_sentences_come_out_before_the_stream_ends():
    streamed, rest = stream("Thanks for your time today. Tell me about your last job. What did you")

    assert streamed == ["Thanks for your time today.", "Tell me about your last job."]
    assert rest == ["What did you"]


def test_a_danda_ends_a_hindi_sentence():
    streamed, rest = stream("हाँ मैं आपकी बात सुन रही हूँ। अब अपनी पिछली नौकरी के बारे में बताइए। आपने वहाँ क्या")

    assert streamed == ["हाँ मैं आपकी बात सुन रही हूँ।", "अब अपनी पिछली नौकरी के बारे में बताइए।"]
    assert rest == ["आपने वहाँ क्या"]


def test_a_double_danda_ends_a_sentence():
    streamed, _ = stream("यह पहली पंक्ति पूरी हो गई है॥ यह दूसरी")

    assert streamed == ["यह पहली पंक्ति पूरी हो गई है॥"]


def test_a_short_piece_joins_the_next_piece():
    streamed, _ = stream("ठीक है। आपकी current job के बारे में बताइए। और")

    assert streamed == ["ठीक है। आपकी current job के बारे में बताइए।"]


def test_speakable_text_removes_the_space_before_a_danda():
    assert to_speakable("मैं सुन रही हूँ ।") == "मैं सुन रही हूँ।"
