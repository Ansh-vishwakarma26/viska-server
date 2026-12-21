import pytest

from viska_server.textclean import join_segments, strip_non_speech


def test_whole_edge_lines_are_dropped() -> None:
    assert join_segments(["Textning: Stina Hedin", "Hej, vi ses.", "Tack för att du tittade!"]) == "Hej, vi ses."


def test_glued_last_sentence_is_dropped() -> None:
    assert join_segments(["Vi ses vid lunch. Uppdrag granskning."]) == "Vi ses vid lunch."


def test_blank_edges_do_not_shield_a_line() -> None:
    assert join_segments(["<|nospeech|>", "Kom ihåg mjölken.", "www.sdimedia.se", "<|nospeech|>"]) == "Kom ihåg mjölken."


def test_real_sentences_are_kept() -> None:
    texts = ["Jag såg Uppdrag granskning i går.", "Tack så mycket. Läs mer på svt.se om du vill."]
    assert join_segments(texts) == " ".join(texts)


@pytest.mark.parametrize("text", [
    "Anna (min syster) kommer på fredag",
    "Se bilaga [2] i avtalet.",
    "Kostnaden (cirka 500 kr) är betald.",
])
def test_brackets_that_are_part_of_the_speech_are_kept(text: str) -> None:
    assert strip_non_speech(text) == text
    assert join_segments([text]) == text


@pytest.mark.parametrize("text", ["(upbeat music)", " [door slams] ", "(någon pratar).", "[BLANK_AUDIO]"])
def test_a_bracket_that_is_all_there_is_goes(text: str) -> None:
    assert strip_non_speech(text) == ""


def test_known_annotations_are_dropped_inside_speech() -> None:
    assert strip_non_speech("Ja [_BEG_] visst (Skrattar) då [Inaudible].") == "Ja visst då ."
    assert strip_non_speech("<|sv|>♪ [MUSIC] Hej (applåder) världen ♫") == "Hej världen"


def test_an_annotation_segment_is_dropped_from_the_joined_text() -> None:
    texts = ["(upbeat music)", "Anna (min syster)", "[door slams]", "kommer."]
    assert join_segments(texts) == "Anna (min syster) kommer."
