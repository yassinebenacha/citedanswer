"""The extractive answer quotes the right sentences, and only whole ones."""
from citedanswer.chunking import Chunk, chunk_text
from citedanswer.llm import extractive_answer
from citedanswer.store import Hit, Store
from citedanswer.text import sentence_spans, split_sentences


def test_the_answering_sentence_is_quoted_even_when_it_comes_last():
    # regression (audit B2): the first two matching sentences were quoted, the answer dropped
    store = Store()
    store.add("policy", "This page explains our refund rules. Refunds are issued within 5 business days. "
                        "Downloads are not eligible for a refund once opened.")
    q = "Are downloads eligible for a refund?"
    answer = extractive_answer(q, store.search(q, 4))
    assert "Downloads are not eligible for a refund once opened." in answer
    assert "This page explains" not in answer   # adds nothing, scores far lower


def test_a_chunk_never_starts_inside_a_sentence():
    # regression (audit B3): a 120-word window cut "Downloads are not" off its sentence
    lead = " ".join(f"Item{i} ships normally." for i in range(29))    # 87 words
    text = lead + " Downloads are not refundable after opening. " + " ".join(f"Note{i} applies." for i in range(30))
    assert text.split().index("not") == 89                           # old chunk #1 started at word 90
    store = Store()
    store.add("policy", text)
    for c in chunk_text("policy", text):
        assert c.text in text                                        # verbatim slice
        assert c.text.split()[0] in {"Downloads"} | {f"Item{i}" for i in range(29)} | {f"Note{i}" for i in range(30)}
    for q in ["refundable after opening", "Are downloads refundable after opening?"]:
        answer = extractive_answer(q, store.search(q, 4))
        assert "Downloads are not refundable after opening." in answer, (q, answer)


def test_chunks_respect_size_and_share_whole_sentences():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(40))
    chunks = chunk_text("d", text, size=50, overlap=14)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 50
        assert c.text.startswith("Sentence") and c.text.endswith(".")
    for a, b in zip(chunks, chunks[1:]):
        shared = set(split_sentences(a.text)) & set(split_sentences(b.text))
        assert 1 <= len(shared) <= 2                                 # 14 words = two 7-word sentences
    covered = set()
    for c in chunks:
        covered |= set(split_sentences(c.text))
    assert covered == set(split_sentences(text))                     # nothing lost


def test_one_sentence_longer_than_a_chunk_falls_back_to_word_windows():
    long_sentence = " ".join(f"w{i}" for i in range(50)) + "."
    chunks = chunk_text("d", "Short intro. " + long_sentence + " Short outro.", size=20, overlap=5)
    assert chunks[0].text == "Short intro."
    assert chunks[1].text.split() == [f"w{i}" for i in range(20)]
    assert chunks[-1].text == "Short outro."


def test_headings_are_separate_and_never_quoted():
    # regression: chunking joined lines, so "# Shipping" was glued to the first sentence
    store = Store()
    store.add("shipping", "# Shipping\nStandard shipping takes 2 to 4 days. Orders above 500 DH ship free.")
    answer = extractive_answer("How long does shipping take?", store.search("How long does shipping take?", 4))
    assert answer.startswith("Standard shipping takes 2 to 4 days.")
    assert "#" not in answer


def test_a_sentence_matches_the_words_of_its_heading():
    # "opening hours" only appears in the heading; the answer is the sentence under it
    store = Store()
    store.add("support", "# Support hours\nOur team is available Monday to Friday from 9:00 to 18:00.")
    q = "What are your opening hours?"
    answer = extractive_answer(q, store.search(q, 4))
    assert answer == "Our team is available Monday to Friday from 9:00 to 18:00. [1]"


def test_a_sentence_adding_a_new_question_term_beats_a_repeat():
    # two sentences repeat "refund"; the one covering "downloaded" must make the cut
    store = Store()
    store.add("refunds", "Customers can request a refund within 30 days. Refunds are issued within "
                         "5 business days. Digital goods that have been downloaded are not refundable.")
    q = "Can I get a refund for a downloaded e-book?"
    answer = extractive_answer(q, store.search(q, 4))
    assert "downloaded are not refundable" in answer


def test_sentence_splitting_keeps_hard_wrapped_lines_together():
    text = "Refunds are issued within\nfive business days. Downloads\nare not refundable."
    assert split_sentences(text) == ["Refunds are issued within five business days.",
                                     "Downloads are not refundable."]


def test_sentence_splitting_on_blocks():
    text = "# Hours\nOpen Monday to Friday\n- Saturday by appointment\n- Closed Sunday\n\nCall us any time"
    assert split_sentences(text) == ["# Hours", "Open Monday to Friday", "- Saturday by appointment",
                                     "- Closed Sunday", "Call us any time"]
    for a, b in sentence_spans(text):
        assert text[a:b] == text[a:b].strip()


def test_best_hit_comes_first_even_when_it_is_not_source_1():
    # the README promise: sentences from the best-matching document come first
    top = Hit(Chunk("refunds", "refunds#0", "Refunds are issued within 5 business days.", 0), 1.0)
    near = Hit(Chunk("returns", "returns#0", "We do not refund digital goods.", 0), 0.9)
    answer = extractive_answer("how fast are refunds issued for digital goods", [top, near])
    assert answer == "We do not refund digital goods. [2] Refunds are issued within 5 business days. [1]"


def test_overlapping_chunks_do_not_repeat_a_sentence():
    shared = "Orders above 500 DH ship free."
    a = Hit(Chunk("s", "s#0", "Refunds take 5 business days. " + shared, 0), 1.0)
    b = Hit(Chunk("s", "s#1", shared + " Tracking numbers are sent by email.", 1), 0.9)
    # both parts match only the shared sentence; the old code quoted it once per chunk
    answer = extractive_answer("Is shipping free and is delivery free?", [a, b])
    assert answer == shared + " [1]"
