"""Wikipedia definition Q&A for the own mid model (no teacher model)."""

from __future__ import annotations

import json

from minibrain import posttrain_data as pd


def _art(title: str, text: str) -> dict[str, str]:
    return {"title": title, "text": text}


def test_lead_sentence_takes_first_definition_and_drops_parentheses():
    text = "폴리에틸렌(영어: polyethylene, PE)은 에틸렌을 중합한 열가소성 수지이다. 포장재로 많이 쓴다.\n둘째 문단."
    assert pd.wiki_lead_sentence("폴리에틸렌", text) == "폴리에틸렌은 에틸렌을 중합한 열가소성 수지이다."


def test_lead_sentence_rejects_non_definitions():
    assert pd.wiki_lead_sentence("서울", "이 문서는 도시에 관한 것입니다") is None  # no "다." ending
    assert pd.wiki_lead_sentence("서울", "대한민국의 수도는 서울이다.") is None  # does not start with the title
    assert pd.wiki_lead_sentence("서울", "서울은 " + "아주 " * 80 + "큰 도시이다.") is None  # too long
    assert pd.wiki_lead_sentence("가", "가는 글자이다.") is None  # one-letter titles are too ambiguous
    assert pd.wiki_lead_sentence("연락처", "연락처는 test@example.com 으로 묻는 주소이다.") is None  # contact details dropped


def test_title_disambiguation_is_stripped():
    assert pd.wiki_lead_sentence("수원 (도시)", "수원은 경기도의 도시이다.") == "수원은 경기도의 도시이다."


def test_question_particles_follow_the_final_consonant():
    assert "서울이 뭐야?" in pd._wiki_questions("서울")
    assert "부산이란?" in pd._wiki_questions("부산")
    assert "파이썬은 무엇인가요?" in pd._wiki_questions("파이썬")
    assert "바다가 뭐야?" in pd._wiki_questions("바다")
    assert "바다란?" in pd._wiki_questions("바다")
    latin = pd._wiki_questions("Python")
    assert latin == ["Python에 대해 알려줘", "Python 설명해 줘"]


def test_generate_is_deterministic_and_one_per_title():
    recs = [
        _art("서울", "서울은 대한민국의 수도이다."),
        _art("서울", "서울은 중복 문서이다."),
        _art("부산", "부산은 항구 도시이다."),
        _art("없음", "정의가 아닌 글"),
    ]
    a = pd.generate_wiki_qa_examples(recs, 10, seed=3)
    b = pd.generate_wiki_qa_examples(recs, 10, seed=3)
    assert a == b
    assert [ex["messages"][2]["content"] for ex in a] == ["서울은 대한민국의 수도이다.", "부산은 항구 도시이다."]
    assert all(ex["messages"][0]["content"] == pd.CHAT_SYSTEM_PROMPT for ex in a)
    assert len(pd.generate_wiki_qa_examples(recs, 1)) == 1


def test_cli_mixed_with_wiki(tmp_path):
    src = tmp_path / "wiki.jsonl"
    rows = [_art(f"도시{i}", f"도시{i}는 가상의 도시이다.") for i in range(30)]
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "sft"
    rc = pd.main(["--mode", "mixed", "--out", str(out), "--n-examples", "40", "--wiki-jsonl", str(src), "--wiki-examples", "20"])
    assert rc == 0
    lines = (out / "train.jsonl").read_text(encoding="utf-8").splitlines() + (out / "valid.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(lines) == 60
    answers = [json.loads(ln)["messages"][2]["content"] for ln in lines]
    assert sum(a.endswith("가상의 도시이다.") for a in answers) == 20


def test_cli_rejects_wiki_without_chat_mode(tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        pd.main(["--mode", "reasoning", "--out", str(tmp_path), "--wiki-jsonl", str(tmp_path / "x.jsonl")])
    with pytest.raises(SystemExit):
        pd.main(["--mode", "mixed", "--out", str(tmp_path), "--wiki-examples", "5"])


def test_english_lead_sentence_and_questions():
    text = "Polyethylene (PE) is the most common plastic in use today. It is a polymer.\nMore."
    assert pd.wiki_lead_sentence_en("Polyethylene", text) == "Polyethylene is the most common plastic in use today."
    assert pd.wiki_lead_sentence_en("Seoul", "The city of Seoul is big.") is None  # does not start with the title
    assert pd.wiki_lead_sentence_en("Seoul", "Seoul has many parks and rivers.") is None  # not a definition
    recs = [{"title": "Busan", "text": "Busan is a port city in South Korea. It is large."}]
    ex = pd.generate_wiki_qa_examples(recs, 5, lang="en")
    assert len(ex) == 1
    assert ex[0]["messages"][1]["content"] in ("What is Busan?", "Tell me about Busan.")
    assert ex[0]["messages"][2]["content"] == "Busan is a port city in South Korea."


def test_write_chat_sft_with_english_wiki(tmp_path):
    ko = [{"title": "부산", "text": "부산은 대한민국 남동부에 있는 광역시이다. 항구 도시이다."}]
    en = [{"title": "Busan", "text": "Busan is a port city in South Korea. It is large."}]
    info = pd.write_chat_sft_jsonl(tmp_path, n_examples=20, wiki_records=ko, n_wiki=5, wiki_en_records=en, n_wiki_en=5)
    assert info["wiki_examples"] == 2
    assert info["en_chat_examples"] == len(pd._CHAT_CONVERSATION_BANK_EN) * pd.EN_CHAT_REPEATS
    assert info["mode"] == "chat+wiki+wiki_en"
    text = (tmp_path / "train.jsonl").read_text(encoding="utf-8") + (tmp_path / "valid.jsonl").read_text(encoding="utf-8")
    assert "Busan is a port city in South Korea." in text and "I'm Nouslet" in text
