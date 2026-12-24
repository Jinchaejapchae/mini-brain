from minibrain import posttrain_data as pd
from minibrain import wiki_rag as rag

KO = [
    {"title": "폴리에틸렌", "text": "폴리에틸렌(PE)은 에틸렌을 중합한 합성수지이다. 가장 많이 쓰는 플라스틱이다.\n둘째 문단."},
    {"title": "폴리", "text": "폴리는 여러 뜻을 가진 말이다."},
    {"title": "서울특별시", "text": "서울특별시는 대한민국의 수도이다."},
    {"title": "서울", "text": "서울은 대한민국의 수도를 줄여 부르는 말이다."},
]
EN = [{"title": "Busan", "text": "Busan is a port city in South Korea. It is large."}]


def test_context_passage_and_question():
    assert pd.wiki_context_passage(KO[0]["text"]) == "폴리에틸렌은 에틸렌을 중합한 합성수지이다. 가장 많이 쓰는 플라스틱이다."
    assert pd.wiki_context_passage("가나다라는 마바이다. 사아자차이다.", max_chars=12) == "가나다라는 마바이다."
    turn = pd.format_context_question("부산이 뭐야?", ["가.", "나."], "ko")
    assert turn == "아래 참고 글을 보고 답해 줘.\n\n[참고 1] 가.\n[참고 2] 나.\n\n질문: 부산이 뭐야?"


def test_context_examples_answer_from_given_text():
    recs = [{"title": f"항목{i}", "text": f"항목{i}은 시험용 문서 {i}번이다. 덧붙인 문장이다."} for i in range(40)]
    ex = pd.generate_wiki_context_qa_examples(recs, 30, seed=3)
    assert len(ex) == 30
    unknown = 0
    for e in ex:
        user, answer = e["messages"][1]["content"], e["messages"][2]["content"]
        assert user.startswith(pd.WIKI_CONTEXT_HEAD["ko"])
        if answer.startswith("참고 글에는"):
            unknown += 1
            assert answer.split("참고 글에는 ")[1].split("에 대한")[0] not in user.split("질문:")[0]
        else:
            assert answer in user  # the answer is copied from the reference text
    assert 0 < unknown < 10


def test_find_articles_prefers_whole_longest_title():
    ix = rag.WikiIndex(rag.build_index(KO + EN))
    assert [n for n, _ in rag.find_articles("폴리에틸렌이 뭐야?", ix)] == ["폴리에틸렌"]
    assert [n for n, _ in rag.find_articles("서울특별시에 대해 알려줘", ix)] == ["서울특별시"]
    assert [n for n, _ in rag.find_articles("서울은 어떤 곳이야?", ix)] == ["서울"]
    assert rag.find_articles("폴리머가 뭐야?", ix) == []  # "폴리" inside another word
    assert [n for n, _ in rag.find_articles("What is busan?", ix)] == ["Busan"]
    assert rag.find_articles("What is the weather?", ix) == []


def test_build_user_turn_and_index_roundtrip(tmp_path):
    ix = rag.build_index(KO)
    path = tmp_path / "ix.jsonl"
    rag.save_index(ix, path)
    loaded = rag.load_index(path)
    assert dict(loaded) == ix
    turn, names = rag.build_user_turn("폴리에틸렌이 뭐야?", loaded)
    assert names == ["폴리에틸렌"] and "[참고 1] 폴리에틸렌은" in turn and turn.endswith("질문: 폴리에틸렌이 뭐야?")
    assert rag.build_user_turn("오늘 기분 어때?", loaded) == ("오늘 기분 어때?", [])


def test_copy_constrained_generate_only_copies_from_a_line_start():
    torch = __import__("pytest").importorskip("torch")
    from minibrain.bpe import ByteBPETokenizer
    from minibrain.config import ModelConfig
    from minibrain.model_torch import ModernGPT

    torch.manual_seed(0)
    tok = ByteBPETokenizer([], pretok="gpt2")  # bytes only: every piece of the text is reachable
    model = ModernGPT(ModelConfig(vocab_size=tok.vocab_size, block_size=256, n_layer=2, n_head=2, n_kv_head=1, n_embd=32))
    model.eval()
    reference = "폴리에틸렌은 합성수지이다. 가볍다.\n서울은 수도이다."
    prompt = tok.encode(pd.format_chat_prompt("폴리에틸렌이 뭐야?", pd.CHAT_SYSTEM_PROMPT)[:60], add_bos=True)
    out = rag.copy_constrained_generate(model, tok, prompt, reference, max_new_tokens=40)
    assert out  # a random model still produces a copied piece
    assert any(line.startswith(out) for line in reference.split("\n"))


def test_no_lookup_for_greetings_and_questions_about_the_assistant():
    ix = rag.WikiIndex(rag.build_index(KO + EN + [
        {"title": "안녕하세요", "text": "안녕하세요는 1981년에 방영된 드라마이다."},
        {"title": "You", "text": "You is a song by a singer. It is short."},
        {"title": "너", "text": "너는 듣는 이를 가리키는 말이다."},
    ]))
    for q in ("안녕하세요", "너는 누구야?", "넌 뭐야?", "Who are you?", "What is it?", "Hello!", "고마워"):
        assert rag.build_user_turn(q, ix) == (q, []), q
    assert rag.build_user_turn("폴리에틸렌이 뭐야?", ix)[1] == ["폴리에틸렌"]
    assert rag.build_user_turn("서울은 어떤 곳이야?", ix)[1] == ["서울"]
    assert rag.build_user_turn("What is Busan?", ix)[1] == ["Busan"]
    assert rag.is_lookup_question("블루레이 디스크에 대해 알려줘")
