"""Starter Korean + English technical corpus and deterministic train/val tokenization."""

from __future__ import annotations

import random
from pathlib import Path

from .bpe import ByteBPETokenizer


_TOPIC_TEMPLATES: list[tuple[str, list[str]]] = [
    (
        "트랜스포머 구조",
        [
            "RMSNorm normalizes hidden activations without subtracting the mean, making {comp} training steady on Mac and GPU.",
            "RoPE rotates query and key vectors by position angle so {comp} captures relative distance cleanly.",
            "SwiGLU uses a gated SiLU projection in {comp}, delivering lower validation loss than plain ReLU.",
            "Grouped Query Attention shares key and value heads across query heads inside {comp} to shrink KV cache memory.",
            "Causal masking forbids position t from attending beyond t so {comp} predicts strictly next tokens.",
            "한국어와 영어 문서를 함께 다룰 때 Byte-BPE 토크나이저는 {comp}의 미등록 토큰을 0으로 줄인다.",
            "바닥부터 구현한 {comp} 블록은 잔차 연결을 통해 깊은 층에서도 기울기를 안정적으로 전달한다.",
        ],
    ),
    (
        "최적화와 실험",
        [
            "AdamW는 임베딩과 정규화 파라미터를 안정화하고 Muon은 {comp}의 2D 행렬 기울기를 직교화한다.",
            "Newton-Schulz 반복을 적용하면 {comp} 가중치 업데이트의 조건수가 개선되어 수렴 속도가 빨라진다.",
            "코사인 학습률 감쇠와 워밍업은 {comp} 초반 발산을 막고 후반 검증 오차를 낮춘다.",
            "동일한 시드와 스텝 수로 {comp}를 비교해야 아키텍처 변경 효과를 공정하게 판정할 수 있다.",
            "검증 비트 오차 val_bpb는 어휘 크기와 무관하게 {comp} 모델의 실제 압축 성능을 잰다.",
            "작은 실험에서도 검증 세트 분리를 철저히 지키면 {comp}의 과적합 여부를 바로 알 수 있다.",
        ],
    ),
    (
        "로컬 실행과 하드웨어",
        [
            "Apple Silicon 맥북에서는 {comp}를 MLX 네이티브 통합 메모리에서 빠르게 학습할 수 있다.",
            "Colab GPU 환경에서는 {comp}의 PyTorch CUDA 백엔드로 큰 프리셋과 긴 문맥을 돌린다.",
            "가중치 공유를 켜면 임베딩 테이블과 {comp} 출력 헤드가 같은 메모리를 써서 파라미터를 절약한다.",
            "단위 테스트로 유한차분 기울기와 인과 마스크를 검증해 두면 {comp} 확장 중 버그가 줄어든다.",
            "In {comp}, keeping pure Python utilities CWD-independent ensures scripts run cleanly from any directory.",
            "Checking VAL_BPB before and after every step lets {comp} experiments keep only verified improvements.",
        ],
    ),
]

_COMPONENTS: list[str] = [
    "MiniBrain-Micro",
    "MiniBrain-Nano",
    "MiniBrain-Small",
    "DecoderBlock",
    "AttentionHead",
    "SwiGLU-FFN",
    "MuonStep",
    "ByteBPE",
    "MacMLX",
    "ColabTorch",
    "BaselineModel",
    "ModernGPT",
]


def build_default_corpus() -> list[str]:
    """Generate ~220 distinct Korean + English technical sentences for Step 2 smoke & ablation."""
    docs: list[str] = []
    for topic, templates in _TOPIC_TEMPLATES:
        for comp in _COMPONENTS:
            for idx, tmpl in enumerate(templates):
                sentence = tmpl.format(comp=comp)
                docs.append(f"[{topic}] {sentence} (case {idx + 1})")
    return docs


def load_corpus(path: Path | None = None) -> list[str]:
    if path is None:
        return build_default_corpus()
    p = path.resolve()
    if p.is_dir():
        docs: list[str] = []
        for f in sorted(list(p.glob("*.txt")) + list(p.glob("*.md"))):
            docs.extend(ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip())
        return docs
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def split_docs(
    docs: list[str], seed: int = 42, val_ratio: float = 0.15
) -> tuple[list[str], list[str]]:
    clean = [d.strip() for d in docs if d.strip()]
    shuffled = list(clean)
    random.Random(seed).shuffle(shuffled)
    n_val = max(4, int(round(len(shuffled) * val_ratio)))
    if len(shuffled) <= n_val:
        return shuffled, shuffled
    return shuffled[n_val:], shuffled[:n_val]


def encode_stream(docs: list[str], tokenizer: ByteBPETokenizer) -> tuple[list[int], int]:
    """Flatten docs into BOS-separated token stream and return (token_ids, target_byte_count)."""
    stream: list[int] = []
    for doc in docs:
        stream.extend(tokenizer.encode(doc, add_bos=True, add_eos=False))
    target_bytes = tokenizer.total_byte_len(stream[1:])
    return stream, target_bytes
