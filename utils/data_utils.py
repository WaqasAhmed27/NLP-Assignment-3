import gzip
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "been", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "his", "i", "if", "in",
    "is", "it", "its", "me", "my", "of", "on", "or", "our", "she", "so", "that",
    "the", "their", "them", "there", "they", "this", "to", "too", "was", "we",
    "were", "with", "you", "your",
}


SENTIMENT_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
DETAIL_NAMES = {0: "short", 1: "medium", 2: "detailed"}


@dataclass
class Vocab:
    stoi: Dict[str, int]
    itos: List[str]
    specials: List[str]

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOKEN]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_text(text: str) -> str:
    text = text or ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"[^a-z0-9\\s\\.!\\?,'-]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def basic_tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+|[.!?,'-]", clean_text(text))


def rating_to_sentiment(rating: float) -> int:
    rating = int(rating)
    if rating <= 2:
        return 0
    if rating == 3:
        return 1
    return 2


def token_count_bucket(token_count: int) -> int:
    if token_count < 24:
        return 0
    if token_count < 64:
        return 1
    return 2


def extract_top_terms(text: str, max_terms: int = 3) -> List[str]:
    tokens = [t for t in basic_tokenize(text) if t.isalnum() and t not in STOPWORDS and len(t) > 2]
    counts = Counter(tokens)
    return [token for token, _ in counts.most_common(max_terms)] or ["general quality"]


def terms_to_phrase(terms: Sequence[str]) -> str:
    if not terms:
        return "general quality"
    if len(terms) == 1:
        return terms[0]
    if len(terms) == 2:
        return f"{terms[0]} and {terms[1]}"
    return f"{terms[0]}, {terms[1]}, and {terms[2]}"


def build_explanation_target(
    review_text: str,
    category_name: str,
    sentiment_name: str,
    detail_name: str,
    retrieved_texts: Sequence[str],
) -> str:
    review_terms = extract_top_terms(review_text, max_terms=3)
    if retrieved_texts:
        retrieved_terms = []
        for text in retrieved_texts[:2]:
            retrieved_terms.extend(extract_top_terms(text, max_terms=2))
        retrieved_phrase = terms_to_phrase(list(dict.fromkeys(retrieved_terms))[:3])
        return (
            f"This {category_name} review is {sentiment_name} and {detail_name}. "
            f"It focuses on {terms_to_phrase(review_terms)}, and similar reviews also mention {retrieved_phrase}."
        )
    return (
        f"This {category_name} review is {sentiment_name} and {detail_name}. "
        f"It mainly focuses on {terms_to_phrase(review_terms)}."
    )


def build_decoder_prompt(
    review_text: str,
    sentiment_name: str,
    category_name: str,
    detail_name: str,
    retrieved_texts: Sequence[str],
) -> str:
    lines = [
        f"review: {review_text}",
        f"predicted_sentiment: {sentiment_name}",
        f"predicted_category: {category_name}",
        f"predicted_detail: {detail_name}",
    ]
    if retrieved_texts:
        for idx, text in enumerate(retrieved_texts, start=1):
            lines.append(f"retrieved_{idx}: {text}")
    else:
        lines.append("retrieved_context: none")
    lines.append("explanation:")
    return "\n".join(lines)


def read_json_gz_records(path: Path, limit: int) -> List[dict]:
    records: List[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if len(records) >= limit:
                break
            payload = json.loads(line)
            review_text = payload.get("reviewText", "").strip()
            rating = payload.get("overall")
            if not review_text or rating is None:
                continue
            records.append(payload)
    return records


def build_balanced_subset(
    dataset_dir: str,
    categories: Dict[str, str],
    samples_per_category: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: List[dict] = []
    dataset_root = Path(dataset_dir)
    for category_name, file_name in categories.items():
        path = dataset_root / file_name
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            reservoir: List[dict] = []
            seen = 0
            for line in handle:
                payload = json.loads(line)
                review_text = payload.get("reviewText", "").strip()
                rating = payload.get("overall")
                if not review_text or rating is None:
                    continue
                record = {
                    "category": category_name,
                    "review_text": review_text,
                    "rating": int(rating),
                }
                if seen < samples_per_category:
                    reservoir.append(record)
                else:
                    replacement_index = rng.randint(0, seen)
                    if replacement_index < samples_per_category:
                        reservoir[replacement_index] = record
                seen += 1
        rows.extend(reservoir[:samples_per_category])
    frame = pd.DataFrame(rows)
    frame["clean_text"] = frame["review_text"].map(clean_text)
    frame["token_count_raw"] = frame["clean_text"].map(lambda x: len(basic_tokenize(x)))
    frame["sentiment_label"] = frame["rating"].map(rating_to_sentiment)
    frame["detail_label"] = frame["token_count_raw"].map(token_count_bucket)
    category_to_id = {name: idx for idx, name in enumerate(sorted(categories))}
    frame["category_label"] = frame["category"].map(category_to_id)
    frame["sample_id"] = np.arange(len(frame))
    return frame


def stratified_split(
    frame: pd.DataFrame,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stratify_key = (
        frame["category"].astype(str)
        + "_"
        + frame["sentiment_label"].astype(str)
        + "_"
        + frame["detail_label"].astype(str)
    )
    train_df, temp_df = train_test_split(
        frame,
        test_size=0.30,
        random_state=seed,
        stratify=stratify_key,
    )
    temp_stratify = (
        temp_df["category"].astype(str)
        + "_"
        + temp_df["sentiment_label"].astype(str)
        + "_"
        + temp_df["detail_label"].astype(str)
    )
    valid_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_stratify,
    )
    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_vocab(
    texts: Sequence[str],
    min_freq: int = 1,
    max_size: int = 40000,
    extra_specials: Sequence[str] | None = None,
) -> Vocab:
    specials = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
    if extra_specials:
        for token in extra_specials:
            if token not in specials:
                specials.append(token)
    counter = Counter()
    for text in texts:
        counter.update(basic_tokenize(text))
    tokens = [
        token
        for token, freq in counter.most_common()
        if freq >= min_freq and token not in specials
    ]
    tokens = tokens[: max(0, max_size - len(specials))]
    itos = specials + tokens
    stoi = {token: idx for idx, token in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos, specials=specials)


def encode_text(text: str, vocab: Vocab, max_length: int, add_bos: bool = False, add_eos: bool = False) -> List[int]:
    tokens = basic_tokenize(text)
    token_ids: List[int] = []
    if add_bos:
        token_ids.append(vocab.bos_id)
    token_ids.extend(vocab.stoi.get(token, vocab.unk_id) for token in tokens)
    if add_eos:
        token_ids.append(vocab.eos_id)
    token_ids = token_ids[:max_length]
    if len(token_ids) < max_length:
        token_ids.extend([vocab.pad_id] * (max_length - len(token_ids)))
    return token_ids


def batch_encode_texts(
    texts: Sequence[str],
    vocab: Vocab,
    max_length: int,
    add_bos: bool = False,
    add_eos: bool = False,
) -> torch.Tensor:
    encoded = [encode_text(text, vocab, max_length, add_bos=add_bos, add_eos=add_eos) for text in texts]
    return torch.tensor(encoded, dtype=torch.long)


def dataframe_to_encoder_tensors(frame: pd.DataFrame, vocab: Vocab, max_length: int) -> Dict[str, torch.Tensor]:
    inputs = batch_encode_texts(frame["clean_text"].tolist(), vocab, max_length=max_length)
    attention_mask = (inputs != vocab.pad_id).long()
    return {
        "input_ids": inputs,
        "attention_mask": attention_mask,
        "sentiment": torch.tensor(frame["sentiment_label"].to_numpy(), dtype=torch.long),
        "detail": torch.tensor(frame["detail_label"].to_numpy(), dtype=torch.long),
        "category": torch.tensor(frame["category_label"].to_numpy(), dtype=torch.long),
    }


def create_decoder_training_frame(
    split_df: pd.DataFrame,
    retrieved_lookup: Dict[int, List[str]],
    use_retrieval: bool = True,
) -> pd.DataFrame:
    records: List[dict] = []
    for row in split_df.itertuples(index=False):
        retrieved_texts = retrieved_lookup.get(int(row.sample_id), []) if use_retrieval else []
        sentiment_name = SENTIMENT_NAMES[int(row.sentiment_label)]
        category_name = str(row.category)
        detail_name = DETAIL_NAMES[int(row.detail_label)]
        prompt = build_decoder_prompt(
            review_text=row.clean_text,
            sentiment_name=sentiment_name,
            category_name=category_name,
            detail_name=detail_name,
            retrieved_texts=retrieved_texts,
        )
        target = build_explanation_target(
            review_text=row.clean_text,
            category_name=category_name,
            sentiment_name=sentiment_name,
            detail_name=detail_name,
            retrieved_texts=retrieved_texts,
        )
        records.append(
            {
                "sample_id": int(row.sample_id),
                "prompt": prompt,
                "target": target,
                "prompt_plus_target": f"{prompt} {target}",
            }
        )
    return pd.DataFrame(records)


def dataframe_to_decoder_tensors(
    frame: pd.DataFrame,
    vocab: Vocab,
    max_length: int,
) -> Dict[str, torch.Tensor]:
    input_rows: List[List[int]] = []
    label_rows: List[List[int]] = []
    for row in frame.itertuples(index=False):
        prompt_tokens = basic_tokenize(row.prompt)
        target_tokens = basic_tokenize(row.target)
        prompt_ids = [vocab.stoi.get(tok, vocab.unk_id) for tok in prompt_tokens]
        target_ids = [vocab.stoi.get(tok, vocab.unk_id) for tok in target_tokens]
        combined = [vocab.bos_id] + prompt_ids + target_ids + [vocab.eos_id]
        labels = [-100] * (1 + len(prompt_ids)) + target_ids + [vocab.eos_id]
        combined = combined[:max_length]
        labels = labels[:max_length]
        if len(combined) < max_length:
            pad_width = max_length - len(combined)
            combined.extend([vocab.pad_id] * pad_width)
            labels.extend([-100] * pad_width)
        input_rows.append(combined)
        label_rows.append(labels)
    inputs = torch.tensor(input_rows, dtype=torch.long)
    labels = torch.tensor(label_rows, dtype=torch.long)
    attention_mask = (inputs != vocab.pad_id).long()
    return {"input_ids": inputs, "attention_mask": attention_mask, "labels": labels}


def percentile_summary(lengths: Sequence[int], percentiles: Sequence[int] = (50, 75, 90, 95, 99)) -> Dict[int, float]:
    array = np.asarray(lengths)
    return {p: float(np.percentile(array, p)) for p in percentiles}


def save_json(data: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def save_dataframe(frame: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)

