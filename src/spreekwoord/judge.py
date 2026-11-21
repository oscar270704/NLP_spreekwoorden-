"""Proverb fit judged by an instruction model, computed once and stored as a table.

NLI and embeddings could not tell whether a proverb fits a situation: on the v7 dev rewrites the best
of 11 variants reached Spearman 0.25 with rated fit (scripts/compare_fit_variants.py). Fit depends only
on the source text and the proverb, not on the rewrite, so a larger model can judge every
(text, candidate) pair once, before training; the reward and retrieval then only look the score up.

The judge reads the text, the proverb and its meaning, and gives a score from 1 to 5. The score is
the expected value over the probabilities of the tokens "1" to "5" after the prompt, from one forward
pass, so no sampling is involved. fit = (score - 1) / 4.

    fit_judge:
      model: Qwen/Qwen2.5-7B-Instruct
      revision: <commit hash>
      quantization: 4bit        # 4bit | 8bit | none; 7B in bf16 does not fit next to Windows in 16 GB
      batch_size: 8
      max_length: 768
      table: qwen2.5-7b         # <interim_dir>/fit_table/<table>.jsonl

The table is derived data: `run.py judge-fit` writes it, with a .meta.yaml sidecar, and it is
committed so a Colab run finds the same scores.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

PROMPT_VERSION = "fit-v1"
SYSTEM = (
    "Je bent een ervaren redacteur Nederlands. Je beoordeelt of een spreekwoord of gezegde qua "
    "betekenis past bij de situatie in een tekst."
)
USER = """Tekst:
{text}

Spreekwoord of gezegde: "{form}"
Betekenis: {meaning}

Past dit spreekwoord bij wat er in de tekst gebeurt, zodat een goede schrijver het hier zou gebruiken?
Let alleen op de betekenis en de situatie, niet op de schrijfstijl van de tekst.
1 = past helemaal niet, 2 = past slecht, 3 = past enigszins, 4 = past goed, 5 = past precies.
Antwoord met alleen één cijfer."""


def text_hash(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).encode("utf-8")).hexdigest()[:16]


def table_key(source: str, proverb_id: str) -> str:
    return f"{text_hash(source)}:{proverb_id}"


def score_to_fit(score: float) -> float:
    return min(1.0, max(0.0, (float(score) - 1.0) / 4.0))


def settings_from(config: Mapping[str, Any]) -> dict[str, Any]:
    section = dict(config.get("fit_judge") or {})
    if not section:
        raise ValueError("this needs a `fit_judge` section in the config")
    unknown = sorted(
        set(section) - {"model", "revision", "quantization", "batch_size", "max_length", "table", "place_table", "device"}
    )
    if unknown:
        raise ValueError(f"fit_judge has unknown keys {unknown}")
    if section.get("quantization", "4bit") not in {"4bit", "8bit", "none"}:
        raise ValueError("fit_judge.quantization must be 4bit, 8bit or none")
    return section


def table_path(config: Mapping[str, Any]) -> Path:
    from spreekwoord.paths import load_paths

    name = settings_from(config).get("table") or "fit_table"
    if "/" in name or "\\" in name:
        raise ValueError("fit_judge.table is a name, not a path")
    return load_paths()["interim_dir"] / "fit_table" / f"{name}.jsonl"


class FitTable:
    """(source text, proverb_id) -> fit in 0..1, from a judge-fit table."""

    def __init__(self, rows: Iterable[Mapping[str, Any]] = ()) -> None:
        self._fit: dict[str, float] = {}
        for row in rows:
            self._fit[row["key"]] = score_to_fit(row["score"])

    @classmethod
    def load(cls, path: Path) -> "FitTable":
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} is missing; run `run.py judge-fit` first")
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(rows)

    def get(self, source: str, proverb_id: str) -> float | None:
        return self._fit.get(table_key(source, proverb_id))

    def __contains__(self, key: tuple[str, str]) -> bool:
        return table_key(*key) in self._fit

    def __len__(self) -> int:
        return len(self._fit)


def build_messages(text: str, form: str, meaning: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(text=text.strip(), form=form, meaning=meaning.strip())},
    ]


def expected_score(probabilities: Sequence[float]) -> float:
    """Expected value of 1..5 from the (unnormalised) probabilities of the five digit tokens."""
    total = float(sum(probabilities))
    if total <= 0:
        raise ValueError("the judge gave no probability to any of the digits 1-5")
    return sum((i + 1) * p for i, p in enumerate(probabilities)) / total


class Judge:
    """Scores (text, form, meaning) triples with a chat model, one forward pass per triple."""

    def __init__(self, settings: Mapping[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        name, revision = settings["model"], settings.get("revision")
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        quantization = settings.get("quantization", "4bit")
        kwargs: dict[str, Any] = {"revision": revision}
        if quantization == "none":
            kwargs["dtype"] = torch.bfloat16
        else:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
                if quantization == "4bit"
                else BitsAndBytesConfig(load_in_8bit=True)
            )
            kwargs["device_map"] = settings.get("device", "auto")
        self.model = AutoModelForCausalLM.from_pretrained(name, **kwargs).eval()
        if quantization == "none":
            self.model.to("cuda" if torch.cuda.is_available() else "cpu")
        self.digits = []
        for digit in "12345":
            ids = self.tokenizer.encode(digit, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"{name}: the digit {digit} is not one token ({ids}); this judge cannot score it")
            self.digits.append(ids[0])
        self.batch_size = int(settings.get("batch_size", 8))
        self.max_length = int(settings.get("max_length", 768))

    def score(self, items: Sequence[tuple[str, str, str]]) -> list[dict[str, Any]]:
        return self.score_messages([build_messages(*item) for item in items])

    def score_messages(self, conversations: Sequence[list[dict[str, str]]]) -> list[dict[str, Any]]:
        return [
            {"score": expected_score(p), "probs": [round(x, 4) for x in p], "mass": round(sum(p), 4)}
            for p in self.next_token_probs(conversations, self.digits)
        ]

    def label_ids(self, labels: Sequence[str]) -> list[int]:
        ids = []
        for label in labels:
            encoded = self.tokenizer.encode(label, add_special_tokens=False)
            if len(encoded) != 1:
                raise ValueError(f"the label {label!r} is not one token ({encoded}); this judge cannot rank with it")
            ids.append(encoded[0])
        return ids

    def choose(
        self, conversations: Sequence[list[dict[str, str]]], labels: Sequence[str], prefix: str = ""
    ) -> list[list[float]]:
        """P(next answer token = label) for each label after `prefix` (the start of the answer, already
        written for the model), unnormalised: the mass shows how sure the model answers with a label."""
        return self.next_token_probs(conversations, self.label_ids(labels), prefix=prefix)

    def next_token_probs(
        self, conversations: Sequence[list[dict[str, str]]], token_ids: Sequence[int], prefix: str = ""
    ) -> list[list[float]]:
        torch = self.torch
        results = []
        for start in range(0, len(conversations), self.batch_size):
            batch = conversations[start : start + self.batch_size]
            prompts = [
                self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False) + prefix
                for messages in batch
            ]
            # No truncation: it would cut off the end of the prompt, where the answer starts.
            encoded = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            if encoded["input_ids"].shape[1] > self.max_length:
                raise ValueError(f"a judge prompt has {encoded['input_ids'].shape[1]} tokens, over max_length")
            encoded = encoded.to(self.model.device)
            with torch.inference_mode():
                logits = self.model(**encoded).logits[:, -1, :].float()
            results.extend(torch.softmax(logits, dim=-1)[:, list(token_ids)].cpu().tolist())
        return results


def judge_pairs(
    pairs: Sequence[tuple[str, str]],
    lexicon: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    judge: Any = None,
    progress: bool = True,
) -> tuple[Path, dict[str, int]]:
    """Add (source text, proverb_id) pairs that are not in the table yet. Appends as it goes, so a
    stopped run resumes. Returns the table path and counts."""
    from spreekwoord.lexicon_filter import display_form

    path = table_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    done, complete = set(), 0
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for line in lines:
            try:
                done.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                break  # a line cut off by a disconnect; it and anything after are judged again
            complete += 1
        path.write_text("".join(lines[:complete]), encoding="utf-8")
    todo, seen = [], set(done)
    for source, pid in pairs:
        key = table_key(source, pid)
        if key not in seen and pid in lexicon:
            seen.add(key)
            todo.append((source, pid))
    if todo and judge is None:
        judge = Judge(settings_from(config))
    step = 64
    with path.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), step):
            chunk = todo[start : start + step]
            items = [(s, display_form(lexicon[p]["canonical_form"]), lexicon[p]["paraphrase"]) for s, p in chunk]
            for (source, pid), result in zip(chunk, judge.score(items), strict=True):
                row = {"key": table_key(source, pid), "text_hash": text_hash(source), "proverb_id": pid, **result}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if progress:
                print(f"  {min(start + step, len(todo))}/{len(todo)} beoordeeld", flush=True)
    return path, {"asked": len(pairs), "new": len(todo), "already": len(pairs) - len(todo)}


def pool_pairs(config: Mapping[str, Any], split: str) -> list[tuple[str, str]]:
    """(text, proverb_id) for the first-stage pool of every text in a split: exactly the proverbs a
    table rerank will look up."""
    from spreekwoord import matching
    from spreekwoord.data import read_split
    from spreekwoord.retrieval import build_retriever

    settings = dict(config["retrieval"])
    pool = int((settings.get("rerank") or {}).get("pool", 20))
    settings.pop("rerank", None)
    retriever = build_retriever({**config, "retrieval": settings})
    pairs = []
    for row in read_split(split):
        in_source = {m["proverb_id"] for m in matching.find_proverbs(row["text"])}
        pairs.extend((row["text"], pid) for pid in retriever.ranked(row["text"], exclude=in_source)[:pool])
    return pairs


def generation_pairs(config: Mapping[str, Any], generations: Path) -> list[tuple[str, str]]:
    """(source text, proverb_id) for every lexicon proverb found in the completions of a generations
    file, so that scoring those completions finds every fit in the table."""
    from spreekwoord import matching
    from spreekwoord.data import read_lexicon
    from spreekwoord.lexicon_filter import ignored_ids

    ignored = ignored_ids(read_lexicon(), config)
    pairs = []
    for line in Path(generations).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            for match in matching.find_proverbs(row["completion"]):
                if match["proverb_id"] not in ignored:
                    pairs.append((row["source_text"], match["proverb_id"]))
            pairs.extend((row["source_text"], pid) for pid in row.get("candidate_ids") or [])
    return pairs


def run_judge_fit(config: Mapping[str, Any], *, split: str | None = None, generations: str | None = None) -> Path:
    from spreekwoord.data import read_lexicon
    from spreekwoord.runmeta import run_metadata, write_meta

    if not (split or generations) or (split and generations):
        raise ValueError("give either a split or a generations file")
    lexicon = {e["proverb_id"]: e for e in read_lexicon()}
    pairs = pool_pairs(config, split) if split else generation_pairs(config, Path(generations))
    path, counts = judge_pairs(pairs, lexicon, config)
    write_meta(
        path,
        run_metadata(
            dict(config),
            step="judge-fit",
            judge=settings_from(config),
            prompt_version=PROMPT_VERSION,
            last_input={"split": split, "generations": generations, **counts},
        ),
    )
    print(f"{counts['new']} nieuwe oordelen, {counts['already']} stonden er al")
    return path


# --- place of a proverb in the text (reward v9, mode insert) --------------------------------------

PLACE_PROMPT_VERSION = "place-v1"
PLACE_SYSTEM = (
    "Je bent een ervaren redacteur Nederlands. Je beoordeelt waar een spreekwoord of gezegde als losse "
    "zin het best in een tekst staat."
)
PLACE_USER = """Oorspronkelijke tekst:
{source}

Dezelfde tekst met het spreekwoord "{form}" (betekenis: {meaning}) als aparte zin, {where}:
{rendered}

Staat het spreekwoord hier op een goede plek? Let op:
- sluit het aan bij de zin ervoor en de zin erna, en onderbreekt het de gedachtegang niet;
- staat het vlak bij het deel van de tekst waar het over gaat;
- als het een zin vervangt: gaat er geen belangrijke informatie verloren en leest de tekst vlot?
Beoordeel alleen de plek, niet of het spreekwoord bij de tekst past.
1 = slechte plek, 2 = matige plek, 3 = kan, 4 = goede plek, 5 = de beste plek.
Antwoord met alleen één cijfer."""


def place_method(config: Mapping[str, Any]) -> str:
    """reward.place.method: `score` (place-v1, every place rated 1-5 on its own) or `rank` (place-rank-v1,
    one choice among all places, asked twice with the labels in opposite order)."""
    method = ((config.get("reward") or {}).get("place") or {}).get("method", "score")
    if method not in ("score", "rank"):
        raise ValueError(f"reward.place.method must be 'score' or 'rank', got {method!r}")
    return method


def place_table_path(config: Mapping[str, Any]) -> Path:
    from spreekwoord.paths import load_paths

    section = settings_from(config)
    suffix = "-place" if place_method(config) == "score" else f"-{PLACE_RANK_VERSION}"
    name = section.get("place_table") or f"{section.get('table') or 'fit_table'}{suffix}"
    if "/" in name or "\\" in name:
        raise ValueError("fit_judge.place_table is a name, not a path")
    return load_paths()["interim_dir"] / "place_table" / f"{name}.jsonl"


def build_place_messages(source: str, form: str, meaning: str, slot: str) -> list[dict[str, str]]:
    from spreekwoord.insertion import describe_slot, render

    user = PLACE_USER.format(
        source=source.strip(),
        form=form,
        meaning=meaning.strip(),
        where=describe_slot(source, slot),
        rendered=render(source, form, slot),
    )
    return [{"role": "system", "content": PLACE_SYSTEM}, {"role": "user", "content": user}]


def _insert_settings(config: Mapping[str, Any]):
    from spreekwoord.insertion import InsertSettings

    reward = config.get("reward") or {}
    if reward.get("mode") != "insert":
        raise ValueError("judge-place belongs to reward.mode 'insert' (configs/train.v9.yaml)")
    return InsertSettings.from_config(reward)


def _read_done(path: Path) -> set[str]:
    """Keys already judged; a line cut off by a disconnect, and anything after it, is dropped."""
    done, complete = set(), 0
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for line in lines:
            try:
                done.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                break
            complete += 1
        path.write_text("".join(lines[:complete]), encoding="utf-8")
    return done


def judge_places(
    items: Sequence[tuple[str, str, str]],
    lexicon: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    judge: Any = None,
    progress: bool = True,
) -> tuple[Path, dict[str, int]]:
    """Add (source, proverb_id, slot) items that are not in the place table yet; resumable."""
    from spreekwoord.insertion import place_key
    from spreekwoord.lexicon_filter import display_form

    if place_method(config) == "rank":
        return judge_places_rank(items, lexicon, config, judge=judge, progress=progress)
    path = place_table_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = _read_done(path)
    todo = []
    for source, pid, slot in items:
        key = place_key(source, pid, slot)
        if key not in seen and pid in lexicon:
            seen.add(key)
            todo.append((source, pid, slot))
    if todo and judge is None:
        judge = Judge(settings_from(config))
    step = 64
    with path.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), step):
            chunk = todo[start : start + step]
            conversations = [
                build_place_messages(s, display_form(lexicon[p]["canonical_form"]), lexicon[p]["paraphrase"], slot)
                for s, p, slot in chunk
            ]
            for (source, pid, slot), result in zip(chunk, judge.score_messages(conversations), strict=True):
                row = {"key": place_key(source, pid, slot), "text_hash": text_hash(source), "proverb_id": pid,
                       "slot": slot, **result}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if progress:
                print(f"  {min(start + step, len(todo))}/{len(todo)} plaatsen beoordeeld", flush=True)
    return path, {"asked": len(items), "new": len(todo), "already": len(items) - len(todo)}


def split_place_items(config: Mapping[str, Any], split: str) -> list[tuple[str, str, str]]:
    """Every slot for every candidate of every text, with the candidates exactly as training (train)
    or generation (dev, test) will offer them."""
    from spreekwoord.insertion import slots
    from spreekwoord.training import build_dataset

    settings = _insert_settings(config)
    items = []
    for row in build_dataset(dict(config), split):
        for pid in row["candidate_ids"]:
            items.extend((row["source_text"], pid, slot) for slot in slots(row["source_text"], settings.allow_replace))
    return items


def generation_place_items(config: Mapping[str, Any], generations: Path) -> list[tuple[str, str, str]]:
    """Every slot for the candidates and for every proverb found in the completions of a file."""
    from spreekwoord import matching
    from spreekwoord.insertion import slots

    settings = _insert_settings(config)
    items = []
    for line in Path(generations).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            pids = dict.fromkeys([*(row.get("candidate_ids") or []),
                                  *(m["proverb_id"] for m in matching.find_proverbs(row["completion"]))])
            for pid in pids:
                items.extend((row["source_text"], pid, slot) for slot in slots(row["source_text"], settings.allow_replace))
    return items


def run_judge_place(config: Mapping[str, Any], *, split: str | None = None, generations: str | None = None) -> Path:
    from spreekwoord.data import read_lexicon
    from spreekwoord.runmeta import run_metadata, write_meta

    if not (split or generations) or (split and generations):
        raise ValueError("give either a split or a generations file")
    lexicon = {e["proverb_id"]: e for e in read_lexicon()}
    items = split_place_items(config, split) if split else generation_place_items(config, Path(generations))
    path, counts = judge_places(items, lexicon, config)
    write_meta(
        path,
        run_metadata(
            dict(config),
            step="judge-place",
            judge=settings_from(config),
            prompt_version=PLACE_PROMPT_VERSION if place_method(config) == "score" else PLACE_RANK_VERSION,
            last_input={"split": split, "generations": generations, **counts},
        ),
    )
    print(f"{counts['new']} nieuwe plaatsoordelen, {counts['already']} stonden er al")
    return path


# --- place by ranking: one choice among all places ------------------------------------------------

# v2: the answer starts with "[" for the model (v1 put only 42 % of the probability on the letters).
# v3: v2 asked for a place that "connects to the sentence before and after"; no edge has both, and v2
# never chose vooraan, achteraan or a replacement. Each version has its own table file, since the
# keys do not hold the prompt version.
PLACE_RANK_VERSION = "place-rank-v3"
ANSWER_PREFIX = "["
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PLACE_RANK_USER = """Tekst, met tussen haakjes de plekken waar een zin kan komen:
{marked}
{replace_block}
Spreekwoord: "{form}"
Betekenis: {meaning}

Het spreekwoord komt als aparte zin in deze tekst. Op welke plek past het het best? Elke plek kan de beste
zijn: vooraan als inleiding op wat volgt, tussen twee zinnen vlak na of voor het moment waar het over gaat,
of achteraan als afsluitende les.{replace_hint}
Antwoord met de letter van de plek tussen haakjes, bijvoorbeeld [B]."""


def build_place_rank_messages(
    source: str, form: str, meaning: str, order: Sequence[str]
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Messages and label -> slot. `order` is the list of slots in the order the labels are handed out;
    the markers stay where their slot is in the text."""
    from spreekwoord.insertion import sentences

    if len(order) > len(LABELS):
        raise ValueError(f"{len(order)} places is more than the {len(LABELS)} labels")
    label_of = {slot: LABELS[i] for i, slot in enumerate(order)}
    parts = sentences(source)
    marked = []
    for i, sentence in enumerate(parts):
        marked.append(f"[{label_of[f'ins{i}']}]")
        marked.append(sentence)
    marked.append(f"[{label_of[f'ins{len(parts)}']}]")
    replaces = [slot for slot in order if slot.startswith("rep")]
    replace_block = ""
    if replaces:
        lines = [f'[{label_of[f"rep{i}"]}] in de plaats van de zin "{parts[i]}"' for i in range(len(parts)) if f"rep{i}" in label_of]
        replace_block = "\nOf het spreekwoord vervangt een zin:\n" + "\n".join(lines) + "\n"
    hint = (" Het mag ook een zin vervangen die al hetzelfde zegt als het spreekwoord; dan staat er niets dubbel."
            if replaces else "")
    user = PLACE_RANK_USER.format(
        marked=" ".join(marked), replace_block=replace_block, form=form, meaning=meaning.strip(), replace_hint=hint
    )
    messages = [{"role": "system", "content": PLACE_SYSTEM}, {"role": "user", "content": user}]
    return messages, {label: slot for slot, label in label_of.items()}


def judge_places_rank(
    items: Sequence[tuple[str, str, str]],
    lexicon: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    judge: Any = None,
    progress: bool = True,
) -> tuple[Path, dict[str, int]]:
    """Per (source, proverb): ask for the best place twice, with the labels handed out in slot order and
    in reverse order (an LLM favours some letters), and store per slot the mean of the two normalised
    probabilities as `prob`. A pair is judged again only if one of its slots is missing."""
    from spreekwoord.insertion import place_key, slots
    from spreekwoord.lexicon_filter import display_form

    allow_replace = _insert_settings(config).allow_replace
    path = place_table_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = _read_done(path)
    pairs = list(dict.fromkeys((source, pid) for source, pid, _ in items if pid in lexicon))
    todo = [(s, p) for s, p in pairs if any(place_key(s, p, slot) not in seen for slot in slots(s, allow_replace))]
    if todo and judge is None:
        judge = Judge(settings_from(config))
    step = 32
    with path.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), step):
            chunk = todo[start : start + step]
            conversations, maps = [], []
            for source, pid in chunk:
                order = slots(source, allow_replace)
                form, meaning = display_form(lexicon[pid]["canonical_form"]), lexicon[pid]["paraphrase"]
                for ordering in (order, order[::-1]):
                    messages, label_to_slot = build_place_rank_messages(source, form, meaning, ordering)
                    conversations.append(messages)
                    maps.append(label_to_slot)
            labels = sorted({label for m in maps for label in m})
            probs = judge.choose(conversations, labels, prefix=ANSWER_PREFIX)
            for k, (source, pid) in enumerate(chunk):
                per_order = []
                for raw, label_to_slot in zip(probs[2 * k : 2 * k + 2], maps[2 * k : 2 * k + 2]):
                    by_slot = {label_to_slot[l]: p for l, p in zip(labels, raw) if l in label_to_slot}
                    mass = sum(by_slot.values())
                    per_order.append(({s: p / mass for s, p in by_slot.items()} if mass > 0 else {}, mass))
                (fwd, mass_f), (rev, mass_r) = per_order
                for slot in slots(source, allow_replace):
                    row = {
                        "key": place_key(source, pid, slot),
                        "text_hash": text_hash(source),
                        "proverb_id": pid,
                        "slot": slot,
                        "prob": (fwd.get(slot, 0.0) + rev.get(slot, 0.0)) / 2,
                        "prob_fwd": round(fwd.get(slot, 0.0), 4),
                        "prob_rev": round(rev.get(slot, 0.0), 4),
                        "mass": round(min(mass_f, mass_r), 4),
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if progress:
                print(f"  {min(start + step, len(todo))}/{len(todo)} (tekst, spreekwoord)-paren gerangschikt", flush=True)
    return path, {"asked": len(pairs), "new": len(todo), "already": len(pairs) - len(todo)}
