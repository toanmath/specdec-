"""Speculative decoding, with an offline example and an optional Transformer demo.

Python 3.10+
    python speculative_decoding.py                  # greedy, no dependencies
    python speculative_decoding.py --sample         # exact speculative sampling
    pip install torch transformers
    python speculative_decoding.py --hf --prompt "The capital of Vietnam is"

The reference loop expects models that share a vocabulary. It operates on
probabilities, so any temperature or truncation must already be incorporated
in the supplied distributions. For pretrained models, --hf uses Transformers'
assisted generation with KV caching. Both examples generate one sequence.
Reference: https://proceedings.mlr.press/v202/leviathan23a.html
"""
import argparse
import math
import random
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

Probs = Sequence[float]
Draft = Callable[[list[int]], Probs]
Verifier = Callable[[list[int], list[int]], Sequence[Probs]]


@dataclass
class Stats:
    target_calls: int = 0
    proposed: int = 0
    accepted: int = 0


def normalize(weights: Probs) -> list[float]:
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Weights must be finite and nonnegative.")
    total = math.fsum(weights)
    if total <= 0:
        raise ValueError("Expected positive probability mass.")
    return [w / total for w in weights]


def pick(probs: Probs, sample: bool, rng: random.Random) -> int:
    if sample:
        return rng.choices(range(len(probs)), weights=probs, k=1)[0]
    return max(range(len(probs)), key=probs.__getitem__)


def speculative_decode(
    prompt: Sequence[int],
    draft_next: Draft,
    target_block: Verifier,
    *,
    max_new_tokens: int = 32,
    draft_length: int = 4,
    sample: bool = False,
    eos_ids: Collection[int] = (),
    seed: int | None = None,
) -> tuple[list[int], Stats]:
    """Return newly generated token IDs (including EOS if reached) and statistics.

    draft_next(h) returns the drafter's next-token weights.
    target_block(h, xs) returns len(xs)+1 target rows. Row i predicts
    the next token after h + xs[:i]. A causal Transformer can score all
    rows in one forward pass. Neither callback should mutate its arguments.
    """
    if not prompt or max_new_tokens < 0 or draft_length < 1:
        raise ValueError("Need a prompt, max_new_tokens >= 0, and draft_length >= 1.")
    rng = random.Random(seed)
    prefix = list(prompt)
    prompt_len = len(prefix)
    end = prompt_len + max_new_tokens
    stats = Stats()

    while len(prefix) < end:
        proposals: list[int] = []
        draft_probs: list[list[float]] = []
        for _ in range(min(draft_length, end - len(prefix))):
            q = normalize(draft_next(prefix + proposals))
            token = pick(q, sample, rng)
            proposals.append(token)
            draft_probs.append(q)
            if token in eos_ids:
                break

        rows = target_block(prefix, proposals)
        if len(rows) != len(proposals) + 1:
            raise ValueError("Verifier must return one row per proposal plus one bonus row.")
        stats.target_calls += 1
        stats.proposed += len(proposals)

        for i, token in enumerate(proposals):
            p = normalize(rows[i])
            q = draft_probs[i]
            if len(p) != len(q):
                raise ValueError("Target and draft must use the same vocabulary.")
            if sample:
                # q[token] > 0 because this token was drawn from q.
                accepted = rng.random() < min(1.0, p[token] / q[token])
                if not accepted:
                    residual = [max(0.0, a - b) for a, b in zip(p, q)]
                    token = pick(normalize(residual), True, rng)
            else:
                best = pick(p, False, rng)
                accepted = token == best
                token = best

            prefix.append(token)
            stats.accepted += int(accepted)
            if token in eos_ids or len(prefix) == end:
                return prefix[prompt_len:], stats
            if not accepted:
                break  # Remaining rows were scored after the wrong token.
        else:
            # Every draft token was accepted. The target already scored this row.
            bonus = pick(normalize(rows[-1]), sample, rng)
            prefix.append(bonus)
            if bonus in eos_ids:
                break

    return prefix[prompt_len:], stats


def offline_demo(args: argparse.Namespace) -> None:
    # A first-order language model. The target prefers a period after "Nội",
    # while the drafter prefers a comma. Rows index the previous token.
    words = ["là", "Hà", "Nội", ".", ",", "<EOS>"]
    target = [
        [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0.9, 0.1, 0], [0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1],
    ]
    draft = target.copy()
    draft[2] = [0, 0, 0, 0.2, 0.8, 0]

    def verify(prefix: list[int], block: list[int]) -> list[Probs]:
        return [target[prev] for prev in [prefix[-1], *block]]

    output, stats = speculative_decode(
        [0], lambda h: draft[h[-1]], verify,
        draft_length=args.draft_length, max_new_tokens=args.max_new_tokens,
        sample=args.sample, eos_ids={5}, seed=args.seed,
    )
    print("Generated tokens:", [words[i] for i in output])
    print(f"Target calls: {stats.target_calls}, proposed: {stats.proposed}, "
          f"accepted draft tokens: {stats.accepted}")


def transformer_demo(args: argparse.Namespace) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("For --hf, install torch and transformers.") from exc

    tokenizer = AutoTokenizer.from_pretrained(args.target)
    draft_tokenizer = AutoTokenizer.from_pretrained(args.draft)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("This example requires identical token-to-ID mappings.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = AutoModelForCausalLM.from_pretrained(args.target).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(args.draft).to(device).eval()
    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
    if inputs.input_ids.shape[1] == 0:
        raise ValueError("The prompt must encode to at least one token.")
    if args.max_new_tokens == 0:
        print(args.prompt)
        return
    torch.manual_seed(args.seed)
    draft.generation_config.num_assistant_tokens = args.draft_length
    draft.generation_config.num_assistant_tokens_schedule = "constant"
    draft.generation_config.assistant_confidence_threshold = 0.0
    options = {"temperature": 1.0, "top_k": 0, "top_p": 1.0} if args.sample else {}
    with torch.inference_mode():
        output = target.generate(
            **inputs, assistant_model=draft, do_sample=args.sample, num_beams=1,
            max_new_tokens=args.max_new_tokens, use_cache=True, **options,
        )
    print(tokenizer.decode(output[0], skip_special_tokens=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--hf", action="store_true", help="use pretrained Hugging Face models")
    cli.add_argument("--target", default="HuggingFaceTB/SmolLM-1.7B")
    cli.add_argument("--draft", default="HuggingFaceTB/SmolLM-135M")
    cli.add_argument("--prompt", default="The capital of Vietnam is")
    cli.add_argument("--sample", action="store_true", help="sample instead of greedy decoding")
    cli.add_argument("--max-new-tokens", type=int, default=32)
    cli.add_argument("--draft-length", type=int, default=4)
    cli.add_argument("--seed", type=int, default=17)
    args = cli.parse_args()
    if args.max_new_tokens < 0 or args.draft_length < 1:
        cli.error("Need --max-new-tokens >= 0 and --draft-length >= 1.")
    if args.hf:
        transformer_demo(args)
    else:
        offline_demo(args)
