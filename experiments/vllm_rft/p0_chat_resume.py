"""Cache each successful normalized chat response before any subsequent CAD work."""
import fcntl
from pathlib import Path


def bind_chat_cache(ctx, case_dir, generation_pin, case_id, helpers):
    """Attach once to a fresh per-case context; helpers supplies read/save/digest_json."""
    if ctx.llm_calls or getattr(ctx, "_chat_cache_bound", False):
        raise ValueError("Chat cache requires a new context")
    folder = Path(case_dir)
    folder.mkdir(parents=True, exist_ok=True)
    live_chat = ctx.chat

    def chat(messages, max_tokens=None, temperature=0.0, reasoning_effort=None,
             timeout=600, retries=3):
        kwargs = dict(max_tokens=max_tokens, temperature=temperature,
                      reasoning_effort=reasoning_effort, timeout=timeout, retries=retries)
        if temperature != 0.0 or reasoning_effort not in (None, "low") or retries < 1:
            return live_chat(messages, **kwargs)

        # llm_calls advances exactly once after a successful live request or validated replay.
        seq = ctx.llm_calls
        key = helpers.digest_json(["p0-chat-v1", generation_pin, case_id, seq,
                                   ctx.endpoint, ctx.model, messages, 0.0,
                                   max_tokens or ctx.default_max_tokens, "low"])
        target = folder / f"{seq:04d}-{key}.json"
        with (folder / ".chat.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                try:
                    row = helpers.read(target)
                    answer = row["answer"]
                    usage = answer["usage"]
                    pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
                    if (row["key"] != key or row["checksum"] != helpers.digest_json([key,answer])
                            or not isinstance(answer["content"],str)
                            or not isinstance(answer["reasoning"],str)
                            or answer["finish_reason"] not in ("stop","length")
                            or type(pt) is not int or type(ct) is not int or pt < 1 or ct < 0):
                        raise ValueError("Invalid cached answer")
                except (ValueError, KeyError, TypeError) as exc:
                    raise RuntimeError(f"Corrupt chat cache for {case_id}, call {seq}") from exc
                ctx.prompt_tokens += pt
                ctx.generated_tokens += ct
                ctx.llm_calls += 1
                ctx.truncated_any |= answer["finish_reason"] == "length"
                return answer

            answer = live_chat(messages, **kwargs)
            helpers.save(target, {"key": key, "answer": answer,
                                  "checksum": helpers.digest_json([key,answer])})
            return answer

    ctx.chat = chat
    ctx._chat_cache_bound = True
    return ctx
