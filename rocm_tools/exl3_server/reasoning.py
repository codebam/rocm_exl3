"""
Reasoning extraction for chat completions, llama.cpp reasoning_format semantics.

With reasoning_format "none" the model output passes through untouched (the server's
historical behavior). Any other value ("auto", "deepseek", ...) splits the output of
<think>...</think> models into delta.reasoning_content and delta.content, which is what the
llama.cpp WebUI and other OpenAI clients with reasoning support expect.

The block can be opened by the chat template (Qwen3.x ends the generation prompt with
"<think>\\n", so the model only emits the closing tag) or by the model itself as the first
thing it outputs. A later "<think>" in the answer is literal text.
"""

OPEN_TAG = "<think>"
CLOSE_TAG = "</think>"


def _partial_suffix(buf: str, tag: str) -> int:
    """Length of the longest suffix of buf that is a proper prefix of tag."""
    for n in range(min(len(buf), len(tag) - 1), 0, -1):
        if tag.startswith(buf[-n:]):
            return n
    return 0


class ReasoningSplitter:
    """
    Incremental splitter: feed() takes streamed text in arbitrary pieces and returns the
    (reasoning, content) text that is safe to emit so far; flush() returns the remainder at
    end of stream. Text that may still turn into a tag is held back, as is whitespace that
    may turn out to be the padding around one, so the result does not depend on chunking.
    """

    def __init__(self, opened: bool):
        # "start": before any output, a leading <think> may still open the block
        self.state = "reasoning" if opened else "start"
        self.buf = ""
        self.lead = True        # strip leading whitespace of the current section

    def feed(self, text: str) -> tuple[str, str]:
        self.buf += text
        reasoning = content = ""
        while True:
            if self.state == "start":
                s = self.buf.lstrip()
                if not s or (OPEN_TAG.startswith(s) and s != OPEN_TAG):
                    break
                if s.startswith(OPEN_TAG):
                    self.buf = s[len(OPEN_TAG):]
                    self.state = "reasoning"
                else:
                    self.buf = s
                    self.state = "content"
                    self.lead = False
                continue

            if self.lead:
                self.buf = self.buf.lstrip()
                if not self.buf:
                    break
                self.lead = False

            if self.state == "reasoning":
                i = self.buf.find(CLOSE_TAG)
                if i >= 0:
                    reasoning += self.buf[:i].rstrip()
                    self.buf = self.buf[i + len(CLOSE_TAG):]
                    self.state = "content"
                    self.lead = True
                    continue
                hold = _partial_suffix(self.buf, CLOSE_TAG)
                body = self.buf[:len(self.buf) - hold]
                hold += len(body) - len(body.rstrip())
                reasoning += self.buf[:len(self.buf) - hold]
                self.buf = self.buf[len(self.buf) - hold:]
                break

            content += self.buf
            self.buf = ""
            break
        return reasoning, content

    def flush(self) -> tuple[str, str]:
        buf, self.buf = self.buf, ""
        if self.state == "reasoning":
            return ("" if self.lead else buf), ""
        if self.state == "start":
            return "", buf.lstrip()
        return "", ("" if self.lead else buf)

    @property
    def in_reasoning(self) -> bool:
        return self.state == "reasoning"


def split_reasoning(text: str) -> tuple[str | None, str]:
    """
    Split a stored assistant message into (reasoning, content). Used on chat history sent by
    clients that keep the raw output, so the template sees the reasoning in its own field
    instead of a stray </think> in the answer. Returns (None, text) when there is no block.
    """
    if CLOSE_TAG not in text:
        return None, text
    s = ReasoningSplitter(opened = not text.lstrip().startswith(OPEN_TAG))
    r, c = s.feed(text)
    r2, c2 = s.flush()
    return r + r2, c + c2
