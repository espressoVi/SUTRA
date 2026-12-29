import re
from dataclasses import dataclass

PROTECTED = re.compile(
    r"(?P<fence>^[ \t]*(?P<fence_mark>`{3,}|~{3,})[^\r\n]*\r?\n"
    r"[\s\S]*?^[ \t]*(?P=fence_mark)[ \t]*(?=\r?$))"
    r"|(?P<display>"
    r"(?<!\\)\\\[[\s\S]*?\\\]"
    r"|(?<![\\$])\$\$[\s\S]*?(?<!\\)\$\$(?!\$)"
    r"|(?<!\\)\\begin\{(?P<env>(?:align(?:at)?|aligned|equation|"
    r"gather|gathered|multline|split|cases|array)\*?)\}"
    r"[\s\S]*?\\end\{(?P=env)\}"
    r")"
    r"|(?P<inline>"
    r"(?<!\\)\\\([^\r\n]*?\\\)"
    r"|(?<![\\$])\$(?![\s$])(?:\\.|[^\\$\r\n])+?(?<!\s)\$(?!\$)"
    r"|(?<!`)(?P<ticks>`+)(?!`)[^\r\n]*?(?<!`)(?P=ticks)(?!`)"
    r")",
    re.MULTILINE,
)

PARAGRAPH = re.compile(r"\r?\n(?:[ \t]*\r?\n)+")
ITEM = re.compile(
    r"^[ \t]*(?:"
    r"(?P<list>(?:\d{1,4}[.)]|[-+*])[ \t]+)"
    r"|(?P<heading>#{1,6}[ \t]+|(?:\*\*)?Step[ \t]+\d+(?:[.:)]|\*\*)[ \t]*)"
    r")",
    re.MULTILINE | re.IGNORECASE,
)
SENTENCE = re.compile(r"""[.!?]+["'”’)\]]*(?=\s+[A-Z])""")
ABBREV = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|cf|Dr|Mr|Mrs|Ms|Fig|Eq|No)"
    r"|\b(?:[A-Z]\.)*[A-Z])\.$",
    re.IGNORECASE,
)

@dataclass(frozen=True)
class Step:
    start: int
    end: int
    text: str
    boundary: str        # Why a new step started here

def segment(response: str, *, split_sentences: bool = True):
    body = response
    chunks, blocks, cursor, origin = [], [], 0, 0
    for match in PROTECTED.finditer(body):
        a, b = match.span()
        chunks.extend((body[cursor:a], "~" * (b - a)))
        cursor = b
        if match.group("display") is not None or match.group("fence") is not None:
            line_start = body.rfind("\n", 0, a) + 1
            line_end = body.find("\n", b)
            if line_end == -1:
                line_end = len(body)
            left = body[line_start:a].strip()
            right = body[b:line_end].strip()
            if not left and right in ("", "."):
                blocks.append((line_start, line_end))
    chunks.append(body[cursor:])
    masked = "".join(chunks)
    cuts = {0: "start", len(body): "end"}
    for match in PARAGRAPH.finditer(masked):
        cuts[match.end()] = "paragraph"
    for a, b in blocks:
        cuts[a] = "display"
        cuts.setdefault(b, "after_display")
    markers = list(ITEM.finditer(masked))
    for match in markers:
        cuts[match.start()] = "heading" if match.group("heading") else "list"
    if split_sentences:
        marker_index = 0
        for match in SENTENCE.finditer(masked):
            p = match.start()
            while marker_index < len(markers) and markers[marker_index].end() <= p:
                marker_index += 1
            if marker_index < len(markers) and markers[marker_index].start() <= p:
                continue
            if masked[p] == "." and ABBREV.search(masked[max(0, p - 40):p + 1]):
                continue
            cuts.setdefault(match.end(), "sentence")
    spans = []
    boundaries = sorted(cuts)
    for a, b in zip(boundaries, boundaries[1:]):
        reason = cuts[a]
        while a < b and body[a].isspace():
            a += 1
        while b > a and body[b - 1].isspace():
            b -= 1
        if a == b:
            continue
        if spans and reason in ("display", "paragraph", "list") and body[spans[-1][0]:spans[-1][1]].rstrip("*_ ").endswith(":"):
            prev_a, _, prev_reason = spans[-1]
            spans[-1] = (prev_a, b, prev_reason)
        else:
            spans.append((a, b, reason))
    return [
        Step(origin + a, origin + b, body[a:b], reason)
        for a, b, reason in spans
    ]
