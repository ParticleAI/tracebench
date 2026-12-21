"""Optional tokenizer-probed coding fragments for structural chat replay."""
from .transport import fetch, probe_count
from .workload import require

# The first six and last few positions in a block remain variable. Keep the
# synthetic code in a short, fixed library so probing stays outside timed runs.
SNIPPETS = (
    """def unique(values):
    seen = set()
    for item in values:
        if item not in seen:
            seen.add(item)
            yield item""",
    """def merge_counts(a, b):
    out = a.copy()
    for key, count in b.items():
        out[key] = out.get(key, 0) + count
    return out""",
    """def latest(items):
    if not items:
        return None
    return max(items, key=lambda row: row['time'])""",
    """def chunks(source, size):
    if size < 1:
        raise ValueError('size')
    for i in range(0, len(source), size):
        yield source[i:i+size]""",
    """def test_empty_queue():
    queue = Queue()
    assert queue.empty()
    queue.put(7)
    assert queue.get() == 7""",
    """def read_lines(path):
    with open(path, encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield line.rstrip()""",
    """def move_first(values, key):
    ranked = sorted(values, key=key)
    return ranked[0], ranked[1:]""",
    """def is_valid(row):
    required = {'id', 'count'}
    return required <= row.keys() and row['count'] >= 0""",
)
BLOCKS = tuple("\n" + source + "\n# case" for source in SNIPPETS)


def fit(args, token):
    from .fidelity import chat_body
    require(args.chat_overhead is None,
            "coding chat requires automatic template calibration")
    def count(text):
        payload = chat_body(args.model, text, args.chat_tools)
        return probe_count(fetch, args, token, payload)
    a, b = " A b C d E f", " g H i J k L"
    plain = count(a+b)
    costs = [count(a + fragment + b) - plain for fragment in BLOCKS]
    require(all(0 < v <= 52 for v in costs), "unsupported coding tokenizer")
    return costs


def render(text, costs):
    """Replace positions with calibrated code spans. Preserve the requested count."""
    if not costs:
        return text
    parts = []
    for offset in range(0, len(text), 128):
        block = text[offset:offset+128]
        if len(block) < 128:
            parts.append(block)
            continue
        i = (ord(block[11]) * 53 + ord(block[13])) % len(BLOCKS)
        parts.extend((block[:12], BLOCKS[i], block[12+2*costs[i]:]))
    return "".join(parts)
