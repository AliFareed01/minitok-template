import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from minitok.automata import build_token_dfa, scan  
from minitok.spec import load_spec  

ENCODINGS = ["r50k_base", "cl100k_base", "o200k_base"]


def minitok_tokens(spec_source, text):
    """minitok tokens as a list of (type, lexeme). Raises ScanError on bad input."""
    spec = load_spec(spec_source)
    return [(t.type, t.lexeme) for t in scan(build_token_dfa(spec), spec, text)]


def tiktoken_tokens(text, encoding="cl100k_base"):
    """tiktoken tokens as a list of bytes (one token can be part of a character)."""
    import tiktoken
    enc = tiktoken.get_encoding(encoding)
    return [enc.decode_single_token_bytes(i) for i in enc.encode(text)]


def show(piece):
    """Readable form of one tiktoken token."""
    try:
        return repr(piece.decode("utf-8"))
    except UnicodeDecodeError:
        return repr(piece)  # a piece of a multi-byte character


def pieces_for_word(pieces, text, word):
    """The tiktoken pieces that cover the first place `word` appears in `text`."""
    start = text.encode("utf-8").find(word.encode("utf-8"))
    end = start + len(word.encode("utf-8"))
    result = []
    pos = 0
    for piece in pieces:
        if pos < end and pos + len(piece) > start:
            result.append(piece)
        pos += len(piece)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        text = argv[0]
    else:
        text = (ROOT / "examples" / "sample.mini").read_text(encoding="utf-8")

    sys.stdout.reconfigure(encoding="utf-8")  # so emoji print on Windows

    tokens = minitok_tokens(ROOT / "examples" / "tokens.json", text)
    print(f"minitok ({len(tokens)} tokens):")
    print("  " + " ".join(f"{kind}:{lexeme}" for kind, lexeme in tokens))

    for encoding in ENCODINGS:
        pieces = tiktoken_tokens(text, encoding)
        print(f"tiktoken {encoding} ({len(pieces)} tokens):")
        print("  " + " ".join(show(p) for p in pieces))
    return 0


if __name__ == "__main__":
    sys.exit(main())
