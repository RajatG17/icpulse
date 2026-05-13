import re

_NUMBER_RE = re.compile(r'\b\d+\b')
_HEX_RE = re.compile(r'b0x[0-9a-fA-F]+\b')
_NODE_RE = re.compile(r'R\d+-M\d+=N\d+=C:[A-Z]\d+-U\d+')
_IP_RE = re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b')

def normalize_log_message(message: str) -> str:
    """
    Normalizes a log message by replacing numbers, hexadecimal values, node identifiers, and IP addresses with placeholders.

    example:
     'timeout after 3000 ms request 123'
    becomes:
     'timeout after <*> ms request <*>'
    """

    msg = message

    msg = _NODE_RE.sub('<NODE>', msg)
    msg = _IP_RE.sub('<IP>', msg)
    msg = _HEX_RE.sub('<HEX>', msg)
    msg = _NUMBER_RE.sub('<*>', msg)

    msg = re.sub(r"\s+", " ", msg).strip().lower()

    return msg
    