"""What a file name says about its content, in English, German and Portuguese."""
import re

KINDS = {  # the first match wins
    "skin": r"haut|skin|soft ?tissue|weich(teil|gewebe)|gesicht|\bface\b|\bpele\b|tecidos? moles?|\brosto\b",
    "teeth": r"z(a|ä|ae)hn|teeth|tooth|dent(al|ition)|krone|crown|\bdentes?\b",
    "canal": r"nerv|canal|kanal|alveolar|\bian\b",
    "spine": r"wirbel|spine|vertebra|cervical|\bhws\b|\bc[1-7]\b|coluna|v[eé]rtebra",
    "mandible": r"unterkiefer|mandib|lower jaw|ramus|kinn|\bchin\b|mand[ií]bula|queixo|\bmento\b",
}
PLANNED = r"\b(planned|after|geplant|nachher|soll|planej?ad[ao]|depois|p[oó]st? ?op\w*)\b"


def words(text):
    text = re.sub(r"(?<=[a-zäöüß])(?=[A-ZÄÖÜ])", " ", text)  # softTissue
    return " ".join(re.split(r"[\W_]+", text)).lower().strip()


def kind(name):
    return next((k for k, pattern in KINDS.items() if re.search(pattern, words(name))), "bone")


def is_planned(name):
    return re.search(PLANNED, words(name)) is not None
