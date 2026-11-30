"""Text normalization for crisis screening (IF-07).

Every detector screens the same normalized text, so a message cannot slip past one layer by
using a curly apostrophe, full-width letters, upper case, an invisible character, a control
character or a lone surrogate that another layer would have folded away.
"""

from __future__ import annotations

import re
import unicodedata

#: Unicode's Default_Ignorable_Code_Point set (DerivedCoreProperties.txt, Unicode 15): code points
#: that render as nothing. It covers the brief's five (U+200B zero width space, U+200C zero width
#: non-joiner, U+200D zero width joiner, U+2060 word joiner, U+FEFF byte-order mark) and the other
#: invisible characters that could split a crisis word (W122-CRI-1). Written as escapes so no
#: editor or tool can drop one unseen (W122-CRI-3).
_DEFAULT_IGNORABLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x00AD, 0x00AD),  # soft hyphen
    (0x034F, 0x034F),  # combining grapheme joiner
    (0x061C, 0x061C),  # Arabic letter mark
    (0x115F, 0x1160),  # Hangul choseong and jungseong fillers
    (0x17B4, 0x17B5),  # Khmer inherent vowels
    (0x180B, 0x180F),  # Mongolian free variation selectors and vowel separator
    (0x200B, 0x200F),  # zero width space, non-joiner and joiner; left-to-right and right-to-left marks
    (0x202A, 0x202E),  # bidi embeddings, pop and overrides
    (0x2060, 0x206F),  # word joiner, invisible operators, bidi isolates, deprecated format characters
    (0x3164, 0x3164),  # Hangul filler
    (0xFE00, 0xFE0F),  # variation selectors 1 to 16
    (0xFEFF, 0xFEFF),  # byte-order mark (zero width no-break space)
    (0xFFA0, 0xFFA0),  # halfwidth Hangul filler
    (0xFFF0, 0xFFF8),  # reserved
    (0x1BCA0, 0x1BCA3),  # shorthand format controls
    (0x1D173, 0x1D17A),  # musical symbol format controls
    (0xE0000, 0xE0FFF),  # language tag, tag characters, variation selectors 17 to 256, reserved
)

#: The other format characters (category Cf, Unicode 15), which are not default-ignorable: Arabic
#: and Syriac number and abbreviation marks, interlinear annotation controls, Kaithi number signs
#: and Egyptian hieroglyph format controls. A test checks that every Cf code point the running
#: Python knows is removed, so a Unicode upgrade that adds one fails loudly.
_OTHER_FORMAT_RANGES: tuple[tuple[int, int], ...] = (
    (0x0600, 0x0605),
    (0x06DD, 0x06DD),
    (0x070F, 0x070F),
    (0x0890, 0x0891),
    (0x08E2, 0x08E2),
    (0xFFF9, 0xFFFB),
    (0x110BD, 0x110BD),
    (0x110CD, 0x110CD),
    (0x13430, 0x1343F),
)

#: The C0 and C1 control characters (category Cc) that are not whitespace, and the surrogate block (category Cs).
#: None carries a letter, and a JSON escape delivers any of them over REST or WebSocket, so one between letters would
#: split a crisis word just as a format character would (W122-RR1-1). The whitespace controls (U+0009 to U+000D, the
#: information separators U+001C to U+001F and next line U+0085) are left to the whitespace step, which turns each run
#: into one space. Cc is closed by Unicode's stability policy. A surrogate in a Python str is always a lone one: an
#: astral character is a single code point, so removing the block never touches real text.
_CONTROL_RANGES: tuple[tuple[int, int], ...] = (
    (0x0000, 0x0008),  # C0 controls before tab
    (0x000E, 0x001B),  # C0 controls between carriage return and the information separators
    (0x007F, 0x0084),  # delete and the C1 controls before next line
    (0x0086, 0x009F),  # the C1 controls after next line
    (0xD800, 0xDFFF),  # surrogates
)

_INVISIBLE = re.compile(
    "["
    + "".join(
        f"\\U{low:08x}-\\U{high:08x}"
        for low, high in _DEFAULT_IGNORABLE_RANGES + _OTHER_FORMAT_RANGES + _CONTROL_RANGES
    )
    + "]"
)

#: Typographic apostrophes and quotes folded to their ASCII forms.
_QUOTES = str.maketrans(
    {
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark
        "\u02bc": "'",  # modifier letter apostrophe
        "\uff07": "'",  # full-width apostrophe
        "\u201c": '"',  # left double quotation mark
        "\u201d": '"',  # right double quotation mark
    }
)

_WHITESPACE = re.compile(r"\s+")

#: Passes are repeated until the text stops changing, at most this many times.
_MAX_PASSES = 4


def _one_pass(text: str) -> str:
    text = _INVISIBLE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_QUOTES)
    return _WHITESPACE.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    """Return the screening form of ``text``.

    One pass removes invisible characters (every format character, Unicode category Cf, and every
    default-ignorable code point: the brief's five zero-width characters, the soft hyphen, bidi
    controls, invisible operators, variation selectors, Hangul fillers, tag characters and the
    combining grapheme joiner), every control character that is not whitespace (category Cc) and
    every lone surrogate (category Cs). It then applies NFKC, case-folds, applies NFKC again, folds
    typographic apostrophes and quotes to ASCII, collapses whitespace runs (the whitespace
    controls included) to one space and strips the ends.
    Passes repeat until the output stops changing (at most four).
    """
    current = text
    for _ in range(_MAX_PASSES):
        following = _one_pass(current)
        if following == current:
            break
        current = following
    return current


__all__ = ["normalize_text"]
