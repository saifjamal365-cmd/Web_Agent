"""The numbers in what was said (`spoken`), written in digits or in words, English or Arabic: to tell whether the
talker's reading of a request holds a number the person never said (words.py)."""
from __future__ import annotations

import re
from typing import Final

_AR_PLAIN = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي",
                           **{chr(0x660 + i): str(i) for i in range(10)}, **{chr(0x6F0 + i): str(i) for i in range(10)}})
_TASHKEEL = re.compile(r"[ً-ْـ]")
_UNITS = {"صفر": 0, "واحد": 1, "وحده": 1, "احد": 1, "اثنين": 2, "اثنان": 2, "ثنين": 2, "اثنتين": 2, "اثنتان": 2,
          "ثلاث": 3, "ثلاثه": 3, "اربع": 4, "اربعه": 4, "خمس": 5, "خمسه": 5, "ست": 6, "سته": 6, "سبع": 7, "سبعه": 7,
          "ثمان": 8, "ثماني": 8, "ثمانيه": 8, "تسع": 9, "تسعه": 9, "عشر": 10, "عشره": 10,
          "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19,
          # Saudi forms of 11-19
          "حدعش": 11, "احدعش": 11, "اطنعش": 12, "ثنعش": 12, "ثلطعش": 13, "اربعطعش": 14, "خمسطعش": 15, "ستطعش": 16,
          "سبعطعش": 17, "ثمنطعش": 18, "تسعطعش": 19}
_TENS = {"عشرين": 20, "عشرون": 20, "ثلاثين": 30, "ثلاثون": 30, "اربعين": 40, "اربعون": 40, "خمسين": 50, "خمسون": 50,
         "ستين": 60, "ستون": 60, "سبعين": 70, "سبعون": 70, "ثمانين": 80, "ثمانون": 80, "تسعين": 90, "تسعون": 90,
         "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_HUNDREDS = {"ميه": 100, "مائه": 100, "مئه": 100, "hundred": 100, "ميتين": 200, "مئتين": 200, "مائتين": 200}
_THOUSANDS = {"الف": 1000, "thousand": 1000, "الفين": 2000}
_HUNDREDS |= {"ميات": 100}
_THOUSANDS |= {"الاف": 1000}
_SCALES: Final = {**_HUNDREDS, **_THOUSANDS}
_WORDS: Final = {**_UNITS, **_TENS, **_SCALES}
# "ثمانمية", "خمسمائة": the count and its hundred in one word
_JOINED_HUNDRED: Final = re.compile(r"^(\w{2,5}?)(?:ميه|مائه|مئه)$")
_STEMS: Final = {"ثلاث": 3, "ثلث": 3, "اربع": 4, "ربع": 4, "خمس": 5, "ست": 6, "سبع": 7, "ثمان": 8, "تسع": 9}


def _hundreds(word: str) -> int:
    """The hundreds a joined word says, 0 for another word."""
    found = _JOINED_HUNDRED.match(word)
    return _STEMS.get(found[1], 0) * 100 if found else 0


def spoken(text: str) -> list[str]:
    """The numbers in `text`, in order, as digits: "واحد وعشرين" -> 21, "forty two" -> 42, "five five one" -> 5, 5, 1."""
    plain = _TASHKEEL.sub("", text.translate(_AR_PLAIN)).lower()
    words = re.findall(r"\d+(?:[.,]\d+)*|[a-z]+|[ء-ي]+", plain)
    found: list[str] = []
    total, part = 0, None   # the thousands so far, and what is being counted below them

    def end() -> None:
        nonlocal total, part
        if total or part is not None:
            found.append(str(total + (part or 0)))
        total, part = 0, None

    for word in words:
        if word[0].isdigit():
            end()
            found.append(word.replace(",", ""))
            continue
        joined = word[0] == "و" and word not in _WORDS and (word[1:] in _WORDS or _hundreds(word[1:]) > 0)
        word = word[1:] if joined else word
        if many := _hundreds(word):
            if part is not None and not joined:
                end()
            part = (part or 0) + many
            continue
        if word in _THOUSANDS:
            total, part = total + (part or 1) * 1000 if _THOUSANDS[word] == 1000 else total + 2000, None
        elif word in _HUNDREDS:
            if part is not None and not (joined or 0 < part < 10):
                end()
            part = (part or 1) * 100 if _HUNDREDS[word] == 100 and not joined else (part or 0) + _HUNDREDS[word]
        elif word in _TENS:
            if part is not None and not joined and part % 100:
                end()
            part = (part or 0) + _TENS[word]
        elif word in ("عشر", "عشره") and part is not None and 0 < part % 100 < 10 and not joined:   # "ثلاث عشر" = 13
            part += 10
        elif word in _UNITS:
            if part is not None and not joined and not (_UNITS[word] < 10 and part % 10 == 0 and part >= 20):
                end()
            part = (part or 0) + _UNITS[word]
        elif word not in ("and", "و"):
            end()
    end()
    return found
