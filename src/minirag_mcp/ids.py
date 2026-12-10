"""Bank and tax ids in OCR text, put right where look-alike characters broke them.

OCR of Russian and Kazakh pages reads the Latin letters of an account as their Cyrillic
twins (K as К) and the Z of KZ as 2, while it mostly gets the digits right. Each id is
rewritten through one fixed table per position: a Cyrillic twin becomes its Latin letter
where a letter may stand, О, l and the like become digits where only a digit may, and 2
or 7 becomes Z as the second letter of a country. Nothing else is tried: no 0/O or 1/I
guesses, which a 1-in-97 check would let through sooner or later. The result is kept
only if it is valid:

- IBAN of every country of the SWIFT IBAN registry (release 101): length, letters and
  digits where the country has them, mod 97. Found anywhere in the text.
- After a label on the same line, the first word that may be one:
  - SWIFT/BIC and the Kazakh BIK (БИК, БСК, BIC, SWIFT): shape and an ISO country. With
    no check digit, only a word that mixes Latin letters or digits with Cyrillic twins is
    touched, and a Cyrillic О or І that may be a digit leaves the word as it is;
  - the Kazakh BIN and IIN (БИН, ИИН, БСН, ЖСН): check digit, month and the digit that
    says BIN or IIN;
  - the Russian INN (ИНН, INN): 10 or 12 digits with their check digits.

A valid id, and one that no rewrite makes valid, is left as it was; spaces between its
characters stay.
"""

from __future__ import annotations

import re

# SWIFT IBAN registry, release 101: the country, then runs of n (digits), a (letters) and
# c (either) in the BBAN.
_REGISTRY = """
AD8n12c AE19n AL8n16c AT16n AZ4a20c BA16n BE12n BG4a6n8c BH4a14c BI23n BR23n1a1c BY4c4n16c
CH5n12c CR18n CY8n16c CZ20n DE18n DJ23n DK14n DO4c20n EE16n EG25n ES20n FI14n FK2a12n FO14n
FR10n11c2n GB4a14n GE2a16n GI4a15c GL14n GR7n16c GT24c HN4a20n HR17n HU24n IE4a14n IL19n
IQ4a15n IS22n IT1a10n12c JO4a4n18c KW4a22c KZ3n13c LB4n20c LC4a24c LI5n12c LT16n LU3n13c
LV4a13c LY21n MC10n11c2n MD20c ME18n MK3n10c2n MN16n MR23n MT4a5n18c MU4a19n3a NI4a20n
NL4a10n NO11n OM3n16c PK4a16c PL24n PS4a21c PT21n QA4a21c RO4a16c RS18n RU14n15c SA2n18c
SC4a20n3a SD14n SE20n SI15n SK20n SM1a10n12c SO19n ST21n SV4a20n TL19n TN20n TR6n16c
UA6n19c VA18n VG4a16n XK16n YE4a4n18c
"""
IBAN = {
    x[:2]: "".join(kind * int(n) for n, kind in re.findall(r"(\d+)([nac])", x[2:]))
    for x in _REGISTRY.split()
}
# ISO 3166-1 alpha-2, and XK, which banks use for Kosovo.
COUNTRIES = frozenset(
    """
AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS
BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE
EG EH ER ES ET FI FJ FK FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM
HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW KY KZ LA LB LC
LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ NA
NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW
SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN TO
TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW XK
""".split()
)

# Cyrillic, Kazakh І and Ү among it, that looks Latin.
_LATIN = dict(zip("АВЕКМНОРСТХУІҮ", "ABEKMHOPCTXYIY", strict=True))
# Where a digit may stand too, О and І may be 0 and 1.
_SURE = {k: v for k, v in _LATIN.items() if k not in "ОІ"}
_DIGIT = dict(zip("OoОоIlІіЗзб", "00001111336", strict=True))
_ZED = {"2": "Z", "7": "Z"}  # the second letter of a country: K2 and K7 are KZ
_UPPER = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_DIGITS = frozenset("0123456789")

_TWINS = "".join(_LATIN)
_HEAD = re.compile(rf"(?<![^\W_])[A-Z{_TWINS}][A-Z27{_TWINS}]")
_WORD = re.compile(r"[^\W_]+")
_LABELS = {
    "bic": ["БИК", "БСК", "BIC", "SWIFT"],
    "kz": ["БИН", "ИИН", "БСН", "ЖСН", "BIN", "IIN"],
    "inn": ["ИНН", "INN"],
}


def _fold(text: str) -> str:
    return "".join(_LATIN.get(c, c) for c in text)


_LABEL = re.compile(
    rf"(?<![^\W_])({'|'.join(_fold(x) for xs in _LABELS.values() for x in xs)})(?![^\W_])",
    re.IGNORECASE,
)
_KIND = {_fold(x).upper(): kind for kind, xs in _LABELS.items() for x in xs}


def fix(text: str) -> tuple[str, int]:
    """The text with every broken id put right, and how many were."""
    text, ibans = _ibans(text)
    text, labeled = _labeled(text)
    return text, ibans + labeled


def _put(chars: str | list[str], kinds: str, either: dict[str, str] = _LATIN) -> str | None:
    """chars rewritten for kinds (a letter, z the second letter of a country, n a digit,
    c either), or None if one of them cannot stand where it is."""
    out = []
    for c, kind in zip(chars, kinds, strict=True):
        if kind == "n":
            c = _DIGIT.get(c, c)
            ok = c in _DIGITS
        elif kind in "az":
            c = _ZED.get(c, c) if kind == "z" else c
            c = _LATIN.get(c, c)
            ok = c in _UPPER
        else:
            c = either.get(c, c)
            ok = c in _UPPER or c in _DIGITS
        if not ok:
            return None
        out.append(c)
    return "".join(out)


def _walk(text: str, start: int, n: int) -> list[int] | None:
    """Where n characters of one token are, from start: letters and digits, at most one
    space between them, and the token ends there."""
    at: list[int] = []
    i = start
    while len(at) < n:
        if at and i < len(text) and text[i] == " ":
            i += 1
        if i >= len(text) or not text[i].isalnum():
            return None
        at.append(i)
        i += 1
    if i < len(text) and text[i].isalnum():
        return None
    return at


def _iban(text: str, start: int) -> tuple[list[int], str] | None:
    """The places and the value of a valid IBAN that starts at start, or None."""
    country = _put(text[start : start + 2], "az")
    if country not in IBAN:
        return None
    kinds = "aznn" + IBAN[country]
    at = _walk(text, start, len(kinds))
    if at is None:
        return None
    iban = _put([text[i] for i in at], kinds)
    if iban is None or int("".join(str(int(c, 36)) for c in iban[4:] + iban[:4])) % 97 != 1:
        return None
    return at, iban


def _ibans(text: str) -> tuple[str, int]:
    chars, count, pos = list(text), 0, 0
    while m := _HEAD.search(text, pos):
        found = _iban(text, m.start())
        if found is None:
            pos = m.start() + 1
            continue
        at, iban = found
        if any(chars[i] != c for i, c in zip(at, iban, strict=True)):
            for i, c in zip(at, iban, strict=True):
                chars[i] = c
            count += 1
        pos = at[-1] + 1
    return "".join(chars), count


def _labeled(text: str) -> tuple[str, int]:
    chars, count, done = list(text), 0, 0
    for m in _LABEL.finditer(_fold(text)):
        if m.start() < done:
            continue
        kind = _KIND[m.group(1).upper()]
        end = text.find("\n", m.end())
        for w in _WORD.finditer(text, m.end(), len(text) if end < 0 else end):
            word = w.group()
            if not _may_be(kind, word):
                continue
            right = _check(kind, word)
            if right is not None:
                if right != word:
                    chars[w.start() : w.end()] = right
                    count += 1
                done = w.end()
            break
    return "".join(chars), count


def _may_be(kind: str, word: str) -> bool:
    """Whether word is what a label of kind is followed by, broken or not; other words
    are passed over."""
    if kind == "bic":
        return all(c in _UPPER or c in _DIGITS or c in _LATIN for c in word) and any(
            c.isascii() for c in word
        )
    return all(c in _DIGITS or c in _DIGIT for c in word) and any(c in _DIGITS for c in word)


def _check(kind: str, word: str) -> str | None:
    """The word put right, or None if no rewrite makes it a valid id of kind."""
    if kind == "bic":
        if len(word) not in (8, 11):
            return None
        bic = _put(word, "aaaaaz" + "c" * (len(word) - 6), either=_SURE)
        return bic if bic and bic[4:6] in COUNTRIES else None
    digits = _put(word, "n" * len(word))
    if digits is None:
        return None
    ok = _kz(digits) if kind == "kz" else _inn(digits)
    return digits if ok else None


def _kz(d: str) -> bool:
    """A Kazakh BIN (YYMM, 4-6 for the kind of body, 0-3 for its unit) or IIN (YYMMDD,
    then 0-6 for the century and sex), with its check digit."""
    if len(d) != 12 or not "01" <= d[2:4] <= "12":
        return False
    if d[4] in "456":
        if d[5] not in "0123":
            return False
    elif not ("01" <= d[4:6] <= "31" and d[6] in "0123456"):
        return False
    digits = [int(c) for c in d]
    s = sum(x * w for x, w in zip(digits, range(1, 12), strict=False)) % 11
    if s == 10:
        second = (3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2)
        s = sum(x * w for x, w in zip(digits, second, strict=False)) % 11
    return s != 10 and s == digits[11]


def _inn(d: str) -> bool:
    """A Russian INN: 10 digits with one check digit, or 12 with two."""

    def check(weights: tuple[int, ...]) -> str:
        return str(sum(int(x) * w for x, w in zip(d, weights, strict=False)) % 11 % 10)

    if len(d) == 10:
        return d[9] == check((2, 4, 10, 3, 5, 9, 4, 6, 8))
    if len(d) == 12:
        return d[10] == check((7, 2, 4, 10, 3, 5, 9, 4, 6, 8)) and d[11] == check(
            (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
        )
    return False
