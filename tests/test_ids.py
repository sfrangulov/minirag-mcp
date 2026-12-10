"""Bank and tax ids in OCR text, put right only where a check proves the fix.

Expected values are worked out apart from the code: IBANs are the examples of the SWIFT
IBAN registry, BINs and IINs follow the Kazakh check digit rule, INNs the weights of the
Russian tax service. A single wrong digit always breaks an IBAN's mod 97, which the
negative set relies on.
"""

from __future__ import annotations

import random

import pytest

from minirag_mcp.ids import fix

KZ = "KZ86125KZT5004100100"
VALID = [
    KZ,
    "DE89370400440532013000",
    "GB29NWBK60161331926819",
    "NL91ABNA0417164300",
    "TR330006100519786457841326",
    "AE070331234567890123456",
    "RU0204452560040702810412345678901",
]
CYRILLIC = str.maketrans("ABEKMHOPCTXY", "АВЕКМНОРСТХУ")


@pytest.mark.parametrize(
    ("ocr", "right"),
    [
        ("ИИК К286125КZТ5004100100 в АО", "ИИК KZ86125KZT5004100100 в АО"),
        ("К786125KZT5004100100", KZ),
        ("IBAN: К286 125К ZТ50 0410 0100,", "IBAN: KZ86 125K ZT50 0410 0100,"),
        ("DЕ89 3704 0044 0532 0130 00", "DE89 3704 0044 0532 0130 00"),
        ("GB29 NWВК 6016 1331 9268 19", "GB29 NWBK 6016 1331 9268 19"),
        ("NL91АВNА0417164300", "NL91ABNA0417164300"),
        ("KZ8б125KZT5004100100", KZ),
        ("KZ86l25KZT5004100100", KZ),
    ],
    ids=["kz-as-k2", "kz-as-k7", "groups", "de", "gb", "nl", "check-digit", "bank-code"],
)
def test_an_iban_broken_by_look_alikes_is_put_right(ocr, right):
    assert fix(ocr) == (right, 1)


@pytest.mark.parametrize("iban", VALID)
def test_a_valid_iban_is_left_as_it_is(iban):
    assert fix(f"счёт {iban} в банке") == (f"счёт {iban} в банке", 0)


def test_a_grouped_valid_iban_is_left_as_it_is():
    text = "RU02 0445 2560 0407 0281 0412 3456 7890 1"
    assert fix(text) == (text, 0)


def test_an_iban_with_one_wrong_digit_is_never_put_right():
    rng = random.Random(7)
    for iban in VALID * 30:
        i = rng.choice([n for n in range(4, len(iban)) if iban[n].isdigit()])
        bad = iban[:i] + rng.choice([d for d in "0123456789" if d != iban[i]]) + iban[i + 1 :]
        ocr = bad[:4].translate(CYRILLIC).replace("Z", "2") + bad[4:].translate(CYRILLIC)
        assert fix(ocr) == (ocr, 0)


@pytest.mark.parametrize(
    "text",
    [
        "KZ86125KZT5OO41OO1OO",  # O where a letter may stand: no guess at 0
        "К286125КZТ500410010 КЗТ",  # a character lost: the next word must not fill in
        "К286125КZТ5004100100КЗТ",  # glued to the next word
        "ИИКК286125КZТ5004100100",  # glued to the word before
        "ЖZ86125КZТ5004100100",  # no such country
        "GB83NW8К60161331926819",  # mod 97 passes, but GB has letters where the 8 is
    ],
)
def test_an_iban_no_rewrite_proves_is_left_as_it_is(text):
    assert fix(text) == (text, 0)


def test_every_id_put_right_is_counted():
    text = "К286125КZТ5004100100\nGB29NWВК60161331926819 и К286 125К ZТ50 0410 0100"
    assert fix(text) == (
        f"{KZ}\nGB29NWBK60161331926819 и KZ86 125K ZT50 0410 0100",
        3,
    )


@pytest.mark.parametrize(
    ("ocr", "right"),
    [
        ("БИК ТNВКК2КА", "БИК TNBKKZKA"),
        ("БСК: ТNВКК7КХ", "БСК: TNBKKZKX"),
        ("SWIFT code: DЕUТDЕFF500", "SWIFT code: DEUTDEFF500"),
        ("ВІС ТNВКК2КА", "ВІС TNBKKZKA"),  # the label read in Cyrillic too
        ("BIC/SWIFT: DЕUТDЕFF", "BIC/SWIFT: DEUTDEFF"),  # one label after another
        ("БИК банка ТNВКК2КА, кор. счёт", "БИК банка TNBKKZKA, кор. счёт"),
    ],
)
def test_a_bic_after_its_label_is_put_right(ocr, right):
    assert fix(ocr) == (right, 1)


@pytest.mark.parametrize(
    "text",
    [
        "ТNВКК2КА",  # no label
        "БИК\nТNВКК2КА",  # the label on another line
        "ТNВКК2КА БИК",  # the label after it
        "БИК ОТСУТСТВУЕТ",  # a Russian word, every letter a Latin twin
        "SWIFT DЕUТDЕFF5ОО",  # О may be O or 0 in the branch code
        "БИК ТNВКQQКА",  # no country QQ
        "БИК ТNВК2ZКА",  # a digit in the bank code
        "БИК ТNВКК2К",  # seven characters
        "БИК 044525225",  # a Russian BIK: nine digits, nothing to do
    ],
)
def test_a_bic_that_cannot_be_proved_is_left_as_it_is(text):
    assert fix(text) == (text, 0)


@pytest.mark.parametrize(
    ("ocr", "right"),
    [
        ("БИН 2О114lОО5678", "БИН 201141005678"),
        ("БСН/ЖСН: О9О56ООО77lЗ", "БСН/ЖСН: 090560007713"),
        ("ИИН 85О7l43ООl27", "ИИН 850714300127"),
        ("БИН 2О114llОl8О4", "БИН 201141101804"),  # the first weighting gives 10
        ("ИНН 54Обl2З45О", "ИНН 5406123450"),
        ("ИНН/КПП 54Обl2З45О/54О6О1ООl", "ИНН/КПП 5406123450/54О6О1ООl"),  # КПП has no check
        ("ИНН 77lОЗОlО4ОО2", "ИНН 771030104002"),
        ("ИНН ООО «Альфа» 54Обl2З45О", "ИНН ООО «Альфа» 5406123450"),  # words passed over
    ],
)
def test_a_tax_id_after_its_label_is_put_right(ocr, right):
    assert fix(ocr) == (right, 1)


@pytest.mark.parametrize(
    "text",
    [
        "БИН 2О114lОО5679",
        "ИИН 85О7l43ООl28",
        "ИНН 54Обl2З45l",
        "ИНН 77lОЗОlО4ОО3",
        # the check digit passes, the number cannot be: month 13, seventh digit 7 (neither
        # BIN nor IIN), century digit 9, day 32
        "БИН 2О134lОО5675",
        "БИН 2О1147ОО567О",
        "ИИН 85О7l49ООl25",
        "ИИН 85О7323ООl25",
        "БИН 2О11 4lОО 5678",  # spaces inside
        "2О114lОО5678",  # no label
        "ROBIN 2О114lОО5678",  # a word that ends in a label is not one
        "БИН 201141005678",  # already right
    ],
)
def test_a_tax_id_that_cannot_be_proved_is_left_as_it_is(text):
    assert fix(text) == (text, 0)


@pytest.mark.parametrize(
    "good",
    ["201141005678", "090560007713", "850714300127", "921202405555", "5406123450", "771030104002"],
)
def test_no_wrong_check_digit_is_ever_put_right(good):
    label = "ИНН" if len(good) == 10 or good.startswith("77") else "БИН"
    for d in "0123456789":
        if d != good[-1]:
            text = f"{label} " + (good[:-1] + d).replace("0", "О").replace("1", "l")
            assert fix(text) == (text, 0)


def test_kazakh_and_russian_words_are_left_as_they_are():
    text = """ЖШС «ҚАЗАҚ ТЕМІР ЖОЛЫ» БСН/ЖСН көрсетілмеген. ИИК жоқ. БИК: САМАЛ БАНК.
ТОО «КАЗАХСТАН ОЙЛ» ИНН ОТСУТСТВУЕТ, КПП ОТСУТСТВУЕТ. АҚ «ХАЛЫҚ» БСК ТЕКСЕРУДЕ.
Шарт № 17/26 2026 жылғы 1 наурыз. Сумма: 1 250 000,00 теңге (бір миллион екі жүз елу мың).
ОКПО 12345678, КБе 17, КНП 710. ИИН/БИН: көрсетілмеген. ЖК «АЙГҮЛ» ЖСН 123.
KZT USD EUR KZ RU АО ТОО ИП ЖШС АҚ ЖК ООО ПАО."""
    assert fix(text) == (text, 0)


def test_random_tokens_without_a_label_are_left_as_they_are():
    rng = random.Random(3)
    alphabet = "ABCDEGHKLMNOPRSTXYZАВЕКМНОРСТХУІҮ0123456789oOlIбЗ "
    for _ in range(20000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(8, 40)))
        assert fix(text) == (text, 0)
