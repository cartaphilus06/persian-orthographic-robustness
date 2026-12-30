def persian_yeh_to_arabic_yeh(text: str) -> str:
    return text.replace("\u06cc", "\u064a")


def persian_kaf_to_arabic_kaf(text: str) -> str:
    return text.replace("\u06a9", "\u0643")


def zwnj_to_space(text: str) -> str:
    return text.replace("\u200c", " ")


TRANSFORMATIONS = {
    "arabic_yeh": persian_yeh_to_arabic_yeh,
    "arabic_kaf": persian_kaf_to_arabic_kaf,
    "zwnj_to_space": zwnj_to_space,
}
# Metrics use row zero as the baseline.
VARIANTS = ("original", *TRANSFORMATIONS)


def generate_query_variants(query: str) -> dict[str, str]:
    return {
        "original": query,
        **{name: transform(query) for name, transform in TRANSFORMATIONS.items()},
    }


def normalize_characters(text: str) -> str:
    return text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")


def normalize_characters_and_spacing(text: str) -> str:
    return normalize_characters(text).replace("\u200c", " ")
