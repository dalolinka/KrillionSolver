import re
import unicodedata
from functools import lru_cache

from rapidfuzz.distance import DamerauLevenshtein

ALIASES = (
    (r"\b(?:mobile|cellular|cell) phone brand\b", "phone brand"),
    (r"\belement (?:which|that) is (?:a )?gas at room temperature\b", "element gaseous at room temperature"),
    (r"\bchemical (?=element gaseous at room temperature)", ""),
    (r"\b(?:the )?capital(?: city)? of (?:any|a|some) (?:country|nation)\b|\b(?:world|national) capital(?: city)?\b", "national capital"),
    (r"\b(?:starting|beginning|begins|start) with\b", "starts with"),
    (r"\b(?:ending|ends) (?:with|in)\b", "ends with"),
    (r"\b(?:whose name |that |which )(?=starts with|ends with)", ""),
    (r"\b(?:the )?letter (?=[a-z]\b)", ""),
    (r"\b(?:found|seen|present|you (?:would |might |could |can )?(?:find|see)) (at|in|on)\b", r"atplace \1"),
    (r"\b(?:what is |name |give |identify |list )?(?:something|an item|a thing|an object) (?:that (?:is |you )?|you'd )?", "thing "),
    (r"\b(?:film|films|movies)\b", "movie"),
    (r"\b(?:nations|nation|countries)\b", "country"),
    (r"\banimals\b", "animal"),
    (r"\b(?:colour|colours|colors)\b", "color"),
    (r"\bcities\b", "city"),
    (r"\b(?:a kind of|a type of|a variety of|an example of|one example of)\b", ""),
    (r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion)\b",
     lambda m: dict(one="1",two="2",three="3",four="4",five="5",six="6",seven="7",eight="8",nine="9",ten="10",
                    hundred="100",thousand="1000",million="1000000",billion="1000000000")[m[0]]),
)
ALIASES = tuple((re.compile(p), r) for p, r in ALIASES)

def clean_prompt(text):
    # Standalone UI glyph present in actual OCR history. Preserve letters, operators and numerals.
    return " ".join(re.sub(r"(?<!\S)[■□▪](?!\S)", " ", text).split())


@lru_cache(maxsize=8192)
def normalize(text):
    text = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    text = text.translate(str.maketrans({"’": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
    text = re.sub(r"[\"']", "", text).replace("isnt", "is not").replace("doesnt", "does not").replace("dont", "do not")
    # Old scans sometimes stored the article between words or after the sentence.
    text = re.sub(r"\.\s+a(?:\s+[i1])?\s*$", "", text)
    text = re.sub(r"\bstarts a with\b", "starts with", text)
    text = re.sub(r"\b(?:a that|that a) starts with\b", "that starts with", text)
    for pattern, replacement in ALIASES:
        text = pattern.sub(replacement, text)
    text = re.sub(r"^(?:(?:can you )?(?:name|give me|give|list|identify)|what is|whats|which is)\s+", "", text.strip())
    text = re.sub(r"^(?:which|what)\s+", "", text)
    text = re.sub(r"^(?:a|an|the)\s+", "", text)
    return " ".join(re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+|[+%<>/=()-]", text))


# Keep the literal scope of restrictions we cannot reliably interpret.
SCOPE = re.compile(r"\b(?:starts with|ends with|with|without|except|excluding|not|never|only|including|"
                   r"outside|inside|under|over|more|less|before|after|between|at least|at most|"
                   r"in|from|by|of|whose|that|which|where|than|using|played|native|called)\b|\(")
GEOGRAPHY = set(("africa african asia asian europe european america american americas antarctica ocean antarctic "
                 "australia australian oceania arctic north south west east northern southern eastern western "
                 "national world state province territory uk us usa england france french german japanese "
                 "canadian british equator caribbean pacific atlantic landlocked").split())
CATEGORIES = set(("desert dessert capital city country state animal mammal bird breed fish island sport game movie actor character "
                  "scientist chemical element color language singer song artist book food drink fruit vegetable "
                  "river mountain tool brand company team instrument planet moon cat dog tree plant car truck "
                  "restaurant kitchen hospital birthday comic author musician").split())
FILLER = set(("a an the name one some any that you could can would might may often usually commonly typically "
              "give me please find found encounter see seen thing something atplace at in of is are be "
              "examples example type kind what which think tell item items list people someone on").split())


@lru_cache(maxsize=8192)
def profile(question):
    q = normalize(question)
    words = frozenset(q.split())
    scope = SCOPE.search(q)
    return (tuple(re.findall(r"\d+(?:[.,]\d+)*|[+%<>/=()-]", q)), words & GEOGRAPHY,
            words & CATEGORIES, q[scope.start():] if scope else "", words - FILLER)


def compatible(question, candidate):
    if normalize(question) == normalize(candidate):
        return True
    a, b = profile(question), profile(candidate)
    if a[:4] != b[:4]:
        return False
    # A missing or substituted qualifier ("freshwater", "saltwater") changes validity.
    left, right = a[4] - b[4], b[4] - a[4]
    if not left and not right:
        return True
    return (len(left) == len(right) == 1 and min(len(next(iter(left))), len(next(iter(right)))) >= 6
            and DamerauLevenshtein.distance(next(iter(left)), next(iter(right))) == 1)


SUBSETS = {
    "national capital": r"(?:capital city in the americas|african capital city|capital city of (?:a european|an asian) country|national capital (?:starts with .+|south of the equator|that is not its countrys largest city))",
    "country": r"(?:landlocked country|island (?:nation|country)|country (?:starts with .+|ends with .+|in .+|without .+|with .+))",
    "animal": r"(?:farm animal|animal (?:starts with .+|without .+|with .+)|(?:1 - word )?animal whose name .+)",
    "chemical element": r"chemical element (?:starts with .+|that is a gas at room temperature)",
    "fruit": r"fruit starts with .+",
    "dessert": r"dessert thats made out of dough",
    "classical composer": r"famous classical composer",
    "prehistoric creature": r"(?:prehistoric mammal|dinosaur)",
    "video game": r"(?:battle royale video game \(.+\)|video game that (?:includes mario|has earned over .+))",
    "marvel character": r"(?:marvel superhero|protagonist of a marvel cinematic universe movie|villain from a marvel cinematic universe movie)",
    "superpower": r"superpower (?:superman has in the comics or movie|any superhero has in the mcu)",
    "thing yellow": r"yellow fruit or vegetable",
}


def is_subset(parent, candidate):
    pattern = SUBSETS.get(normalize(parent))
    return bool(pattern and re.fullmatch(pattern, normalize(candidate)))


def answer_allowed(question, answer):
    q = normalize(question)
    a = "".join(c for c in unicodedata.normalize("NFKD", answer.casefold().strip()) if not unicodedata.combining(c))
    if q == "element gaseous at room temperature" and a not in {
        "hydrogen","helium","nitrogen","oxygen","fluorine","neon","chlorine","argon","krypton","xenon","radon"
    }:
        return False
    for operator, check in (("starts with", a.startswith), ("ends with", a.endswith)):
        match = re.search(rf"\b{operator} (?:the word )?([a-z]+(?: or [a-z]+)*)(?= \(|$)", q)
        if match:
            choices = match[1].split(" or ")
            negated = bool(re.search(r"\b(?:not|never)\s*$", q[:match.start()]))
            if all(len(v) <= 4 for v in choices) and check(tuple(choices)) == negated:
                return False
    if "starts with a vowel" in q and not a.startswith(tuple("aeiou")):
        return False
    if "starts with 2 consonants" in q and not re.match(r"[b-df-hj-np-tv-z]{2}", a):
        return False
    forbidden = re.search(r"\b(?:without|does not (?:have|contain)) (?:an? |the )?([a-z])(?: in (?:its|the) name|$)", q)
    required = re.search(r"\b(?:with|has|containing) (?:an? |the )?([a-z]) in (?:its|the) name\b", q)
    if forbidden and forbidden[1] in a or required and required[1] not in a:
        return False
    letters = sum(c.isalpha() for c in a)
    second = re.search(r"second letter is ([a-z])\b", q)
    if second and a[1:2] != second[1]:
        return False
    both = re.search(r"with both an? ([a-z]) and an? ([a-z]) in its name", q)
    if both and not all(letter in a for letter in both.groups()):
        return False
    count = re.search(r"\b(\d+) (?:- )?letter (?:english )?name\b|\bname is (?:exactly )?(\d+) letters(?: long)?\b", q)
    if count and letters != int(count[1] or count[2]):
        return False
    bounds = re.search(r"\b(\d+) or (more|fewer) letters\b", q)
    if bounds and ((bounds[2] == "more" and letters < int(bounds[1])) or
                   (bounds[2] == "fewer" and letters > int(bounds[1]))):
        return False
    word_count = re.search(r"\b(\d+) (?:- )?word\b|\b(?:exactly|name has) (\d+) words\b", q)
    return not word_count or len(a.split()) == int(word_count[1] or word_count[2])
