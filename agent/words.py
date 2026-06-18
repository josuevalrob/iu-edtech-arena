"""A small, everyday-survival German word bank for adult migrants.

Curated for Amara's world: food, the home, the city, documents — the nouns you
hit in week one of living in Germany, not textbook abstractions. Each entry is
(word, gender, english). Drawn from the derDieDas dataset; deliberately small —
the agent reasons over these, it doesn't need thousands.

A real deployment would load tens of thousands of nouns from a DB; the agent
loop is identical. Keeping ~40 here keeps the demo legible.
"""
from __future__ import annotations

# (word, gender 'm'/'f'/'n', english)
WORDS: list[tuple[str, str, str]] = [
    # Food & kitchen — week-one survival
    ("Brot", "n", "bread"),
    ("Butter", "f", "butter"),
    ("Milch", "f", "milk"),
    ("Wasser", "n", "water"),
    ("Apfel", "m", "apple"),
    ("Kartoffel", "f", "potato"),
    ("Suppe", "f", "soup"),
    ("Löffel", "m", "spoon"),
    ("Gabel", "f", "fork"),
    ("Messer", "n", "knife"),
    ("Tasse", "f", "cup"),
    ("Würstchen", "n", "small sausage"),  # -chen trap: das, not die
    # Home
    ("Wohnung", "f", "flat"),          # -ung rule
    ("Zimmer", "n", "room"),
    ("Tür", "f", "door"),
    ("Fenster", "n", "window"),
    ("Tisch", "m", "table"),
    ("Stuhl", "m", "chair"),
    ("Bett", "n", "bed"),
    ("Lampe", "f", "lamp"),            # -e heuristic
    ("Schlüssel", "m", "key"),
    # City & getting around
    ("Straße", "f", "street"),
    ("Bahnhof", "m", "train station"),
    ("Zug", "m", "train"),
    ("Bus", "m", "bus"),
    ("Stadt", "f", "city"),
    ("Markt", "m", "market"),
    ("Geld", "n", "money"),
    ("Arbeit", "f", "work"),
    # Bureaucracy — the migrant's daily wall
    ("Termin", "m", "appointment"),
    ("Amt", "n", "government office"),
    ("Antrag", "m", "application"),
    ("Ausweis", "m", "ID card"),
    ("Dokument", "n", "document"),     # -ment rule
    ("Anmeldung", "f", "registration"),  # -ung rule
    ("Versicherung", "f", "insurance"),  # -ung rule
    ("Universität", "f", "university"),  # -tät rule
    # The famous trap
    ("Mädchen", "n", "girl"),          # das, despite meaning — -chen wins
    ("Junge", "m", "boy"),
    ("Familie", "f", "family"),        # -ie rule
]
