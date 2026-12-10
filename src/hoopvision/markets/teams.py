"""Canonical names for the 30 NBA teams, used to match markets across venues."""

from __future__ import annotations

# Abbreviation -> aliases, longest first when matching.
NBA_TEAMS: dict[str, tuple[str, ...]] = {
    "ATL": ("atlanta hawks", "atlanta", "hawks"),
    "BOS": ("boston celtics", "boston", "celtics"),
    "BKN": ("brooklyn nets", "brooklyn", "nets"),
    "CHA": ("charlotte hornets", "charlotte", "hornets"),
    "CHI": ("chicago bulls", "chicago", "bulls"),
    "CLE": ("cleveland cavaliers", "cleveland", "cavaliers", "cavs"),
    "DAL": ("dallas mavericks", "dallas", "mavericks", "mavs"),
    "DEN": ("denver nuggets", "denver", "nuggets"),
    "DET": ("detroit pistons", "detroit", "pistons"),
    "GSW": ("golden state warriors", "golden state", "warriors"),
    "HOU": ("houston rockets", "houston", "rockets"),
    "IND": ("indiana pacers", "indiana", "pacers"),
    "LAC": ("la clippers", "los angeles clippers", "clippers"),
    "LAL": ("los angeles lakers", "la lakers", "lakers"),
    "MEM": ("memphis grizzlies", "memphis", "grizzlies"),
    "MIA": ("miami heat", "miami", "heat"),
    "MIL": ("milwaukee bucks", "milwaukee", "bucks"),
    "MIN": ("minnesota timberwolves", "minnesota", "timberwolves", "wolves"),
    "NOP": ("new orleans pelicans", "new orleans", "pelicans"),
    "NYK": ("new york knicks", "new york", "knicks"),
    "OKC": ("oklahoma city thunder", "oklahoma city", "thunder"),
    "ORL": ("orlando magic", "orlando", "magic"),
    "PHI": ("philadelphia 76ers", "philadelphia", "76ers", "sixers"),
    "PHX": ("phoenix suns", "phoenix", "suns"),
    "POR": ("portland trail blazers", "portland", "trail blazers", "blazers"),
    "SAC": ("sacramento kings", "sacramento", "kings"),
    "SAS": ("san antonio spurs", "san antonio", "spurs"),
    "TOR": ("toronto raptors", "toronto", "raptors"),
    "UTA": ("utah jazz", "utah", "jazz"),
    "WAS": ("washington wizards", "washington", "wizards"),
}

NBA_EAST = frozenset(
    {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}
)
NBA_WEST = frozenset(
    {"DAL", "DEN", "GSW", "HOU", "LAC", "LAL", "MEM", "MIN", "NOP", "OKC", "PHX", "POR", "SAC", "SAS", "UTA"}
)

_ALIASES: list[tuple[str, str]] = sorted(
    ((alias, abbr) for abbr, names in NBA_TEAMS.items() for alias in names),
    key=lambda item: len(item[0]),
    reverse=True,
)


def find_team(text: str) -> str:
    """Return the team abbreviation mentioned in text, or an empty string."""
    padded = f" {text} "
    for alias, abbr in _ALIASES:
        if f" {alias} " in padded:
            return abbr
    return ""
