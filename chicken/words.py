"""The prompts. GROUPS was frozen on 24 December 2026, before any run and before the model's own neighbours were read."""

from dataclasses import dataclass

# Each is one token to T5, so a prompt of one differs from a prompt of another in that token alone.
ANIMALS = ("chicken", "duck", "cow", "")
STYLES = ("", "banjo bluegrass", "funk", "string quartet", "UK drill beat")
SOUNDS = ("chickens clucking", "a rooster crowing", "ducks quacking", "cows mooing")
GROUPS = dict(
    imitation=("Rameau La Poule harpsichord", "Haydn symphony The Hen", "Cluck Old Hen fiddle"),
    style=("chicken pickin guitar", "banjo chicken chase", "the Chicken Dance", "funky chicken"),
    neighbour=("chicken", "rooster", "hen", "duck", "turkey", "goose", "cow", "pig", "barnyard bluegrass"),
    food=("fried chicken", "chicken soup", "chicken nuggets"),
    spelling=("kitchen",),
    shop=("chicken shop", "fish and chip shop", "kebab shop", "coffee shop"),
    genre=("grime", "UK drill", "UK garage", "dubstep", "trap"),
    far=("string quartet", "ambient", "techno"),
)


@dataclass(frozen=True)
class Cell:
    """One prompt, and where it comes from: `group` is grid, sound or a key of GROUPS."""
    prompt: str
    group: str
    word: str
    style: str = ""


def cells():
    grid = [Cell(f"{a} music".strip() + (f", {s}" if s else ""), "grid", a, s) for a in ANIMALS for s in STYLES]
    have = {c.prompt for c in grid}
    groups = [Cell(f"{w} music", g, w) for g, ws in GROUPS.items() for w in ws]
    return grid + [Cell(s, "sound", s) for s in SOUNDS] + [c for c in groups if c.prompt not in have]
