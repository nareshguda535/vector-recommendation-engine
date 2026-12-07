"""Sample product catalog, generated in code (deterministic).

Each item has a category, tags and a text description built from them, which
is what gets embedded. Users are defined by liked item ids; a held-out slice
of each user's likes (5 items) is the relevance ground truth for
precision@k, so a perfect recommender can reach precision@5 = 1.0.
"""
from __future__ import annotations

CATEGORIES = {
    "audio": ["wireless headphones", "bluetooth speaker", "soundbar", "earbuds",
              "studio microphone", "vinyl turntable", "noise cancelling headphones",
              "portable radio", "audio amplifier", "dj controller"],
    "fitness": ["yoga mat", "dumbbell set", "resistance bands", "fitness tracker",
                "foam roller", "kettlebell", "pull up bar", "massage gun",
                "weight bench", "jump rope"],
    "kitchen": ["air fryer", "espresso maker", "cast iron skillet", "knife set",
                "blender", "stand mixer", "rice cooker", "food processor",
                "dutch oven", "coffee grinder"],
    "outdoors": ["camping tent", "hiking backpack", "insulated bottle", "trekking poles",
                 "sleeping bag", "camp stove", "headlamp", "hammock",
                 "trail shoes", "water filter"],
    "office": ["standing desk", "ergonomic chair", "mechanical keyboard", "desk monitor arm",
               "laptop dock", "desk lamp", "webcam", "monitor light bar",
               "cable organizer", "footrest"],
}

TAG_WORDS = {
    "audio": "music sound listening bass noise cancelling portable audio",
    "fitness": "workout exercise training strength cardio home gym health",
    "kitchen": "cooking baking food chef home kitchen meal prep",
    "outdoors": "camping hiking trail nature adventure waterproof durable outdoor",
    "office": "work desk productivity ergonomic home office computer setup",
}


def build_catalog() -> list[dict]:
    items = []
    item_id = 0
    for category, names in CATEGORIES.items():
        for name in names:
            items.append(
                {
                    "id": item_id,
                    "name": name,
                    "category": category,
                    "tags": TAG_WORDS[category].split(),
                    "text": f"{name}. {TAG_WORDS[category]}. Category: {category}.",
                }
            )
            item_id += 1
    return items


# Users: 3 profile likes + 5 held-out likes per single-category user, all
# drawn from their category's 10 items (2 items per category stay spare).
def build_users(items: list[dict]) -> list[dict]:
    by_cat: dict[str, list[int]] = {}
    for it in items:
        by_cat.setdefault(it["category"], []).append(it["id"])

    def likes(cat: str, start: int, n: int) -> list[int]:
        ids = by_cat[cat]
        return [ids[(start + i) % len(ids)] for i in range(n)]

    users = []
    for user, cat in (
        ("u1_audio_fan", "audio"),
        ("u2_fitness_coach", "fitness"),
        ("u3_home_chef", "kitchen"),
        ("u4_trail_hiker", "outdoors"),
        ("u5_remote_worker", "office"),
    ):
        users.append({"user": user, "profile": likes(cat, 0, 3), "held_out": likes(cat, 3, 5)})
    # Mixed taste: audio + fitness
    users.append({
        "user": "u6_mixed",
        "profile": likes("audio", 0, 2) + likes("fitness", 0, 2),
        "held_out": likes("audio", 3, 3) + likes("fitness", 3, 2),
    })
    return users


if __name__ == "__main__":
    catalog = build_catalog()
    print(f"{len(catalog)} items across {len(CATEGORIES)} categories")
    for user in build_users(catalog):
        print(user)
