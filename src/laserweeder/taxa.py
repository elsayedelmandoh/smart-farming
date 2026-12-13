"""Taxon selection for the pest / non-target dataset.

Everything here is a public iNaturalist taxon id, so the dataset can be
re-pulled by anyone with the manifest that ``fetch.py`` writes.
"""

# group -> (display name, iNaturalist taxon id, role)
PESTS = {
    "aphid": ("Aphididae (aphids)", 52381),
    "whitefly": ("Aleyrodidae (whiteflies)", 154784),
    "spider_mite": ("Tetranychidae (spider mites)", 128552),
    "bollworm": ("Helicoverpa armigera (cotton bollworm)", 83806),
}

NON_TARGET = {
    "honey_bee": ("Apis mellifera (honey bee)", 47219),
    "ladybird": ("Coccinellidae (ladybirds, aphid predators)", 48486),
    "lacewing": ("Chrysopidae (lacewings, aphid predators)", 52425),
    "hoverfly": ("Syrphidae (hoverflies, pollinators)", 49995),
}

# Leaf / crop backgrounds, used only to build the synthetic field composites.
BACKGROUNDS = {
    "cotton": ("Gossypium hirsutum (cotton)", 77299),
    "tomato": ("Solanum lycopersicum (tomato)", 51737),
    "cucumber": ("Cucumis sativus (cucumber)", 54919),
}

ROLE = {}
for _k in PESTS:
    ROLE[_k] = "pest"
for _k in NON_TARGET:
    ROLE[_k] = "non_target"
# negative class: leaf and soil with no insect in the crop
ROLE["background"] = "none"

ALL_CLASSES = list(PESTS) + list(NON_TARGET) + ["background"]
