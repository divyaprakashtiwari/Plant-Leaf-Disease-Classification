"""Plain-language notes for each class the model knows.

Keys are the dataset folder names exactly as saved in results/class_names.json.
Value: (crop, condition, what it usually looks like).
"""

HEALTHY = "No spots, patches or curling that match any of the diseases the model knows."

CLASS_INFO = {
    "Pepper__bell___Bacterial_spot": (
        "Bell pepper", "Bacterial spot",
        "Small dark, water-soaked spots that turn brown. Badly hit leaves can drop early."),
    "Pepper__bell___healthy": ("Bell pepper", "Healthy", HEALTHY),
    "Potato___Early_blight": (
        "Potato", "Early blight",
        "Dark brown spots with rings inside them, like a target. Usually on older leaves first."),
    "Potato___Late_blight": (
        "Potato", "Late blight",
        "Large, dark, water-soaked patches that spread fast in cool, wet weather."),
    "Potato___healthy": ("Potato", "Healthy", HEALTHY),
    "Tomato_Bacterial_spot": (
        "Tomato", "Bacterial spot",
        "Small dark spots, sometimes with a yellow edge, that can run together."),
    "Tomato_Early_blight": (
        "Tomato", "Early blight",
        "Brown spots with rings inside them, usually starting on the older leaves."),
    "Tomato_Late_blight": (
        "Tomato", "Late blight",
        "Large, greasy-looking grey-green to brown patches."),
    "Tomato_Leaf_Mold": (
        "Tomato", "Leaf mold",
        "Pale yellow patches on top of the leaf and an olive-grey fuzz underneath."),
    "Tomato_Septoria_leaf_spot": (
        "Tomato", "Septoria leaf spot",
        "Many small round spots with grey centres and dark edges."),
    "Tomato_Spider_mites_Two_spotted_spider_mite": (
        "Tomato", "Spider mites",
        "Tiny pale speckles that make the leaf look dusty or bronzed, sometimes with fine webbing."),
    "Tomato__Target_Spot": (
        "Tomato", "Target spot",
        "Brown spots with rings inside them. Easy to mix up with early blight."),
    "Tomato__Tomato_YellowLeaf__Curl_Virus": (
        "Tomato", "Yellow leaf curl virus",
        "Leaves curl upward and turn yellow at the edges, and the plant stays small."),
    "Tomato__Tomato_mosaic_virus": (
        "Tomato", "Mosaic virus",
        "Patchy light and dark green mottling, sometimes with curled or narrow leaves."),
    "Tomato_healthy": ("Tomato", "Healthy", HEALTHY),
}