MODEL_DIR_MAP = {"flux": "FLUX_2_KLEIN", "sdxl": "SDXL_TURBO", "zimage": "Z_IMAGE_TURBO"}
SPLITS = ["TRAIN", "VAL", "TEST"]
ATTRIBUTES = {
    "gender": {"folder": "GROUND_TRUTH_DISTRIBUTIONS_GENDER", "classes": ["Male", "Female"]},
    "race": {"folder": "GROUND_TRUTH_DISTRIBUTIONS_RACE",
             "classes": ["White", "Black", "Asian", "Indian", "Middle Eastern", "Latino/Hispanic"]},
}
ATTRIBUTE_BY_NUM_CLASSES = {len(v["classes"]): name for name, v in ATTRIBUTES.items()}  # {2: "gender", 6: "race"}


def safe_name(class_name: str) -> str:
    """Column-name form of a class: 'Latino/Hispanic' -> 'Latino_Hispanic'."""
    return class_name.replace(" ", "_").replace("/", "_")
