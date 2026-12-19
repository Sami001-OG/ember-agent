"""Bundled model identifiers. Credentials always come from the user."""

NIM_LIGHTNING = "nvidia/nemotron-3.5-lightning-30b-a3b"
NIM_ULTRA = "nvidia/nemotron-3-ultra-550b-a55b"
OPENCODE_1214_FREE = "deepseek-v4.1-flash-free"
DEFAULT_MODEL = f"nim/{NIM_LIGHTNING}"
BUNDLED_MODELS = {
    "nim": (NIM_LIGHTNING, NIM_ULTRA),
    "opencode-zen": (OPENCODE_1214_FREE,),
}
