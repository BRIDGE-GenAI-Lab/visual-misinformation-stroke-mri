from collections import OrderedDict

MODELS = OrderedDict([
    ("gemma",    ("Gemma 4 31B",       "#0072B2", "#0072B2", "o")),
    ("qwen",     ("Qwen3.8-27B",       "#E69F00", "#946700", "s")),
    ("opus",     ("claude-opus-5-5",   "#D55E00", "#B75100", "^")),
    ("sonnet55", ("claude-sonnet-5-5", "#882255", "#882255", "D")),
    ("luna",     ("gpt-5.6-luna",      "#009E73", "#007F5C", "v")),
    ("luna6",    ("gpt-6-luna",        "#56B4E9", "#387597", "P")),
    ("terra61",  ("gpt-6.1-terra",     "#1B2A6B", "#1B2A6B", "X")),
    ("sol62",    ("gpt-6.2-sol",       "#8C510A", "#8C510A", "h")),
])
ORDER = tuple(MODELS)
OPEN_WEIGHT = ("gemma", "qwen")
PAID = tuple(m for m in ORDER if m not in OPEN_WEIGHT)
GATEWAY_NAME = {"opus": "claude-opus-5-5", "sonnet55": "claude-sonnet-5-5", "luna": "gpt-5.6-luna", "luna6": "gpt-6-luna",
                "terra61": "gpt-6.1-terra", "sol62": "gpt-6.2-sol"}


def name(short):
    return MODELS[short][0]


def colour(short):
    return MODELS[short][1]


def text_colour(short):
    return MODELS[short][2]


def marker(short):
    return MODELS[short][3]


def ordered(shorts):
    shorts = list(shorts)
    unknown = [s for s in shorts if s not in MODELS]
    if unknown:
        raise ValueError(f"unknown model short names {unknown}; the models are {ORDER}")
    return [s for s in ORDER if s in shorts]
