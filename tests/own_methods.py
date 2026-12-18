"""An experiment of ``benchmarks.run`` with methods and studies of its own, for ``test_run``: how well is a list of numbers known?"""
import os

COLUMNS, TABLES = ("apart",), {"parts": ("part", "found")}


def settings(text):
    return [text]


def study(setting, seed, _data):
    return [seed + 1.0, seed + 2.0]


def facts(numbers):
    return {"traits": len(numbers)}


def close(numbers, _keep, _threads):
    return [{"r2": 0.5, "apart": number, "parts": [{"part": part, "found": number * part} for part in (1, 2)]} for number in numbers]


def broken(_numbers, _keep, _threads):
    raise ArithmeticError("no number")


METHODS = {"gone": lambda *_: os.abort(), "close": close, "broken": broken}
