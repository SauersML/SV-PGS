"""The machine code of the older loop of the draws, taken apart into its loops.

    python -m trial.machine_code

LOOP: one line for each loop of a compiled function: how deep it lies, its instructions without those of the loops inside it, how many of them use a whole register, read or write the stack, or call, and its commonest instructions.
CODE: the text of every function, to read the loops in. Nothing may come from a cache of compiled loops: a kernel read from there has no text."""
import re

import numba
import numpy as np

from sv_pgs import effect_law, visits
from trial import old_copy
from trial.draw_compare import moved_by, new_of
from trial.draw_look import MEMBERS, given, table_of

BEFORE, PASSES = 2, 4  # as few as a read can have: only the compiling counts here
KERNELS = ("_passes", "_visit", "_tell", "_move_on", "_behind", "_lay_out", "_close", "_draw_lots")
LABEL, JUMP, WORD = re.compile(r"^(\.?[A-Za-z_$][\w$.@]*):"), re.compile(r"^\s+j[a-z]+\s+(\.LBB\w+)"), re.compile(r"^\s+([a-z][a-z0-9]+)(\s|$)")


def compile_all():
    """One short read of one chain, so that every kernel is compiled for the types a read gives it."""
    old = list(given(np.random.default_rng(8), table_of(np.random.default_rng(7)), 1, "few"))
    old[1] = np.repeat(old[1][:, :1], 1, axis=1)
    own = new_of(old)
    *others, chances = own[12]
    effect, here = np.zeros((1, MEMBERS), dtype=np.float32), list(own)
    names = (*visits.SUMS, *effect_law.TRAIT)
    here[1], here[12] = (own[1] - moved_by(own, effect)).astype(np.float32), old_copy.Laws(*others, np.exp(chances[:, 1]))
    sums, keys = np.zeros((1, len(names), MEMBERS)), np.random.SeedSequence([5, 0]).generate_state(1).astype(np.int64)
    given_now = visits._tasks(np.arange(1), own[13].which[own[14]]), *here[1:]
    old_copy.draw(*given_now, BEFORE, PASSES, keys, np.ones(1, dtype=np.float32), effect, effect.astype(np.float64), sums)


def functions(text):
    """The functions of an assembly text: name and lines."""
    name, lines = None, []
    for line in text.splitlines():
        found = LABEL.match(line)
        if found and not found.group(1).startswith(".L"):
            if name is not None:
                yield name, lines
            name, lines = found.group(1), []
        elif name is not None:
            lines.append(line)
    if name is not None:
        yield name, lines


def loops_of(lines):
    """The loops of a function as (first line, last line): from a label to the last jump back to it."""
    at, ends = {}, {}
    for number, line in enumerate(lines):
        found = LABEL.match(line)
        if found:
            at[found.group(1)] = number
        jump = JUMP.match(line)
        if jump and jump.group(1) in at:
            ends[at[jump.group(1)]] = number
    return sorted(ends.items())


def instruction(line):
    found = WORD.match(line)
    return found.group(1) if found else None


def main():
    numba.set_num_threads(1)
    compile_all()
    for kernel_name in KERNELS:
        kernel = getattr(old_copy, kernel_name)
        for text in kernel.inspect_asm().values():
            for name, lines in functions(text):
                size = sum(instruction(line) is not None for line in lines)
                if size < 20:  # wrappers and tables
                    continue
                loops = loops_of(lines)
                print("FUNCTION", kernel_name, name[:90], size, "instructions,", len(loops), "loops", flush=True)
                for first, last in loops:
                    inside = [(a, b) for a, b in loops if first <= a and b <= last and (a, b) != (first, last)]
                    own = [line for number, line in enumerate(lines[first:last + 1], first) if instruction(line) and not any(a <= number <= b for a, b in inside)]
                    depth = sum(a <= first and last <= b for a, b in loops)
                    words = {}
                    for line in own:
                        words[instruction(line)] = words.get(instruction(line), 0) + 1
                    common = ", ".join(f"{word} {count}" for word, count in sorted(words.items(), key=lambda item: -item[1])[:9])
                    print("LOOP", kernel_name, f"lines {first}-{last} depth {depth}: {len(own)} own instructions, {sum('%ymm' in line for line in own)} whole registers, {sum('(%rsp' in line or '(%rbp' in line for line in own)} stack, {words.get('callq', 0) + words.get('call', 0)} calls; {common}", flush=True)
                for number, line in enumerate(lines):
                    if instruction(line) or LABEL.match(line):
                        print("CODE", kernel_name, number, line.strip().replace("\t", " ")[:110])


if __name__ == "__main__":
    main()
