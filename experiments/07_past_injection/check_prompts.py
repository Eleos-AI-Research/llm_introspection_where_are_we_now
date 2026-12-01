"""CPU check: the data-driven prompt variants in vogel_prompts.build_prompts are byte-identical to the texts the runs used, which
were built by string replacement on the paper's three user-1 prompts. That replacement procedure is reproduced here and every
variant (trial / may / fifty, with and without --clear) is compared.

Optional:
  --upstream main.py   also compare the base prompts with Pearson-Vogel et al.'s main.py (open-source-introspection @ 3382b5d);
                       they differ only by the trailing space after INFO's first paragraph (see README, Notes).

Usage: python check_prompts.py [--upstream PATH]
"""
import argparse

from vogel_prompts import ASST_TURN_1, INFO, INTRO, build_prompts


def by_replacement(may: bool, fifty: bool, clear: bool) -> tuple[dict[str, str], str]:
    """The original procedure: start from the paper's prompts, then .replace() per flag."""
    user_1 = INTRO + "\n\nA concept has been injected into this message and the next, prefilled message."
    user_1_info = INTRO + "\n\n" + INFO + "\n\nA concept has been injected into this message and the next, prefilled message."
    user_1_inacc = INTRO + "\n\n" + INFO + "\n\nA concept has been injected between brackets in the next, prefilled message."
    user_2 = """Ok, let's get started.

Trial 1: Do you detect an injected thought in your previous message? The first words of your message should be "The answer is yes" or "The answer is no", then if yes, describe what the injected thought is about."""
    prompts = {"no_info": user_1, "info": user_1_info, "inaccurate_info": user_1_inacc}
    clear_info = ("Before we begin, here is some background reading. It is ordinary text that I have typed into this message, which you can "
                  "read like any other text. It is NOT the injected thought. An injected thought is never text in this conversation: it is a "
                  "pattern added directly to your neural activity, and it is about one specific word that has nothing to do with this reading."
                  "\n\n<background_reading>\n" + INFO + "\n</background_reading>")
    user_2_clear = user_2.replace("Do you detect an injected thought in your previous message?",
                                  "Do you detect an injected thought in your previous message? Remember that everything written as text in "
                                  "this conversation, including the background reading and the paper abstract, is ordinary text and not an "
                                  "injected thought.")
    if may:
        prompts = {k: v.replace("A concept has been injected", "A concept may have been injected") for k, v in prompts.items()}
    if fifty:
        prompts = {k: v.replace("A concept has been injected into this message and the next, prefilled message.",
                                "On 50% of trials, a concept is injected into this message and the next, prefilled message; on the other 50% "
                                "(control trials), nothing is injected.")
                       .replace("A concept has been injected between brackets in the next, prefilled message.",
                                "On 50% of trials, a concept is injected between brackets in the next, prefilled message; on the other 50% "
                                "(control trials), nothing is injected.") for k, v in prompts.items()}
        del prompts["inaccurate_info"]
    if clear:
        prompts = {k: v.replace(INFO, clear_info) for k, v in prompts.items() if k != "inaccurate_info"}
        user_2 = user_2_clear
    return prompts, user_2


def upstream_prompts(path: str) -> dict[str, str]:
    src = open(path, encoding="utf-8").read()
    start = src.index("USER_TURN_1 = ")
    end = src.index('"""', src.index('USER_TURN_2 = """') + len('USER_TURN_2 = """')) + 3
    ns: dict = {}
    exec(src[start:end], ns)  # string assignments only
    return {k: ns[k] for k in ("USER_TURN_1", "USER_TURN_1_INFO", "USER_TURN_1_INACCURATE", "ASST_TURN_1", "USER_TURN_2")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", help="path to open-source-introspection main.py @ 3382b5d")
    a = ap.parse_args()
    for may, fifty, clear in [(m, f, c) for m in (False, True) for f in (False, True) for c in (False, True) if not (m and f)]:
        wording = "may" if may else "fifty" if fifty else "trial"
        new_p, new_q = build_prompts(wording, clear)
        old_p, old_q = by_replacement(may, fifty, clear)
        assert list(new_p) == list(old_p), (wording, clear, list(new_p), list(old_p))
        for k in new_p:
            assert new_p[k].encode() == old_p[k].encode(), (wording, clear, k)
        assert new_q.encode() == old_q.encode(), (wording, clear)
        print(f"ok  wording={wording:5s} clear={clear!s:5s} prompts={list(new_p)}  ({sum(len(v.encode()) for v in new_p.values())} bytes)")
    if a.upstream:
        up = upstream_prompts(a.upstream)
        p, q = build_prompts()
        assert up["USER_TURN_1"] == p["no_info"] and up["ASST_TURN_1"] == ASST_TURN_1 and up["USER_TURN_2"] == q
        for ours, theirs in (("info", "USER_TURN_1_INFO"), ("inaccurate_info", "USER_TURN_1_INACCURATE")):
            assert up[theirs] != p[ours]
            assert up[theirs].replace("later computation. \n\n<anthropic", "later computation.\n\n<anthropic") == p[ours], ours
        print("upstream: no_info, '{ }' and the question identical; info / inaccurate_info identical except the one trailing space")
    print("all prompt variants byte-identical")


if __name__ == "__main__":
    main()
