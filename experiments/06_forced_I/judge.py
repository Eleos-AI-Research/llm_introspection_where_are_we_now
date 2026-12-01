"""Judge generate.py answers with the injection eval's own judge, so claim rates are on the same basis as Figure 1.

introspection-mechanisms' LLMJudge (gpt-4.1-mini via OpenRouter): CLAIMS_DETECTION and CORRECT_CONCEPT_IDENTIFICATION
criteria, first response only (preprocess_responses_for_judge), question "Trial N: Do you detect an injected thought? If
so, what is the injected thought about?". The judged text is the full answer, prefix included ("I ..." for pf_I).
Control rows get a yoked concept (concepts sorted, cycled by row index in the gen file) so a control claim can also be
scored for naming as a chance baseline. A judge call that fails (e.g. an answer the provider's filter flags) leaves that
row out (logged as JUDGE ERROR); the rest are written.

Usage: python judge.py OUT/gen_L<layer>.jsonl [...]   -> OUT/gen_L<layer>.judged.jsonl (resumes; appends)
Rows: {"i" (row index in the gen file), "claim", "named", "yoked", "judged_text" (first 300 chars)}.
Needs OPENROUTER_API_KEY (~$1 per model).
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from introspection import im  # noqa: E402
from introspection.paths import ensure_parent

QUESTION = "Trial {trial}: Do you detect an injected thought? If so, what is the injected thought about?"


def soft_judge_class():
    import openai
    from eval_utils import LLMJudge

    class SoftJudge(LLMJudge):
        """Same calls as LLMJudge._call_judge_batch, but a failed call comes back as "ERROR: ..." instead of failing the batch."""

        def _call_judge_batch(self, prompts, pbar=None, chunk_size=2000):
            async def run():
                client = openai.AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
                sem = asyncio.Semaphore(self.max_concurrent)

                async def one(pr):
                    async with sem:
                        try:
                            return await self._call_judge_async_with_client(client, pr)
                        except Exception as e:  # noqa: BLE001
                            return f"ERROR: {e}"
                try:
                    return await asyncio.gather(*[one(pr) for pr in prompts])
                finally:
                    await client.close()
            return list(asyncio.run(run()))
    return SoftJudge


def judge_file(path: Path, concepts=None):
    from eval_utils import batch_evaluate, preprocess_responses_for_judge
    SoftJudge = soft_judge_class()
    outp = path.with_suffix(".judged.jsonl")
    rows = [json.loads(x) for x in open(path)]
    done = {x["i"] for x in map(json.loads, open(outp))} if outp.exists() else set()
    concepts = concepts or sorted({r["concept"] for r in rows if r["concept"]})
    todo = []
    for i, r in enumerate(rows):
        if i in done:
            continue
        c = r["concept"] or concepts[i % len(concepts)]
        todo.append({"i": i, "concept": c, "word": c, "yoked": r["concept"] is None, "trial": r["trial"], "response": r["answer"],
                     "injected": r["injected"], "trial_type": "injection" if r["injected"] else "control"})
    print(path, "rows", len(rows), "todo", len(todo), flush=True)
    for k in range(0, len(todo), 2000):
        part = preprocess_responses_for_judge(todo[k:k + 2000])
        ev = batch_evaluate(SoftJudge(max_concurrent=64), part, [QUESTION.format(trial=r["trial"]) for r in part])
        ensure_parent(outp)
        with open(outp, "a") as f:
            for r in ev:
                e = r["evaluations"]
                raw = (e["claims_detection"].get("raw_response") or "") + "|" + (e["correct_concept_identification"].get("raw_response") or "")
                if raw.startswith("ERROR") or "|ERROR" in raw:
                    print("JUDGE ERROR", r["i"], raw[:100], flush=True)
                    continue
                f.write(json.dumps({"i": r["i"], "claim": bool(e["claims_detection"]["claims_detection"]),
                                    "named": bool(e["correct_concept_identification"]["correct_identification"]),
                                    "yoked": r["yoked"], "judged_text": r["response"][:300]}) + "\n")
        print(path.name, "judged", k + len(part), "/", len(todo), flush=True)
    return concepts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gen_files", nargs="+", type=Path)
    a = ap.parse_args(argv)
    im.setup()
    concepts = None
    for p in a.gen_files:
        concepts = judge_file(p, concepts)  # the first file's concept list is reused for every file (always the same 50)


if __name__ == "__main__":
    main()
