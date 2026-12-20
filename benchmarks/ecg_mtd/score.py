"""Score responses with ECG-Agent's judge prompts."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from http.client import HTTPException
from itertools import combinations
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
from statistics import mean, pvariance, stdev, variance
from time import sleep
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from rich.console import Console
from rich.progress import track

from .config import parse_args, response_leads, save_settings
from .data import (append, iter_rows, load_cases, load_references,
                   reference_responses, response_text)
from .prompts import direct_prompt, faithfulness_prompt, quality_prompt, tool_prompt

console = Console(highlight=False)
MAX_ATTEMPTS = 3
MIN_JUDGES = 2
TASK_GROUPS = ("tool_response", "direct_response", "faithfulness", "dialogue")
METRIC_FIELDS = {
    "response": ("accuracy", "completeness"),
    "dialogue": ("naturalness", "cefr_adherence"),
    "faithfulness": ("faithfulness",),
}
FAILED_STATUS = {
    "response": "missing_response",
    "dialogue": "incomplete_dialogue",
}
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
PROVIDER_SORTS = ("price", "throughput", "latency")


def task_group(task):
    if task["metric"] == "response":
        return ("direct_response" if task["category"] == "direct_response"
                else "tool_response")
    return task["metric"]


def tasks(cases, responses, references):
    for case in cases:
        key = case["case_id"]
        questions = case["user_turns"]
        case_references = references.get(key, {})
        turns = {}
        for turn in responses.get(key, {}).get("turns", []):
            index = turn["turn"]
            if index in turns:
                raise ValueError(f"Duplicate response turn for ECG {key}: {index}")
            if index < 0 or index >= len(questions) or turn.get("query") != questions[index]:
                raise ValueError(f"Response question differs for ECG {key}, turn {index}")
            if turn.get("status") == "ok":
                turn = {**turn, "response": response_text(turn["response"])}
            turns[index] = turn
        expected = {entry["turn"]: entry["category"]
                    for entry in reference_responses(case["reference_dialogue"])}
        for index, query in enumerate(questions):
            reference = case_references.get(query)
            if reference is None and index not in expected:
                continue
            category = reference["category"] if reference else expected[index]
            turn = turns.get(index, {})
            task = {"id": f"{key}:response:{index}", "case_id": key, "metric": "response",
                    "turn": index, "category": category}
            if reference is None:
                yield {**task, "status": "missing_reference", "query": query}
                continue
            if turn.get("status") != "ok":
                yield {**task, "status": "missing_response"}
                continue
            data = {"response": turn["response"], "context": {"user_query": turn["query"]}}
            if turn.get("evidence"):
                data["tool_output"] = "\n\n".join(turn["evidence"])
            prompt = (direct_prompt(key, data, "eko", reference["response"])
                      if category == "direct_response" else
                      tool_prompt(key, data, "eko", reference["response"], category))
            yield {**task, "prompt": prompt}
        for index in range(len(questions)):
            turn = turns.get(index, {})
            task = {"id": f"{key}:faithfulness:{index}", "case_id": key,
                    "metric": "faithfulness", "turn": index}
            if turn.get("status") != "ok":
                yield {**task, "status": "missing_response"}
            elif not turn.get("evidence"):
                yield {**task, "status": "no_evidence"}
            else:
                yield {**task, "prompt": faithfulness_prompt(
                    "\n\n".join(turn["evidence"]), turn["response"])}
        task = {"id": f"{key}:dialogue", "case_id": key, "metric": "dialogue"}
        if any(turns.get(i, {}).get("status") != "ok" for i in range(len(questions))):
            yield {**task, "status": "incomplete_dialogue"}
            continue
        dialogue = "\n".join(
            f"User: {query}\nAssistant: {turns[i]['response']}"
            for i, query in enumerate(questions))
        yield {**task, "prompt": quality_prompt(dialogue, case["cefr_level"])}


def judge(prompt, model, api_key, *, reasoning_effort=None, provider_sort=None):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "stream": False}
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}
    if provider_sort is not None:
        payload["provider"] = {"sort": provider_sort}
    request = Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def judge_text(response):
    if not isinstance(response, dict):
        raise ValueError("Judge response must be a JSON object")
    if response.get("error"):
        raise RuntimeError(f"OpenRouter judge error: {response['error']}")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Judge returned no completion choice")
    choice = choices[0]
    finish = choice.get("finish_reason")
    if finish != "stop":
        raise RuntimeError(f"Judge completion ended with finish_reason={finish!r}")
    message = choice.get("message")
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Judge returned no text")
    return text


def parse_scores(text, metric):
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    if metric == "faithfulness":
        text = text.strip()
        if text not in ("0", "1"):
            raise ValueError("Judge faithfulness score must be 0 or 1")
        return {"faithfulness": int(text)}
    labels = ({"accuracy": "Accuracy", "completeness": "Completeness"} if metric == "response"
              else {"naturalness": "Naturalness Score", "cefr_adherence": "CEFR Adherence Score"})
    scores = {}
    for name, label in labels.items():
        # The frozen prompts show literal brackets around each score.
        matches = re.findall(rf"^[ \t]*{label}:[ \t]*([1-5]|\[[1-5]\])[ \t]*\r?$",
                             text, re.MULTILINE | re.IGNORECASE)
        values = {int(value.strip("[]")) for value in matches}
        if len(values) != 1:
            raise ValueError(f"Judge response must contain an unambiguous '{label}: <1-5>'")
        scores[name] = values.pop()
    return scores


def estimate_cost(prompts, model, output_tokens):
    """Estimate a full run using OpenRouter's current catalog rates."""
    url = f"https://openrouter.ai/api/v1/model/{quote(model, safe='/:')}"
    with urlopen(url, timeout=15) as response:
        pricing = json.load(response)["data"]["pricing"]
    prices = {key: float(pricing[key]) for key in ("prompt", "completion")}
    prices["request"] = float(pricing.get("request", 0))
    if any(not isfinite(price) or price < 0 for price in prices.values()):
        raise ValueError(f"No fixed pricing available for {model}")

    chars_per_token = 4
    input_tokens = sum(ceil(len(prompt) / chars_per_token) for prompt in prompts)
    output_tokens *= len(prompts)
    input_cost = input_tokens * prices["prompt"]
    output_cost = output_tokens * prices["completion"]
    request_cost = len(prompts) * prices["request"]
    return {"input_tokens": input_tokens, "output_tokens": output_tokens,
            "input_usd": input_cost, "output_usd": output_cost,
            "request_usd": request_cost, "total_usd": input_cost + output_cost + request_cost}


def score(task, model, api_key, *, reasoning_effort=None, provider_sort=None):
    if "status" in task:
        return task
    for attempt in range(MAX_ATTEMPTS):
        row = {**task, "raw_response": "", "status": "judge_error"}
        response = None
        delay = 2 ** attempt
        try:
            response = judge(task["prompt"], model, api_key,
                             reasoning_effort=reasoning_effort, provider_sort=provider_sort)
            row["raw_response"] = judge_text(response)
            row["scores"] = parse_scores(row["raw_response"], task["metric"])
            row["status"] = "ok"
            return row
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace").strip()
            row.update(http_status=error.code,
                       error=f"OpenRouter judge HTTP {error.code} for {model}: {detail or error.reason}")
            retry_after = error.headers.get("Retry-After", "") if error.headers else ""
            if retry_after.isdecimal():
                delay = max(delay, int(retry_after))
        except (OSError, HTTPException, ValueError, RuntimeError) as error:
            row["error"] = str(error)
            if response is not None:
                row["judge_response"] = response
            if isinstance(error, RuntimeError):
                detail = response.get("error") if isinstance(response, dict) else None
                if not isinstance(detail, dict) or not isinstance(detail.get("code"), int):
                    return row
                row["http_status"] = detail["code"]
        status = row.get("http_status")
        if status is not None and status not in (408, 429) and status < 500:
            return row
        if attempt + 1 < MAX_ATTEMPTS:
            sleep(delay)
    return row


def score_pending(pending, concurrency, *, reasoning_effort=None, provider_sort=None):
    """Keep one shared request limit and yield each result as soon as it finishes."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key and any("prompt" in task for _, task in pending):
        raise SystemExit("Set OPENROUTER_API_KEY to score pending tasks")
    jobs = iter(pending)
    active = {}
    stopped = set()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while True:
            for model, task in jobs:
                if model in stopped:
                    continue
                active[pool.submit(score, task, model, api_key,
                                   reasoning_effort=reasoning_effort,
                                   provider_sort=provider_sort)] = model
                if len(active) == concurrency:
                    break
            if not active:
                return
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                model = active.pop(future)
                row = future.result()
                # Stop dispatching to inaccessible models, but drain in-flight calls.
                if row.get("http_status") in (401, 402, 403, 404):
                    stopped.add(model)
                yield model, row


def resume(output, planned):
    existing = {row["id"]: row for row in iter_rows(output, missing_ok=True)}
    results = {}
    for task in planned:
        previous = existing.get(task["id"])
        if (previous and previous["status"] not in ("judge_error", "pending")
                and all(previous.get(key) == value for key, value in task.items())
                and ("prompt" in previous) == ("prompt" in task)):
            results[task["id"]] = previous
    return results


def _quadratic_kappa(first, second):
    """Quadratic-weighted Cohen's kappa (Fleiss & Cohen, 1973); unweighted kappa on 0/1."""
    if len(first) < 2:
        return None
    mx, my = mean(first), mean(second)
    expected = pvariance(first, mx) + pvariance(second, my) + (mx - my) ** 2
    if not expected:
        return None
    observed = mean((a - b) ** 2 for a, b in zip(first, second))
    return 1.0 - observed / expected


def _krippendorff_alpha(series):
    """Interval Krippendorff's alpha on complete ratings (Krippendorff, 2011); nominal on 0/1."""
    if len(series) < 2 or len(series[0]) < 2:
        return None
    total = variance(value for values in series for value in values)
    if not total:
        return None
    within = mean(variance(item) for item in zip(*series))
    return 1.0 - within / total


def _agreement(by_judge):
    judges = list(by_judge)
    series = [by_judge[judge] for judge in judges]
    count = len(series[0])
    pairwise = {
        f"{first} vs {second}": {
            "quadratic_kappa": _quadratic_kappa(by_judge[first], by_judge[second]),
            "exact": sum(x == y for x, y in zip(by_judge[first], by_judge[second])) / count,
        }
        for first, second in combinations(judges, 2)
    }
    return {"krippendorff_alpha": _krippendorff_alpha(series), "pairwise": pairwise}


def matched_scores(planned, results):
    for task in planned:
        if "status" in task:
            yield task
            continue
        judge_scores = {}
        for model, by_id in results.items():
            row = by_id.get(task["id"])
            if row is not None and row["status"] == "ok":
                judge_scores[model] = row["scores"]
        if len(judge_scores) < MIN_JUDGES:
            yield {**task, "status": "unmatched"}
            continue
        scores = {name: mean(values[name] for values in judge_scores.values())
                  for name in METRIC_FIELDS[task["metric"]]}
        yield {**task, "status": "ok", "scores": scores, "judge_scores": judge_scores}


def _summarize_judges(entry, ratings, judges, fields):
    entry.update(stds={}, scored_stds={}, agreement={})
    # Every agreement statistic uses the same fully rated items.
    complete = [item for item in ratings if all(judge in item for judge in judges)]
    for name in fields:
        values = [[item[judge][name] for item in ratings if judge in item] for judge in judges]
        if ratings:
            values = [scores for scores in values if scores]
            scored = [mean(scores) for scores in values]
            entry["scored_means"][name] = mean(scored)
            entry["scored_stds"][name] = stdev(scored)
        if ratings or entry["failed"]:
            # Only agent failures contribute zeros. Missing judge ratings are omitted.
            penalized = [sum(scores) / (len(scores) + entry["failed"]) for scores in values]
            entry["means"][name] = mean(penalized)
            entry["stds"][name] = stdev(penalized)
        if complete:
            entry["agreement"][name] = _agreement({
                judge: [item[judge][name] for item in complete] for judge in judges
            })


def summarize(rows, *, group_by="category", judges=None):
    summary = {}
    totals = {}
    ratings = {}
    multi = judges is not None and len(judges) > 1
    for row in rows:
        metric = row["metric"]
        group = row.get(group_by, metric)
        entry = summary.setdefault(
            group,
            {"total": 0, "scored": 0, "failed": 0, "status_counts": {}, "means": {}, "scored_means": {}},
        )
        sums = totals.setdefault(group, {name: 0.0 for name in METRIC_FIELDS[metric]})
        if multi:
            ratings.setdefault(group, [])
        entry["total"] += 1
        status = row["status"]
        entry["status_counts"][status] = entry["status_counts"].get(status, 0) + 1
        if status == "ok":
            entry["scored"] += 1
            if multi:
                ratings[group].append(row["judge_scores"])
                continue
            for name, value in row["scores"].items():
                sums[name] += value
        elif status == FAILED_STATUS.get(metric):
            entry["failed"] += 1

    for group, entry in summary.items():
        sums = totals[group]
        if multi:
            _summarize_judges(entry, ratings[group], judges, sums.keys())
            continue
        # Failed responses and incomplete dialogues score 0 in the main mean.
        denominator = entry["scored"] + entry["failed"]
        if denominator:
            entry["means"] = {name: total / denominator for name, total in sums.items()}
        if entry["scored"]:
            entry["scored_means"] = {name: total / entry["scored"] for name, total in sums.items()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-dataset", required=True,
                        help="Judge reference answers; independent of the inference dataset")
    parser.add_argument("--reference-split", default="test")
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--additional-judges", nargs="+", default=[], metavar="MODEL",
                        help="Also score with these models and average jointly scored tasks")
    parser.add_argument("--tasks", nargs="+", choices=TASK_GROUPS, default=list(TASK_GROUPS),
                        help="Task groups to score (default: all four)")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default=None,
                        help="OpenRouter reasoning.effort for judge calls")
    parser.add_argument("--provider-sort", choices=PROVIDER_SORTS, default=None,
                        help="OpenRouter provider.sort routing preference")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Maximum concurrent requests across all judges (default: 8)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Estimate full scoring cost without scoring or writing files")
    parser.add_argument("--estimate-output-tokens", type=int, default=512,
                        help="Assumed output tokens per judge call, including reasoning (default: 512)")
    args = parse_args(parser, "score")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.estimate_output_tokens <= 0:
        parser.error("--estimate-output-tokens must be positive")
    if not isinstance(args.additional_judges, list) or not all(
            isinstance(model, str) and model.strip() for model in args.additional_judges):
        parser.error("additional_judges must be a list of model IDs")
    if not isinstance(args.tasks, list) or not args.tasks or any(
            group not in TASK_GROUPS for group in args.tasks):
        parser.error(f"tasks must be drawn from: {', '.join(TASK_GROUPS)}")
    selected_tasks = [group for group in TASK_GROUPS if group in set(args.tasks)]
    if args.reasoning_effort is not None and args.reasoning_effort not in REASONING_EFFORTS:
        parser.error(f"reasoning_effort must be one of: {', '.join(REASONING_EFFORTS)}")
    if args.provider_sort is not None and args.provider_sort not in PROVIDER_SORTS:
        parser.error(f"provider_sort must be one of: {', '.join(PROVIDER_SORTS)}")
    outputs = {args.judge_model: args.output}
    for model in args.additional_judges:
        output = args.output.with_name(f"scores-{model.replace('/', '-')}.jsonl")
        if model in outputs or output in outputs.values():
            parser.error("Each judge must have a distinct model and output path")
        outputs[model] = output

    response_config = args.responses.with_suffix(args.responses.suffix + ".config.json")
    if response_config.exists():
        settings = json.loads(response_config.read_text())
        if settings.get("history") != "generated":
            parser.error("Responses must use generated conversation history")
        changed = [key for key in ("dataset", "split")
                   if settings.get(key) != getattr(args, key)]
        try:
            if response_leads(settings) != args.leads:
                changed.append("leads")
        except ValueError as error:
            parser.error(f"Invalid waveform leads in {response_config}: {error}")
        if changed:
            parser.error(f"Response settings differ: {', '.join(changed)}")
    cases = load_cases(args.dataset, args.split, args.max_samples)
    references = load_references(args.reference_dataset, args.reference_split)
    responses = {row["case_id"]: row for row in iter_rows(args.responses)}
    planned = [task for task in tasks(cases, responses, references)
               if task_group(task) in selected_tasks]
    if args.dry_run:
        prompts = [task["prompt"] for task in planned if "prompt" in task]
        console.print(f"Full run: {len(prompts) * len(outputs)} judge calls, "
                      f"{len(planned) - len(prompts)} skipped tasks per judge "
                      "(includes already scored tasks, excludes retries).")
        if not prompts:
            console.print("Estimated scoring cost: $0.0000 USD")
            return
        total = 0
        for model in outputs:
            console.print(f"Judge: {model}", markup=False)
            try:
                cost = estimate_cost(prompts, model, args.estimate_output_tokens)
            except (OSError, ValueError, KeyError, TypeError) as error:
                parser.exit(1, f"Cost estimate unavailable: {error}\n")
            total += cost["total_usd"]
            console.print(f"  Input: ~{cost['input_tokens']:,} tokens (${cost['input_usd']:.4f})")
            console.print(f"  Output: ~{cost['output_tokens']:,} tokens (${cost['output_usd']:.4f})")
            if cost["request_usd"]:
                console.print(f"  Request fees: ${cost['request_usd']:.4f}")
        console.print(f"Estimated scoring cost: ${total:.4f} USD")
        console.print(f"Assumes 4 characters/input token and {args.estimate_output_tokens} "
                      "output tokens/call, including reasoning; this is not a spending cap.")
        console.print("Uses live OpenRouter catalog rates; routing, caching, pricing tiers, "
                      "and credit purchase fees may change the cost.")
        return

    metadata = {"dataset": args.dataset, "split": args.split,
                "reference_dataset": args.reference_dataset, "reference_split": args.reference_split,
                "leads": args.leads, "history": "generated",
                "reasoning_effort": args.reasoning_effort, "provider_sort": args.provider_sort}
    results = {}
    for model, output in outputs.items():
        save_settings(output, {**metadata, "responses": args.responses, "max_samples": args.max_samples,
                               "judge_model": model})
        results[model] = resume(output, planned)
    resumed = {model: len(rows) for model, rows in results.items()}
    pending = [(model, task) for task in planned for model in outputs
               if task["id"] not in results[model]]
    detailed = args.max_samples is not None
    with ExitStack() as stack:
        streams = {model: stack.enter_context(output.open("a")) for model, output in outputs.items()}
        for model, row in track(score_pending(pending, args.batch_size,
                                              reasoning_effort=args.reasoning_effort,
                                              provider_sort=args.provider_sort),
                                total=len(pending),
                                description="Scoring tasks", console=console, disable=detailed):
            append(streams[model], row)
            results[model][row["id"]] = row
            if detailed or row["status"] == "judge_error":
                scores = ", ".join(f"{key}={value}" for key, value in row.get("scores", {}).items())
                detail = row.get("error") or scores
                console.print(f"{model} {row['id']}: {row['status']}" + (f" ({detail})" if detail else ""),
                              markup=False)

    metadata.update(tasks=selected_tasks, dialogues_expected=len(cases), tasks_expected=len(planned),
                    dialogues_completed=sum(responses.get(c["case_id"], {}).get("status") == "ok"
                                            for c in cases))
    failed = False
    for model, output in outputs.items():
        console.print(f"Judge: {model}", markup=False)
        rows = results[model].values()
        write_summary(output.with_suffix(".summary.json"), rows, {**metadata, "judge_model": model},
                      resumed=resumed[model])
        failed |= any(row["status"] == "judge_error" for row in rows)
    if len(outputs) > 1:
        console.print("Mean across judges on matched tasks")
        judges = list(outputs)
        write_summary(args.output.with_suffix(".mean.summary.json"), list(matched_scores(planned, results)),
                      {**metadata, "judge_models": judges}, judges=judges)
    if failed:
        raise SystemExit(1)


def _format_group(label, entry):
    failed = f" ({entry['failed']} failed=0)" if entry["failed"] else ""
    stds = entry.get("stds", {})
    agreement = entry.get("agreement", {})
    parts = []
    for name, value in entry["means"].items():
        text = f"{name}={value:.3f}"
        if name in stds:
            text += f"±{stds[name]:.3f}"
        alpha = agreement.get(name, {}).get("krippendorff_alpha")
        if alpha is not None:
            text += f" (alpha={alpha:.3f})"
        parts.append(text)
    means = ", ".join(parts)
    return f"{label}: {entry['scored']}/{entry['total']} scored{failed}" + (f"; {means}" if means else "")


def write_summary(path, results, metadata, *, resumed=0, judges=None):
    counts = Counter(row["status"] for row in results)
    skipped = {status: count for status, count in counts.items()
               if status not in ("ok", "pending", "judge_error")}
    tool_rows = [row for row in results
                 if row.get("category") in ("post_classification", "post_measurement")]
    empty_tool = {
        "total": 0, "scored": 0, "failed": 0, "status_counts": {}, "means": {}, "scored_means": {},
    }
    if judges is not None and len(judges) > 1:
        empty_tool.update(stds={}, scored_stds={}, agreement={})
    tool_response = summarize(tool_rows, group_by="metric", judges=judges).get("response", empty_tool)
    expected = metadata["tasks_expected"]
    report = {**metadata, "tasks_recorded": len(results),
              "tasks_resumed": resumed, "tasks_unprocessed": expected - len(results),
              "status_counts": dict(counts), "skipped": skipped,
              "metrics": summarize(results, judges=judges), "tool_response": tool_response}
    path.write_text(json.dumps(report, indent=2) + "\n")
    console.print(f"Tasks: {len(results)}/{expected} recorded, {resumed} reused, "
                  f"{report['tasks_unprocessed']} not processed.")
    console.print(f"Scores: {counts['ok']} completed, {counts['judge_error']} failed, "
                  f"{counts['pending']} pending, {sum(skipped.values())} skipped.")
    for status, count in sorted(skipped.items()):
        console.print(f"  {status}: {count}")
    for group, entry in report["metrics"].items():
        console.print(_format_group(group, entry))
    console.print(_format_group("Tool responses", tool_response))
    console.print(f"Summary: {path}", markup=False)


if __name__ == "__main__":
    main()
