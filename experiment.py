"""Harness policy simulation: retry strategy x error type, compaction trigger.

Part 1 - tool-call failure handling. A task needs N=12 successful tool
steps. Each attempt can fail two ways:
  infra error   (429/timeout/DNS, p=0.08): retrying the SAME call works
  semantic error (bad args/wrong tool, p=0.06): only the model can fix it,
                 and only if the error is shown to the model as observation
Policies:
  A no-retry        : any failure kills the run
  B model-retries   : every error shown to model; model retries (infra
                      errors pollute context, model sometimes "fixes"
                      a correct call into a wrong one, p=0.15 per infra)
  C harness-retries : harness retries infra errors silently w/ backoff
                      (max 3), semantic errors go to model as observation
  D C + idempotency : like C, plus idempotency keys on write steps
                      (30% of steps are writes; a retried write without
                      key duplicates the side effect with p=0.5)
Metrics: success rate, model steps, context tokens (error observations
cost 300 tokens each), duplicate side effects per run.

Part 2 - compaction trigger. Context grows 4k tokens/step, window 128k,
task 60 steps. Trigger compaction at X% of window: compaction costs a
summary call (2k in / 1k out) and loses each pinned fact with prob
proportional to how much history was folded. Earlier trigger = more
compactions = more loss events but lower per-call input tokens.
Metrics: total input tokens billed, expected facts lost (of 20 pinned).
"""
import json
import random
import statistics

random.seed(7)
RUNS = 4000
N_STEPS = 12
P_INFRA, P_SEMANTIC = 0.08, 0.06
ERR_TOKENS = 300


def run_task(policy: str) -> dict:
    steps_done = model_steps = err_tokens = dupes = 0
    budget = 40  # max model steps, harness hard cap
    while steps_done < N_STEPS and model_steps < budget:
        model_steps += 1
        is_write = random.random() < 0.3
        attempt = 0
        while True:
            attempt += 1
            r = random.random()
            if r < P_INFRA:  # infra failure
                if policy == "A":
                    return dict(ok=False, model_steps=model_steps, err_tokens=err_tokens, dupes=dupes)
                if policy == "B":
                    err_tokens += ERR_TOKENS
                    if random.random() < 0.15:  # model "fixes" correct call -> semantic error next
                        err_tokens += ERR_TOKENS
                        model_steps += 1
                    break  # back to model, step not done
                # C / D: silent harness retry
                if is_write and policy == "C" and random.random() < 0.5:
                    dupes += 1
                if attempt >= 4:
                    return dict(ok=False, model_steps=model_steps, err_tokens=err_tokens, dupes=dupes)
                continue
            if r < P_INFRA + P_SEMANTIC:  # semantic failure
                if policy == "A":
                    return dict(ok=False, model_steps=model_steps, err_tokens=err_tokens, dupes=dupes)
                err_tokens += ERR_TOKENS
                break  # observation to model, step not done
            steps_done += 1
            break
    return dict(ok=steps_done >= N_STEPS, model_steps=model_steps,
                err_tokens=err_tokens, dupes=dupes)


def part1():
    out = {}
    for policy, name in [("A", "A 无重试"), ("B", "B 错误全给模型"),
                         ("C", "C harness重试基础设施错误"), ("D", "D C+幂等键")]:
        rs = [run_task(policy) for _ in range(RUNS)]
        out[name] = {
            "success_rate": round(statistics.mean(r["ok"] for r in rs), 3),
            "model_steps_mean": round(statistics.mean(r["model_steps"] for r in rs), 2),
            "error_tokens_mean": round(statistics.mean(r["err_tokens"] for r in rs)),
            "dupes_per_run": round(statistics.mean(r["dupes"] for r in rs), 3),
        }
        print(name, out[name])
    return out


def part2():
    window, growth, steps, facts = 128_000, 4_000, 60, 20
    out = {}
    for trigger in (0.5, 0.7, 0.8, 0.9, 0.95):
        ctx, billed, compactions, facts_alive = 8_000, 0, 0, float(facts)
        for _ in range(steps):
            billed += ctx
            ctx += growth
            if ctx > window * trigger:
                folded = ctx - 12_000  # keep system+recent 12k, fold the rest
                billed += folded // 4  # summary call input (sampled history)
                loss_p = 0.02 + 0.10 * (folded / window)
                facts_alive *= (1 - loss_p)
                ctx = 12_000 + 1_000  # recent + summary
                compactions += 1
        out[f"trigger_{trigger}"] = {
            "compactions": compactions,
            "billed_input_tokens": billed,
            "facts_lost_expected": round(facts - facts_alive, 2),
        }
        print(trigger, out[f"trigger_{trigger}"])
    return out


if __name__ == "__main__":
    results = {"retry_policies": part1(), "compaction_trigger": part2()}
    json.dump(results, open("results.json", "w"), ensure_ascii=False, indent=2)
