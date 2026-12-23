"""Benchmark tool for measuring KAI runtime inference performance."""

import argparse
import time

from kai.sdk import KaiEngine


def run_benchmark(engine, prompt, max_length, temperature, top_p, use_chat_template):
    """Run a single benchmark pass and return timing metrics."""
    input_ids = engine.tokenize(prompt, use_chat_template=use_chat_template)
    num_input_tokens = len(input_ids)

    t_start = time.perf_counter()
    tokens = []
    first_token_time = None

    for token_id in engine.generate_tokens(
        prompt,
        max_length=max_length,
        temperature=temperature,
        top_p=top_p,
        use_chat_template=use_chat_template,
    ):
        if first_token_time is None:
            first_token_time = time.perf_counter()
        tokens.append(token_id)

    t_end = time.perf_counter()

    num_output_tokens = len(tokens)
    total_time = t_end - t_start
    ttft = first_token_time - t_start if first_token_time else 0.0

    # Decode-phase time (after first token)
    decode_time = total_time - ttft
    # Tokens per second for decode phase (excludes first token)
    decode_tokens = max(num_output_tokens - 1, 0)
    tps = decode_tokens / decode_time if decode_time > 0 else 0.0

    output_text = engine.detokenize(tokens)

    return {
        "input_tokens": num_input_tokens,
        "output_tokens": num_output_tokens,
        "total_time_s": total_time,
        "ttft_s": ttft,
        "decode_time_s": decode_time,
        "tokens_per_second": tps,
        "output_text": output_text,
    }


def main():
    parser = argparse.ArgumentParser(
        description="KAI Runtime - Inference Benchmark"
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default="Explain quantum computing in simple terms.",
        help="Prompt to benchmark (default: 'Explain quantum computing in simple terms.')",
    )
    parser.add_argument(
        "--weight-dir",
        required=True,
        help="Path to model weights directory",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Model name override for dispatch",
    )
    parser.add_argument(
        "--lib-path",
        default=None,
        help="Path to libkai_runtime.so",
    )
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--runs", type=int, default=1, help="Number of benchmark runs")
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Send raw text without chat template",
    )
    args = parser.parse_args()

    kwargs = {"weight_dir": args.weight_dir}
    if args.lib_path:
        kwargs["lib_path"] = args.lib_path
    if args.model_name:
        kwargs["model_name"] = args.model_name

    engine = KaiEngine(**kwargs)
    use_template = not args.no_chat_template

    print(f"Model: {engine.model_name}")
    print(f"Layers: {engine.config['num_hidden_layers']}, "
          f"Hidden: {engine.config['hidden_size']}, "
          f"Vocab: {engine.config['vocab_size']}")
    print(f"Prompt: {args.prompt!r}")
    print(f"Max length: {args.max_length}")
    print(f"Runs: {args.runs}")
    print("-" * 60)

    results = []
    for i in range(args.runs):
        r = run_benchmark(
            engine, args.prompt, args.max_length,
            args.temperature, args.top_p, use_template,
        )
        results.append(r)

        print(f"\nRun {i + 1}/{args.runs}:")
        print(f"  Input tokens:      {r['input_tokens']}")
        print(f"  Output tokens:     {r['output_tokens']}")
        print(f"  Time to first token: {r['ttft_s']:.3f}s")
        print(f"  Decode time:       {r['decode_time_s']:.3f}s")
        print(f"  Total time:        {r['total_time_s']:.3f}s")
        print(f"  Tokens/sec:        {r['tokens_per_second']:.2f}")
        print(f"  Output: {r['output_text'][:100]}{'...' if len(r['output_text']) > 100 else ''}")

    if args.runs > 1:
        avg_ttft = sum(r["ttft_s"] for r in results) / len(results)
        avg_tps = sum(r["tokens_per_second"] for r in results) / len(results)
        avg_total = sum(r["total_time_s"] for r in results) / len(results)
        print("\n" + "=" * 60)
        print(f"Average over {args.runs} runs:")
        print(f"  Avg TTFT:          {avg_ttft:.3f}s")
        print(f"  Avg tokens/sec:    {avg_tps:.2f}")
        print(f"  Avg total time:    {avg_total:.3f}s")

    engine.close()


if __name__ == "__main__":
    main()
