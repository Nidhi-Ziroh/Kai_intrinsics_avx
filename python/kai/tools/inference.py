"""CLI tool for running LLM inference with the KAI runtime."""

import argparse
import sys

from kai.sdk import KaiEngine


def main():
    parser = argparse.ArgumentParser(
        description="KAI Runtime - Multi-Model LLM Inference"
    )
    parser.add_argument(
        "--prompt",
        nargs="?",
        help="Text prompt for generation (omit for interactive mode)",
    )
    parser.add_argument(
        "--weight-dir",
        required=True,
        help="Path to model weights directory (must contain config.json)",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Model name override for dispatch (e.g. 'qwen', 'llama'). "
             "Auto-detected from config.json if omitted.",
    )
    parser.add_argument(
        "--lib-path",
        default=None,
        help="Path to libkai_runtime.so (auto-detected if omitted)",
    )
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument(
        "--use-chat-template",
        action="store_true",
        help="Send text with chat template wrapping",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream tokens as they are generated",
    )
    args = parser.parse_args()

    kwargs = {"weight_dir": args.weight_dir}
    if args.lib_path:
        kwargs["lib_path"] = args.lib_path
    if args.model_name:
        kwargs["model_name"] = args.model_name

    engine = KaiEngine(**kwargs)
    print(f"Model: {engine.model_name}")
    print(f"Layers: {engine.config['num_hidden_layers']}, "
          f"Hidden: {engine.config['hidden_size']}, "
          f"Vocab: {engine.config['vocab_size']}")
    print()

    try:
        if args.prompt:
            _run_single(engine, args)
        else:
            _run_interactive(engine, args)
    finally:
        engine.close()


def _run_single(engine, args):
    """Run a single prompt and exit."""
    use_template =  args.use_chat_template

    if args.stream:
        for text in engine.generate_stream(
            args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p,
            use_chat_template=use_template,
        ):
            print(text, end="", flush=True)
        print()
    else:
        result = engine.generate(
            args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p,
            use_chat_template=use_template,
        )
        print(result)


def _run_interactive(engine, args):
    """Interactive REPL mode."""
    use_template = not args.no_chat_template
    print("KAI Runtime - Interactive Mode (Ctrl+D or 'quit' to exit)")
    print(f"Model weights: {args.weight_dir}")
    print()

    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if prompt.strip().lower() in ("quit", "exit"):
            break
        if not prompt.strip():
            continue

        print()
        for text in engine.generate_stream(
            prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p,
            use_chat_template=use_template,
        ):
            print(text, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()
