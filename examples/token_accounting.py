"""Compare two supplied texts without contacting an LLM or running compression."""

from contextflux.core.tokenizer import get_tokenizer
from contextflux.metrics.tokens import TokenAccounting


def main() -> None:
    """Display measurement provenance alongside the signed savings."""
    tokenizer = get_tokenizer("gpt-4o")
    report = TokenAccounting(
        original=tokenizer.count_text("hello world"),
        optimized=tokenizer.count_text("hello"),
    )
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
