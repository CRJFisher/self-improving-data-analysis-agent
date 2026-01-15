from rich.console import Console
from rich.prompt import Prompt

from src.agent.loop import create_agent, run_agent
from src.config import load_config

console = Console()


def main() -> None:
    """Main entry point for the data analysis agent."""
    console.print("[bold blue]Data Analysis Agent[/bold blue]")
    console.print("Loading...")

    config = load_config()
    state = create_agent(config)

    console.print(f"[green]Loaded {len(state.df)} rows of data[/green]")
    console.print("Type 'quit' to exit.\n")

    while True:
        question = Prompt.ask("[bold]Question[/bold]")
        if question.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        with console.status("Thinking..."):
            response = run_agent(state, question)

        if response.error:
            console.print(f"[red]Error: {response.error}[/red]")
        else:
            console.print(f"\n[bold]Answer:[/bold] {response.answer}\n")


if __name__ == "__main__":
    main()
