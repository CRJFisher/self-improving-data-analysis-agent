from rich.console import Console
from rich.prompt import Prompt

from src.agent.learning_loop import run_learning_loop
from src.agent.loop import create_agent, reload_agent_state, run_agent_with_trajectory
from src.agent.trajectory import with_feedback
from src.config import load_config

console = Console()


def collect_feedback() -> str | None:
    """Prompt user for feedback on the answer.

    Returns:
        Feedback string if provided, None otherwise.
    """
    console.print("\n[dim]Was this answer correct? (y/n/skip)[/dim]")
    response = Prompt.ask(
        "[bold]Feedback[/bold]",
        choices=["y", "n", "skip", ""],
        default="skip",
        show_choices=False,
    )

    if response.lower() in ("y", "yes"):
        return None  # No feedback needed - answer was correct

    if response.lower() in ("n", "no"):
        feedback = Prompt.ask("[bold]What was wrong or needs clarification?[/bold]")
        if feedback.strip():
            return feedback.strip()
        return None

    return None  # Skip - no feedback


def main() -> None:
    """Main entry point for the data analysis agent."""
    console.print("[bold blue]Data Analysis Agent[/bold blue]")
    console.print("Loading...")

    config = load_config()
    state = create_agent(config)

    console.print(f"[green]Loaded {len(state.df)} rows of data[/green]")
    if state.improvements.helpers:
        console.print(f"[green]Loaded {len(state.improvements.helpers)} learned helpers[/green]")
    console.print("Type 'quit' to exit.\n")

    while True:
        question = Prompt.ask("[bold]Question[/bold]")
        if question.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        with console.status("Thinking..."):
            response, trajectory = run_agent_with_trajectory(state, question)

        if response.error:
            console.print(f"[red]Error: {response.error}[/red]")
        else:
            console.print(f"\n[bold]Answer:[/bold] {response.answer}\n")

        # Collect user feedback
        feedback = collect_feedback()
        if feedback:
            trajectory = with_feedback(trajectory, feedback)
            console.print("[dim]Feedback recorded for learning.[/dim]")

        # Run learning loop to potentially improve for next time
        with console.status("Learning..."):
            learning_result = run_learning_loop(state, trajectory)

        if learning_result.helpers_created or learning_result.helpers_updated:
            console.print(
                f"[dim]Learned: created {len(learning_result.helpers_created)} helpers, "
                f"updated {len(learning_result.helpers_updated)} helpers[/dim]"
            )
            # Reload state with new improvements
            state = reload_agent_state(state)


if __name__ == "__main__":
    main()
