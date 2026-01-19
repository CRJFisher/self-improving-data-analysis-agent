from rich.console import Console
from rich.prompt import Prompt

from src.agent.learning_loop import run_learning_loop
from src.agent.loop import create_agent, run_agent_with_trajectory
from src.agent.trajectory import with_feedback
from src.config import load_config
from src.display import display_answer, display_error, phase_footer, phase_header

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

        # User-Interaction Agent phase
        question_preview = question[:50] + "..." if len(question) > 50 else question
        phase_header("User-Interaction Agent", "user_interaction", question_preview)

        response, trajectory = run_agent_with_trajectory(state, question, learning_mode=True)

        if response.error:
            display_error(response.error)
        else:
            display_answer(response.answer)

        phase_footer("user_interaction")

        # Collect user feedback
        feedback = collect_feedback()
        if feedback:
            trajectory = with_feedback(trajectory, feedback)
            console.print("[dim]Feedback recorded for learning.[/dim]")

        # Learning Loop phase
        phase_header("Learning Loop", "learning_loop")

        learning_result = run_learning_loop(state, trajectory)

        if learning_result.helpers_created or learning_result.helpers_updated:
            console.print(
                f"[green]Learned: created {len(learning_result.helpers_created)} helpers, "
                f"updated {len(learning_result.helpers_updated)} helpers[/green]"
            )

        # Always use the updated state from learning loop (contains fresh improvements from disk)
        state = learning_result.updated_state

        phase_footer("learning_loop")


if __name__ == "__main__":
    main()
