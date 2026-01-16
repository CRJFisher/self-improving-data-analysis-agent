"""Tests for trajectory data structures."""


from src.agent.trajectory import (
    AgentOutput,
    Message,
    ToolCall,
    Trajectory,
    UserFeedback,
    UserInput,
    get_code_executed,
    get_final_answer,
    get_last_result,
    get_question,
    get_tool_calls,
    get_user_feedback,
    had_error,
    had_recovery,
    with_feedback,
)
from src.errors.detection import DetectedError


class TestMessageTypes:
    """Tests for individual message types."""

    def test_user_input_creation(self) -> None:
        """UserInput stores user's question or input."""
        msg = UserInput(content="What is the revenue?")
        assert msg.content == "What is the revenue?"

    def test_agent_output_creation(self) -> None:
        """AgentOutput stores agent's text response."""
        msg = AgentOutput(content="The revenue is $100.")
        assert msg.content == "The revenue is $100."

    def test_user_feedback_creation(self) -> None:
        """UserFeedback stores user's feedback as a string."""
        msg = UserFeedback(content="The answer should include Q1 only")
        assert msg.content == "The answer should include Q1 only"

    def test_tool_call_creation(self) -> None:
        """ToolCall stores tool invocation details."""
        tc = ToolCall(
            name="execute_code",
            input={"code": "print('hello')"},
            result="hello",
            is_error=False,
        )
        assert tc.name == "execute_code"
        assert tc.input == {"code": "print('hello')"}
        assert tc.result == "hello"
        assert tc.is_error is False


class TestTrajectory:
    """Tests for Trajectory with message list."""

    def test_trajectory_with_messages(self) -> None:
        """Trajectory stores messages as a tuple."""
        messages: tuple[Message, ...] = (
            UserInput(content="What is the revenue?"),
            ToolCall(
                name="execute_code",
                input={"code": "df['Amount'].sum()"},
                result="100",
                is_error=False,
            ),
            AgentOutput(content="The revenue is $100."),
        )
        trajectory = Trajectory(messages=messages)
        assert len(trajectory.messages) == 3
        assert trajectory.error is None
        assert trajectory.loop_error is None

    def test_trajectory_with_error(self) -> None:
        """Trajectory can store detected error."""
        error = DetectedError(
            error_type="execution_error",
            message="KeyError",
            code_executed="df['Revenue']",
            result_content="KeyError: 'Revenue'",
        )
        trajectory = Trajectory(messages=(), error=error)
        assert trajectory.error is not None
        assert trajectory.error.error_type == "execution_error"

    def test_trajectory_with_loop_error(self) -> None:
        """Trajectory can store loop error."""
        trajectory = Trajectory(messages=(), loop_error="Max turns exceeded")
        assert trajectory.loop_error == "Max turns exceeded"


class TestGetQuestion:
    """Tests for get_question helper function."""

    def test_extracts_first_user_input(self) -> None:
        """get_question extracts the first UserInput content."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="What is the revenue?"),
                ToolCall(name="execute_code", input={}, result="100", is_error=False),
                AgentOutput(content="$100"),
            )
        )
        assert get_question(trajectory) == "What is the revenue?"

    def test_returns_empty_when_no_user_input(self) -> None:
        """get_question returns empty string when no UserInput exists."""
        trajectory = Trajectory(
            messages=(AgentOutput(content="$100"),)
        )
        assert get_question(trajectory) == ""

    def test_returns_first_user_input_only(self) -> None:
        """get_question returns only the first UserInput (multi-turn)."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="First question"),
                AgentOutput(content="First answer"),
                UserInput(content="Follow-up question"),
                AgentOutput(content="Second answer"),
            )
        )
        assert get_question(trajectory) == "First question"


class TestGetToolCalls:
    """Tests for get_tool_calls helper function."""

    def test_extracts_all_tool_calls(self) -> None:
        """get_tool_calls extracts all ToolCall messages."""
        tc1 = ToolCall(name="execute_code", input={"code": "1"}, result="1", is_error=False)
        tc2 = ToolCall(name="execute_code", input={"code": "2"}, result="2", is_error=True)
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                tc1,
                tc2,
                AgentOutput(content="Answer"),
            )
        )
        tool_calls = get_tool_calls(trajectory)
        assert len(tool_calls) == 2
        assert tool_calls[0] == tc1
        assert tool_calls[1] == tc2

    def test_returns_empty_tuple_when_no_tool_calls(self) -> None:
        """get_tool_calls returns empty tuple when no ToolCalls exist."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                AgentOutput(content="Answer"),
            )
        )
        assert get_tool_calls(trajectory) == ()


class TestGetFinalAnswer:
    """Tests for get_final_answer helper function."""

    def test_extracts_last_agent_output(self) -> None:
        """get_final_answer extracts the last AgentOutput content."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                AgentOutput(content="Intermediate"),
                AgentOutput(content="Final answer"),
            )
        )
        assert get_final_answer(trajectory) == "Final answer"

    def test_returns_empty_when_no_agent_output(self) -> None:
        """get_final_answer returns empty string when no AgentOutput exists."""
        trajectory = Trajectory(
            messages=(UserInput(content="Question"),)
        )
        assert get_final_answer(trajectory) == ""


class TestGetUserFeedback:
    """Tests for get_user_feedback helper function."""

    def test_extracts_last_user_feedback(self) -> None:
        """get_user_feedback extracts the last UserFeedback content."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                AgentOutput(content="Answer"),
                UserFeedback(content="That's wrong, it should be X"),
            )
        )
        assert get_user_feedback(trajectory) == "That's wrong, it should be X"

    def test_returns_none_when_no_feedback(self) -> None:
        """get_user_feedback returns None when no UserFeedback exists."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                AgentOutput(content="Answer"),
            )
        )
        assert get_user_feedback(trajectory) is None

    def test_extracts_last_feedback_when_multiple(self) -> None:
        """get_user_feedback extracts the last UserFeedback when multiple exist."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                AgentOutput(content="Answer 1"),
                UserFeedback(content="First feedback"),
                AgentOutput(content="Answer 2"),
                UserFeedback(content="Second feedback"),
            )
        )
        assert get_user_feedback(trajectory) == "Second feedback"


class TestGetCodeExecuted:
    """Tests for get_code_executed helper function."""

    def test_extracts_last_execute_code_input(self) -> None:
        """get_code_executed extracts code from last execute_code call."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                ToolCall(
                    name="execute_code",
                    input={"code": "first_code()"},
                    result="1",
                    is_error=False,
                ),
                ToolCall(
                    name="execute_code",
                    input={"code": "second_code()"},
                    result="2",
                    is_error=False,
                ),
            )
        )
        assert get_code_executed(trajectory) == "second_code()"

    def test_returns_empty_when_no_execute_code(self) -> None:
        """get_code_executed returns empty string when no execute_code call."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                ToolCall(name="other_tool", input={}, result="", is_error=False),
            )
        )
        assert get_code_executed(trajectory) == ""


class TestGetLastResult:
    """Tests for get_last_result helper function."""

    def test_extracts_last_tool_call_result(self) -> None:
        """get_last_result extracts result from the last tool call."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                ToolCall(name="execute_code", input={}, result="first", is_error=False),
                ToolCall(name="execute_code", input={}, result="last", is_error=False),
            )
        )
        assert get_last_result(trajectory) == "last"

    def test_returns_empty_when_no_tool_calls(self) -> None:
        """get_last_result returns empty string when no tool calls."""
        trajectory = Trajectory(
            messages=(UserInput(content="Question"),)
        )
        assert get_last_result(trajectory) == ""


class TestHadError:
    """Tests for had_error helper function."""

    def test_true_when_error_set(self) -> None:
        """had_error returns True when error is set."""
        error = DetectedError(
            error_type="execution_error",
            message="Error",
            code_executed="",
            result_content="",
        )
        trajectory = Trajectory(messages=(), error=error)
        assert had_error(trajectory) is True

    def test_true_when_loop_error_set(self) -> None:
        """had_error returns True when loop_error is set."""
        trajectory = Trajectory(messages=(), loop_error="Max turns")
        assert had_error(trajectory) is True

    def test_false_when_no_errors(self) -> None:
        """had_error returns False when no errors."""
        trajectory = Trajectory(messages=())
        assert had_error(trajectory) is False


class TestHadRecovery:
    """Tests for had_recovery helper function."""

    def test_true_when_error_followed_by_success(self) -> None:
        """had_recovery returns True when error is followed by success."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                ToolCall(name="execute_code", input={}, result="Error", is_error=True),
                ToolCall(name="execute_code", input={}, result="Success", is_error=False),
            )
        )
        assert had_recovery(trajectory) is True

    def test_false_when_only_errors(self) -> None:
        """had_recovery returns False when only errors."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                ToolCall(name="execute_code", input={}, result="Error1", is_error=True),
                ToolCall(name="execute_code", input={}, result="Error2", is_error=True),
            )
        )
        assert had_recovery(trajectory) is False

    def test_false_when_only_success(self) -> None:
        """had_recovery returns False when only successes."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                ToolCall(name="execute_code", input={}, result="OK", is_error=False),
            )
        )
        assert had_recovery(trajectory) is False

    def test_false_when_fewer_than_two_tool_calls(self) -> None:
        """had_recovery returns False when fewer than 2 tool calls."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                ToolCall(name="execute_code", input={}, result="Error", is_error=True),
            )
        )
        assert had_recovery(trajectory) is False


class TestWithFeedback:
    """Tests for with_feedback helper function."""

    def test_appends_user_feedback(self) -> None:
        """with_feedback appends UserFeedback to messages."""
        trajectory = Trajectory(
            messages=(
                UserInput(content="Question"),
                AgentOutput(content="Answer"),
            )
        )
        updated = with_feedback(trajectory, "That's incorrect")
        assert len(updated.messages) == 3
        assert isinstance(updated.messages[-1], UserFeedback)
        assert updated.messages[-1].content == "That's incorrect"

    def test_preserves_error(self) -> None:
        """with_feedback preserves error field."""
        error = DetectedError(
            error_type="execution_error",
            message="Error",
            code_executed="",
            result_content="",
        )
        trajectory = Trajectory(messages=(), error=error)
        updated = with_feedback(trajectory, "Feedback")
        assert updated.error == error

    def test_preserves_loop_error(self) -> None:
        """with_feedback preserves loop_error field."""
        trajectory = Trajectory(messages=(), loop_error="Max turns")
        updated = with_feedback(trajectory, "Feedback")
        assert updated.loop_error == "Max turns"
