import unittest
from types import SimpleNamespace
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from langgraph_shield import Guardrail, ToolCallRefused


class ExplicitToolNodeTests(unittest.TestCase):
    def make_guardrail(self, tool_nodes=()):
        guardrail = Guardrail([SimpleNamespace(reset=lambda: None)],
                              tool_nodes=tool_nodes)
        guardrail._root_run_id = uuid4()
        return guardrail

    @staticmethod
    def start_node(guardrail, node, state):
        guardrail.on_chain_start(
            {"name": node}, state, run_id=uuid4(),
            parent_run_id=guardrail._root_run_id,
            metadata={"langgraph_node": node}, name=node)

    def test_ordinary_node_with_tool_calls_is_observed_normally(self):
        guardrail = self.make_guardrail()
        seen = []
        guardrail._observe_all = lambda node, state: seen.append((node, state))
        guardrail._observe_tool_batch = lambda *args: self.fail(
            "ordinary node was inferred to be a ToolNode")
        state = {"messages": [
            AIMessage(content="", tool_calls=[{
                "id": "1", "name": "search", "args": {}}])
        ]}

        self.start_node(guardrail, "custom", state)

        self.assertEqual(seen, [("custom", state)])

    def test_designated_tool_node_observes_explicit_batch(self):
        guardrail = self.make_guardrail(tool_nodes={"tools"})
        seen = []
        guardrail._observe_tool_batch = (
            lambda node, state, batch: seen.append((node, state, batch)))
        guardrail._observe_all = lambda *args: self.fail(
            "designated ToolNode used ordinary observation")
        requesting_message = AIMessage(content="", tool_calls=[{
            "id": "1", "name": "search", "args": {}}])
        calls = requesting_message.tool_calls
        later_message = HumanMessage(content="custom node output")
        state = {"messages": [requesting_message, later_message]}

        self.start_node(guardrail, "tools", state)

        self.assertEqual(seen, [("tools", state, calls)])
        self.assertIs(seen[0][2], calls)

        replacement = [{"id": "2", "name": "lookup", "args": {}}]
        updated = guardrail._with_tool_calls(state, replacement)
        replacement.clear()
        self.assertEqual(
            updated["messages"][0].tool_calls,
            [{"id": "2", "name": "lookup", "args": {}}])
        self.assertIs(updated["messages"][1], later_message)
        self.assertEqual(state["messages"][0].tool_calls, calls)

    def test_designated_tool_node_requires_latest_ai_message_tool_calls(self):
        guardrail = self.make_guardrail(tool_nodes={"tools"})
        cases = (
            ({}, "non-empty messages list"),
            ({"messages": [HumanMessage(content="later")]},
             "no AIMessage found"),
            ({"messages": [AIMessage(content="no calls")]},
             "latest AIMessage has no tool_calls"),
        )
        for state, message in cases:
            with self.subTest(state=state):
                with self.assertRaisesRegex(
                        ValueError, message):
                    self.start_node(guardrail, "tools", state)

    def test_recognized_node_rejects_non_dict_inputs(self):
        guardrail = self.make_guardrail()
        with self.assertRaisesRegex(TypeError, "graph node 'custom'.*list"):
            self.start_node(guardrail, "custom", [])

    def test_unrelated_base_tool_callback_is_ignored(self):
        guardrail = self.make_guardrail(tool_nodes={"tools"})
        guardrail._refused_tool_calls = {"c1": "refused"}

        # Same ID, but the callback belongs to an undesignated custom node.
        guardrail.on_tool_start(
            {"name": "search"}, "{}", run_id=uuid4(),
            parent_run_id=guardrail._root_run_id,
            metadata={"langgraph_node": "custom"}, tool_call_id="c1")

    def test_designated_tool_callback_requires_id(self):
        guardrail = self.make_guardrail(tool_nodes={"tools"})
        with self.assertRaisesRegex(ValueError, "requires.*tool_call_id"):
            guardrail.on_tool_start(
                {"name": "search"}, "{}", run_id=uuid4(),
                parent_run_id=guardrail._root_run_id,
                metadata={"langgraph_node": "tools"})

    def test_designated_tool_callback_enforces_selected_refusal(self):
        guardrail = self.make_guardrail(tool_nodes={"tools"})
        guardrail._refused_tool_calls = {"c1": "selected subset excluded it"}
        with self.assertRaisesRegex(ToolCallRefused, "selected subset"):
            guardrail.on_tool_start(
                {"name": "search"}, "{}", run_id=uuid4(),
                parent_run_id=guardrail._root_run_id,
                metadata={"langgraph_node": "tools"}, tool_call_id="c1")

    def test_root_end_rejects_non_dict_outputs(self):
        guardrail = self.make_guardrail()
        with self.assertRaisesRegex(TypeError, "root on_chain_end.*list"):
            guardrail.on_chain_end([], run_id=guardrail._root_run_id)


if __name__ == "__main__":
    unittest.main()
