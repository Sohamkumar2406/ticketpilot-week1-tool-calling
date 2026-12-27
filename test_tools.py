"""Offline unit tests for TicketPilot Week 1 tool functions (no API key required)."""

import unittest

from main import (
    LOOKUP_CUSTOMER_DECLARATION,
    LOOKUP_ORDER_STATUS_DECLARATION,
    TOOL_REGISTRY,
    lookup_customer,
    lookup_order_status,
)


class TestTicketPilotTools(unittest.TestCase):
    def test_known_order_status(self) -> None:
        result = lookup_order_status("A123")
        self.assertTrue(result["found"])
        self.assertEqual(result["order_id"], "A123")
        self.assertEqual(result["status"], "Shipped")
        self.assertEqual(result["carrier"], "BlueDart")

    def test_order_lookup_is_case_insensitive_and_trimmed(self) -> None:
        result = lookup_order_status("  b456 ")
        self.assertTrue(result["found"])
        self.assertEqual(result["order_id"], "B456")
        self.assertEqual(result["status"], "Delivered")

    def test_unknown_order_returns_not_found(self) -> None:
        result = lookup_order_status("Z999")
        self.assertFalse(result["found"])
        self.assertEqual(result["status"], "not found")
        self.assertIn("Z999", result["message"])

    def test_known_customer_lookup(self) -> None:
        result = lookup_customer("PRIYA.SHARMA@EXAMPLE.COM")
        self.assertTrue(result["found"])
        self.assertEqual(result["name"], "Priya Sharma")
        self.assertEqual(result["latest_order_id"], "A123")

    def test_unknown_customer_returns_not_found(self) -> None:
        result = lookup_customer("unknown@example.com")
        self.assertFalse(result["found"])
        self.assertEqual(result["status"], "not found")

    def test_declarations_match_registry(self) -> None:
        self.assertIn(LOOKUP_ORDER_STATUS_DECLARATION.name, TOOL_REGISTRY)
        self.assertIn(LOOKUP_CUSTOMER_DECLARATION.name, TOOL_REGISTRY)


if __name__ == "__main__":
    unittest.main()
