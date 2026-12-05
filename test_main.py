import base64
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

import main


def _fake_daily_snapshot():
    return main.DailySnapshotResponse(
        journal_summary="Energized hackathon morning with kopi, Cloud Run insights, and two clear tasks.",
        mood_label="Focused",
        mood_emoji="⚡",
        energy_level="medium",
        food_log=[
            main.FoodItem(meal_slot="drink", item="Kopi O", emoji="☕", vibe_tag="caffeine"),
            main.FoodItem(meal_slot="lunch", item="Chicken Rice", emoji="🍗", vibe_tag="fuel"),
        ],
        til_spark=main.TilSpark(
            topic="Cloud Run Binding",
            takeaway="Containers must bind 0.0.0.0 and read PORT from environment variables.",
            category="cloud",
        ),
        quest_title="Ship-It Sprint",
        encouragement="Start with one tiny step and momentum will carry you!",
        tasks=[
            main.TaskItem(
                title="Finish pitch deck",
                bucket="must_do",
                category="hackathon",
                est_minutes=20,
                first_tiny_step="Write the 3 slide titles in a blank deck.",
                xp=40,
            ),
            main.TaskItem(
                title="Buy milk",
                bucket="quick_win",
                category="errands",
                est_minutes=10,
                first_tiny_step="Add milk to phone reminder before heading out.",
                xp=15,
            ),
        ],
    )


class TestDayBentoApp(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        main._rate_buckets.clear()
        self.transport = httpx.ASGITransport(app=main.app)
        self.client = httpx.AsyncClient(transport=self.transport, base_url="http://testserver")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_healthz_returns_ok_without_api_key(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            res = await self.client.get("/healthz")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"status": "ok"})

    async def test_index_renders_escaped_badge_and_never_exposes_key(self):
        secret = "AIzaSySUPER_SECRET_TEST_KEY_12345"
        with patch.dict(
            "os.environ",
            {"BADGE_TEXT": "LIVE <REV 2>", "GEMINI_API_KEY": secret},
            clear=False,
        ):
            res = await self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("LIVE &lt;REV 2&gt;", res.text)
        self.assertNotIn(secret, res.text)
        self.assertIn("DayBento", res.text)

    async def test_journal_validation_empty_and_too_long(self):
        res_empty = await self.client.post("/api/journal-to-tasks", json={"journal_text": "   "})
        self.assertEqual(res_empty.status_code, 400)

        res_long = await self.client.post(
            "/api/journal-to-tasks", json={"journal_text": "a" * (main.MAX_INPUT_CHARS + 1)}
        )
        self.assertEqual(res_long.status_code, 400)

    async def test_journal_invalid_image_mime_rejected(self):
        res = await self.client.post(
            "/api/journal-to-tasks",
            json={
                "journal_text": "had lunch",
                "image_base64": base64.b64encode(b"fake").decode(),
                "image_mime_type": "image/svg+xml",
            },
        )
        self.assertEqual(res.status_code, 400)

    async def test_journal_missing_api_key_returns_503(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            res = await self.client.post("/api/journal-to-tasks", json={"journal_text": "had kopi"})
        self.assertEqual(res.status_code, 503)

    async def test_journal_to_tasks_happy_path_and_no_raw_text_logged(self):
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=_fake_daily_snapshot()
        )
        secret_diary = "VERY_PRIVATE_JOURNAL_PHRASE_999"

        with patch.object(main, "get_genai_client", return_value=fake_client):
            with self.assertLogs("daybento", level=logging.INFO) as logs:
                res = await self.client.post(
                    "/api/journal-to-tasks",
                    json={"journal_text": secret_diary, "tone": "playful"},
                )

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(len(body["food_log"]), 2)
        self.assertEqual(body["til_spark"]["topic"], "Cloud Run Binding")
        self.assertEqual(len(body["tasks"]), 2)
        for line in logs.output:
            self.assertNotIn(secret_diary, line)

    async def test_journal_multimodal_image_passes_part_to_gemini(self):
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=_fake_daily_snapshot()
        )
        tiny_jpg = base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF").decode()

        with patch.object(main, "get_genai_client", return_value=fake_client):
            res = await self.client.post(
                "/api/journal-to-tasks",
                json={
                    "journal_text": "",
                    "image_base64": tiny_jpg,
                    "image_mime_type": "image/jpeg",
                },
            )
        self.assertEqual(res.status_code, 200)
        call_kwargs = fake_client.models.generate_content.call_args.kwargs
        self.assertIsInstance(call_kwargs["contents"], list)
        self.assertEqual(len(call_kwargs["contents"]), 2)

    async def test_split_task_happy_path_and_validation(self):
        res_bad = await self.client.post("/api/split-task", json={"task_title": "  "})
        self.assertEqual(res_bad.status_code, 400)

        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=main.TaskSplitResponse(
                two_min_starter="Open your slide deck and title slide 1.",
                micro_steps=["Write problem bullet", "Paste screenshot", "Practice 60s pitch"],
                pep_talk="Tiny start, huge finish!",
            )
        )
        with patch.object(main, "get_genai_client", return_value=fake_client):
            res = await self.client.post(
                "/api/split-task",
                json={"task_title": "Finish pitch deck", "energy_level": "low", "tone": "calm"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.json()["micro_steps"]), 3)

    async def test_rate_limiter_enforces_429(self):
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=_fake_daily_snapshot()
        )
        with patch.dict("os.environ", {"RATE_LIMIT_PER_MIN": "2"}, clear=False):
            with patch.object(main, "get_genai_client", return_value=fake_client):
                r1 = await self.client.post("/api/journal-to-tasks", json={"journal_text": "one"})
                r2 = await self.client.post("/api/journal-to-tasks", json={"journal_text": "two"})
                r3 = await self.client.post("/api/journal-to-tasks", json={"journal_text": "three"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r3.status_code, 429)

    async def test_til_quiz_happy_path_and_empty_validation(self):
        res_empty = await self.client.post("/api/til-quiz", json={"sparks": [], "journal_summary": ""})
        self.assertEqual(res_empty.status_code, 400)

        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=main._GeminiQuizResponse(
                questions=[
                    main._GeminiQuizQuestion(
                        question="What host must Cloud Run apps bind to?",
                        option_a="0.0.0.0",
                        option_b="127.0.0.1",
                        option_c="localhost",
                        option_d="192.168.0.1",
                        correct_index=0,
                        fun_fact="Binding 0.0.0.0 lets Cloud Run route external traffic.",
                    )
                ]
            )
        )
        with patch.object(main, "get_genai_client", return_value=fake_client):
            res = await self.client.post(
                "/api/til-quiz",
                json={"sparks": [{"topic": "Cloud Run", "takeaway": "Bind 0.0.0.0 and PORT"}]},
            )
        self.assertEqual(res.status_code, 200)
        q = res.json()["questions"][0]
        self.assertEqual(len(q["options"]), 4)
        self.assertEqual(q["correct_index"], 0)

    async def test_mochi_chat_study_assistant_and_validation(self):
        res_empty = await self.client.post("/api/mochi-chat", json={"message": "   "})
        self.assertEqual(res_empty.status_code, 400)

        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            parsed=main.MochiChatResponse(
                reply="Think of binary search like opening a phonebook in the middle each time—halving the search space!",
                suggested_spark=main.TilSpark(
                    topic="Binary Search O(log n)",
                    takeaway="Halving a sorted list on each step finds any target in O(log n) time.",
                    category="study",
                ),
                follow_up_chip="Quiz me on binary search",
            )
        )
        with patch.object(main, "get_genai_client", return_value=fake_client):
            res = await self.client.post(
                "/api/mochi-chat",
                json={"message": "explain binary search simply", "mode": "eli5", "energy_level": "medium"},
            )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("phonebook", body["reply"])
        self.assertEqual(body["suggested_spark"]["topic"], "Binary Search O(log n)")


if __name__ == "__main__":
    unittest.main()
