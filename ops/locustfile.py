"""Start against a local gateway with a Locust host of http://127.0.0.1:8000."""

import os

from locust import HttpUser, between, task


class InferenceUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task
    def route(self):
        key = os.getenv("INFEROPT_API_KEY")
        self.client.post(
            "/v1/chat/completions",
            json={
                "model": "inferopt/auto",
                "messages": [{"role": "user", "content": "Calculate 25 + 17"}],
                "temperature": 0,
                "metadata": {"cache_safe": True, "deadline_ms": 5000},
            },
            headers={"Authorization": "Bearer " + key} if key else {},
        )
