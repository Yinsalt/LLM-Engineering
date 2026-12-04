import os
import reflex as rx
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

API_KEY = "YOUR_API_KEY"
URL = "ENDPOINT"
MODEL = "YOUR_PREFERRED_MODEL"
SYSTEM_MSG = "You are a tech pirate."

llm = AsyncOpenAI(api_key=os.getenv(API_KEY), base_url=URL)


class State(rx.State):
    history: list[dict[str, str]] = []
    message: str = ""
    processing: bool = False

    @rx.event
    def set_message(self, value: str):
        self.message = value

    @rx.event
    async def send(self):
        if not self.message.strip() or self.processing:
            return

        self.history.append({"role": "user", "content": self.message})
        self.message = ""
        self.processing = True
        yield

        msgs = [{"role": "system", "content": SYSTEM_MSG}] + self.history
        try:
            response = await llm.chat.completions.create(model=MODEL, messages=msgs)
            answer = response.choices[0].message.content
        except Exception as e:
            answer = f"Fehler: {e}"

        self.history.append({"role": "assistant", "content": answer})
        self.processing = False


def message_bubble(m: dict) -> rx.Component:
    is_user = m["role"] == "user"
    return rx.box(
        rx.markdown(m["content"]),
        background_color=rx.cond(is_user, rx.color("accent", 4), rx.color("gray", 3)),
        align_self=rx.cond(is_user, "flex-end", "flex-start"),
        padding="0.5em 1em",
        border_radius="12px",
        max_width="80%",
    )


def index() -> rx.Component:
    return rx.container(
        rx.vstack(
            rx.heading("Chat", size="6"),
            rx.vstack(
                rx.foreach(State.history, message_bubble),
                width="100%",
                spacing="3",
                flex="1",
                overflow_y="auto",
            ),
            rx.form(
                rx.hstack(
                    rx.input(
                        value=State.message,
                        on_change=State.set_message,
                        placeholder="Enter message...",
                        flex="1",
                    ),
                    rx.button("Senden", type="submit", loading=State.processing),
                    width="100%",
                ),
                on_submit=State.send,
                width="100%",
            ),
            height="95vh",
            width="100%",
        ),
        size="2",
    )


app = rx.App()
app.add_page(index, title="Chat")
