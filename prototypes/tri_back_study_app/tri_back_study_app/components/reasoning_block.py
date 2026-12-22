"""Arm 2 step-wise clinical reasoning timeline component."""

from __future__ import annotations

import reflex as rx

from tri_back_study_app.models.chat_types import ReasoningStepItem


def _reasoning_step_card(step: ReasoningStepItem, idx: int) -> rx.Component:
    return rx.box(
        rx.box(idx + 1, class_name="reasoning-step-badge"),
        rx.box(
            rx.text(step["title"], class_name="reasoning-step-title"),
            rx.text(step["summary"], class_name="reasoning-step-summary"),
            class_name="reasoning-step-body",
        ),
        class_name="reasoning-step-card",
    )


def reasoning_block(
    steps: list[ReasoningStepItem],
    fallback_text: str = "",
) -> rx.Component:
    return rx.cond(
        steps.length() > 0,
        rx.box(
            rx.text(
                "How we arrived at this recommendation",
                class_name="reasoning-heading",
            ),
            rx.box(
                rx.foreach(steps, _reasoning_step_card),
                class_name="reasoning-timeline",
            ),
            rx.text(
                "This summary explains how your answers guided the recommendation "
                "above and is not a medical diagnosis.",
                class_name="reasoning-disclaimer",
            ),
            class_name="reasoning-panel",
        ),
        rx.cond(
            fallback_text != "",
            rx.box(
                rx.text(
                    "Clinical reasoning",
                    font_weight="bold",
                    color="var(--blue-800)",
                    margin_bottom="0.35rem",
                ),
                rx.text(fallback_text, class_name="reasoning-block"),
            ),
            rx.fragment(),
        ),
    )
