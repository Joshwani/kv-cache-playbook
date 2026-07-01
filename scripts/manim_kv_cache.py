"""Manim scene for the KV-cache decode explainer.

Renders a short animation contrasting cached decode (compute one new K/V row,
reuse the rest) with full recompute (rebuild every K/V row each step), framed by
a simple transformer-block pipeline.

Render a GIF (no LaTeX required, uses Pango text):

    manim -qm --format=gif scripts/manim_kv_cache.py KVCacheFlow

The output lands under ``media/videos/manim_kv_cache/720p30/KVCacheFlow.gif``.
Copy it to ``web/kv-cache-flow.gif`` to update the README hero.
"""

from __future__ import annotations

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    FadeIn,
    FadeOut,
    Flash,
    ManimColor,
    RoundedRectangle,
    Scene,
    Square,
    Text,
    Transform,
    VGroup,
    Write,
    config,
)

BG = ManimColor("#0d1117")
PANEL = ManimColor("#161b22")
BORDER = ManimColor("#2a3441")
EMPTY = ManimColor("#0b0f14")
TEXT = ManimColor("#e6edf3")
MUTED = ManimColor("#9aa7b4")
REUSE = ManimColor("#58a6ff")
FRESH = ManimColor("#3fb950")
RECOMP = ManimColor("#d29922")

config.background_color = BG

N_TOKENS = 6
PIPELINE = ["Token t", "Embed", "Q / K / V", "Attention", "Next token"]


def make_node(label: str) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.12,
        width=1.9,
        height=0.85,
        stroke_color=BORDER,
        stroke_width=2,
        fill_color=PANEL,
        fill_opacity=1.0,
    )
    text = Text(label, font_size=20, color=TEXT)
    return VGroup(box, text)


def make_cache_cells(n: int) -> VGroup:
    cells = VGroup()
    for i in range(n):
        square = Square(
            side_length=0.85,
            stroke_color=BORDER,
            stroke_width=2,
            fill_color=EMPTY,
            fill_opacity=1.0,
        )
        tag = Text(f"t{i}", font_size=18, color=MUTED).move_to(square)
        cells.add(VGroup(square, tag))
    cells.arrange(RIGHT, buff=0.18)
    return cells


class KVCacheFlow(Scene):
    def construct(self) -> None:
        title = Text("KV cache: reuse vs. recompute", font_size=34, color=TEXT).to_edge(UP, buff=0.4)
        self.play(Write(title), run_time=1.0)

        # Pipeline row
        nodes = VGroup(*[make_node(label) for label in PIPELINE])
        nodes.arrange(RIGHT, buff=0.55).next_to(title, DOWN, buff=0.7)
        arrows = VGroup()
        for left, right in zip(nodes[:-1], nodes[1:]):
            arrows.add(
                Arrow(
                    left.get_right(),
                    right.get_left(),
                    buff=0.08,
                    stroke_width=3,
                    color=MUTED,
                    max_tip_length_to_length_ratio=0.3,
                )
            )
        self.play(FadeIn(nodes, shift=UP * 0.2), run_time=0.8)
        self.play(Create(arrows), run_time=0.7)

        qkv_node = nodes[2]
        attn_node = nodes[3]

        # KV cache
        cache_label = Text("KV cache", font_size=22, color=MUTED)
        cells = make_cache_cells(N_TOKENS)
        cache_group = VGroup(cache_label, cells).arrange(DOWN, buff=0.3)
        cache_group.next_to(nodes, DOWN, buff=1.15)
        self.play(FadeIn(cache_group, shift=UP * 0.2), run_time=0.7)

        write_arrow = Arrow(
            qkv_node.get_bottom(),
            cells.get_top() + LEFT * 2.0,
            buff=0.15,
            color=FRESH,
            stroke_width=3,
        )
        read_arrow = Arrow(
            cells.get_top() + RIGHT * 2.0,
            attn_node.get_bottom(),
            buff=0.15,
            color=REUSE,
            stroke_width=3,
        )

        # --- Phase 1: cached decode ---
        self.play(nodes.animate.set_opacity(0.35), arrows.animate.set_opacity(0.25), run_time=0.4)
        phase = Text("Cached decode: compute 1 new K/V, reuse the rest", font_size=24, color=FRESH)
        phase.to_edge(DOWN, buff=0.4)
        self.play(FadeIn(phase), FadeIn(write_arrow), FadeIn(read_arrow), run_time=0.5)

        counter = Text("projections so far: 0", font_size=24, color=TEXT)
        counter.next_to(cache_group, DOWN, buff=0.5)
        self.play(FadeIn(counter), run_time=0.3)

        for t in range(N_TOKENS):
            square = cells[t][0]
            self.play(square.animate.set_fill(FRESH, opacity=1.0).set_stroke(FRESH), run_time=0.3)
            self.play(
                Flash(square, color=FRESH, line_length=0.15, num_lines=10, flash_radius=0.55),
                run_time=0.25,
            )
            if t >= 1:
                self.play(
                    *[cells[j][0].animate.set_fill(REUSE, opacity=1.0).set_stroke(REUSE) for j in range(t)],
                    run_time=0.25,
                )
            new_counter = Text(f"projections so far: {t + 1}", font_size=24, color=TEXT).move_to(counter)
            self.play(Transform(counter, new_counter), run_time=0.2)

        cached_total = Text(f"Cached total: {N_TOKENS} projections", font_size=26, color=FRESH)
        cached_total.move_to(counter)
        self.play(Transform(counter, cached_total), run_time=0.5)
        self.wait(0.9)

        # --- Phase 2: full recompute ---
        self.play(
            FadeOut(phase),
            FadeOut(write_arrow),
            FadeOut(read_arrow),
            *[cells[i][0].animate.set_fill(EMPTY, opacity=1.0).set_stroke(BORDER) for i in range(N_TOKENS)],
            run_time=0.6,
        )
        phase_full = Text("Full recompute: rebuild every K/V, every step", font_size=24, color=RECOMP)
        phase_full.to_edge(DOWN, buff=0.4)
        self.play(FadeIn(phase_full), run_time=0.5)

        running = 0
        for t in range(N_TOKENS):
            running += t + 1
            self.play(
                *[cells[j][0].animate.set_fill(RECOMP, opacity=1.0).set_stroke(RECOMP) for j in range(t + 1)],
                run_time=0.3,
            )
            new_counter = Text(f"projections so far: {running}", font_size=24, color=TEXT).move_to(counter)
            self.play(Transform(counter, new_counter), run_time=0.2)
            if t < N_TOKENS - 1:
                self.play(
                    *[cells[j][0].animate.set_fill(EMPTY, opacity=1.0).set_stroke(BORDER) for j in range(t + 1)],
                    run_time=0.2,
                )

        full_total = running

        # --- Closing comparison ---
        summary = VGroup(
            Text(f"Cached: {N_TOKENS} K/V projections", font_size=28, color=FRESH),
            Text(f"Full recompute: {full_total} K/V projections", font_size=28, color=RECOMP),
            Text(
                f"{full_total / N_TOKENS:.1f}x less projection work, identical outputs",
                font_size=24,
                color=TEXT,
            ),
        ).arrange(DOWN, buff=0.3)
        summary.next_to(cache_group, DOWN, buff=0.5)
        self.play(FadeOut(counter), FadeOut(phase_full), FadeIn(summary), run_time=0.8)
        self.wait(1.6)
