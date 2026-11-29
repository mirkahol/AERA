"""Council members: the interfaces, and implementations backed by Claude models.

Anything with ``assess`` and ``vote`` can sit on the council, and anything with
``moderate`` can chair it, so other model providers plug in by implementing the
two small protocols below.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

import anthropic
from PIL import Image
from pydantic import BaseModel

from aera.council import prompts
from aera.schema import Ballot, Candidate, ExpertReport, ModeratorReport, Usage

T = TypeVar("T", bound=BaseModel)

#: Longest image side sent to a model. Larger images are downscaled first.
MAX_IMAGE_SIDE = 1568


class Abstained(Exception):
    """A model declined, or returned nothing usable, for this frame."""


@dataclass(frozen=True)
class EncodedImage:
    """A frame prepared once and shared by every council member."""

    data: str
    media_type: str = "image/jpeg"

    @classmethod
    def from_jpeg(cls, jpeg: bytes, max_side: int = MAX_IMAGE_SIDE) -> EncodedImage:
        with Image.open(io.BytesIO(jpeg)) as image:
            if max(image.size) > max_side:
                image = image.convert("RGB")
                image.thumbnail((max_side, max_side))
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=88)
                jpeg = buffer.getvalue()
        return cls(data=base64.standard_b64encode(jpeg).decode())

    def block(self) -> dict:
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": self.media_type, "data": self.data},
        }


@runtime_checkable
class Expert(Protocol):
    name: str
    model: str

    def assess(self, image: EncodedImage) -> tuple[ExpertReport, Usage]:
        """First round: an independent report on the frame."""
        ...

    def vote(self, image: EncodedImage, candidates: list[Candidate]) -> tuple[Ballot, Usage]:
        """Second round: votes on findings this expert did not report."""
        ...


@runtime_checkable
class Moderator(Protocol):
    model: str

    def moderate(
        self, image: EncodedImage, candidates: list[Candidate], n_experts: int
    ) -> tuple[ModeratorReport, Usage]: ...


def describe_candidates(candidates: list[Candidate], n_experts: int | None = None) -> str:
    """Candidates as JSON for a prompt. Experts are anonymised to letters.

    Vote tallies are included only when ``n_experts`` is given (for the moderator);
    voting experts see the claims without knowing how many colleagues made them.
    """
    names = sorted({name for c in candidates for name in c.descriptions | c.comments})
    alias = {name: f"Expert {chr(65 + i)}" for i, name in enumerate(names)}
    items = []
    for c in candidates:
        item = {
            "candidate_id": c.id,
            "label_type": c.label_type,
            "severity": c.severity,
            "box": [round(v, 3) for v in c.box],
            "reported_as": [text for _, text in sorted(c.descriptions.items())],
        }
        if n_experts is not None:
            item["reported_as"] = {alias[n]: t for n, t in sorted(c.descriptions.items())}
            item["votes"] = {
                "experts_on_council": n_experts,
                "agree": len(c.agree),
                "disagree": len(c.disagree),
                "unsure": len(c.unsure),
            }
            item["voter_comments"] = {alias[n]: t for n, t in sorted(c.comments.items())}
        items.append(item)
    return json.dumps(items, indent=2)


class _ClaudeMember:
    def __init__(
        self,
        model: str,
        client: anthropic.Anthropic | None = None,
        effort: str = "medium",
        name: str | None = None,
    ):
        self.model = model
        self.name = name or model
        self.effort = effort
        self._client = client or anthropic.Anthropic()

    def _ask(self, system: str, image: EncodedImage, text: str, schema: type[T]) -> tuple[T, Usage]:
        # No refusal fallback is configured on purpose: a council vote has to come
        # from the model it is attributed to, so a declined request is an abstention.
        response = self._client.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": [image.block(), {"type": "text", "text": text}]}],
            output_format=schema,
        )
        usage = response.usage
        spent = Usage(
            input_tokens=usage.input_tokens
            + (usage.cache_creation_input_tokens or 0)
            + (usage.cache_read_input_tokens or 0),
            output_tokens=usage.output_tokens,
        )
        if response.stop_reason == "refusal":
            raise Abstained(f"{self.model} declined the request")
        if response.parsed_output is None:
            raise Abstained(f"{self.model} returned no parsable output ({response.stop_reason})")
        return response.parsed_output, spent


class ClaudeExpert(_ClaudeMember):
    """A council expert backed by one Claude model."""

    def assess(self, image: EncodedImage) -> tuple[ExpertReport, Usage]:
        return self._ask(prompts.EXPERT_SYSTEM, image, prompts.EXPERT_USER, ExpertReport)

    def vote(self, image: EncodedImage, candidates: list[Candidate]) -> tuple[Ballot, Usage]:
        text = "Candidates to vote on:\n" + describe_candidates(candidates)
        return self._ask(prompts.BALLOT_SYSTEM, image, text, Ballot)


class ClaudeModerator(_ClaudeMember):
    """The council's chair, backed by one Claude model."""

    def moderate(
        self, image: EncodedImage, candidates: list[Candidate], n_experts: int
    ) -> tuple[ModeratorReport, Usage]:
        text = "Candidates and votes:\n" + describe_candidates(candidates, n_experts)
        return self._ask(prompts.MODERATOR_SYSTEM, image, text, ModeratorReport)


class ScriptedExpert:
    """An expert that replays fixed answers. For tests, demos and ablations."""

    def __init__(self, name: str, report: ExpertReport, stance: str = "agree"):
        self.name = name
        self.model = f"scripted:{name}"
        self._report = report
        self._stance = stance

    def assess(self, image: EncodedImage) -> tuple[ExpertReport, Usage]:
        return self._report, Usage()

    def vote(self, image: EncodedImage, candidates: list[Candidate]) -> tuple[Ballot, Usage]:
        votes = [
            {
                "candidate_id": c.id,
                "stance": self._stance,
                "severity": c.severity,
                "comment": f"scripted {self._stance}",
            }
            for c in candidates
        ]
        return Ballot.model_validate({"votes": votes}), Usage()
